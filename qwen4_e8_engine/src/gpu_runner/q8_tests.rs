use super::{MatvecOp, MultiMatvecOp, BATCH_STRIDE, MAX_BATCH, QSA_PREFILL_BATCH};
use half::f16;
use std::collections::HashMap;
use wgpu::{util::DeviceExt, BufferUsages as Usage};

fn append_tile4_weights(words: &mut Vec<u32>, rows: u32, cols: u32, sample: &mut impl FnMut() -> u32) -> (u32, u32) {
    words.resize(words.len().next_multiple_of(4) + 4, 0xcccc_cccc);
    let scales = words.len() as u32 * 4;
    // Scale layout: [four-row tile][Q8 block][two FP16 pairs].
    for _ in 0..rows * cols / 64 {
        let mut scale = || f16::from_f32((sample() >> 16) as f32 / 65536.0 - 0.5).to_bits();
        words.push(u32::from(scale()) | (u32::from(scale()) << 16));
    }
    let quants = words.len() as u32 * 4;
    // Quant layout: [four-row tile][block][int8 quad][row].
    words.extend((0..rows * cols / 4).map(|_| sample()));
    (scales, quants)
}

#[test]
#[ignore = "requires exclusive access to a Vulkan GPU with subgroup support"]
fn packed_q8_wide_prefill_matches_independent_tiles_on_vulkan() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })).expect("Vulkan adapter");
    eprintln!("Q8 bitwise check on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::SUBGROUP,
        required_limits: adapter.limits(),
        ..Default::default()
    }, None)).unwrap();
    let module = device.create_shader_module(wgpu::include_wgsl!("../shaders/gpu_q8.wgsl"));

    const X: u32 = 12;
    const UNWRITTEN: u32 = 0x7fc0_00ab;
    const TILE_WORDS: usize = BATCH_STRIDE as usize * MAX_BATCH;
    const STATE_WORDS: usize = BATCH_STRIDE as usize * QSA_PREFILL_BATCH;
    let buffer = |label, usage| device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label), size: (STATE_WORDS * 4) as u64, usage, mapped_at_creation: false,
    });
    let state = buffer("Q8 fixture input/output", Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC);
    let readback = buffer("Q8 fixture readback", Usage::MAP_READ | Usage::COPY_DST);
    let init = |label: &str, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label), contents, usage,
    });
    let layout_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
    };
    use wgpu::BufferBindingType::{Storage, Uniform};
    let state_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None, entries: &[
            layout_entry(0, Storage { read_only: false }), layout_entry(3, Uniform), layout_entry(4, Uniform),
        ],
    });
    let weights_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None, entries: &[layout_entry(0, Storage { read_only: true })],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[&state_layout, &weights_layout], push_constant_ranges: &[],
    });

    let mut seed = 0x493f_2a91u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for (name, merged, cols, rows, outputs) in [
        ("standalone K=256", false, 256, [1028, 0, 0, 0], [8196, 0, 0, 0]),
        ("standalone K=4096", false, 4096, [2048, 0, 0, 0], [10252, 0, 0, 0]),
        ("merged four targets", true, 2048, [4, 12, 8, 4], [8196, 8256, 8236, 11004]),
    ] {
        let mut weights = Vec::new();
        let mut mop = MultiMatvecOp {
            x_off: X, k_cols: cols, n_targets: 0, total_rows: 0,
            slabs: [0; 4], scales: [0; 4], quants: [0; 4], m_rows: rows, y_offs: outputs, row_starts: [0; 4],
        };
        for (i, &m) in rows.iter().enumerate().filter(|&(_, &m)| m != 0) {
            (mop.scales[i], mop.quants[i]) = append_tile4_weights(&mut weights, m, cols, &mut sample);
            mop.row_starts[i] = mop.total_rows;
            mop.total_rows += m;
            mop.n_targets += 1;
        }
        let op = MatvecOp {
            slab_idx: 0, scales_off: mop.scales[0], quants_off: mop.quants[0], m_rows: rows[0],
            k_cols: cols, x_off: X, y_off: outputs[0], aux_off: 0,
        };
        let uniform = init("Q8 standalone op", bytemuck::bytes_of(&op), Usage::UNIFORM);
        let multi = init("Q8 merged op", bytemuck::bytes_of(&mop), Usage::UNIFORM);
        let packed = init("Q8 packed fixture weights", bytemuck::cast_slice(&weights), Usage::STORAGE);
        let state_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &state_layout, entries: &[(0, &state), (3, &uniform), (4, &multi)]
                .map(|(binding, buf)| wgpu::BindGroupEntry { binding, resource: buf.as_entire_binding() }),
        });
        let weights_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &weights_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: packed.as_entire_binding() }],
        });
        let mut input = vec![UNWRITTEN; STATE_WORDS];
        for b in 0..QSA_PREFILL_BATCH {
            let start = b * BATCH_STRIDE as usize + X as usize;
            for word in &mut input[start..start + cols as usize] {
                *word = (((sample() >> 16) as i32 - 32768) as f32 / 32768.0).to_bits();
            }
        }
        let run = |input: &[u32], tiles| {
            let entry = "q8_matvec_packed";
            let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &HashMap::from([
                        ("Q8_BATCH".into(), MAX_BATCH as f64), ("Q8_MERGED".into(), f64::from(u8::from(merged))),
                    ]),
                    ..Default::default()
                },
                cache: None,
            });
            queue.write_buffer(&state, 0, bytemuck::cast_slice(input));
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&p);
                cp.set_bind_group(0, &state_bg, &[]);
                cp.set_bind_group(1, &weights_bg, &[]);
                cp.dispatch_workgroups(mop.total_rows.div_ceil(8), 1, tiles);
            }
            let bytes = (input.len() * 4) as u64;
            enc.copy_buffer_to_buffer(&state, 0, &readback, 0, bytes);
            queue.submit(Some(enc.finish()));
            let slice = readback.slice(..bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
            device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let words = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range()).to_vec();
            readback.unmap();
            words
        };
        let actual = run(&input, (QSA_PREFILL_BATCH / MAX_BATCH) as u32);
        let mut restored = actual.clone();
        for (i, tile) in input.chunks_exact(TILE_WORDS).enumerate() {
            let expected = run(tile, 1);
            assert!(actual[i * TILE_WORDS..][..TILE_WORDS] == expected, "{name} projection tile {i} changed");
        }
        for b in 0..QSA_PREFILL_BATCH {
            for (&m, &y) in rows.iter().zip(&outputs).filter(|&(&m, _)| m != 0) {
                let start = b * BATCH_STRIDE as usize + y as usize;
                for word in &mut restored[start..start + m as usize] {
                    assert!(f32::from_bits(*word).is_finite(), "{name} lane {b} unwritten/non-finite output");
                    *word = UNWRITTEN;
                }
            }
        }
        assert!(restored == input, "{name} changed input or guards");
    }
}
