use super::{shader_compiler, LayerOp, MoeOp, BATCH_STRIDE, MAX_BATCH, OFF_MOE_ACT, OFF_MOE_GU, OFF_X_ROT};
use wgpu::{util::DeviceExt, BufferBindingType::{Storage, Uniform}, BufferUsages as Usage};

const FUSED: &str = "swiglu_fwht_down";
const K: u32 = 512;
const SLOTS: u32 = 8;
const GUARD: u32 = 0x7fc0_00ab;
const WORDS: usize = BATCH_STRIDE as usize * MAX_BATCH + 32;

#[test]
fn fused_probe_compiles_without_gpu() {
    shader_compiler(include_str!("../shaders/gpu_swiglu_fwht.wgsl"))(FUSED, &[]);
}

#[test]
#[ignore = "requires exclusive access to a Vulkan GPU with subgroup support"]
fn swiglu_down_fwht_matches_split_on_vulkan() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default()
    })).expect("Vulkan adapter");
    eprintln!("SwiGLU/down FWHT bitwise check on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::SUBGROUP, required_limits: adapter.limits(), ..Default::default()
    }, None)).unwrap();
    let layers = device.create_shader_module(wgpu::include_wgsl!("../shaders/gpu_layers.wgsl"));
    let e8 = device.create_shader_module(wgpu::include_wgsl!("../shaders/gpu_e8.wgsl"));
    let fusion = device.create_shader_module(wgpu::include_wgsl!("../shaders/gpu_swiglu_fwht.wgsl"));
    let init = |contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
    let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (WORDS * 4) as u64, usage, mapped_at_creation: false });
    let state = buffer(Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC);
    let readback = buffer(Usage::COPY_DST | Usage::MAP_READ);
    let mut seed = 0x64_cf33beu32;
    let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
    let signs_off = 11;
    let signs: Vec<u32> = (0..signs_off + K).map(|i| {
        if i < signs_off { GUARD } else if random() >> 31 == 0 { 1.0f32.to_bits() } else { (-1.0f32).to_bits() }
    }).collect();
    let signs = init(bytemuck::cast_slice(&signs), Usage::STORAGE);
    let swiglu_op = LayerOp { p0: OFF_MOE_GU, p1: OFF_MOE_ACT, p2: K, p3: 2 * K, p4: 0, p5: 0, p6: 0, p7: 0 };
    let fwht_op = MoeOp {
        tensor_base: 0, m_rows: 2048, k_cols: K, is_high: 1, signs_off,
        x_off: OFF_MOE_ACT, x_rot_off: OFF_X_ROT, y_off: 0, sh_out_off: 0, top8_idx_off: 0, top8_w_off: 0, sub_gain_low: 0.60,
    };
    let swiglu_op = init(bytemuck::bytes_of(&swiglu_op), Usage::UNIFORM);
    let fwht_op = init(bytemuck::bytes_of(&fwht_op), Usage::UNIFORM);
    let fusion_op = init(bytemuck::cast_slice(&[OFF_MOE_GU, OFF_MOE_ACT, OFF_X_ROT, signs_off, K]), Usage::UNIFORM);
    let dummy = init(&[0u8; 128], Usage::STORAGE);
    let rw = Storage { read_only: false };
    let r = Storage { read_only: true };
    let pipeline = |name, module, bindings: &[(u32, wgpu::BufferBindingType, &wgpu::Buffer)]| {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(name), entries: &bindings.iter().map(|&(binding, ty, _)| wgpu::BindGroupLayoutEntry {
                binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            }).collect::<Vec<_>>(),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(name), bind_group_layouts: &[&bgl], push_constant_ranges: &[],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name), layout: &bgl, entries: &bindings.iter().map(|&(binding, _, buf)| wgpu::BindGroupEntry {
                binding, resource: buf.as_entire_binding(),
            }).collect::<Vec<_>>(),
        });
        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name), layout: Some(&layout), module, entry_point: Some(name),
            cache: None, compilation_options: Default::default(),
        });
        (p, bg)
    };
    let swiglu = pipeline("swiglu_batch", &layers, &[(0, rw, &state), (5, Uniform, &swiglu_op)]);
    let fwht = pipeline("fwht_batch", &e8, &[(0, rw, &state), (1, r, &dummy), (2, r, &signs), (3, r, &dummy), (4, Uniform, &fwht_op)]);
    let fused = pipeline(FUSED, &fusion, &[(0, rw, &state), (1, r, &signs), (2, Uniform, &fusion_op)]);
    let run = |input: &[u32], bs, combined| {
        queue.write_buffer(&state, 0, bytemuck::cast_slice(input));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            if combined {
                p.set_pipeline(&fused.0);
                p.set_bind_group(0, &fused.1, &[]);
            } else {
                p.set_pipeline(&swiglu.0);
                p.set_bind_group(0, &swiglu.1, &[]);
                p.dispatch_workgroups(2, SLOTS, bs);
                p.set_pipeline(&fwht.0);
                p.set_bind_group(0, &fwht.1, &[]);
            }
            p.dispatch_workgroups(SLOTS, bs, 1);
        }
        enc.copy_buffer_to_buffer(&state, 0, &readback, 0, state.size());
        queue.submit(Some(enc.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let words = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range()).to_vec();
        readback.unmap();
        words
    };
    let mut checked = 0;
    let mut mismatches = [0, 0];
    for case in 0..4 {
        let mut input = vec![GUARD; WORDS];
        for lane in 0..MAX_BATCH {
            let base = lane * BATCH_STRIDE as usize + OFF_MOE_GU as usize;
            for s in 0..SLOTS as usize {
                for i in 0..K as usize {
                    let unit = (random() >> 8) as f32 / 8388608.0 - 1.0;
                    let other = (random() >> 8) as f32 / 8388608.0 - 1.0;
                    let pair = match case {
                        0 => (unit * 4.0, other * 4.0),
                        1 => (unit * 0.005, other * 0.02),
                        2 => ([0.0, -0.0, -80.0, 80.0, -20.0, 20.0, unit, -unit][(i + lane + s) % 8], other * 50.0),
                        _ => (0.625 + unit * 0.00001, if i % 2 == 0 { 2.0 + other * 0.000001 } else { -2.0 + other * 0.000001 }),
                    };
                    let src = base + s * 2 * K as usize + i;
                    input[src] = pair.0.to_bits();
                    input[src + K as usize] = pair.1.to_bits();
                }
            }
        }
        for bs in 1..=MAX_BATCH {
            let expected = run(&input, bs as u32, false);
            let actual = run(&input, bs as u32, true);
            for (i, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
                let lane = i / BATCH_STRIDE as usize;
                let off = (i % BATCH_STRIDE as usize) as u32;
                let range = [OFF_MOE_ACT, OFF_X_ROT].iter().position(|&p| (p..p + SLOTS * K).contains(&off));
                if let Some(which) = range.filter(|_| lane < bs) {
                    checked += 1;
                    assert!(f32::from_bits(e).is_finite() && f32::from_bits(a).is_finite(), "case={case} B={bs} state word {i}: missing/nonfinite write");
                    if e != a {
                        mismatches[which] += 1;
                        if mismatches[which] <= 4 {
                            eprintln!("case={case} B={bs} output={which} lane={lane} word={off}: split {e:08x}, fused {a:08x}");
                        }
                    }
                } else {
                    assert_eq!(e, input[i], "split wrote input/guard: case={case} B={bs} state word {i}");
                    assert_eq!(a, input[i], "fused wrote input/guard: case={case} B={bs} state word {i}");
                }
            }
        }
    }
    eprintln!("{checked} compared FP32 words across B=1..4, all eight slots; {} CSR-input and {} FWHT mismatches; guard words intact", mismatches[0], mismatches[1]);
    assert_eq!(mismatches, [0, 0], "SwiGLU + down FWHT did not match the split dispatches bitwise");
}
