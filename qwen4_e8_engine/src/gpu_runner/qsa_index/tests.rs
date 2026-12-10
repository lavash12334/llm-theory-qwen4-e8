use super::*;
use crate::gpu_runner::{shader_compiler, MatvecOp, BATCH_STRIDE};
use bytemuck::cast_slice;
use half::f16;
use serde::Deserialize;
use std::{collections::HashMap, sync::mpsc, time::Instant};
use wgpu::util::DeviceExt;

const WIDTH: usize = (HEADS + 1) * DIM;
const INPUT: usize = 2048;
const STATE: usize = MAX_BATCH * BATCH_STRIDE as usize;

#[test]
fn qsa_shaders_compile_without_a_gpu() {
    let compile = shader_compiler(SHADER);
    for entry in ENTRIES { compile(entry, &[]); }
    shader_compiler(hot::SHADER)(hot::ENTRY, &[]);
    shader_compiler(resident::SHADER)(resident::ENTRY, &[]);
}

#[derive(Deserialize)]
struct Oracle {
    columns: Vec<usize>,
    quants: Vec<Vec<i8>>,
    scales: Vec<Vec<f32>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    pos: usize,
    features: Vec<Vec<f32>>,
    query: Vec<Vec<Vec<f32>>>,
    projected: Vec<Vec<f32>>,
    compact: Vec<Vec<f32>>,
    selected: Vec<Vec<usize>>,
}

fn buffer(device: &wgpu::Device, words: usize, usage: Usage) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (words * 4) as u64, usage, mapped_at_creation: false })
}

fn read<T: Pod>(device: &wgpu::Device, buf: &wgpu::Buffer, words: usize) -> Vec<T> {
    let slice = buf.slice(..(words * 4) as u64);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let out = cast_slice(&slice.get_mapped_range()).to_vec();
    buf.unmap();
    out
}

fn copy(enc: &mut wgpu::CommandEncoder, src: &wgpu::Buffer, first: usize, dst: &wgpu::Buffer, off: usize, words: usize) {
    if words > 0 { enc.copy_buffer_to_buffer(src, (first * 4) as u64, dst, (off * 4) as u64, (words * 4) as u64); }
}

fn projection(device: &wgpu::Device, state: &wgpu::Buffer, reference: &Oracle)
    -> (wgpu::ComputePipeline, wgpu::BindGroup, wgpu::BindGroup)
{
    let scale_words = WIDTH * INPUT / 64;
    let mut packed = vec![0u32; scale_words + WIDTH * INPUT / 4];
    for r in 0..WIDTH {
        for (i, &c) in reference.columns.iter().enumerate() {
            let scale = f16::from_f32(reference.scales[r][i]).to_bits();
            packed[r * INPUT / 64 + c / 64] |= u32::from(scale) << ((c / 32 % 2) * 16);
            packed[scale_words + r * INPUT / 4 + c / 4] |= u32::from(reference.quants[r][i] as u8) << ((c % 4) * 8);
        }
    }
    let init = |contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
    let weights = init(cast_slice(&packed), Usage::STORAGE);
    let op = init(bytes_of(&MatvecOp { slab_idx: 0, scales_off: 0, quants_off: (scale_words * 4) as u32,
        m_rows: WIDTH as u32, k_cols: INPUT as u32, x_off: 0, y_off: INPUT as u32, aux_off: 0 }), Usage::UNIFORM);
    let multi = init(bytes_of(&super::super::MultiMatvecOp::zeroed()), Usage::UNIFORM);
    let binding = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
    use wgpu::BufferBindingType::{Storage, Uniform};
    let inputs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None,
        entries: &[binding(0, Storage { read_only: false }), binding(3, Uniform), binding(4, Uniform)] });
    let slabs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None,
        entries: &[0, 1, 2, 3].map(|i| binding(i, Storage { read_only: true })) });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None,
        bind_group_layouts: &[&inputs, &slabs], push_constant_ranges: &[] });
    let module = device.create_shader_module(wgpu::include_wgsl!("../../shaders/gpu_q8.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("QSA projection fixture"), layout: Some(&layout), module: &module, entry_point: Some("q8_matvec_tiled"),
        compilation_options: wgpu::PipelineCompilationOptions { constants: &HashMap::from([
            ("Q8_DIRECT_SLAB".into(), 1.0), ("Q8_BATCH".into(), MAX_BATCH as f64), ("Q8_MERGED".into(), 0.0),
        ]), ..Default::default() }, cache: None,
    });
    let bind = |group, buffers: &[(u32, &wgpu::Buffer)]| device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(group),
        entries: &buffers.iter().map(|&(binding, buf)| wgpu::BindGroupEntry { binding, resource: buf.as_entire_binding() }).collect::<Vec<_>>(),
    });
    let input = bind(0, &[(0, state), (3, &op), (4, &multi)]);
    let slabs = bind(1, &[(0, &weights), (1, &weights), (2, &weights), (3, &weights)]);
    (pipeline, input, slabs)
}

// The Python oracle evaluates RoPE in f64. Bound the error from evaluating
// inverse frequency and the phase in f32 by phase * 3 eps, scaled by the
// rotated pair's norm. Outside RoPE, only the reduction/RMSNorm can differ.
fn rope_error(vector: &[f32], d: usize, pos: usize) -> f32 {
    let rotation = if d < 64 {
        let phase = pos as f64 / 1e7f64.powf((d % 32) as f64 / 32.0);
        vector[d].hypot(vector[d ^ 32]) * (phase as f32 * (3.0 * f32::EPSILON))
    } else { 0.0 };
    2e-5 + rotation
}

fn compact_error(words: &[u32], key: &[f32], pos: usize) -> f32 {
    let mut worst = 0.0f32;
    for (i, &x) in key.iter().enumerate() {
        let block = i / 32 * 32..(i / 32 + 1) * 32;
        let full_scale = key[block.clone()].iter().fold(0.0f32, |a, x| a.max(x.abs())) / 127.0;
        let norm_error = block.map(|d| rope_error(key, d, pos)).fold(0.0f32, f32::max);
        let half = (words[32 + i / 64] >> (16 * (i / 32 % 2))) as u16;
        let scale = f16::from_bits(half).to_f32();
        let q = (words[i / 4] >> (i % 4 * 8)) as u8 as i8;
        let error = (x - f32::from(q) * scale).abs();
        assert!((full_scale - scale).abs() <= full_scale / 1024.0 + norm_error / 127.0);
        assert!(error <= 0.502 * full_scale + 127.0 * (full_scale - scale).abs() + rope_error(key, i, pos), "index key dimension {i}: {error}");
        worst = worst.max(error);
    }
    worst
}

fn oracle_pass(device: &wgpu::Device, queue: &wgpu::Queue, state: &wgpu::Buffer, norms: &wgpu::Buffer, reference: &Oracle) {
    const FIRST: usize = TOP - 1;
    let index = Index::new(device, state, norms, 4096, 2).unwrap();
    let (projection, input, slabs) = projection(device, state, reference);
    let rb = buffer(device, MAX_BATCH * (2 * WIDTH + TOP) + 4 * KEY_WORDS, Usage::COPY_DST | Usage::MAP_READ);
    let selection = buffer(device, MAX_BATCH * TOP, Usage::COPY_DST | Usage::MAP_READ);
    let mut worst = [0.0f32; 3];
    for step in &reference.steps {
        let batch = step.features.len();
        let mut hidden = vec![0.0f32; STATE];
        for (b, row) in step.features.iter().enumerate() {
            for (&c, &x) in reference.columns.iter().zip(row) { hidden[b * BATCH_STRIDE as usize + c] = x; }
        }
        queue.write_buffer(state, 0, cast_slice(&hidden));
        let op = index.stage(queue, 1, step.pos, batch, INPUT as u32, [0, DIM as u32]);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&projection);
            pass.set_bind_group(0, &input, &[]);
            pass.set_bind_group(1, &slabs, &[]);
            pass.dispatch_workgroups((WIDTH / 8) as u32, 1, 1);
        }
        for b in 0..batch { copy(&mut enc, state, b * BATCH_STRIDE as usize + INPUT, &rb, b * WIDTH, WIDTH); }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            index.prepare(&mut pass, &op);
            index.score(&mut pass, &op);
            index.select(&mut pass, &op);
        }
        for b in 0..batch { copy(&mut enc, state, b * BATCH_STRIDE as usize + INPUT, &rb, (batch + b) * WIDTH, WIDTH); }
        copy(&mut enc, &index.keys, (index.groups + FIRST) * KEY_WORDS, &rb, 2 * batch * WIDTH, step.compact.len() * KEY_WORDS);
        index.copy_selected(&mut enc, &op, &selection);
        queue.submit(Some(enc.finish()));
        let actual: Vec<u32> = read(device, &rb, 2 * batch * WIDTH + step.compact.len() * KEY_WORDS);
        let picks: Vec<u32> = read(device, &selection, batch * TOP);
        for b in 0..batch {
            let raw = &actual[b * WIDTH..][..WIDTH];
            for (i, (&a, &want)) in raw.iter().zip(&step.projected[b]).enumerate() {
                let err = (f32::from_bits(a) - want).abs();
                assert!(err <= 2e-5, "projection at pos {} lane {b} dim {i}: {err} (got {}, expected {want})", step.pos, f32::from_bits(a));
                worst[0] = worst[0].max(err);
            }
            let prepared = &actual[(batch + b) * WIDTH..][..HEADS * DIM];
            for (actual, want) in prepared.chunks_exact(DIM).zip(&step.query[b]) {
                for (d, &a) in actual.iter().enumerate() {
                    let err = (f32::from_bits(a) - want[d]).abs();
                    assert!(err <= rope_error(want, d, step.pos + b), "prepared Q at pos {} lane {b} dim {d}: {err}", step.pos);
                    worst[1] = worst[1].max(err);
                }
            }
            assert_eq!(selected_rows(&picks[b * TOP..][..TOP], step.pos + b + 1).unwrap(), step.selected[b], "causal selection at {} lane {b}", step.pos);
        }
        for (g, key) in step.compact.iter().enumerate() {
            worst[2] = worst[2].max(compact_error(&actual[2 * batch * WIDTH + g * KEY_WORDS..][..KEY_WORDS], key, (FIRST + g) * GROUP));
        }
    }
    eprintln!("QSA CPU parity incl. partial rollback: max projection={:.2e}, prepared Q={:.2e}, dequant K={:.2e}", worst[0], worst[1], worst[2]);
}

fn tiled_pass(device: &wgpu::Device, queue: &wgpu::Queue, state: &wgpu::Buffer, norms: &wgpu::Buffer, max_seq: usize) {
    let index = Index::new(device, state, norms, max_seq, 1).unwrap();
    let mut keys = vec![0u32; index.groups * KEY_WORDS];
    let pattern = |g: usize| ((g * 1237 ^ (g >> 3)) % 61) as u32;
    for (g, key) in keys.chunks_exact_mut(KEY_WORDS).enumerate() {
        key[0] = pattern(g);
        key[32] = 0x3c00; // Exactly 1.0: intentionally many ties across tiles.
    }
    let mut hidden = vec![0.0f32; STATE];
    for b in 0..MAX_BATCH { hidden[b * BATCH_STRIDE as usize + INPUT + b] = 1.0; }
    queue.write_buffer(state, 0, cast_slice(&hidden));
    queue.write_buffer(&index.keys, 0, cast_slice(&keys));
    let pos = max_seq - MAX_BATCH;
    let op = index.stage(queue, 0, pos, MAX_BATCH, INPUT as u32, [0, DIM as u32]);
    let rb = buffer(device, MAX_BATCH * TOP, Usage::COPY_DST | Usage::MAP_READ);
    // Wall incl. synchronization, not model throughput or GPU timestamps.
    let run = |f: &dyn Fn(&mut wgpu::ComputePass)| {
        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        f(&mut enc.begin_compute_pass(&Default::default()));
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        start.elapsed().as_secs_f64() * 1e3
    };
    device.poll(wgpu::Maintain::Wait);
    let score_ms = run(&|pass| index.score(pass, &op));
    let select_ms = run(&|pass| index.select(pass, &op));
    let mut enc = device.create_command_encoder(&Default::default());
    index.copy_selected(&mut enc, &op, &rb);
    queue.submit(Some(enc.finish()));
    let actual: Vec<u32> = read(device, &rb, MAX_BATCH * TOP);
    for lane in 0..MAX_BATCH {
        let visible = (pos + lane + 1) / GROUP;
        let mut sorted: Vec<u32> = (0..visible as u32).collect();
        sorted.sort_unstable_by_key(|&g| (std::cmp::Reverse(if lane == 0 { pattern(g as usize) } else { 0 }), g));
        assert_eq!(&actual[lane * TOP..][..TOP], &sorted[..TOP], "{max_seq} lane={lane} ranked IDs");
    }
    eprintln!("QSA synthetic {max_seq} B=4 wall (submit + wait): scoring {score_ms:.3} ms, top-k {select_ms:.3} ms; exact ties and picks");
}

fn scatter_pass(device: &wgpu::Device, queue: &wgpu::Queue) {
    const CAP: usize = 12;
    const POS: usize = 130;
    const SEALED: usize = 128;
    use hot::{ROW_WORDS, MAP_WORDS, RECENT_ROWS};
    let words: Vec<u32> = (0..(POS + MAX_BATCH) * ROW_WORDS).map(|i| (i as u32).wrapping_mul(0x517c_c1b7)).collect();
    let mut gpu = hot::GpuSlots::new(device, CAP);
    let mut slots = hot::Slots::new(CAP);
    let region = (CAP + RECENT_ROWS) * ROW_WORDS;
    let readback = buffer(device, region + MAX_BATCH * MAP_WORDS, Usage::MAP_READ | Usage::COPY_DST);
    queue.write_buffer(&gpu.rows, (CAP * ROW_WORDS * 4) as u64, cast_slice(&words[SEALED * ROW_WORDS..]));
    for (lanes, misses, evicted) in [
        ([vec![0, 1, 2, 3, 128, 130], vec![0, 1, 5, 131]], 5, 0),
        ([vec![0, 1, 2, 3, 128, 130], vec![0, 1, 5, 131]], 0, 0),
        ([vec![0, 6, 9, 10, 11, 12, 128, 130], vec![0, 13, 14, 15, 16, 131]], 9, 2),
    ] {
        let plan = slots.plan(&lanes, POS, SEALED).unwrap();
        assert_eq!((plan.misses.len(), plan.evicted), (misses, evicted));
        let start = Instant::now();
        let bytes = gpu.pack(&words, &plan);
        assert_eq!(bytes, misses * (ROW_WORDS + 1) * 4);
        gpu.stage(queue, &plan);
        let mut enc = device.create_command_encoder(&Default::default());
        gpu.scatter(&mut enc.begin_compute_pass(&Default::default()), &plan);
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut enc = device.create_command_encoder(&Default::default());
        copy(&mut enc, &gpu.rows, 0, &readback, 0, region);
        copy(&mut enc, &gpu.lane_map, 0, &readback, region, lanes.len() * MAP_WORDS);
        queue.submit(Some(enc.finish()));
        let out: Vec<u32> = read(device, &readback, region + lanes.len() * MAP_WORDS);
        for (b, rows) in lanes.iter().enumerate() {
            let map = &out[region + b * MAP_WORDS..][..MAP_WORDS];
            assert_eq!(map[0] as usize, rows.len());
            for (&row, &slot) in rows.iter().zip(&map[1..]) {
                assert_eq!(&out[slot as usize * ROW_WORDS..][..ROW_WORDS], &words[row * ROW_WORDS..][..ROW_WORDS]);
            }
        }
        eprintln!("QSA scatter {misses} misses/{evicted} evictions: {bytes} upload bytes (+ lane map), pack + submit + wait {ms:.3} ms");
    }
}

#[test]
#[ignore = "requires a Vulkan GPU with subgroups"]
fn resident_map_on_vulkan() {
    use crate::gpu_runner::LayerOp;
    use hot::MAP_WORDS;
    use resident::RESIDENT_ROWS;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default()
    })).expect("Vulkan adapter");
    eprintln!("QSA resident fixture on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::SUBGROUP, required_limits: adapter.limits(), ..Default::default()
    }, None)).unwrap();
    let state = buffer(&device, QSA_PREFILL_BATCH * BATCH_STRIDE as usize, Usage::STORAGE | Usage::COPY_DST);
    let norms = buffer(&device, DIM, Usage::STORAGE);
    let index = Index::new(&device, &state, &norms, 8192, 2).unwrap();
    let slots = hot::GpuSlots::allocate(&device, RESIDENT_ROWS, RESIDENT_ROWS).unwrap();
    let ops = buffer(&device, 2 * OPS_STRIDE as usize / 4, Usage::UNIFORM | Usage::COPY_DST);
    let maps = resident::ResidentMap::new(&device, index.candidates(), &slots.lane_map, &ops);
    let pitch = TOP + MAP_WORDS;
    let readback = buffer(&device, QSA_PREFILL_BATCH * pitch, Usage::MAP_READ | Usage::COPY_DST);
    let score = |g: usize, b: usize| ((g * 1237 ^ (g >> 3) ^ b * 381) % 61) as u32;
    let mut keys = vec![0u32; RESIDENT_ROWS / GROUP * KEY_WORDS];
    for (g, key) in keys.chunks_exact_mut(KEY_WORDS).enumerate() {
        key[0] = score(g, 0) | (score(g, 1) << 8);
        key[32] = 0x3c00; // unit scale, including exact score ties
    }
    queue.write_buffer(&index.keys, (index.groups * KEY_WORDS * 4) as u64, cast_slice(&keys));
    for lane in 0..QSA_PREFILL_BATCH {
        let offset = lane * BATCH_STRIDE as usize + INPUT + lane % 2;
        queue.write_buffer(&state, (offset * 4) as u64, bytes_of(&1.0f32));
    }
    for (pos, batch) in [(2048, 4), (2050, 4), (3072, 16), (4080, 16), (4095, 1)] {
        let selected = index.stage(&queue, 1, pos, batch, INPUT as u32, [0, DIM as u32]);
        let (base, stride) = selected.selection_layout();
        queue.write_buffer(&ops, OPS_STRIDE, bytes_of(&LayerOp {
            p0: 0, p1: 0, p2: RESIDENT_ROWS as u32, p3: pos as u32, p4: 0, p5: base, p6: stride, p7: 0,
        }));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            index.score(&mut pass, &selected);
            index.select(&mut pass, &selected);
        }
        maps.dispatch(&mut enc.begin_compute_pass(&Default::default()), OPS_STRIDE as u32, batch as u32);
        index.copy_selected(&mut enc, &selected, &readback);
        copy(&mut enc, &slots.lane_map, 0, &readback, batch * TOP, batch * MAP_WORDS);
        queue.submit(Some(enc.finish()));
        let actual: Vec<u32> = read(&device, &readback, batch * pitch);
        for lane in 0..batch {
            let visible = pos + lane + 1;
            let picks = &actual[lane * TOP..][..TOP];
            let mut ranked: Vec<_> = (0..visible / GROUP).collect();
            ranked.sort_unstable_by_key(|&g| (std::cmp::Reverse(score(g, lane % 2)), g));
            assert_eq!(picks, ranked[..TOP].iter().map(|&g| g as u32).collect::<Vec<_>>(), "{visible} ranked IDs");
            let rows = selected_rows(picks, visible).unwrap();
            let map = &actual[batch * TOP + lane * MAP_WORDS..];
            assert_eq!(map[0], ((lane as u32) << 16) | rows.len() as u32, "{visible} lane header");
            let expected: Vec<_> = rows.iter().map(|row| (RESIDENT_ROWS + row) as u32).collect();
            assert_eq!(&map[1..1 + rows.len()], expected, "{visible} causal slot order");
        }
    }
}

#[test]
#[ignore = "requires exclusive access to a Vulkan GPU with subgroups and the pinned Python oracle"]
fn qsa_index_and_hot_slots_on_vulkan() {
    let reference: Oracle = serde_json::from_reader(std::fs::File::open(std::env::var_os("QWEN4_QSA_ORACLE").unwrap()).unwrap()).unwrap();
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("Vulkan adapter");
    eprintln!("QSA fixture on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::SUBGROUP, required_limits: adapter.limits(), ..Default::default()
    }, None)).unwrap();
    let state = buffer(&device, STATE, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST);
    let norm: Vec<_> = reference.q_norm.iter().chain(&reference.k_norm).map(|&x| f16::from_f32(x).to_bits()).collect();
    let norms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: cast_slice(&norm), usage: Usage::STORAGE });
    oracle_pass(&device, &queue, &state, &norms, &reference);
    for len in [32768, 131072, crate::gpu_runner::MAX_QSA_SEQ, crate::gpu_runner::EXPERIMENTAL_QSA_SEQ] {
        tiled_pass(&device, &queue, &state, &norms, len);
    }
    scatter_pass(&device, &queue);
}
