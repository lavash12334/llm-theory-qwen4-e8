use super::*;
use crate::gpu_runner::{shader_compiler, LayerOp, BATCH_STRIDE, MAX_BATCH, OFF_ATTN_CORE,
    OFF_K_RAW, OFF_QKV_ACT, OFF_Q_ROT, OFF_V_RAW, OPS_STRIDE};
use bytemuck::{bytes_of, cast_slice};
use half::f16;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

#[test]
fn layout_caps_gpu_and_seals_only_full_committed_pages() {
    for mtp in [false, true] {
        let layout = Layout::new(513, mtp);
        let per_page = (10 + usize::from(mtp)) * 69_632;
        assert_eq!(layout.gpu_bytes(), 9 * per_page);
        assert_eq!(layout.page_words() as usize * 4, per_page);
        assert_eq!(layout.copy_span(7, Part::Target), (7 * per_page as u64, 696_320));
        if mtp { assert_eq!(layout.copy_span(7, Part::Mtp), ((7 * per_page + 696_320) as u64, 69_632)); }
    }
    let mut backing = Backing::default();
    assert_eq!(backing.unsealed(63), 0..0);
    assert_eq!(backing.unsealed(64), 0..1);
    backing.pages.push(Box::new([]));
    assert_eq!(backing.unsealed(127), 1..1);
    assert_eq!(backing.unsealed(128), 1..2);
    assert_eq!(Layout::new(MAX_DENSE_SEQ, true).gpu_bytes(), 24_510_464);
}

#[test]
fn paged_q8_kernels_compile_without_gpu() {
    let compile = shader_compiler(SHADER);
    for mtp in [false, true] {
        let constants = [("PAGE_WORDS", f64::from(Layout::new(1024, mtp).page_words()))];
        compile(QK_ENTRY, &constants);
        compile(GQA_ENTRY, &constants);
    }
}

const D: usize = 256;
const ROW_WORDS: usize = ROW_BYTES / 4;
const VECTOR_WORDS: usize = VECTOR_BYTES / 4;

fn pattern(seed: usize, dim: usize) -> f32 {
    let x = (seed.wrapping_mul(173) + dim * 51 + dim * dim * 17) % 397;
    (x as f32 - 198.0) / 123.1
}

fn vector_offset(layout: Layout, layer: usize, pos: usize) -> usize {
    (pos / PAGE_TOKENS) * layout.page_words() as usize
        + layer * LAYER_PAGE_BYTES / 4 + (pos % PAGE_TOKENS) * ROW_WORDS
}

fn scale_at(words: &[u32], d: usize) -> f32 {
    let scale = (words[64 + d / 64] >> (16 * ((d / 32) % 2))) as u16;
    f16::from_bits(scale).to_f32()
}

fn dequant(words: &[u32], d: usize) -> f32 {
    let q = (words[d / 4] >> (8 * (d % 4))) as u8 as i8;
    q as f32 * scale_at(words, d)
}

fn rms_rope(raw: &[f32], weights: &[f16], pos: usize) -> [f32; D] {
    let inv = (raw.iter().map(|x| x * x).sum::<f32>() / D as f32 + 1e-6).sqrt().recip();
    let normalized: [f32; D] = std::array::from_fn(|i| raw[i] * inv * (1.0 + weights[i].to_f32()));
    std::array::from_fn(|i| {
        let pair = i % 32;
        let angle = pos as f32 / 1e7f32.powf(pair as f32 / 32.0);
        match i {
            0..32 => normalized[i] * angle.cos() - normalized[i + 32] * angle.sin(),
            32..64 => normalized[i] * angle.cos() + normalized[i - 32] * angle.sin(),
            _ => normalized[i],
        }
    })
}

fn check_attention(state: &[f32], input: &[f32], words: &[u32], layout: Layout, layer: usize,
                   pos: usize, b: usize) -> f32 {
    // Use the captured Q8 rows but an independent f64 dense softmax. Check
    // both query groups of the two KV heads, and both edges of each group.
    let b_off = b * BATCH_STRIDE as usize;
    let mut max_error = 0.0f32;
    for h in [0, 7, 8, 15] {
        let q = &state[b_off + OFF_Q_ROT as usize + h * D..][..D];
        let first = |t| vector_offset(layout, layer, t) + (h / 8) * 2 * VECTOR_WORDS;
        let logits: Vec<f64> = (0..=pos + b).map(|t| {
            let k = &words[first(t)..];
            (0..D).map(|d| f64::from(q[d]) * f64::from(dequant(k, d))).sum::<f64>() / 16.0
        }).collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = logits.into_iter().map(|s| (s - max).exp()).collect();
        let exp_sum: f64 = weights.iter().sum();
        for d in 0..D {
            let gate = input[b_off + OFF_QKV_ACT as usize + h * 2 * D + D + d];
            let sigmoid = 1.0 / (1.0 + (-f64::from(gate)).exp());
            let v = weights.iter().enumerate().map(|(t, w)| {
                w * f64::from(dequant(&words[first(t) + VECTOR_WORDS..], d))
            }).sum::<f64>() / exp_sum;
            let output = state[b_off + OFF_ATTN_CORE as usize + h * D + d];
            let error = (output - (v * sigmoid) as f32).abs();
            assert!(error < 2e-4, "pos={pos} B lane={b} qh={h} d={d}: error {error}");
            max_error = max_error.max(error);
        }
    }
    max_error
}

#[test]
#[ignore = "requires exclusive access to a Vulkan GPU with subgroups"]
fn paged_q8_causal_attention_and_ram_seals_on_vulkan() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default()
    })).expect("Vulkan adapter");
    eprintln!("Paged KV fixture on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::SUBGROUP, required_limits: adapter.limits(), ..Default::default()
    }, None)).unwrap();
    let layout = Layout::new(MAX_DENSE_SEQ, true);
    let mut kv = PagedKv::new(&device, layout).unwrap();
    let layer = TARGET_LAYERS - 1;
    let mut words = vec![0u32; layout.gpu_bytes() / 4];
    for pos in 0..MAX_DENSE_SEQ {
        for (v, vec) in words[vector_offset(layout, layer, pos)..][..ROW_WORDS].chunks_exact_mut(VECTOR_WORDS).enumerate() {
            for (w, q) in vec[..64].iter_mut().enumerate() {
                *q = u32::from_le_bytes(std::array::from_fn(|j| (119.0 * pattern(pos * 4 + v, w * 4 + j) / 1.61) as i8 as u8));
            }
            for (pair, scales) in vec[64..].iter_mut().enumerate() {
                let low = u32::from(f16::from_f32(0.004 * (pair + 1) as f32).to_bits());
                *scales = low | (u32::from(f16::from_f32(0.008 + 0.002 * v as f32).to_bits()) << 16);
            }
        }
    }
    queue.write_buffer(&kv.gpu, 0, cast_slice(&words));
    let state_bytes = u64::from(BATCH_STRIDE) * MAX_BATCH as u64 * 4;
    let state = create_buffer(&device, "fixture state", state_bytes, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST).unwrap();
    let ops = create_buffer(&device, "fixture ops", 2 * OPS_STRIDE, Usage::UNIFORM | Usage::COPY_DST).unwrap();
    let rb = create_buffer(&device, "fixture readback", state_bytes + (MAX_BATCH * ROW_BYTES) as u64, Usage::MAP_READ | Usage::COPY_DST).unwrap();
    let weights: Vec<f16> = (0..2 * D).map(|d| f16::from_f32(0.12 * pattern(41, d))).collect();
    let fp = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: cast_slice(&weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>()), usage: Usage::STORAGE,
    });
    let binding = |binding, ty, dynamic| wgpu::BindGroupLayoutEntry {
        binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
    };
    use wgpu::BufferBindingType::{Storage, Uniform};
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[
        binding(0, Storage { read_only: false }, false), binding(1, Storage { read_only: true }, false),
        binding(2, Storage { read_only: false }, false), binding(5, Uniform, true),
    ] });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl, entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: state.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: fp.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: kv.gpu.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &ops, offset: 0, size: std::num::NonZeroU64::new(OPS_STRIDE),
        }) },
    ] });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
    let module = device.create_shader_module(wgpu::include_wgsl!("../../shaders/gpu_paged_kv.wgsl"));
    let make = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry), layout: Some(&pl), module: &module, entry_point: Some(entry), cache: None,
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &HashMap::from([("PAGE_WORDS".to_owned(), f64::from(layout.page_words()))]), ..Default::default()
        },
    });
    let (qk, gqa) = (make(QK_ENTRY), make(GQA_ENTRY));
    let gpu = kv.gpu.clone();
    let run = |pos: usize, bs: usize, layer: usize, kv_only: bool, seed: usize| -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        let mut input = vec![-999.0f32; state_bytes as usize / 4];
        for b in 0..bs {
            let base = b * BATCH_STRIDE as usize;
            for (i, x) in input[base + OFF_QKV_ACT as usize..][..32 * D].iter_mut().enumerate() { *x = pattern(seed + b, i); }
            for (i, x) in input[base + OFF_K_RAW as usize..][..2 * D].iter_mut().enumerate() { *x = pattern(seed + 2 * b, i); }
            for (i, x) in input[base + OFF_V_RAW as usize..][..2 * D].iter_mut().enumerate() {
                // A zero block and highly distinct later lanes expose bad scales or masking.
                *x = if i % D < 32 { 0.0 } else { pattern(seed + 3 * b, i) + 3.5 * b as f32 };
            }
        }
        queue.write_buffer(&state, 0, cast_slice(&input));
        let base = Layout::layer_words(layer);
        let k_op = LayerOp { p0: if kv_only { u32::MAX } else { OFF_QKV_ACT }, p1: OFF_K_RAW, p2: OFF_V_RAW,
            p3: 0, p4: D as u32, p5: base, p6: pos as u32, p7: OFF_Q_ROT };
        let g_op = LayerOp { p0: OFF_Q_ROT, p1: OFF_QKV_ACT, p2: base, p3: pos as u32 + 1,
            p4: OFF_ATTN_CORE, p5: 0, p6: 0, p7: 0 };
        queue.write_buffer(&ops, 0, bytes_of(&k_op));
        queue.write_buffer(&ops, OPS_STRIDE, bytes_of(&g_op));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&qk);
            pass.set_bind_group(0, &bg, &[0]);
            pass.dispatch_workgroups(if kv_only { 2 } else { 18 }, bs as u32, 1);
            if !kv_only {
                pass.set_pipeline(&gqa);
                pass.set_bind_group(0, &bg, &[OPS_STRIDE as u32]);
                pass.dispatch_workgroups(16, bs as u32, 1);
            }
        }
        enc.copy_buffer_to_buffer(&state, 0, &rb, 0, state_bytes);
        for b in 0..bs {
            enc.copy_buffer_to_buffer(&gpu, (4 * vector_offset(layout, layer, pos + b)) as u64,
                &rb, state_bytes + (b * ROW_BYTES) as u64, ROW_BYTES as u64);
        }
        queue.submit(Some(enc.finish()));
        let slice = rb.slice(..state_bytes + (bs * ROW_BYTES) as u64);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let (output, packed): (Vec<f32>, Vec<u32>) = {
            let data = slice.get_mapped_range();
            (cast_slice(&data[..state_bytes as usize]).to_vec(), cast_slice(&data[state_bytes as usize..]).to_vec())
        };
        rb.unmap();
        for b in 0..bs {
            let off = b * BATCH_STRIDE as usize;
            let row = &packed[b * ROW_WORDS..][..ROW_WORDS];
            for kh in 0..2 {
                let key = rms_rope(&input[off + OFF_K_RAW as usize + kh * D..][..D], &weights[D..], pos + b);
                let value = &input[off + OFF_V_RAW as usize + kh * D..][..D];
                for (plane, expected) in [&key[..], value].into_iter().enumerate() {
                    let vec = &row[(kh * 2 + plane) * VECTOR_WORDS..][..VECTOR_WORDS];
                    for (d, &x) in expected.iter().enumerate() {
                        let max = expected[d / 32 * 32..][..32].iter().map(|v| v.abs()).fold(0.0, f32::max);
                        let full_scale = max / 127.0;
                        let stored_scale = scale_at(vec, d);
                        let scale_error = (stored_scale - full_scale).abs();
                        // Vulkan may round pack2x16float toward zero. Allow
                        // one half-float ULP, not half an ULP (nearest only).
                        assert!(scale_error <= full_scale / 1024.0 + 2e-6,
                            "pos={} KV head={kh} plane={plane} d={d}: stored scale {stored_scale}, wanted {full_scale}", pos + b);
                        let got = dequant(vec, d);
                        assert!((got - x).abs() <= 0.502 * full_scale + 127.0 * scale_error + 0.0002,
                            "pos={} KV head={kh} plane={plane} d={d}: dequantized {got}, wanted {x}", pos + b);
                    }
                }
            }
            if kv_only {
                assert!(output[off + OFF_Q_ROT as usize..][..16 * D].iter().all(|&q| q == -999.0));
            } else {
                let expected = rms_rope(&input[off + OFF_QKV_ACT as usize..][..D], &weights[..D], pos + b);
                assert!(output[off + OFF_Q_ROT as usize..][..D].iter().zip(expected).all(|(a, b)| (a - b).abs() < 3e-4));
            }
        }
        (input, output, packed)
    };

    let mut worst = 0.0f32;
    for (pos, bs) in [(62, 4), (510, 4), (2044, 4)] {
        let (input, output, packed) = run(pos, bs, layer, false, 91 + pos);
        for b in 0..bs {
            words[vector_offset(layout, layer, pos + b)..][..ROW_WORDS].copy_from_slice(&packed[b * ROW_WORDS..][..ROW_WORDS]);
        }
        for b in 0..bs { worst = worst.max(check_attention(&output, &input, &words, layout, layer, pos, b)); }
    }
    // The four forward lanes at 510 wrote 510..513. Commit only row 510,
    // repair 511 (different input), then seal page 7. MTP uses KV-only.
    kv.checkpoint(&device, &queue, 511, 0).unwrap();
    let report = kv.finish(&device).unwrap();
    assert_eq!((report.target_ram_pages, report.mtp_ram_pages), (7, 0));
    let (_, _, target_row) = run(511, 1, layer, false, 751);
    let (_, _, mtp_row) = run(511, 1, TARGET_LAYERS, true, 937);
    kv.checkpoint(&device, &queue, 512, 512).unwrap();
    let report = kv.finish(&device).unwrap();
    assert_eq!((report.target_ram_pages, report.mtp_ram_pages), (8, 8));
    assert_eq!(report.ram_bytes, 8 * layout.page_bytes());
    let row = |bytes: &[u8]| bytes[bytes.len() - ROW_BYTES..].to_vec();
    assert_eq!(row(&kv.target.pages[7]), cast_slice::<u32, u8>(&target_row));
    assert_eq!(row(&kv.mtp.pages[7]), cast_slice::<u32, u8>(&mtp_row));
    kv.reset();
    assert_eq!(kv.finish(&device).unwrap().ram_bytes, 0);
    eprintln!("Paged Q8_0: 64/512 crossings and 2048 bound, max FP64 softmax oracle error {worst:.2e}; repaired target/MTP RAM pages exact");
}
