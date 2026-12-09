use super::{retain_pipeline, RETAIN_ENTRY, RETAIN_SHADER, WORKGROUP_BYTES};
use crate::gpu_runner::{
    shader_compiler, LayerOp, BATCH_STRIDE, MAX_BATCH, OFF_A, OFF_ATTN_CORE, OFF_B,
    OFF_BATCH_SIZE, OFF_QKV_ACT, OFF_Z,
};
use half::f16;
use wgpu::{util::DeviceExt, BufferUsages as Usage};

#[test]
fn retained_ssm_compiles_without_a_gpu() {
    shader_compiler(RETAIN_SHADER)(RETAIN_ENTRY, &[]);

    // Keep the runtime limit check in sync with the scratch used by this entry.
    use wgpu::naga::{proc::Layouter, valid::{Capabilities, ValidationFlags, Validator}, AddressSpace};
    let module = wgpu::naga::front::wgsl::parse_str(RETAIN_SHADER).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).unwrap();
    let entry = module.entry_points.iter().position(|ep| ep.name == RETAIN_ENTRY).unwrap();
    let mut layout = Layouter::default();
    layout.update(module.to_ctx()).unwrap();
    let bytes: u32 = module.global_variables.iter()
        .filter(|(handle, var)| var.space == AddressSpace::WorkGroup && !info.get_entry_point(entry)[*handle].is_empty())
        .map(|(_, var)| layout[var.ty].size)
        .sum();
    assert_eq!(bytes, WORKGROUP_BYTES);
}

#[test]
#[ignore = "requires exclusive access to a Vulkan GPU with 32 KiB of workgroup memory"]
fn retained_ssm_matches_legacy_on_vulkan() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })).expect("Vulkan adapter");
    let limits = adapter.limits();
    assert!(limits.max_compute_workgroup_storage_size >= WORKGROUP_BYTES);
    eprintln!("SSM bitwise check on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wgpu::Features::SUBGROUP,
        required_limits: limits,
        ..Default::default()
    }, None)).unwrap();
    let module = device.create_shader_module(wgpu::include_wgsl!("../../shaders/gpu_layers.wgsl"));
    let legacy = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("deltanet_ssm legacy"),
        layout: None,
        module: &module,
        entry_point: Some("deltanet_ssm"),
        compilation_options: Default::default(),
        cache: None,
    });
    let retained = retain_pipeline(&device, None);

    const OUTPUT_WORDS: usize = 32 * 128;
    // Nonzero layer offset and guard words on both sides of the SSM region.
    const FIRST: usize = 16;
    const END: usize = FIRST + 32 * 128 * 64;
    const STATE_WORDS: usize = END + 16;
    const SNAP_WORDS: usize = STATE_WORDS * (MAX_BATCH - 1);
    const UNWRITTEN: u32 = 0xcccc_cccc;
    let work = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
    let buffer = |label, words: usize, usage| device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (words * 4) as u64,
        usage,
        mapped_at_creation: false,
    });
    let state = buffer("SSM fixture input/output", MAX_BATCH * BATCH_STRIDE as usize, work);
    let packed = buffer("SSM fixture packed state", STATE_WORDS, work);
    let snaps = buffer("SSM fixture snapshots", SNAP_WORDS, work);
    let readback = buffer("SSM fixture readback", STATE_WORDS + SNAP_WORDS + MAX_BATCH * OUTPUT_WORDS, Usage::MAP_READ | Usage::COPY_DST);
    let op = LayerOp {
        p0: OFF_QKV_ACT, p1: OFF_Z, p2: OFF_B, p3: OFF_A,
        p4: 0, p5: 32, p6: 64, p7: (FIRST * 2) as u32,
    };
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SSM fixture op"), contents: bytemuck::bytes_of(&op), usage: Usage::UNIFORM,
    });
    let weights: Vec<u16> = (0..192).map(|i| {
        let base = if i < 32 { -0.5 } else if i < 64 { -1.0 } else { 1.0 };
        f16::from_f32(base + (i % 11) as f32 / 32.0).to_bits()
    }).collect();
    let fp = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("SSM fixture weights"), contents: bytemuck::cast_slice(&weights), usage: Usage::STORAGE,
    });
    let bind_group = |p: &wgpu::ComputePipeline| device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &p.get_bind_group_layout(0),
        entries: &[(0, &state), (1, &fp), (3, &packed), (5, &uniform), (6, &snaps)]
            .map(|(binding, buf)| wgpu::BindGroupEntry { binding, resource: buf.as_entire_binding() }),
    });
    let legacy_bg = bind_group(&legacy);
    let retained_bg = bind_group(&retained);
    let untouched_snaps = vec![UNWRITTEN; SNAP_WORDS];

    let mut seed = 0x4c16_38b1u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) as i32 - 32768) as f32 / 32768.0
    };
    let inputs: Vec<f32> = (0..MAX_BATCH * BATCH_STRIDE as usize).map(|_| sample()).collect();
    let mut initial = vec![UNWRITTEN; STATE_WORDS];
    for (i, word) in initial[FIRST..END].iter_mut().enumerate() {
        // Mix normal FP16 recurrence with sparsity and small residuals.
        let scale = match i % 7 { 0 => 0.0, 1 => 0.0001, _ => 0.25 };
        let lo = f16::from_f32(sample() * scale).to_bits();
        let hi = f16::from_f32(sample() * scale).to_bits();
        *word = u32::from(lo) | (u32::from(hi) << 16);
    }
    let run = |bs: usize, pipeline: &wgpu::ComputePipeline, bg: &wgpu::BindGroup| {
        queue.write_buffer(&state, 0, bytemuck::cast_slice(&inputs));
        queue.write_buffer(&state, u64::from(OFF_BATCH_SIZE) * 4, bytemuck::cast_slice(&[bs as f32, (bs - 1) as f32]));
        queue.write_buffer(&packed, 0, bytemuck::cast_slice(&initial));
        queue.write_buffer(&snaps, 0, bytemuck::cast_slice(&untouched_snaps));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(pipeline);
            cp.set_bind_group(0, bg, &[]);
            cp.dispatch_workgroups(32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&packed, 0, &readback, 0, packed.size());
        enc.copy_buffer_to_buffer(&snaps, 0, &readback, packed.size(), snaps.size());
        for b in 0..bs {
            let src = b as u64 * u64::from(BATCH_STRIDE) + u64::from(OFF_ATTN_CORE);
            let dst = (STATE_WORDS + SNAP_WORDS + b * OUTPUT_WORDS) as u64;
            enc.copy_buffer_to_buffer(&state, src * 4, &readback, dst * 4, (OUTPUT_WORDS * 4) as u64);
        }
        queue.submit(Some(enc.finish()));
        let end = STATE_WORDS + SNAP_WORDS + bs * OUTPUT_WORDS;
        let slice = readback.slice(..(end * 4) as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let words = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range()).to_vec();
        readback.unmap();
        words
    };
    for bs in 2..=MAX_BATCH {
        let expected = run(bs, &legacy, &legacy_bg);
        let actual = run(bs, &retained, &retained_bg);
        let check = |label, start, end| {
            for (i, (&a, &b)) in actual[start..end].iter().zip(&expected[start..end]).enumerate() {
                assert_eq!(a, b, "B={bs} {label} word {i}: retained {a:08x}, legacy {b:08x}");
            }
        };
        check("packed final", 0, STATE_WORDS);
        assert_ne!(&actual[FIRST..END], &initial[FIRST..END]);
        for lane in 0..(MAX_BATCH - 1) {
            let start = STATE_WORDS * (1 + lane);
            check("snapshot", start, start + STATE_WORDS);
            if lane < bs - 1 {
                assert!(actual[start + FIRST..start + END].iter().all(|&w| w != UNWRITTEN));
            } else {
                assert!(actual[start..start + STATE_WORDS].iter().all(|&w| w == UNWRITTEN));
            }
        }
        check("FP32 outputs", STATE_WORDS + SNAP_WORDS, expected.len());
        eprintln!("B={bs}: packed final state, {} rollback snapshots and {bs} FP32 outputs match bitwise", bs - 1);
    }
}
