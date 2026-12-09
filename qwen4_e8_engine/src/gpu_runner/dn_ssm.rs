const RETAIN_SHADER: &str = concat!(
    include_str!("../shaders/gpu_layers.wgsl"),
    "\n",
    include_str!("../shaders/gpu_dn_ssm_retain.wgsl"),
);
// Packed tile, normalized Q/K and separate RMS scratch, in u32 words.
const WORKGROUP_BYTES: u32 = (120 * 64 + 2 * 128 + 64) * 4;
const RETAIN_ENTRY: &str = "deltanet_ssm_retain";

pub(super) fn pipeline_if_enabled(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> Option<wgpu::ComputePipeline> {
    if std::env::var("QWEN4_DN_SSM_RETAIN").as_deref() != Ok("1") {
        return None;
    }
    let limit = device.limits().max_compute_workgroup_storage_size;
    if limit < WORKGROUP_BYTES {
        eprintln!("[GpuRunner] DeltaNet SSM retain needs {WORKGROUP_BYTES} workgroup bytes (limit {limit}); using legacy");
        return None;
    }
    let pipeline = retain_pipeline(device, Some(layout));
    eprintln!("[GpuRunner] DeltaNet SSM retain enabled for verifier B=2–4 ({WORKGROUP_BYTES} workgroup bytes)");
    Some(pipeline)
}

fn retain_pipeline(device: &wgpu::Device, layout: Option<&wgpu::PipelineLayout>) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(RETAIN_ENTRY),
        source: wgpu::ShaderSource::Wgsl(RETAIN_SHADER.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(RETAIN_ENTRY),
        layout,
        module: &module,
        entry_point: Some(RETAIN_ENTRY),
        compilation_options: wgpu::PipelineCompilationOptions {
            // The tile is written by its owners before use, and every scratch
            // reduction initializes its own lanes before the first barrier.
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    })
}

#[cfg(test)]
mod tests;
