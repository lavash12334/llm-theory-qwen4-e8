use super::super::OPS_STRIDE;
use std::num::NonZeroU64;

pub(super) const SHADER: &str = include_str!("../../shaders/gpu_qsa_resident.wgsl");
pub(super) const ENTRY: &str = "qsa_resident_map";
pub(in crate::gpu_runner) const RESIDENT_ROWS: usize = 4096;

pub(in crate::gpu_runner) struct ResidentMap {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
}

impl ResidentMap {
    pub(in crate::gpu_runner) fn new(device: &wgpu::Device, candidates: &wgpu::Buffer, slots: &wgpu::Buffer,
        ops: &wgpu::Buffer) -> Self
    {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(ENTRY), entries: &[0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
                binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 2 { wgpu::BufferBindingType::Uniform }
                        else { wgpu::BufferBindingType::Storage { read_only: binding == 0 } },
                    has_dynamic_offset: binding == 2,
                    min_binding_size: if binding == 2 { NonZeroU64::new(OPS_STRIDE) } else { None },
                },
            }),
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(ENTRY), layout: &layout, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: candidates.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: ops, offset: 0, size: NonZeroU64::new(OPS_STRIDE),
                }) },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(ENTRY), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(ENTRY), source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ENTRY), layout: Some(&pl), module: &module, entry_point: Some(ENTRY),
            compilation_options: Default::default(), cache: None,
        });
        Self { pipeline, bindings }
    }

    pub(in crate::gpu_runner) fn dispatch(&self, pass: &mut wgpu::ComputePass, offset: u32, batch: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[offset]);
        pass.dispatch_workgroups(1, batch, 1);
    }
}
