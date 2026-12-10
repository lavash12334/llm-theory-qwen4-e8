use ash::vk;

pub(super) const UPLOAD_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const MIB: u64 = 1024 * 1024;

/// One host-writable buffer for all the large startup copies. Remapping waits
/// for the preceding copy before its bytes are overwritten.
pub(crate) struct StartupUpload {
    staging: wgpu::Buffer,
    budget_support: Result<(), &'static str>,
}

impl StartupUpload {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, GpuAllocError> {
        let staging = create_buffer(device, "startup upload staging", UPLOAD_BYTES as u64,
            wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC)?;
        Ok(Self { staging, budget_support: budget_support(device) })
    }

    pub(crate) fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue,
        dst: &wgpu::Buffer, mut offset: u64, bytes: &[u8]) -> Result<(), String>
    {
        assert_eq!(offset % wgpu::COPY_BUFFER_ALIGNMENT, 0);
        assert_eq!(bytes.len() as u64 % wgpu::COPY_BUFFER_ALIGNMENT, 0);
        for chunk in bytes.chunks(UPLOAD_BYTES) {
            let size = chunk.len() as u64;
            let slice = self.staging.slice(..size);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Write, move |r| { let _ = tx.send(r); });
            device.poll(wgpu::Maintain::Wait);
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("Cannot map upload staging: {e}"))?;
            slice.get_mapped_range_mut().copy_from_slice(chunk);
            self.staging.unmap();

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("startup weight copy"),
            });
            enc.copy_buffer_to_buffer(&self.staging, 0, dst, offset, size);
            queue.submit(Some(enc.finish()));
            offset += size;
        }
        Ok(())
    }

    pub(crate) fn log_vram(&self, device: &wgpu::Device, phase: &str) {
        log_budget(device, phase, self.budget_support);
    }
}

pub(crate) fn create_upload_target(device: &wgpu::Device, label: &str, size: u64) -> Result<wgpu::Buffer, GpuAllocError> {
    create_buffer(device, label, size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)
}

pub(crate) fn log_current_vram(device: &wgpu::Device, phase: &str) {
    log_budget(device, phase, budget_support(device));
}

#[derive(Debug)]
pub(crate) struct GpuAllocError {
    label: String,
    size: u64,
    source: wgpu::Error,
}

impl GpuAllocError {
    pub(crate) fn is_oom(&self) -> bool {
        use wgpu::core::{device::DeviceError, resource::CreateBufferError};
        use std::error::Error;
        if matches!(self.source, wgpu::Error::OutOfMemory { .. }) { return true; }
        // wgpu 24 can report a Vulkan allocation failure as Validation
        // wrapping a core CreateBufferError. Do not retry real validation errors.
        let mut source = self.source.source();
        while let Some(error) = source {
            if matches!(error.downcast_ref::<CreateBufferError>(), Some(CreateBufferError::Device(DeviceError::OutOfMemory)))
                || matches!(error.downcast_ref::<DeviceError>(), Some(DeviceError::OutOfMemory)) { return true; }
            source = error.source();
        }
        false
    }
}

impl std::fmt::Display for GpuAllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Cannot allocate {} ({} bytes): {}", self.label, self.size, self.source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::core::{device::DeviceError, error::ContextError, resource::CreateBufferError};

    #[test]
    fn scoped_allocation_distinguishes_wrapped_oom_from_validation_errors() {
        let wrapped = |error: CreateBufferError| GpuAllocError { label: "test".into(), size: 16,
            source: wgpu::Error::Validation { description: String::new(), source: Box::new(ContextError {
                fn_ident: "Device::create_buffer", label: "test".into(), source: Box::new(error),
            }) } };
        assert!(wrapped(CreateBufferError::Device(DeviceError::OutOfMemory)).is_oom());
        assert!(!wrapped(CreateBufferError::MaxBufferSize { requested: 16, maximum: 8 }).is_oom());
    }
}

pub(crate) fn create_buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, GpuAllocError> {
    scoped_buffer(device, label, size, usage, false)
}

pub(crate) fn initialized_buffer(device: &wgpu::Device, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, GpuAllocError> {
    assert!(!data.is_empty() && data.len() % wgpu::COPY_BUFFER_ALIGNMENT as usize == 0);
    let buffer = scoped_buffer(device, label, data.len() as u64, usage, true)?;
    buffer.slice(..).get_mapped_range_mut().copy_from_slice(data);
    buffer.unmap();
    Ok(buffer)
}

fn scoped_buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages, mapped_at_creation: bool)
    -> Result<wgpu::Buffer, GpuAllocError>
{
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation });
    let validation = pollster::block_on(device.pop_error_scope());
    let oom = pollster::block_on(device.pop_error_scope());
    validation.or(oom).map_or(Ok(buffer), |source| Err(GpuAllocError { label: label.into(), size, source }))
}

fn budget_support(device: &wgpu::Device) -> Result<(), &'static str> {
    // Only read physical-device properties; no wgpu calls inside the HAL callback.
    unsafe {
        device.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| {
            let hal = hal.ok_or("not a Vulkan device")?;
            let instance = hal.shared_instance();
            if instance.instance_api_version() < vk::API_VERSION_1_1 {
                return Err("requires Vulkan 1.1 physical-device queries");
            }
            // A physical-device query needs the extension advertised, not enabled on VkDevice.
            let extensions = instance.raw_instance().enumerate_device_extension_properties(hal.raw_physical_device())
                .map_err(|_| "could not enumerate device extensions")?;
            if !extensions.iter().any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME)) {
                return Err("VK_EXT_memory_budget not advertised");
            }
            Ok(())
        })
    }
}

fn log_budget(device: &wgpu::Device, phase: &str, support: Result<(), &'static str>) {
    let heaps = support.and_then(|()| {
        // SAFETY: read-only Vulkan queries, using handles owned by the live wgpu device.
        unsafe {
            device.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| {
                let hal = hal.ok_or("not a Vulkan device")?;
                let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
                let properties = {
                    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
                    hal.shared_instance().raw_instance().get_physical_device_memory_properties2(hal.raw_physical_device(), &mut props);
                    props.memory_properties
                };
                let local: Vec<_> = properties.memory_heaps[..properties.memory_heap_count as usize].iter().enumerate()
                    .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|(i, heap)| (i, budget.heap_usage[i], budget.heap_budget[i], heap.size))
                    .collect();
                if local.is_empty() || local.iter().all(|&(_, _, budget, _)| budget == 0) {
                    Err("driver returned no device-local budget")
                } else {
                    Ok(local)
                }
            })
        }
    });
    match heaps {
        Ok(heaps) => {
            for (i, usage, budget, size) in heaps {
                eprintln!("[VRAM] {phase}: heap {i} usage={} MiB budget={} MiB headroom={} MiB capacity={} MiB",
                    usage / MIB, budget / MIB, budget.saturating_sub(usage) / MIB, size / MIB);
            }
        }
        Err(reason) => {
            eprintln!("[VRAM] {phase}: device-local budget unavailable ({reason})");
            if let Some(report) = device.generate_allocator_report() {
                eprintln!("[VRAM] wgpu allocator (all heaps): allocated={} MiB reserved={} MiB",
                    report.total_allocated_bytes / MIB, report.total_reserved_bytes / MIB);
            }
        }
    }
}
