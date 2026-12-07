use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

mod q8_pack;

#[derive(Debug, Deserialize)]
pub struct ModelIndex {
    pub format: String,
    pub alignment: usize,
    pub model_type: String,
    #[serde(default)]
    pub gpu_end_offset: u64,
    #[serde(default)]
    pub engram_table: EngramMeta,
    pub tensors: HashMap<String, TensorMeta>,
}

#[derive(Debug, Default, Deserialize)]
pub struct EngramMeta {
    pub file: String,
    pub dtype: String,
    pub num_shards: usize,
    pub shard_shape: [usize; 2],
    pub shards_written: usize,
}

#[derive(Debug, Deserialize)]
pub struct CsrMeta {
    pub packed24: bool,
    pub col_bits: u32,
    pub nnz: u32,
    #[serde(default)]
    pub row_counts_bytes: u64,
    #[serde(default)]
    pub entries_bytes: u64,
    #[serde(default)]
    pub row_ptr_bytes: u64,
    #[serde(default)]
    pub col_idx_bytes: u64,
    #[serde(default)]
    pub vals_bytes: u64,
}

#[derive(Debug, Deserialize)]
pub struct ExpertMeta {
    pub offset: u64,
    pub nbytes: u64,
    pub e8_bytes: u64,
    pub micro_scales_bytes: u64,
    pub row_scale_bytes: u64,
    pub csr: CsrMeta,
}

#[derive(Debug, Deserialize)]
pub struct TensorMeta {
    pub quant: String,
    pub shape: Vec<usize>,
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub nbytes: u64,
    #[serde(default)]
    pub scale_group: u32,
    #[serde(default)]
    pub hadamard_signs: Vec<i8>,
    #[serde(default)]
    pub experts: Vec<ExpertMeta>,
    #[serde(default)]
    pub scales_nbytes: u64,
    #[serde(default)]
    pub quants_nbytes: u64,
}

pub struct VramSlab {
    pub buffer: wgpu::Buffer,
    pub base_offset: u64,
    pub size: u64,
}

pub struct LoadedModel {
    pub index: ModelIndex,
    pub slabs: Vec<VramSlab>,
    pub vram_loaded_bytes: u64,
    pub engram_mmap: Option<Mmap>,
    pub packed_q8: HashSet<u64>,
}

impl LoadedModel {
    pub fn load(dir: &Path, device: &wgpu::Device, queue: &wgpu::Queue, max_slab_bytes: u64, pack_deltanet: bool) -> Result<Self, String> {
        let idx_path = dir.join("qwen4_e8.index.json");
        let idx_str = std::fs::read_to_string(&idx_path)
            .map_err(|e| format!("Failed to read {}: {e}", idx_path.display()))?;
        let index: ModelIndex =
            serde_json::from_str(&idx_str).map_err(|e| format!("Invalid index JSON: {e}"))?;

        let bin_path = dir.join("qwen4_e8.bin");
        let mut bin_file = File::open(&bin_path)
            .map_err(|e| format!("Failed to open {}: {e}", bin_path.display()))?;
        let file_size = bin_file
            .metadata()
            .map_err(|e| format!("stat failed: {e}"))?
            .len();
        let total_size = if index.gpu_end_offset > 0 && index.gpu_end_offset <= file_size {
            index.gpu_end_offset
        } else {
            file_size
        };

        let mut slabs = Vec::new();
        let slab_cap = max_slab_bytes.max(64 * 1024 * 1024);
        let packs = if pack_deltanet { q8_pack::deltanet(&index, slab_cap, total_size) } else { Vec::new() };
        let mut packed_q8 = HashSet::new();
        let mut pack_scratch = Vec::new();
        let mut offset = 0u64;
        while offset < total_size {
            let chunk = (total_size - offset).min(slab_cap);
            let padded = (chunk + 3) & !3;
            let mut buf = vec![0u8; padded as usize];
            bin_file
                .seek(SeekFrom::Start(offset))
                .map_err(|e| e.to_string())?;
            bin_file
                .read_exact(&mut buf[..chunk as usize])
                .map_err(|e| e.to_string())?;

            device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_slab"),
                size: padded,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            device.poll(wgpu::Maintain::Wait);
            let err_val = pollster::block_on(device.pop_error_scope());
            let err_oom = pollster::block_on(device.pop_error_scope());
            if err_val.is_some() || err_oom.is_some() {
                eprintln!(
                    "[Load] VRAM budget reached at {:.2} GiB; remaining {:.2} GiB will stream from host mmap",
                    offset as f64 / (1024.0 * 1024.0 * 1024.0),
                    (total_size - offset) as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                break;
            }
            for pack in packs.iter().filter(|p| (offset..offset + chunk).contains(&p.offset)) {
                pack.write(&mut buf, offset, &mut pack_scratch);
                packed_q8.insert(pack.offset);
            }
            queue.write_buffer(&gpu_buf, 0, &buf);
            queue.submit(None);
            device.poll(wgpu::Maintain::Wait);
            slabs.push(VramSlab {
                buffer: gpu_buf,
                base_offset: offset,
                size: chunk,
            });
            offset += chunk;
        }
        let vram_loaded_bytes = offset;
        if pack_deltanet {
            eprintln!("[Load] Reordered {} DeltaNet Q8 tensors for vector loads", packed_q8.len());
        }

        let eng_path = dir.join(&index.engram_table.file);
        let engram_mmap = if eng_path.exists() && eng_path.metadata().map(|m| m.len()).unwrap_or(0) > 0 {
            let f = File::open(&eng_path).map_err(|e| e.to_string())?;
            Some(unsafe { Mmap::map(&f) }.map_err(|e| e.to_string())?)
        } else {
            None
        };

        Ok(Self {
            index,
            slabs,
            vram_loaded_bytes,
            engram_mmap,
            packed_q8,
        })
    }

    /// Resolve a global byte offset range in qwen4_e8.bin to (slab_index, local_byte_offset).
    pub fn resolve_range(&self, global_off: u64, nbytes: u64) -> Option<(usize, u32)> {
        for (i, s) in self.slabs.iter().enumerate() {
            if global_off >= s.base_offset && global_off + nbytes <= s.base_offset + s.size {
                return Some((i, (global_off - s.base_offset) as u32));
            }
        }
        None
    }
}
