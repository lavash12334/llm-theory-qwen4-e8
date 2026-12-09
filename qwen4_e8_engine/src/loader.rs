use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

pub(crate) mod q8_pack;
mod upload;

pub(crate) use upload::{create_buffer, create_upload_target, initialized_buffer, log_current_vram, GpuAllocError, StartupUpload};
use q8_pack::PackMode;
use upload::{MIB, UPLOAD_BYTES};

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
    q8_pack_mode: PackMode,
}

impl LoadedModel {
    pub fn load(dir: &Path, device: &wgpu::Device, queue: &wgpu::Queue, upload: &mut StartupUpload,
        max_slab_bytes: u64, q8_pack_mode: PackMode) -> Result<Self, String>
    {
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
        let slab_cap = max_slab_bytes.max(64 * MIB);
        let capacity = UPLOAD_BYTES as u64;
        let packs = pack_plan(&index, q8_pack_mode, slab_cap, total_size)?;
        let mut remaining_packs = packs.as_slice();
        let mut packed_q8 = HashSet::new();
        let mut buf = vec![0u8; align_copy(total_size.min(capacity)) as usize];
        let mut pack_scratch = Vec::new();
        eprintln!("[Load] Target weights: {:.1} MiB; reusable {} MiB upload staging",
            total_size as f64 / MIB as f64, capacity / MIB);
        let mut offset = 0u64;
        while offset < total_size {
            let size = (total_size - offset).min(slab_cap);
            let end = offset + size;
            let slab_label = format!("target slab {} ({:.1} MiB)", slabs.len() + 1, size as f64 / MIB as f64);
            upload.log_vram(device, &format!("before {slab_label}"));
            let gpu_buf = match create_upload_target(device, "vram_slab", align_copy(size)) {
                Ok(buffer) => buffer,
                Err(e) => {
                    upload.log_vram(device, &format!("failed to allocate {slab_label}"));
                    eprintln!("[Load] {e}; remaining {:.2} GiB will stream from host mmap where supported",
                        (total_size - offset) as f64 / (1024 * MIB) as f64);
                    break;
                }
            };
            bin_file
                .seek(SeekFrom::Start(offset))
                .map_err(|e| e.to_string())?;

            let split = remaining_packs.partition_point(|p| p.offset < end);
            let chunks = SlabChunks { next: offset, end, capacity, packs: &remaining_packs[..split] };
            for (range, packs) in chunks {
                let local = range.start - offset;
                let bytes = read_chunk(&mut bin_file, &mut buf, range, packs, &mut pack_scratch)
                    .map_err(|e| format!("Failed to read {} at byte {}: {e}", bin_path.display(), offset + local))?;
                upload.upload(device, queue, &gpu_buf, local, bytes)?;
                packed_q8.extend(packs.iter().map(|p| p.offset));
            }
            device.poll(wgpu::Maintain::Wait);
            upload.log_vram(device, &format!("after {slab_label}"));
            remaining_packs = &remaining_packs[split..];
            slabs.push(VramSlab {
                buffer: gpu_buf,
                base_offset: offset,
                size,
            });
            offset = end;
        }
        let vram_loaded_bytes = offset;
        if q8_pack_mode != PackMode::Off {
            let layout = if q8_pack_mode == PackMode::All { "eligible" } else { "DeltaNet" };
            let bytes: u64 = packs.iter().filter(|p| p.offset < offset).map(|p| p.end() - p.offset).sum();
            eprintln!("[Load] Reordered {} {layout} target Q8 tensors ({:.1} MiB) for vector loads",
                packed_q8.len(), bytes as f64 / MIB as f64);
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
            q8_pack_mode,
        })
    }

    pub(crate) fn upload_mtp_weights(&self, index: &ModelIndex, bytes: &[u8], slab: &wgpu::Buffer,
        device: &wgpu::Device, queue: &wgpu::Queue, upload: &mut StartupUpload) -> Result<HashSet<u64>, String>
    {
        let size = bytes.len() as u64;
        let packs = if self.q8_pack_mode == PackMode::All {
            pack_plan(index, PackMode::All, size, size)?
        } else {
            Vec::new()
        };
        if packs.is_empty() {
            upload.upload(device, queue, slab, 0, bytes)?;
        } else {
            let capacity = UPLOAD_BYTES as u64;
            let mut reader = bytes;
            let mut buf = vec![0; bytes.len().min(UPLOAD_BYTES)];
            let mut scratch = Vec::new();
            for (range, chunk_packs) in (SlabChunks { next: 0, end: size, capacity, packs: &packs }) {
                let start = range.start;
                let chunk = read_chunk(&mut reader, &mut buf, range, chunk_packs, &mut scratch)
                    .map_err(|e| format!("Failed to read MTP weights at byte {start}: {e}"))?;
                upload.upload(device, queue, slab, start, chunk)?;
            }
            let packed_bytes: u64 = packs.iter().map(|p| p.end() - p.offset).sum();
            eprintln!("[MTP] Reordered {} eligible Q8 tensors ({:.1} MiB) for vector loads",
                packs.len(), packed_bytes as f64 / MIB as f64);
        }
        Ok(packs.into_iter().map(|p| p.offset).collect())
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

fn pack_plan(index: &ModelIndex, mode: PackMode, slab_cap: u64, size: u64) -> Result<Vec<q8_pack::Pack>, String> {
    let packs = q8_pack::select(index, mode, slab_cap, size, UPLOAD_BYTES as u64);
    if packs.windows(2).any(|pair| pair[0].end() > pair[1].offset) {
        return Err("Overlapping packed Q8 tensors in model index".into());
    }
    Ok(packs)
}

fn align_copy(bytes: u64) -> u64 {
    bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
}

struct SlabChunks<'a> {
    next: u64,
    end: u64,
    capacity: u64,
    // Sorted, non-overlapping packs, entirely inside this slab, each <= capacity.
    packs: &'a [q8_pack::Pack],
}

impl<'a> Iterator for SlabChunks<'a> {
    type Item = (Range<u64>, &'a [q8_pack::Pack]);

    fn next(&mut self) -> Option<Self::Item> {
        let start = self.next;
        if start == self.end { return None; }
        let mut end = (start + self.capacity).min(self.end);
        let mut split = self.packs.partition_point(|p| p.offset < end);
        if let Some(pack) = self.packs[..split].last().filter(|p| p.end() > end) {
            // Moving the cut back leaves the whole tensor for the next chunk.
            end = pack.offset;
            split -= 1;
        }
        assert!(end > start);
        let packs = &self.packs[..split];
        self.packs = &self.packs[split..];
        self.next = end;
        Some((start..end, packs))
    }
}

fn read_chunk<'a>(reader: &mut impl Read, buf: &'a mut [u8], range: Range<u64>, packs: &[q8_pack::Pack],
    scratch: &mut Vec<u8>) -> std::io::Result<&'a [u8]>
{
    let size = range.end - range.start;
    let buf = &mut buf[..align_copy(size) as usize];
    let (data, padding) = buf.split_at_mut(size as usize);
    reader.read_exact(data)?;
    for pack in packs { pack.write(data, range.start, scratch); }
    padding.fill(0);
    Ok(buf)
}
