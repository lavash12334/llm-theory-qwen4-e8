use super::super::paged_kv::{PAGE_TOKENS, ROW_BYTES, TARGET_LAYERS};
use super::super::QSA_PREFILL_BATCH;
use serde::Serialize;
use std::{path::Path, sync::Arc};

#[cfg(windows)]
mod file;

const BLOCKS_PER_VECTOR: usize = 8;
const Q4_BLOCK_BYTES: usize = 2 + 16;
const Q4_ROW_BYTES: usize = 4 * BLOCKS_PER_VECTOR * Q4_BLOCK_BYTES;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(super) enum Format {
    #[default]
    #[serde(rename = "q8_0")]
    Q8,
    #[serde(rename = "q4_0")]
    Q4,
}

impl Format {
    fn row_bytes(self) -> usize { if self == Self::Q8 { ROW_BYTES } else { Q4_ROW_BYTES } }
    fn page_bytes(self) -> usize { PAGE_TOKENS * self.row_bytes() }
    pub(super) fn bytes_for(self, target: usize, mtp: usize) -> usize {
        (target.div_ceil(PAGE_TOKENS) * TARGET_LAYERS + mtp.div_ceil(PAGE_TOKENS)) * self.page_bytes()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Backing {
    #[default]
    Ram,
    File,
}

pub(super) fn file_capacity(dir: &Path) -> Result<usize, String> {
    #[cfg(windows)]
    { file::capacity(dir) }
    #[cfg(not(windows))]
    { let _ = dir; Err("QSA temporary file backing is only supported on Windows".into()) }
}

enum Storage {
    Ram(Vec<Vec<u8>>),
    #[cfg(windows)]
    File(file::FilePages),
}

impl Default for Storage {
    fn default() -> Self { Self::Ram(Vec::new()) }
}

impl Storage {
    fn page(&self, page: usize) -> &[u8] {
        match self {
            Self::Ram(pages) => &pages[page],
            #[cfg(windows)]
            Self::File(pages) => pages.page(page),
        }
    }

    fn page_mut(&mut self, page: usize, bytes: usize) -> Result<&mut [u8], String> {
        match self {
            Self::Ram(pages) => {
                if page == pages.len() {
                    pages.try_reserve(1).map_err(|e| format!("QSA RAM page table: {e}"))?;
                    pages.push(zeroed(bytes)?);
                }
                Ok(&mut pages[page])
            }
            #[cfg(windows)]
            Self::File(pages) => pages.page_mut(page),
        }
    }
}

/// Confirmed rows in 64-token pages, with a separate private scratch suffix.
/// Rejected or unrepaired rows never reach a page.
#[derive(Default)]
pub(super) struct RamPages {
    format: Format,
    storage: Storage,
    committed: usize,
    suffix: Vec<u8>,
    tentative: usize,
}

impl RamPages {
    pub(super) fn set_format(&mut self, format: Format) {
        assert_eq!(self.committed, 0);
        self.format = format;
    }

    pub(super) fn use_file(&mut self, dir: Arc<Path>, end: usize) {
        assert_eq!(self.committed, 0);
        #[cfg(windows)]
        { self.storage = Storage::File(file::FilePages::new(dir, self.format.page_bytes(), end.div_ceil(PAGE_TOKENS))); }
        #[cfg(not(windows))]
        { let _ = (dir, end); unreachable!("file backing is only admitted on Windows"); }
    }

    pub(super) fn stage(&mut self, pos: usize, rows: &[u8]) -> Result<(), String> {
        let count = rows.len() / ROW_BYTES;
        let start = pos.checked_sub(self.committed).ok_or("Cannot overwrite committed QSA KV")?;
        if rows.len() % ROW_BYTES != 0 || count == 0 || start > self.tentative || count > QSA_PREFILL_BATCH - start {
            return Err("Noncontiguous QSA KV suffix".into());
        }
        if self.suffix.is_empty() { self.suffix = zeroed(QSA_PREFILL_BATCH * ROW_BYTES)?; }
        self.suffix[start * ROW_BYTES..][..rows.len()].copy_from_slice(rows);
        self.tentative = start + count;
        Ok(())
    }

    pub(super) fn copy_row(&self, pos: usize, out: &mut [u8]) -> Result<(), String> {
        if pos < self.committed {
            let row_bytes = self.format.row_bytes();
            let data = &self.storage.page(pos / PAGE_TOKENS)[(pos % PAGE_TOKENS) * row_bytes..][..row_bytes];
            match self.format {
                Format::Q8 => out.copy_from_slice(data),
                Format::Q4 => expand_q4(data, out),
            }
        } else if pos < self.committed + self.tentative {
            out.copy_from_slice(&self.suffix[(pos - self.committed) * ROW_BYTES..][..ROW_BYTES]);
        } else {
            return Err("Selected a QSA KV row outside the written prefix".into());
        }
        Ok(())
    }

    pub(super) fn commit(&mut self, end: usize) -> Result<(), String> {
        let start = self.committed;
        if !(start..=start + self.tentative).contains(&end) {
            return Err("QSA KV checkpoint is outside the contiguous prefix".into());
        }
        let row_bytes = self.format.row_bytes();
        while self.committed < end {
            let page_id = self.committed / PAGE_TOKENS;
            let offset = self.committed % PAGE_TOKENS;
            let rows = (PAGE_TOKENS - offset).min(end - self.committed);
            let src = (self.committed - start) * ROW_BYTES;
            let src = &self.suffix[src..][..rows * ROW_BYTES];
            let page = self.storage.page_mut(page_id, self.format.page_bytes())?;
            let dst = &mut page[offset * row_bytes..][..rows * row_bytes];
            match self.format {
                Format::Q8 => dst.copy_from_slice(src),
                Format::Q4 => {
                    for (src, dst) in src.chunks_exact(ROW_BYTES).zip(dst.chunks_exact_mut(Q4_ROW_BYTES)) {
                        pack_q4(src, dst);
                    }
                }
            }
            self.committed += rows;
        }
        self.tentative = 0;
        Ok(())
    }

    pub(super) fn truncate_ram(&mut self, end: usize) -> bool {
        if end > self.committed { return false; }
        match &mut self.storage {
            Storage::Ram(pages) => pages.truncate(end.div_ceil(PAGE_TOKENS)),
            #[cfg(windows)]
            Storage::File(_) => return false,
        }
        self.committed = end;
        self.tentative = 0;
        true
    }

    pub(super) fn bytes(&self) -> usize {
        match &self.storage {
            Storage::Ram(pages) => pages.len() * self.format.page_bytes(),
            #[cfg(windows)]
            Storage::File(pages) => pages.bytes(),
        }
    }
    pub(super) fn full_pages(&self) -> usize { self.committed / PAGE_TOKENS }
}

fn zeroed(bytes: usize) -> Result<Vec<u8>, String> {
    let mut data = Vec::new();
    data.try_reserve_exact(bytes).map_err(|e| format!("QSA RAM page or suffix: {e}"))?;
    data.resize(bytes, 0);
    Ok(data)
}

// In Q4 mode the GPU packer already emitted [-8,7] quants with their Q4
// scales. The RAM representation changes layout, not values. A cache hit,
// a reload and a tentative row therefore use the same K/V byte-for-byte.
fn pack_q4(expanded: &[u8], packed: &mut [u8]) {
    for (vector, blocks) in expanded.chunks_exact(ROW_BYTES / 4).zip(packed.chunks_exact_mut(Q4_ROW_BYTES / 4)) {
        let (qs, scales) = vector.split_at(32 * BLOCKS_PER_VECTOR);
        for ((q, s), dst) in qs.chunks_exact(32).zip(scales.chunks_exact(2)).zip(blocks.chunks_exact_mut(Q4_BLOCK_BYTES)) {
            dst[..2].copy_from_slice(s);
            for i in 0..16 {
                let lo = q[i].wrapping_add(8);
                let hi = q[i + 16].wrapping_add(8);
                debug_assert!(lo < 16 && hi < 16);
                dst[2 + i] = lo | (hi << 4);
            }
        }
    }
}

fn expand_q4(packed: &[u8], expanded: &mut [u8]) {
    for (blocks, vector) in packed.chunks_exact(Q4_ROW_BYTES / 4).zip(expanded.chunks_exact_mut(ROW_BYTES / 4)) {
        let (qs, scales) = vector.split_at_mut(32 * BLOCKS_PER_VECTOR);
        for ((q, s), src) in qs.chunks_exact_mut(32).zip(scales.chunks_exact_mut(2)).zip(blocks.chunks_exact(Q4_BLOCK_BYTES)) {
            s.copy_from_slice(&src[..2]);
            for (i, &nibbles) in src[2..].iter().enumerate() {
                q[i] = (nibbles & 15).wrapping_sub(8);
                q[i + 16] = (nibbles >> 4).wrapping_sub(8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::MAX_BATCH;
    use super::super::super::paged_kv::LAYER_PAGE_BYTES;

    fn row(kv: &RamPages, pos: usize) -> Result<[u8; ROW_BYTES], String> {
        let mut bytes = [0; ROW_BYTES];
        kv.copy_row(pos, &mut bytes)?;
        Ok(bytes)
    }

    #[test]
    fn ram_rewind_hides_partial_page_and_tentative_suffix() {
        for format in [Format::Q8, Format::Q4] {
            let mut kv = RamPages::default();
            kv.set_format(format);
            let old = [3; QSA_PREFILL_BATCH * ROW_BYTES];
            for pos in (0..130).step_by(QSA_PREFILL_BATCH) {
                let end = (pos + QSA_PREFILL_BATCH).min(130);
                kv.stage(pos, &old[..(end - pos) * ROW_BYTES]).unwrap();
                kv.commit(end).unwrap();
            }
            kv.stage(130, &[7; ROW_BYTES]).unwrap();
            assert!(!kv.truncate_ram(131)); // Not committed.
            assert!(kv.truncate_ram(65));
            assert_eq!(kv.bytes(), 2 * format.page_bytes());
            assert_eq!(row(&kv, 64).unwrap(), [3; ROW_BYTES]);
            assert!(row(&kv, 65).is_err());
            assert!(row(&kv, 130).is_err());
            kv.stage(65, &[5; ROW_BYTES]).unwrap();
            kv.commit(66).unwrap();
            assert_eq!(row(&kv, 65).unwrap(), [5; ROW_BYTES]);
            assert!(row(&kv, 66).is_err());
        }
    }

    #[test]
    fn pages_are_lazy_and_only_authoritative_rows_are_written() {
        let mut kv = RamPages::default();
        assert_eq!(kv.bytes(), 0);
        for base in (0..60).step_by(4) {
            kv.stage(base, &[2; MAX_BATCH * ROW_BYTES]).unwrap();
            kv.commit(base + 4).unwrap();
        }
        kv.stage(60, &[3; 3 * ROW_BYTES]).unwrap();
        kv.commit(63).unwrap();
        kv.stage(63, &[11; MAX_BATCH * ROW_BYTES]).unwrap();
        assert_eq!(kv.bytes(), LAYER_PAGE_BYTES);
        // Drafted positions 64..66 were rejected. Replace only 64 and 65.
        kv.stage(64, &[13; 2 * ROW_BYTES]).unwrap();
        assert!(row(&kv, 66).is_err());
        kv.commit(66).unwrap();
        assert_eq!(kv.bytes(), 2 * LAYER_PAGE_BYTES);
        assert_eq!(kv.full_pages(), 1);
        assert_eq!(row(&kv, 62).unwrap(), [3; ROW_BYTES]);
        assert_eq!(row(&kv, 63).unwrap(), [11; ROW_BYTES]);
        assert_eq!(row(&kv, 65).unwrap(), [13; ROW_BYTES]);
        assert!(row(&kv, 66).is_err());
        assert!(kv.stage(65, &[5; ROW_BYTES]).is_err());
        assert!(kv.stage(67, &[5; ROW_BYTES]).is_err());
    }

    #[test]
    fn budget_includes_all_layers_and_the_partial_page() {
        assert_eq!(Format::Q8.bytes_for(64, 63), 11 * LAYER_PAGE_BYTES);
        assert_eq!(Format::Q8.bytes_for(65, 64), 21 * LAYER_PAGE_BYTES);
        assert_eq!(Format::Q8.bytes_for(32768, 32768), 374 * 1024 * 1024);
        assert_eq!(Format::Q8.bytes_for(131072, 131072), 1496 * 1024 * 1024);
        assert_eq!(Format::Q4.bytes_for(131072, 131072), 792 * 1024 * 1024);
    }

    #[test]
    fn q4_round_trip_preserves_quants_and_signed_scale_bits() {
        let mut expanded = [0u8; ROW_BYTES];
        for (v, vector) in expanded.chunks_exact_mut(ROW_BYTES / 4).enumerate() {
            for (i, x) in vector[..256].iter_mut().enumerate() { *x = ((i * 7 % 16) as i8 - 8) as u8; }
            for (i, s) in vector[256..].iter_mut().enumerate() { *s = 0x80u8 | (v * 16 + i) as u8; }
        }
        let mut kv = RamPages::default();
        kv.set_format(Format::Q4);
        kv.stage(0, &expanded.repeat(2)).unwrap();
        assert_eq!(row(&kv, 1).unwrap(), expanded);
        kv.commit(1).unwrap();
        assert_eq!(kv.bytes(), Q4_ROW_BYTES * PAGE_TOKENS);
        assert_eq!(&kv.storage.page(0)[..3], &[0x80, 0x81, 0x00]);
        assert_eq!(row(&kv, 0).unwrap(), expanded);
        assert!(row(&kv, 1).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn mapped_extents_are_lazy_and_match_ram_through_rollback_and_rollover() {
        const EDGE: usize = file::PAGES_PER_EXTENT * PAGE_TOKENS;
        let dir = std::env::temp_dir().join(format!("qwen4-qsa-fixture-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct RemoveDir<'a>(&'a Path);
        impl Drop for RemoveDir<'_> { fn drop(&mut self) { let _ = std::fs::remove_dir(self.0); } }
        let _cleanup = RemoveDir(&dir);
        for format in [Format::Q8, Format::Q4] {
            let mut memory = RamPages::default();
            let mut disk = RamPages::default();
            memory.set_format(format);
            disk.set_format(format);
            disk.use_file(dir.clone().into(), EDGE + 3);
            let files = || std::fs::read_dir(&dir).unwrap().count();
            assert_eq!((disk.bytes(), files()), (0, 0));
            for kv in [&mut memory, &mut disk] {
                let data = [3; QSA_PREFILL_BATCH * ROW_BYTES];
                for base in (0..EDGE - 1).step_by(QSA_PREFILL_BATCH) {
                    let n = (EDGE - 1 - base).min(QSA_PREFILL_BATCH);
                    kv.stage(base, &data[..n * ROW_BYTES]).unwrap();
                    kv.commit(base + n).unwrap();
                }
            }
            assert_eq!((disk.bytes(), files()), (file::PAGES_PER_EXTENT * format.page_bytes(), 1));
            for kv in [&mut memory, &mut disk] {
                kv.stage(EDGE - 1, &[5; MAX_BATCH * ROW_BYTES]).unwrap();
                kv.commit(EDGE + 1).unwrap();
                assert!(row(kv, EDGE + 1).is_err());
                kv.stage(EDGE + 1, &[7; ROW_BYTES]).unwrap();
                kv.commit(EDGE + 2).unwrap();
            }
            for (pos, expected) in [(0, 3), (EDGE - 2, 3), (EDGE - 1, 5), (EDGE, 5), (EDGE + 1, 7)] {
                assert_eq!(row(&disk, pos).unwrap(), [expected; ROW_BYTES]);
                assert_eq!(row(&disk, pos).unwrap(), row(&memory, pos).unwrap());
            }
            assert!(row(&disk, EDGE + 2).is_err());
            assert_eq!(disk.full_pages(), file::PAGES_PER_EXTENT);
            assert_eq!((disk.bytes(), files()), ((file::PAGES_PER_EXTENT + 1) * format.page_bytes(), 2));
            drop(disk);
            assert_eq!(files(), 0, "no KV scratch files may persist after Drop");
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "writes up to 5760 MiB of temporary Q4 pages; Windows/RAM/disk diagnostic only"]
    fn mapped_extents_fill_both_full_windows() {
        use super::super::{available_page_ram, EXPERIMENTAL_QSA_SEQ, MAX_QSA_SEQ, MIB};
        let dir = std::env::temp_dir().join(format!("qwen4-qsa-full-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct RemoveDir<'a>(&'a Path);
        impl Drop for RemoveDir<'_> { fn drop(&mut self) { let _ = std::fs::remove_dir(self.0); } }
        let _cleanup = RemoveDir(&dir);
        for (end, mtp_end) in [(MAX_QSA_SEQ, MAX_QSA_SEQ - 1), (EXPERIMENTAL_QSA_SEQ, 0)] {
            let format = Format::Q4;
            let required = format.bytes_for(end, mtp_end);
            let start = std::time::Instant::now();
            let disk_before = file_capacity(&dir).unwrap();
            let commit_before = available_page_ram().unwrap().commit;
            let mut low_commit = commit_before;
            assert!(disk_before >= required, "not enough room to start full QSA KV fixture");
            let mut layers: Vec<_> = (0..TARGET_LAYERS + usize::from(mtp_end != 0)).map(|i| {
                let limit = if i == TARGET_LAYERS { mtp_end } else { end };
                let mut kv = RamPages::default();
                kv.set_format(format);
                kv.use_file(dir.clone().into(), limit);
                (kv, limit)
            }).collect();
            let data = [7; QSA_PREFILL_BATCH * ROW_BYTES];
            for pos in (0..end).step_by(QSA_PREFILL_BATCH) {
                for (kv, limit) in &mut layers {
                    let n = (*limit - pos).min(QSA_PREFILL_BATCH);
                    kv.stage(pos, &data[..n * ROW_BYTES]).unwrap();
                    kv.commit(pos + n).unwrap();
                }
                if pos % (1 << 16) == 0 { low_commit = low_commit.min(available_page_ram().unwrap().commit); }
            }
            low_commit = low_commit.min(available_page_ram().unwrap().commit);
            for (kv, limit) in &layers {
                for pos in [0, *limit / 2, *limit - 1] { assert_eq!(row(kv, pos).unwrap(), [7; ROW_BYTES]); }
                assert!(row(kv, *limit).is_err());
            }
            assert_eq!(layers.iter().map(|(kv, _)| kv.bytes()).sum::<usize>(), required);
            let disk_in_use = disk_before.saturating_sub(file_capacity(&dir).unwrap());
            drop(layers);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
            eprintln!("Full Q4 mmap fixture {end} tokens (+{mtp_end} MTP): {required} bytes, {} MiB disk delta, commit free {} -> min {} MiB, {:.2}s, scratch files deleted",
                disk_in_use / MIB, commit_before / MIB, low_commit / MIB, start.elapsed().as_secs_f64());
        }
    }
}
