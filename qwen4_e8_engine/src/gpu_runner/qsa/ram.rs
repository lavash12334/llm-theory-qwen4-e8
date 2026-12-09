use super::super::paged_kv::{PAGE_TOKENS, ROW_BYTES, TARGET_LAYERS};
use super::super::QSA_PREFILL_BATCH;
use serde::Serialize;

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

/// Confirmed rows in 64-token RAM pages, with a separate wide scratch suffix.
/// Rejected or unrepaired rows never reach a page.
#[derive(Default)]
pub(super) struct RamPages {
    format: Format,
    pages: Vec<Vec<u8>>,
    committed: usize,
    suffix: Vec<u8>,
    tentative: usize,
}

impl RamPages {
    pub(super) fn set_format(&mut self, format: Format) {
        assert_eq!(self.committed, 0);
        self.format = format;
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
            let data = &self.pages[pos / PAGE_TOKENS][(pos % PAGE_TOKENS) * row_bytes..][..row_bytes];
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
            if page_id == self.pages.len() {
                self.pages.try_reserve(1).map_err(|e| format!("QSA RAM page table: {e}"))?;
                self.pages.push(zeroed(self.format.page_bytes())?);
            }
            let offset = self.committed % PAGE_TOKENS;
            let rows = (PAGE_TOKENS - offset).min(end - self.committed);
            let src = (self.committed - start) * ROW_BYTES;
            let src = &self.suffix[src..][..rows * ROW_BYTES];
            let dst = &mut self.pages[page_id][offset * row_bytes..][..rows * row_bytes];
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

    pub(super) fn bytes(&self) -> usize { self.pages.len() * self.format.page_bytes() }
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
        assert_eq!(&kv.pages[0][..3], &[0x80, 0x81, 0x00]);
        assert_eq!(row(&kv, 0).unwrap(), expanded);
        assert!(row(&kv, 1).is_err());
    }
}
