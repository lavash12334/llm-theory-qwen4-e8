use super::{ModelIndex, TensorMeta};

const TILE_ROWS: usize = 4;
const INPUTS: [&str; 4] = [
    "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight",
];

pub(super) struct Pack {
    pub(super) offset: u64,
    rows: usize,
    cols: usize,
}

impl Pack {
    fn candidate(meta: &TensorMeta, slab_cap: u64, total_size: u64) -> Option<Self> {
        let &[rows, cols] = meta.shape.as_slice() else { return None; };
        let quants = rows.checked_mul(cols)?;
        let scales = quants / 16;
        let bytes = quants.checked_add(scales)? as u64;
        let end = meta.offset.checked_add(bytes)?;
        let local = meta.offset % slab_cap;
        if meta.quant != "Q8_0" || rows == 0 || cols == 0 || rows % TILE_ROWS != 0 || cols % 256 != 0
            || meta.scales_nbytes != scales as u64 || meta.nbytes != bytes
            || local % 16 != 0 || bytes > slab_cap - local || end > total_size
        {
            return None;
        }
        Some(Self { offset: meta.offset, rows, cols })
    }

    pub(super) fn write(&self, slab: &mut [u8], base: u64, scratch: &mut Vec<u8>) {
        let local = (self.offset - base) as usize;
        let quants = self.rows * self.cols;
        let scales = quants / 16;
        let bytes = &mut slab[local..local + scales + quants];
        scratch.resize(bytes.len(), 0);
        let (dst_sc, dst_q) = scratch.split_at_mut(scales);
        let (src_sc, src_q) = bytes.split_at(scales);
        interleave::<2>(src_sc, dst_sc, self.cols / 16);
        interleave::<4>(src_q, dst_q, self.cols);
        bytes.copy_from_slice(scratch);
    }
}

// [row][word] to [row_tile][word][in_tile_row]. No decoding or rounding:
// copy raw FP16 scale bits and packed int8 quads without changing their size.
fn interleave<const N: usize>(src: &[u8], dst: &mut [u8], row_bytes: usize) {
    let tile_bytes = TILE_ROWS * row_bytes;
    for (rows, out) in src.chunks_exact(tile_bytes).zip(dst.chunks_exact_mut(tile_bytes)) {
        let (a, tail) = rows.split_at(row_bytes);
        let (b, tail) = tail.split_at(row_bytes);
        let (c, d) = tail.split_at(row_bytes);
        for (i, word) in out.chunks_exact_mut(TILE_ROWS * N).enumerate() {
            let j = i * N;
            word[..N].copy_from_slice(&a[j..j + N]);
            word[N..2 * N].copy_from_slice(&b[j..j + N]);
            word[2 * N..3 * N].copy_from_slice(&c[j..j + N]);
            word[3 * N..4 * N].copy_from_slice(&d[j..j + N]);
        }
    }
}

pub(super) fn deltanet(index: &ModelIndex, slab_cap: u64, total_size: u64) -> Vec<Pack> {
    let find = |prefix: &str, name: &str| {
        Pack::candidate(index.tensors.get(&format!("{prefix}.linear_attn.{name}"))?, slab_cap, total_size)
    };
    let mut packs = Vec::new();
    for prefix in index.tensors.keys().filter_map(|name| name.strip_suffix(".linear_attn.in_proj_qkv.weight")) {
        // The merged QKV/Z/B/A command must use a single layout and slab.
        let inputs: Option<Vec<_>> = INPUTS.iter().map(|name| find(prefix, name)).collect();
        if let Some(inputs) = inputs.filter(|g| g.iter().all(|p| p.cols == 2048 && p.offset / slab_cap == g[0].offset / slab_cap)) {
            packs.extend(inputs);
        }
        if let Some(out) = find(prefix, "out_proj.weight").filter(|p| p.rows >= 1024) {
            packs.push(out);
        }
    }
    packs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_row_tiles_preserve_every_q8_word_and_scale_bit() {
        let pack = Pack { offset: 48, rows: 12, cols: 512 };
        let scales = pack.rows * pack.cols / 16;
        let size = scales + pack.rows * pack.cols;
        let mut slab: Vec<_> = (0..16 + size + 16).map(|i| (i.wrapping_mul(37) ^ (i >> 8)) as u8).collect();
        let original = slab.clone();
        pack.write(&mut slab, 32, &mut Vec::new());
        let inner = &slab[16..16 + size];
        let source = &original[16..16 + size];
        for row in 0..pack.rows {
            let (tile, lane) = (row / TILE_ROWS, row % TILE_ROWS);
            let blocks = pack.cols / 32;
            for b in 0..blocks {
                let from = (row * blocks + b) * 2;
                let to = ((tile * blocks + b) * TILE_ROWS + lane) * 2;
                assert_eq!(source[from..from + 2], inner[to..to + 2]);
            }
            let words = pack.cols / 4;
            for w in 0..words {
                let from = scales + (row * words + w) * 4;
                let to = scales + ((tile * words + w) * TILE_ROWS + lane) * 4;
                assert_eq!(source[from..from + 4], inner[to..to + 4]);
            }
        }
        assert_eq!(slab[..16], original[..16]);
        assert_eq!(slab[16 + size..], original[16 + size..]);
    }

    #[test]
    fn does_not_pack_a_partial_or_misaligned_slab_tensor() {
        let mut meta: TensorMeta = serde_json::from_value(serde_json::json!({
            "quant": "Q8_0", "shape": [4, 256], "offset": 512, "nbytes": 1088, "scales_nbytes": 64,
        })).unwrap();
        assert!(Pack::candidate(&meta, 2048, 4096).is_some());
        assert!(Pack::candidate(&meta, 1024, 4096).is_none());
        assert!(Pack::candidate(&meta, 2048, 1599).is_none());
        meta.offset += 4;
        assert!(Pack::candidate(&meta, 2048, 4096).is_none());
    }
}
