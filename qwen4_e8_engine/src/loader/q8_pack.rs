use super::{ModelIndex, TensorMeta};

pub(crate) const TILE_ROWS: usize = 4;
const COL_ALIGNMENT: usize = 256;
pub(crate) const MERGED_COLS: u32 = 2048;
pub(crate) const DN_INPUTS: [&str; 4] = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"];
pub(crate) const ATTN_INPUTS: [&str; 3] = ["q_proj", "k_proj", "v_proj"];
pub(crate) const SHARED_INPUTS: [&str; 2] = ["gate_proj", "up_proj"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PackMode {
    Off,
    DeltaNet,
    All,
}

impl PackMode {
    pub(crate) fn from_flags(gpu_runner: bool, all: Option<&str>, dn: Option<&str>) -> Self {
        match (all, dn) {
            (Some("all"), _) => Self::All,
            (_, Some("1")) => Self::DeltaNet,
            (None, None) if gpu_runner => Self::All, // All already includes DeltaNet.
            _ => Self::Off,
        }
    }
}

#[test]
fn gpu_pack_defaults_to_all_without_changing_explicit_legacy_flags() {
    use PackMode::*;
    assert!(PackMode::from_flags(true, None, None) == All);
    assert!(PackMode::from_flags(false, None, None) == Off);
    assert!(PackMode::from_flags(true, Some("0"), None) == Off);
    assert!(PackMode::from_flags(true, Some("0"), Some("1")) == DeltaNet);
    assert!(PackMode::from_flags(true, Some("all"), Some("1")) == All);
}

pub(crate) fn standalone_compatible(rows: usize, cols: usize) -> bool {
    rows >= 1024 && rows % TILE_ROWS == 0 && cols != 0 && cols % COL_ALIGNMENT == 0
}

pub(super) struct Pack {
    pub(super) offset: u64,
    rows: usize,
    cols: usize,
}

impl Pack {
    fn candidate(meta: &TensorMeta, slab_cap: u64, total_size: u64, chunk_cap: u64) -> Option<Self> {
        let &[rows, cols] = meta.shape.as_slice() else { return None; };
        let quants = rows.checked_mul(cols)?;
        let scales = quants / 16;
        let bytes = quants.checked_add(scales)? as u64;
        let end = meta.offset.checked_add(bytes)?;
        let local = meta.offset % slab_cap;
        if meta.quant != "Q8_0" || rows == 0 || cols == 0 || rows % TILE_ROWS != 0 || cols % COL_ALIGNMENT != 0
            || meta.scales_nbytes != scales as u64 || meta.nbytes != bytes
            || local % 16 != 0 || bytes > slab_cap - local || end > total_size || bytes > chunk_cap
        {
            return None;
        }
        Some(Self { offset: meta.offset, rows, cols })
    }

    pub(super) fn end(&self) -> u64 {
        let quants = self.rows * self.cols;
        self.offset + (quants + quants / 16) as u64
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

pub(super) fn select(index: &ModelIndex, mode: PackMode, slab_cap: u64, total_size: u64, chunk_cap: u64) -> Vec<Pack> {
    let mut packs = Vec::new();
    if mode == PackMode::Off { return packs; }
    let all = mode == PackMode::All;
    let candidate = |meta| Pack::candidate(meta, slab_cap, total_size, chunk_cap);
    for (name, meta) in &index.tensors {
        let Some((prefix, proj)) = name.strip_suffix(".weight").and_then(|s| s.rsplit_once('.')) else { continue; };
        let block = prefix.rsplit('.').next().unwrap();
        let group: &[&str] = match block {
            "linear_attn" => &DN_INPUTS,
            "self_attn" if all => &ATTN_INPUTS,
            "shared_expert" if all => &SHARED_INPUTS,
            _ => &[],
        };
        if group.first() == Some(&proj) {
            // Each merged dispatch requires every member on one slab and in
            // the same layout. MTP's K/V-only dispatch is a subset of Q/K/V.
            let inputs: Option<Vec<_>> = group.iter().map(|p| {
                candidate(index.tensors.get(&format!("{prefix}.{p}.weight"))?)
            }).collect();
            if let Some(inputs) = inputs.filter(|g| g.iter().all(|p| {
                p.cols == MERGED_COLS as usize && p.offset / slab_cap == g[0].offset / slab_cap
            })) {
                packs.extend(inputs);
            }
        }

        // Only readers served by the ordinary tiled matvec. Leave lm_head
        // (shortlist/stop rows), embeddings, fused HC down/SiLU, fc_hidden,
        // and the inactive attention indexer in the original layout.
        let standalone = (block, proj) == ("linear_attn", "out_proj") || all && (
            matches!((block, proj), ("self_attn", "o_proj") | ("shared_expert", "down_proj")
                | ("attn_hyper_connection" | "mlp_hyper_connection" | "hyper_connection_mixer", "input_mix_weight_up")
                | ("ple", "key_proj" | "value_proj"))
            || (prefix, proj) == ("mtp", "fc_embedding")
        );
        if standalone {
            if let Some(pack) = candidate(meta).filter(|p| standalone_compatible(p.rows, p.cols)) {
                packs.push(pack);
            }
        }
    }
    packs.sort_unstable_by_key(|p| p.offset);
    packs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::{read_chunk, SlabChunks};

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
        assert!(Pack::candidate(&meta, 2048, 4096, 1088).is_some());
        assert!(Pack::candidate(&meta, 2048, 4096, 1084).is_none());
        assert!(Pack::candidate(&meta, 1024, 4096, 1088).is_none());
        assert!(Pack::candidate(&meta, 2048, 1599, 1088).is_none());
        meta.offset += 4;
        assert!(Pack::candidate(&meta, 2048, 4096, 1088).is_none());
    }

    #[test]
    fn chunked_upload_matches_full_slab_repack_and_pads_only_the_tail() {
        let base = 4096;
        let size = 6301;
        let capacity = 2048;
        let packs = [1536, 3072, 5120].map(|offset| Pack { offset: base + offset, rows: 4, cols: 256 });
        let original: Vec<_> = (0..size).map(|i| ((i * 37) ^ (i >> 8)) as u8).collect();
        let mut scratch = Vec::new();
        let mut expected = original.clone();
        for pack in &packs { pack.write(&mut expected, base, &mut scratch); }
        expected.resize(6304, 0);

        let mut reader = original.as_slice();
        let mut buf = vec![255; capacity as usize];
        let mut bytes = Vec::new();
        let mut ends = Vec::new();
        for (range, packs) in (SlabChunks { next: base, end: base + size, capacity, packs: &packs }) {
            ends.push(range.end - base);
            assert_eq!((range.start - base) % wgpu::COPY_BUFFER_ALIGNMENT, 0);
            bytes.extend_from_slice(read_chunk(&mut reader, &mut buf, range, packs, &mut scratch).unwrap());
        }
        assert_eq!(ends, [1536, 3072, 5120, 6301]);
        assert!(reader.is_empty());
        assert_eq!(bytes, expected);
    }

    #[test]
    fn oversized_member_falls_back_for_the_entire_merged_group() {
        let tensors = DN_INPUTS.iter().zip([(28672, 20), (2048, 4), (11264, 4), (20480, 4)])
            .map(|(name, (offset, rows))| (format!("layer.linear_attn.{name}.weight"), serde_json::json!({
                "quant": "Q8_0", "shape": [rows, 2048], "offset": offset,
                "nbytes": rows * 2176, "scales_nbytes": rows * 128,
            }))).collect::<std::collections::HashMap<_, _>>();
        let index = serde_json::from_value(serde_json::json!({
            "format": "test", "model_type": "test", "alignment": 64, "tensors": tensors,
        })).unwrap();
        let packs = select(&index, PackMode::DeltaNet, 131072, 131072, 65536);
        assert_eq!(packs.iter().map(|p| p.offset).collect::<Vec<_>>(), [2048, 11264, 20480, 28672]);
        assert!(select(&index, PackMode::DeltaNet, 131072, 131072, 32768).is_empty());
        assert!(select(&index, PackMode::DeltaNet, 40960, 131072, 65536).is_empty());
    }

    #[test]
    fn all_packs_only_compatible_tiled_readers() {
        let specs = [
            ("layer.self_attn.q_proj", 8, 2048, true),
            ("layer.self_attn.k_proj", 4, 2048, true),
            ("layer.self_attn.v_proj", 4, 2048, true),
            ("layer.self_attn.o_proj", 1024, 512, true),
            ("layer.attn_hyper_connection.input_mix_weight_up", 1024, 256, true),
            ("layer.attn_hyper_connection.input_mix_weight_down", 1024, 256, false),
            ("layer.mlp.shared_expert.gate_proj", 512, 2048, true),
            ("layer.mlp.shared_expert.up_proj", 512, 2048, true),
            ("layer.mlp.shared_expert.down_proj", 2048, 512, true),
            ("mtp.fc_embedding", 1024, 2048, true),
            ("mtp.fc_hidden", 1024, 2048, false),
            ("lm_head", 1024, 2048, false),
            ("embed_tokens", 1024, 2048, false),
            ("layer.self_attn.indexer.index_qk_proj", 1024, 2048, false),
        ];
        let sb = 4 << 20;
        let tensors = specs.iter().enumerate().map(|(i, (name, m, k, _))| {
            let quants = m * k;
            (format!("{name}.weight"), serde_json::json!({
                "quant": "Q8_0", "shape": [m, k], "offset": i as u64 * sb,
                "nbytes": quants + quants / 16, "scales_nbytes": quants / 16,
            }))
        }).collect::<std::collections::HashMap<_, _>>();
        let mut index: ModelIndex = serde_json::from_value(serde_json::json!({
            "format": "test", "model_type": "test", "alignment": 64, "tensors": tensors,
        })).unwrap();
        let file = sb * specs.len() as u64;
        let offsets = |slab| select(&index, PackMode::All, slab, file, sb).into_iter().map(|p| p.offset).collect::<Vec<_>>();
        let expected: Vec<_> = specs.iter().enumerate().filter(|(_, spec)| spec.3).map(|(i, _)| i as u64 * sb).collect();
        assert_eq!(offsets(file), expected);
        assert!(select(&index, PackMode::Off, file, file, sb).is_empty());
        assert!(select(&index, PackMode::DeltaNet, file, file, sb).is_empty());
        assert_eq!(offsets(sb), [3 * sb, 4 * sb, 8 * sb, 9 * sb]); // no partial merged packs across slabs

        index.tensors.remove("layer.self_attn.v_proj.weight");
        index.tensors.get_mut("layer.mlp.shared_expert.up_proj.weight").unwrap().offset += 4;
        let packs = select(&index, PackMode::All, file, file, sb);
        assert_eq!(packs.into_iter().map(|p| p.offset).collect::<Vec<_>>(), [3 * sb, 4 * sb, 8 * sb, 9 * sb]);
    }
}
