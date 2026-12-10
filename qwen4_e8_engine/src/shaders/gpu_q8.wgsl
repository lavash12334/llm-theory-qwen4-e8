// GPU-resident Q8_0 MatVec, FP32 MatVec, and Argmax reading/writing directly from state_buf

struct MatvecOp {
    slab_idx: u32,
    scales_off: u32,
    quants_off: u32,
    m_rows: u32,
    k_cols: u32,
    x_off: u32,
    y_off: u32,
    aux_off: u32,
};

struct MultiMatvecOp {
    x_off: u32,
    k_cols: u32,
    n_targets: u32,
    total_rows: u32,
    slabs: vec4<u32>,
    scales: vec4<u32>,
    quants: vec4<u32>,
    m_rows: vec4<u32>,
    y_offs: vec4<u32>,
    row_starts: vec4<u32>,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
// Tiled entry points use aligned views with whole-vector stores.
@group(0) @binding(0) var<storage, read_write> state4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> fp_weights: array<u32>;
@group(0) @binding(2) var<storage, read_write> argmax_out: array<u32>;
@group(0) @binding(3) var<uniform> op: MatvecOp;
@group(0) @binding(4) var<uniform> mop: MultiMatvecOp;

fn read_fp_f32(idx: u32) -> f32 {
    let w = fp_weights[idx >> 1u];
    let bits = select(w & 0xFFFFu, w >> 16u, (idx & 1u) == 1u);
    return unpack2x16float(bits).x;
}

@group(1) @binding(0) var<storage, read> slab0: array<u32>;
@group(1) @binding(0) var<storage, read> slab0_packed: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read> slab1: array<u32>;
@group(1) @binding(2) var<storage, read> slab2: array<u32>;
@group(1) @binding(3) var<storage, read> slab3: array<u32>;

// Most operations select their weight buffer at encode time, not per load.
// The small fallback switch serves the few merged projections that span slabs.
override Q8_DIRECT_SLAB: bool = false;

fn read_slab_u32(slab: u32, word_idx: u32) -> u32 {
    if (Q8_DIRECT_SLAB) { return slab0[word_idx]; }
    switch (slab) {
        case 0u: { return slab0[word_idx]; }
        case 1u: { return slab1[word_idx]; }
        case 2u: { return slab2[word_idx]; }
        default: { return slab3[word_idx]; }
    }
}

override Q8_BATCH: u32 = 1u;
override Q8_MERGED: bool = true;
override Q8_PACK_PREFETCH: bool = false;

fn q8_dot4_ordered(w: vec4<f32>, x: vec4<f32>) -> f32 {
    return w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
}

fn q8_tiled_accumulate(acc: vec4<f32>, sc: f32, word: u32, x0: vec4<f32>,
    x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> vec4<f32> {
    var w: vec4<f32>;
    if (Q8_PACK_PREFETCH) {
        w = vec4<f32>(unpack4xI8(word)) * sc;
    } else {
        w = vec4<f32>(f32(i32(word << 24u) >> 24u),
            f32(i32(word << 16u) >> 24u), f32(i32(word << 8u) >> 24u),
            f32(i32(word) >> 24u)) * sc;
    }
    var sum = acc;
    sum.x += q8_dot4_ordered(w, x0);
    if (Q8_BATCH > 1u) { sum.y += q8_dot4_ordered(w, x1); }
    if (Q8_BATCH > 2u) { sum.z += q8_dot4_ordered(w, x2); }
    if (Q8_BATCH > 3u) { sum.w += q8_dot4_ordered(w, x3); }
    return sum;
}

fn q8_tiled_step(acc: vec4<f32>, soff: u32, qword: u32, x0: vec4<f32>,
    x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> vec4<f32> {
    let sc = unpack2x16float(read_slab_u16(0u, soff)).x;
    return q8_tiled_accumulate(acc, sc, slab0[qword], x0, x1, x2, x3);
}

struct Q8Tile {
    row: u32,
    y: u32,
    y_stride: u32,
    scales: u32,
    quants: u32,
    x: u32,
    cols: u32,
};

fn q8_tile(mg: u32, first_lane: u32) -> Q8Tile {
    let b = first_lane * BATCH_STRIDE;
    if (Q8_MERGED) {
        var t_idx = 0u;
        if (mop.n_targets > 1u && mg >= mop.row_starts.y) { t_idx = 1u; }
        if (mop.n_targets > 2u && mg >= mop.row_starts.z) { t_idx = 2u; }
        if (mop.n_targets > 3u && mg >= mop.row_starts.w) { t_idx = 3u; }
        let m = mg - mop.row_starts[t_idx];
        return Q8Tile(m, (b + mop.y_offs[t_idx] + m) >> 2u, BATCH_STRIDE >> 2u,
            mop.scales[t_idx], mop.quants[t_idx], (b + mop.x_off) >> 2u, 2048u);
    }
    let stride = select(BATCH_STRIDE, LOGITS_STRIDE, op.y_off == OFF_LOGITS);
    return Q8Tile(mg, (first_lane * stride + op.y_off + mg) >> 2u, stride >> 2u,
        op.scales_off, op.quants_off, (b + op.x_off) >> 2u, op.k_cols);
}

// Direct-slab projections with four-row-aligned segments. Each logical
// 64-lane group reuses four input values per token across four output rows,
// without changing the dot's per-lane accumulation order.
@compute @workgroup_size(128, 1, 1)
fn q8_matvec_tiled(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let group = lid.x >> 6u;
    let lane = lid.x & 63u;
    let mg = (wid.x + wid.y * 65535u) * 8u + group * 4u;
    let valid = mg < select(op.m_rows, mop.total_rows, Q8_MERGED);
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var tile: Q8Tile;
    if (valid) {
        tile = q8_tile(mg, wid.z * Q8_BATCH);
        let sc_stride = tile.cols >> 4u;
        let q_stride = tile.cols >> 2u;
        let sc_off = tile.scales + tile.row * sc_stride;
        let q_off = (tile.quants >> 2u) + tile.row * q_stride;
        let w_idx = lane & 7u;
        let blocks = tile.cols >> 5u;
        let stride = BATCH_STRIDE >> 2u;
        for (var b0 = 0u; b0 < blocks; b0 += 8u) {
            let b = b0 + (lane >> 3u);
            let off = tile.x + b * 8u + w_idx;
            let x0 = state4[off];
            var x1 = vec4<f32>(0.0);
            var x2 = vec4<f32>(0.0);
            var x3 = vec4<f32>(0.0);
            if (Q8_BATCH > 1u) { x1 = state4[off + stride]; }
            if (Q8_BATCH > 2u) { x2 = state4[off + 2u * stride]; }
            if (Q8_BATCH > 3u) { x3 = state4[off + 3u * stride]; }
            let sc = sc_off + b * 2u;
            let qw = q_off + b * 8u + w_idx;
            acc0 = q8_tiled_step(acc0, sc, qw, x0, x1, x2, x3);
            acc1 = q8_tiled_step(acc1, sc + sc_stride, qw + q_stride, x0, x1, x2, x3);
            acc2 = q8_tiled_step(acc2, sc + 2u * sc_stride, qw + 2u * q_stride, x0, x1, x2, x3);
            acc3 = q8_tiled_step(acc3, sc + 3u * sc_stride, qw + 3u * q_stride, x0, x1, x2, x3);
        }
    }

    q8_write_tile(group, lane, sg_size, valid, tile, acc0, acc1, acc2, acc3);
}

struct Q8PackedSums { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> }

fn q8_packed_step(sums: Q8PackedSums, x: u32, scale_off: u32, block: u32, w: vec4<u32>) -> Q8PackedSums {
    let stride = BATCH_STRIDE >> 2u;
    let x0 = state4[x];
    var x1 = vec4<f32>(0.0);
    var x2 = vec4<f32>(0.0);
    var x3 = vec4<f32>(0.0);
    if (Q8_BATCH > 1u) { x1 = state4[x + stride]; }
    if (Q8_BATCH > 2u) { x2 = state4[x + 2u * stride]; }
    if (Q8_BATCH > 3u) { x3 = state4[x + 3u * stride]; }
    let packed_scale = slab0_packed[scale_off + (block >> 1u)];
    let s = select(packed_scale.xy, packed_scale.zw, (block & 1u) != 0u);
    let scales = vec4(unpack2x16float(s.x), unpack2x16float(s.y));
    return Q8PackedSums(
        q8_tiled_accumulate(sums.a, scales.x, w.x, x0, x1, x2, x3),
        q8_tiled_accumulate(sums.b, scales.y, w.y, x0, x1, x2, x3),
        q8_tiled_accumulate(sums.c, scales.z, w.z, x0, x1, x2, x3),
        q8_tiled_accumulate(sums.d, scales.w, w.w, x0, x1, x2, x3));
}

// Same lanes, block order and reduction as q8_matvec_tiled. The upload
// packs one four-row vector per quant word and eight scale halves per pair
// of blocks, so an invocation can load four rows with one aligned read.
@compute @workgroup_size(128, 1, 1)
fn q8_matvec_packed(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let group = lid.x >> 6u;
    let lane = lid.x & 63u;
    let mg = (wid.x + wid.y * 65535u) * 8u + group * 4u;
    let valid = mg < select(op.m_rows, mop.total_rows, Q8_MERGED);
    let zero = vec4<f32>(0.0);
    var sums = Q8PackedSums(zero, zero, zero, zero);
    var tile: Q8Tile;
    if (valid) {
        tile = q8_tile(mg, wid.z * Q8_BATCH);
        let blocks = tile.cols >> 5u;
        let tile_row = tile.row >> 2u;
        let sc_off = (tile.scales >> 4u) + tile_row * (blocks >> 1u);
        let q_off = (tile.quants >> 4u) + tile_row * (tile.cols >> 2u);
        let w_idx = lane & 7u;
        var b0 = 0u;
        if (Q8_PACK_PREFETCH) {
            // Issue both quant reads before the dependent dot products, but
            // keep the original per-lane accumulation and reduction order.
            for (; b0 + 8u < blocks; b0 += 16u) {
                let b = b0 + (lane >> 3u);
                let q = b * 8u + w_idx;
                let first = slab0_packed[q_off + q];
                let second = slab0_packed[q_off + q + 64u];
                sums = q8_packed_step(sums, tile.x + q, sc_off, b, first);
                sums = q8_packed_step(sums, tile.x + q + 64u, sc_off, b + 8u, second);
            }
        }
        for (; b0 < blocks; b0 += 8u) {
            let b = b0 + (lane >> 3u);
            let q = b * 8u + w_idx;
            sums = q8_packed_step(sums, tile.x + q, sc_off, b, slab0_packed[q_off + q]);
        }
    }

    q8_write_tile(group, lane, sg_size, valid, tile, sums.a, sums.b, sums.c, sums.d);
}

fn q8_write_tile(group: u32, lane: u32, sg_size: u32, valid: bool, tile: Q8Tile,
    acc0: vec4<f32>, acc1: vec4<f32>, acc2: vec4<f32>, acc3: vec4<f32>) {
    var sum0 = sum_q8_subgroup(acc0, Q8_BATCH);
    var sum1 = sum_q8_subgroup(acc1, Q8_BATCH);
    var sum2 = sum_q8_subgroup(acc2, Q8_BATCH);
    var sum3 = sum_q8_subgroup(acc3, Q8_BATCH);
    if (sg_size == 32u) {
        let base = group * 8u;
        if ((lane & 31u) == 0u) {
            let i = base + (lane >> 5u);
            sg_red[i] = sum0;
            sg_red[i + 2u] = sum1;
            sg_red[i + 4u] = sum2;
            sg_red[i + 6u] = sum3;
        }
        workgroupBarrier();
        if (lane == 0u) {
            sum0 = sg_red[base] + sg_red[base + 1u];
            sum1 = sg_red[base + 2u] + sg_red[base + 3u];
            sum2 = sg_red[base + 4u] + sg_red[base + 5u];
            sum3 = sg_red[base + 6u] + sg_red[base + 7u];
        }
    }
    if (lane == 0u && valid) {
        state4[tile.y] = vec4<f32>(sum0.x, sum1.x, sum2.x, sum3.x);
        if (Q8_BATCH > 1u) { state4[tile.y + tile.y_stride] = vec4<f32>(sum0.y, sum1.y, sum2.y, sum3.y); }
        if (Q8_BATCH > 2u) { state4[tile.y + 2u * tile.y_stride] = vec4<f32>(sum0.z, sum1.z, sum2.z, sum3.z); }
        if (Q8_BATCH > 3u) { state4[tile.y + 3u * tile.y_stride] = vec4<f32>(sum0.w, sum1.w, sum2.w, sum3.w); }
    }
}

fn read_slab_u16(slab: u32, byte_off: u32) -> u32 {
    let w = read_slab_u32(slab, byte_off >> 2u);
    let shift = (byte_off & 2u) * 8u;
    return (w >> shift) & 0xFFFFu;
}

var<workgroup> smem_x: array<f32, 2048>;
var<workgroup> sg_red: array<vec4<f32>, 32>;

const BATCH_STRIDE: u32 = 128000u;
const OFF_LOGITS: u32 = 512000u;
const LOGITS_STRIDE: u32 = 262144u;
const OFF_BATCH_SIZE: u32 = BATCH_STRIDE - 2u;
const PROJECTION_TILE_BATCH: u32 = 4u;

fn projection_batch() -> u32 {
    // All wide dispatches consist of full tiles; a partial tile only occurs at B <= 4.
    return clamp(u32(state[OFF_BATCH_SIZE]), 1u, PROJECTION_TILE_BATCH);
}

fn sum_q8_subgroup(acc: vec4<f32>, bs: u32) -> vec4<f32> {
    var sum = vec4<f32>(subgroupAdd(acc.x), 0.0, 0.0, 0.0);
    if (bs > 1u) { sum.y = subgroupAdd(acc.y); }
    if (bs > 2u) { sum.z = subgroupAdd(acc.z); }
    if (bs > 3u) { sum.w = subgroupAdd(acc.w); }
    return sum;
}

// Give every batch lane and every row its own partial sum. Reusing a slot
// immediately after a barrier lets wave 1 overwrite it before wave 0 reads it.
fn reduce_q8(acc: vec4<f32>, bs: u32, lane: u32, sg_size: u32, row: u32) -> vec4<f32> {
    var sum = sum_q8_subgroup(acc, bs);
    if (sg_size == 32u) {
        if (lane == 0u || lane == 32u) { sg_red[2u * row + (lane >> 5u)] = sum; }
        workgroupBarrier();
        if (lane == 0u) { sum = sg_red[2u * row] + sg_red[2u * row + 1u]; }
    }
    return sum;
}

fn write_q8(out: u32, stride: u32, bs: u32, sum: vec4<f32>) {
    state[out] = sum.x;
    if (bs > 1u) { state[out + stride] = sum.y; }
    if (bs > 2u) { state[out + 2u * stride] = sum.z; }
    if (bs > 3u) { state[out + 3u * stride] = sum.w; }
}

// 256 threads = 4 rows/pass x 4 passes = 16 rows per workgroup (used for large m like lm_head)
@compute @workgroup_size(256, 1, 1)
fn q8_matvec_state(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let tid = lid.x;
    let wg_row_base = (wid.x + wid.y * 65535u) * 16u;
    let sub_id = tid >> 6u;     // 0..3
    let lane = tid & 63u;       // 0..63
    let bs = projection_batch();
    let first_lane = wid.z * PROJECTION_TILE_BATCH;
    let x_off = first_lane * BATCH_STRIDE + op.x_off;
    let is_logits = op.y_off == OFF_LOGITS;
    let y_stride = select(BATCH_STRIDE, LOGITS_STRIDE, is_logits);

    let use_smem = op.k_cols <= 2048u;
    if (use_smem) {
        for (var i = tid; i < op.k_cols; i += 256u) {
            smem_x[i] = state[x_off + i];
        }
        workgroupBarrier();
    }

    let blocks_per_row = op.k_cols >> 5u;
    let slab = op.slab_idx;
    let w_idx = lane & 7u;
    let blk_in_grp = lane >> 3u;

    for (var iter_p = 0u; iter_p < 4u; iter_p += 1u) {
        let m = wg_row_base + iter_p * 4u + sub_id;
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        if (m < op.m_rows) {
            let row_blk_base = m * blocks_per_row;
            for (var b0 = 0u; b0 < blocks_per_row; b0 += 8u) {
                let b = b0 + blk_in_grp;
                if (b < blocks_per_row) {
                    let blk_idx = row_blk_base + b;
                    let sc = unpack2x16float(read_slab_u16(slab, op.scales_off + blk_idx * 2u)).x;
                    let q_word = ((op.quants_off + blk_idx * 32u) >> 2u) + w_idx;
                    let word = read_slab_u32(slab, q_word);
                    let f0 = f32(i32(word << 24u) >> 24u) * sc;
                    let f1 = f32(i32((word >> 8u) << 24u) >> 24u) * sc;
                    let f2 = f32(i32((word >> 16u) << 24u) >> 24u) * sc;
                    let f3 = f32(i32((word >> 24u) << 24u) >> 24u) * sc;
                    let xj = b * 32u + w_idx * 4u;
                    if (use_smem) {
                        acc0 += f0 * smem_x[xj + 0u] + f1 * smem_x[xj + 1u] + f2 * smem_x[xj + 2u] + f3 * smem_x[xj + 3u];
                    } else {
                        let gx = x_off + xj;
                        acc0 += f0 * state[gx + 0u] + f1 * state[gx + 1u] + f2 * state[gx + 2u] + f3 * state[gx + 3u];
                    }
                    if (bs > 1u) {
                        let gx1 = BATCH_STRIDE + x_off + xj;
                        acc1 += f0 * state[gx1 + 0u] + f1 * state[gx1 + 1u] + f2 * state[gx1 + 2u] + f3 * state[gx1 + 3u];
                    }
                    if (bs > 2u) {
                        let gx2 = 2u * BATCH_STRIDE + x_off + xj;
                        acc2 += f0 * state[gx2 + 0u] + f1 * state[gx2 + 1u] + f2 * state[gx2 + 2u] + f3 * state[gx2 + 3u];
                    }
                    if (bs > 3u) {
                        let gx3 = 3u * BATCH_STRIDE + x_off + xj;
                        acc3 += f0 * state[gx3 + 0u] + f1 * state[gx3 + 1u] + f2 * state[gx3 + 2u] + f3 * state[gx3 + 3u];
                    }
                }
            }
        }

        let sum = reduce_q8(vec4<f32>(acc0, acc1, acc2, acc3), bs, lane, sg_size, iter_p * 4u + sub_id);
        if (lane == 0u && m < op.m_rows) {
            write_q8(first_lane * y_stride + op.y_off + m, y_stride, bs, sum);
        }
    }
}

fn q8_row_partials(m: u32, lane: u32, x_off: u32, stride: u32, bs: u32) -> vec4<f32> {
    let k_cols = op.k_cols & 0x7FFFFFFFu;
    let blocks_per_row = k_cols >> 5u;
    let row_blk_base = m * blocks_per_row;
    let slab = op.slab_idx;
    let w_idx = lane & 7u;
    let blk_in_grp = lane >> 3u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    for (var b0 = 0u; b0 < blocks_per_row; b0 += 8u) {
        let b = b0 + blk_in_grp;
        if (b < blocks_per_row) {
            let blk_idx = row_blk_base + b;
            let sc = unpack2x16float(read_slab_u16(slab, op.scales_off + blk_idx * 2u)).x;
            let q_word = ((op.quants_off + blk_idx * 32u) >> 2u) + w_idx;
            let word = read_slab_u32(slab, q_word);
            let f0 = f32(i32(word << 24u) >> 24u) * sc;
            let f1 = f32(i32((word >> 8u) << 24u) >> 24u) * sc;
            let f2 = f32(i32((word >> 16u) << 24u) >> 24u) * sc;
            let f3 = f32(i32((word >> 24u) << 24u) >> 24u) * sc;
            let xj = x_off + b * 32u + w_idx * 4u;
            acc0 += f0 * state[xj + 0u] + f1 * state[xj + 1u] + f2 * state[xj + 2u] + f3 * state[xj + 3u];
            if (bs > 1u) {
                let x1 = xj + stride;
                acc1 += f0 * state[x1 + 0u] + f1 * state[x1 + 1u] + f2 * state[x1 + 2u] + f3 * state[x1 + 3u];
            }
            if (bs > 2u) {
                let x2 = xj + 2u * stride;
                acc2 += f0 * state[x2 + 0u] + f1 * state[x2 + 1u] + f2 * state[x2 + 2u] + f3 * state[x2 + 3u];
            }
            if (bs > 3u) {
                let x3 = xj + 3u * stride;
                acc3 += f0 * state[x3 + 0u] + f1 * state[x3 + 1u] + f2 * state[x3 + 2u] + f3 * state[x3 + 3u];
            }
        }
    }
    return vec4<f32>(acc0, acc1, acc2, acc3);
}

// Fast 1-row kernel for small/medium matrices.
@compute @workgroup_size(64, 1, 1)
fn q8_matvec_1row(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let m = wid.x;
    if (m >= op.m_rows) { return; }
    let bs = projection_batch();
    let b_off = wid.z * PROJECTION_TILE_BATCH * BATCH_STRIDE;
    let acc = q8_row_partials(m, lid.x, b_off + op.x_off, BATCH_STRIDE, bs);
    var sum = reduce_q8(acc, bs, lid.x, sg_size, 0u);
    if (lid.x == 0u) {
        if ((op.k_cols & 0x80000000u) != 0u) { sum = sum / (vec4<f32>(1.0) + exp(-sum)); }
        write_q8(b_off + op.y_off + m, BATCH_STRIDE, bs, sum);
    }
}

// Qwen4 MTP: project each HC stream with the same 2048x2048 fc_hidden,
// then add the fc_embedding result independently to each stream.
@compute @workgroup_size(64, 1, 1)
fn q8_mtp_hidden(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let b_off = wid.y * BATCH_STRIDE;
    let acc = q8_row_partials(wid.x, lid.x, b_off + op.x_off, 2048u, 4u);
    let sum = reduce_q8(acc, 4u, lid.x, sg_size, 0u);
    if (lid.x == 0u) {
        let embedding = state[b_off + op.aux_off + wid.x];
        write_q8(b_off + op.y_off + wid.x, 2048u, 4u, sum + vec4<f32>(embedding));
    }
}

// 4-wavefront (256 threads) per row for tiny m <= 16 (e.g., block_inject_weight m=4, k=8192)
@compute @workgroup_size(256, 1, 1)
fn q8_matvec_small_m(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let m = wid.x;
    if (m >= op.m_rows) { return; }
    let tid = lid.x;
    let do_silu = (op.k_cols & 0x80000000u) != 0u;
    let k_cols = op.k_cols & 0x7FFFFFFFu;
    let blocks_per_row = k_cols >> 5u;
    let row_blk_base = m * blocks_per_row;
    let slab = op.slab_idx;
    let w_idx = tid & 7u;
    let blk_in_grp = tid >> 3u; // 0..31

    var acc: f32 = 0.0;
    for (var b0 = 0u; b0 < blocks_per_row; b0 += 32u) {
        let b = b0 + blk_in_grp;
        if (b < blocks_per_row) {
            let blk_idx = row_blk_base + b;
            let sc = unpack2x16float(read_slab_u16(slab, op.scales_off + blk_idx * 2u)).x;
            let q_word = ((op.quants_off + blk_idx * 32u) >> 2u) + w_idx;
            let word = read_slab_u32(slab, q_word);
            let i0 = i32(word << 24u) >> 24u;
            let i1 = i32((word >> 8u) << 24u) >> 24u;
            let i2 = i32((word >> 16u) << 24u) >> 24u;
            let i3 = i32((word >> 24u) << 24u) >> 24u;
            let xj = op.x_off + b * 32u + w_idx * 4u;
            acc += (f32(i0) * state[xj + 0u]
                  + f32(i1) * state[xj + 1u]
                  + f32(i2) * state[xj + 2u]
                  + f32(i3) * state[xj + 3u]) * sc;
        }
    }
    let sg_sum = subgroupAdd(acc);
    if (sg_lid == 0u) {
        smem_x[tid / sg_size] = sg_sum;
    }
    workgroupBarrier();
    if (tid == 0u) {
        var row_sum: f32 = 0.0;
        let n_sg = 256u / sg_size;
        for (var s = 0u; s < n_sg; s += 1u) {
            row_sum += smem_x[s];
        }
        if (do_silu) {
            row_sum = row_sum / (1.0 + exp(-row_sum));
        }
        state[op.y_off + m] = row_sum;
    }
}

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn fp_matvec_state(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = wid.x + wid.y * 65535u;
    if (m >= op.m_rows) { return; }
    let tid = lid.x;
    let bs = projection_batch();
    let b_off = wid.z * PROJECTION_TILE_BATCH * BATCH_STRIDE;
    let x_off = b_off + op.x_off;

    let w_base = op.scales_off + m * op.k_cols;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    for (var c = tid; c < op.k_cols; c += 64u) {
        let w = read_fp_f32(w_base + c);
        acc0 += w * state[x_off + c];
        if (bs > 1u) { acc1 += w * state[BATCH_STRIDE + x_off + c]; }
        if (bs > 2u) { acc2 += w * state[2u * BATCH_STRIDE + x_off + c]; }
        if (bs > 3u) { acc3 += w * state[3u * BATCH_STRIDE + x_off + c]; }
    }

    for (var b = 0u; b < bs; b += 1u) {
        var v = acc0;
        if (b == 1u) { v = acc1; }
        else if (b == 2u) { v = acc2; }
        else if (b == 3u) { v = acc3; }
        red[tid] = v;
        workgroupBarrier();
        if (tid < 32u) { red[tid] += red[tid + 32u]; }
        workgroupBarrier();
        if (tid < 16u) { red[tid] += red[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u)  { red[tid] += red[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u)  { red[tid] += red[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u)  { red[tid] += red[tid + 2u]; }
        workgroupBarrier();
        if (tid == 0u) {
            state[b_off + b * BATCH_STRIDE + op.y_off + m] = red[0] + red[1];
        }
        workgroupBarrier();
    }
}

var<workgroup> am_val: array<f32, 256>;
var<workgroup> am_idx: array<u32, 256>;
override ARGMAX_TILED: bool = false;
const ARGMAX_TILE_ROWS: u32 = 4096u;
const ARGMAX_TILES: u32 = LOGITS_STRIDE / ARGMAX_TILE_ROWS;

fn argmax_scratch(lane: u32, tile: u32) -> u32 {
    return 4u + 2u * (lane * ARGMAX_TILES + tile);
}

// Legacy ties come from the left child of the 128,64,...,1 tree, not
// from ascending token ID. Compare that lane priority across tiles, then
// the first logit in the lane's original strided walk.
fn argmax_precedes(a: u32, b: u32) -> bool {
    let ar = reverseBits(a & 255u);
    let br = reverseBits(b & 255u);
    return ar < br || (ar == br && a < b);
}

fn argmax_reduce(tid: u32, width: u32, cross_tile_ties: bool) {
    for (var s = width >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let v = am_val[tid + s];
            let idx = am_idx[tid + s];
            if (v > am_val[tid] || (cross_tile_ties && v == am_val[tid] && argmax_precedes(idx, am_idx[tid]))) {
                am_val[tid] = v;
                am_idx[tid] = idx;
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn argmax_state(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.y;
    let tid = lid.x;
    let start = select(0u, wid.x * ARGMAX_TILE_ROWS, ARGMAX_TILED);
    let end = select(op.m_rows, min(op.m_rows, start + ARGMAX_TILE_ROWS), ARGMAX_TILED);
    let base = op.x_off + b * LOGITS_STRIDE; // logits offset in state

    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i = start + tid; i < end; i += 256u) {
        let v = state[base + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    am_val[tid] = best_v;
    am_idx[tid] = best_i;
    workgroupBarrier();

    argmax_reduce(tid, 256u, false);

    if (tid == 0u) {
        if (ARGMAX_TILED) {
            let slot = argmax_scratch(b, wid.x);
            argmax_out[slot] = bitcast<u32>(am_val[0]);
            argmax_out[slot + 1u] = am_idx[0];
        } else {
            argmax_out[b] = am_idx[0];
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn argmax_finish_tiles(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    var v = -1e30;
    var idx = 0u;
    let tid = lid.x;
    if (tid * ARGMAX_TILE_ROWS < op.m_rows) {
        let slot = argmax_scratch(wid.y, tid);
        v = bitcast<f32>(argmax_out[slot]);
        idx = argmax_out[slot + 1u];
    }
    am_val[tid] = v;
    am_idx[tid] = idx;
    workgroupBarrier();
    argmax_reduce(tid, 64u, true);
    if (tid == 0u) { argmax_out[wid.y] = am_idx[0]; }
}

@compute @workgroup_size(256, 1, 1)
fn q8_matvec_multi(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let tid = lid.x;
    let wg_row_base = (wid.x + wid.y * 65535u) * 16u;
    let sub_id = tid >> 6u;
    let lane = tid & 63u;
    let bs = projection_batch();
    let b_off = wid.z * PROJECTION_TILE_BATCH * BATCH_STRIDE;
    let x_off = b_off + mop.x_off;

    let use_smem = mop.k_cols <= 2048u;
    if (use_smem) {
        for (var i = tid; i < mop.k_cols; i += 256u) {
            smem_x[i] = state[x_off + i];
        }
        workgroupBarrier();
    }

    let blocks_per_row = mop.k_cols >> 5u;
    let w_idx = lane & 7u;
    let blk_in_grp = lane >> 3u;

    for (var iter_p = 0u; iter_p < 4u; iter_p += 1u) {
        let mg = wg_row_base + iter_p * 4u + sub_id;
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        var t_idx: u32 = 0u;
        var local_m: u32 = 0u;

        if (mg < mop.total_rows) {
            if (mop.n_targets > 1u && mg >= mop.row_starts.y) { t_idx = 1u; }
            if (mop.n_targets > 2u && mg >= mop.row_starts.z) { t_idx = 2u; }
            if (mop.n_targets > 3u && mg >= mop.row_starts.w) { t_idx = 3u; }

            let r_start = mop.row_starts[t_idx];
            local_m = mg - r_start;
            let slab = mop.slabs[t_idx];
            let sc_off = mop.scales[t_idx];
            let q_off = mop.quants[t_idx];
            let row_blk_base = local_m * blocks_per_row;

            for (var b0 = 0u; b0 < blocks_per_row; b0 += 8u) {
                let b = b0 + blk_in_grp;
                if (b < blocks_per_row) {
                    let blk_idx = row_blk_base + b;
                    let sc = unpack2x16float(read_slab_u16(slab, sc_off + blk_idx * 2u)).x;
                    let q_word = ((q_off + blk_idx * 32u) >> 2u) + w_idx;
                    let word = read_slab_u32(slab, q_word);
                    let f0 = f32(i32(word << 24u) >> 24u) * sc;
                    let f1 = f32(i32((word >> 8u) << 24u) >> 24u) * sc;
                    let f2 = f32(i32((word >> 16u) << 24u) >> 24u) * sc;
                    let f3 = f32(i32((word >> 24u) << 24u) >> 24u) * sc;
                    let xj = b * 32u + w_idx * 4u;
                    if (use_smem) {
                        acc0 += f0 * smem_x[xj + 0u] + f1 * smem_x[xj + 1u] + f2 * smem_x[xj + 2u] + f3 * smem_x[xj + 3u];
                    } else {
                        let gx = x_off + xj;
                        acc0 += f0 * state[gx + 0u] + f1 * state[gx + 1u] + f2 * state[gx + 2u] + f3 * state[gx + 3u];
                    }
                    if (bs > 1u) {
                        let gx1 = BATCH_STRIDE + x_off + xj;
                        acc1 += f0 * state[gx1 + 0u] + f1 * state[gx1 + 1u] + f2 * state[gx1 + 2u] + f3 * state[gx1 + 3u];
                    }
                    if (bs > 2u) {
                        let gx2 = 2u * BATCH_STRIDE + x_off + xj;
                        acc2 += f0 * state[gx2 + 0u] + f1 * state[gx2 + 1u] + f2 * state[gx2 + 2u] + f3 * state[gx2 + 3u];
                    }
                    if (bs > 3u) {
                        let gx3 = 3u * BATCH_STRIDE + x_off + xj;
                        acc3 += f0 * state[gx3 + 0u] + f1 * state[gx3 + 1u] + f2 * state[gx3 + 2u] + f3 * state[gx3 + 3u];
                    }
                }
            }
        }

        let sum = reduce_q8(vec4<f32>(acc0, acc1, acc2, acc3), bs, lane, sg_size, iter_p * 4u + sub_id);
        if (lane == 0u && mg < mop.total_rows) {
            write_q8(b_off + mop.y_offs[t_idx] + local_m, BATCH_STRIDE, bs, sum);
        }
    }
}
