// GPU-resident Q8_0 MatVec, FP32 MatVec, and Argmax reading/writing directly from state_buf

struct MatvecOp {
    slab_idx: u32,
    scales_off: u32,
    quants_off: u32,
    m_rows: u32,
    k_cols: u32,
    x_off: u32,
    y_off: u32,
    _pad: u32,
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
@group(1) @binding(1) var<storage, read> slab1: array<u32>;
@group(1) @binding(2) var<storage, read> slab2: array<u32>;
@group(1) @binding(3) var<storage, read> slab3: array<u32>;
@group(1) @binding(4) var<storage, read> slab4: array<u32>;
@group(1) @binding(5) var<storage, read> slab5: array<u32>;
@group(1) @binding(6) var<storage, read> slab6: array<u32>;
@group(1) @binding(7) var<storage, read> slab7: array<u32>;
@group(1) @binding(8) var<storage, read> slab8: array<u32>;
@group(1) @binding(9) var<storage, read> slab9: array<u32>;
@group(1) @binding(10) var<storage, read> slab10: array<u32>;
@group(1) @binding(11) var<storage, read> slab11: array<u32>;

fn read_slab_u32(slab: u32, word_idx: u32) -> u32 {
    switch (slab) {
        case 0u: { return slab0[word_idx]; }
        case 1u: { return slab1[word_idx]; }
        case 2u: { return slab2[word_idx]; }
        case 3u: { return slab3[word_idx]; }
        case 4u: { return slab4[word_idx]; }
        case 5u: { return slab5[word_idx]; }
        case 6u: { return slab6[word_idx]; }
        case 7u: { return slab7[word_idx]; }
        case 8u: { return slab8[word_idx]; }
        case 9u: { return slab9[word_idx]; }
        case 10u: { return slab10[word_idx]; }
        default: { return slab11[word_idx]; }
    }
}

fn read_slab_u16(slab: u32, byte_off: u32) -> u32 {
    let w = read_slab_u32(slab, byte_off >> 2u);
    let shift = (byte_off & 2u) * 8u;
    return (w >> shift) & 0xFFFFu;
}

var<workgroup> smem_x: array<f32, 2048>;
var<workgroup> sg_red: array<f32, 8>;

const BATCH_STRIDE: u32 = 128000u;
const OFF_LOGITS: u32 = 512000u;
const LOGITS_STRIDE: u32 = 262144u;
const OFF_BATCH_SIZE: u32 = 1560576u;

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
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));
    let is_logits = op.y_off == OFF_LOGITS;
    let y_stride = select(BATCH_STRIDE, LOGITS_STRIDE, is_logits);

    let use_smem = op.k_cols <= 2048u;
    if (use_smem) {
        for (var i = tid; i < op.k_cols; i += 256u) {
            smem_x[i] = state[op.x_off + i];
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
                        let gx = op.x_off + xj;
                        acc0 += f0 * state[gx + 0u] + f1 * state[gx + 1u] + f2 * state[gx + 2u] + f3 * state[gx + 3u];
                    }
                    if (bs > 1u) {
                        let gx1 = BATCH_STRIDE + op.x_off + xj;
                        acc1 += f0 * state[gx1 + 0u] + f1 * state[gx1 + 1u] + f2 * state[gx1 + 2u] + f3 * state[gx1 + 3u];
                    }
                    if (bs > 2u) {
                        let gx2 = 2u * BATCH_STRIDE + op.x_off + xj;
                        acc2 += f0 * state[gx2 + 0u] + f1 * state[gx2 + 1u] + f2 * state[gx2 + 2u] + f3 * state[gx2 + 3u];
                    }
                    if (bs > 3u) {
                        let gx3 = 3u * BATCH_STRIDE + op.x_off + xj;
                        acc3 += f0 * state[gx3 + 0u] + f1 * state[gx3 + 1u] + f2 * state[gx3 + 2u] + f3 * state[gx3 + 3u];
                    }
                }
            }
        }

        let s0 = subgroupAdd(acc0);
        if (sg_size == 32u) {
            if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s0; }
            workgroupBarrier();
            if (lane == 0u && m < op.m_rows) { state[op.y_off + m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
        } else {
            if (lane == 0u && m < op.m_rows) { state[op.y_off + m] = s0; }
        }
        if (bs > 1u) {
            let s1 = subgroupAdd(acc1);
            if (sg_size == 32u) {
                if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s1; }
                workgroupBarrier();
                if (lane == 0u && m < op.m_rows) { state[y_stride + op.y_off + m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
            } else {
                if (lane == 0u && m < op.m_rows) { state[y_stride + op.y_off + m] = s1; }
            }
        }
        if (bs > 2u) {
            let s2 = subgroupAdd(acc2);
            if (sg_size == 32u) {
                if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s2; }
                workgroupBarrier();
                if (lane == 0u && m < op.m_rows) { state[2u * y_stride + op.y_off + m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
            } else {
                if (lane == 0u && m < op.m_rows) { state[2u * y_stride + op.y_off + m] = s2; }
            }
        }
        if (bs > 3u) {
            let s3 = subgroupAdd(acc3);
            if (sg_size == 32u) {
                if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s3; }
                workgroupBarrier();
                if (lane == 0u && m < op.m_rows) { state[3u * y_stride + op.y_off + m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
            } else {
                if (lane == 0u && m < op.m_rows) { state[3u * y_stride + op.y_off + m] = s3; }
            }
        }
    }
}

// Fast 1-row-per-wavefront (64 threads) kernel for small/medium matrices (m <= 8192) -> 16x more workgroups!
@compute @workgroup_size(64, 1, 1)
fn q8_matvec_1row(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let m = wid.x;
    if (m >= op.m_rows) { return; }
    let lane = lid.x;
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));
    let do_silu = (op.k_cols & 0x80000000u) != 0u;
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
            let xj = op.x_off + b * 32u + w_idx * 4u;
            acc0 += f0 * state[xj + 0u] + f1 * state[xj + 1u] + f2 * state[xj + 2u] + f3 * state[xj + 3u];
            if (bs > 1u) {
                let x1 = xj + BATCH_STRIDE;
                acc1 += f0 * state[x1 + 0u] + f1 * state[x1 + 1u] + f2 * state[x1 + 2u] + f3 * state[x1 + 3u];
            }
            if (bs > 2u) {
                let x2 = xj + 2u * BATCH_STRIDE;
                acc2 += f0 * state[x2 + 0u] + f1 * state[x2 + 1u] + f2 * state[x2 + 2u] + f3 * state[x2 + 3u];
            }
            if (bs > 3u) {
                let x3 = xj + 3u * BATCH_STRIDE;
                acc3 += f0 * state[x3 + 0u] + f1 * state[x3 + 1u] + f2 * state[x3 + 2u] + f3 * state[x3 + 3u];
            }
        }
    }
    let s0 = subgroupAdd(acc0);
    if (sg_size == 32u) {
        if (lane == 0u || lane == 32u) { sg_red[lane >> 5u] = s0; }
        workgroupBarrier();
        if (lane == 0u) {
            var v = sg_red[0] + sg_red[1];
            if (do_silu) { v = v / (1.0 + exp(-v)); }
            state[op.y_off + m] = v;
        }
    } else if (lane == 0u) {
        var v = s0;
        if (do_silu) { v = v / (1.0 + exp(-v)); }
        state[op.y_off + m] = v;
    }
    if (bs > 1u) {
        let s1 = subgroupAdd(acc1);
        if (sg_size == 32u) {
            if (lane == 0u || lane == 32u) { sg_red[lane >> 5u] = s1; }
            workgroupBarrier();
            if (lane == 0u) {
                var v = sg_red[0] + sg_red[1];
                if (do_silu) { v = v / (1.0 + exp(-v)); }
                state[BATCH_STRIDE + op.y_off + m] = v;
            }
        } else if (lane == 0u) {
            var v = s1;
            if (do_silu) { v = v / (1.0 + exp(-v)); }
            state[BATCH_STRIDE + op.y_off + m] = v;
        }
    }
    if (bs > 2u) {
        let s2 = subgroupAdd(acc2);
        if (sg_size == 32u) {
            if (lane == 0u || lane == 32u) { sg_red[lane >> 5u] = s2; }
            workgroupBarrier();
            if (lane == 0u) {
                var v = sg_red[0] + sg_red[1];
                if (do_silu) { v = v / (1.0 + exp(-v)); }
                state[2u * BATCH_STRIDE + op.y_off + m] = v;
            }
        } else if (lane == 0u) {
            var v = s2;
            if (do_silu) { v = v / (1.0 + exp(-v)); }
            state[2u * BATCH_STRIDE + op.y_off + m] = v;
        }
    }
    if (bs > 3u) {
        let s3 = subgroupAdd(acc3);
        if (sg_size == 32u) {
            if (lane == 0u || lane == 32u) { sg_red[lane >> 5u] = s3; }
            workgroupBarrier();
            if (lane == 0u) {
                var v = sg_red[0] + sg_red[1];
                if (do_silu) { v = v / (1.0 + exp(-v)); }
                state[3u * BATCH_STRIDE + op.y_off + m] = v;
            }
        } else if (lane == 0u) {
            var v = s3;
            if (do_silu) { v = v / (1.0 + exp(-v)); }
            state[3u * BATCH_STRIDE + op.y_off + m] = v;
        }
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
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));

    let w_base = op.scales_off + m * op.k_cols;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    for (var c = tid; c < op.k_cols; c += 64u) {
        let w = read_fp_f32(w_base + c);
        acc0 += w * state[op.x_off + c];
        if (bs > 1u) { acc1 += w * state[BATCH_STRIDE + op.x_off + c]; }
        if (bs > 2u) { acc2 += w * state[2u * BATCH_STRIDE + op.x_off + c]; }
        if (bs > 3u) { acc3 += w * state[3u * BATCH_STRIDE + op.x_off + c]; }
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
            state[b * BATCH_STRIDE + op.y_off + m] = red[0] + red[1];
        }
        workgroupBarrier();
    }
}

var<workgroup> am_val: array<f32, 256>;
var<workgroup> am_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn argmax_state(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.y;
    let tid = lid.x;
    let n = op.m_rows; // vocab_size
    let base = op.x_off + b * LOGITS_STRIDE; // logits offset in state

    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i = tid; i < n; i += 256u) {
        let v = state[base + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    am_val[tid] = best_v;
    am_idx[tid] = best_i;
    workgroupBarrier();

    var s = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            if (am_val[tid + s] > am_val[tid]) {
                am_val[tid] = am_val[tid + s];
                am_idx[tid] = am_idx[tid + s];
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        argmax_out[b] = am_idx[0];
    }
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
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));

    let use_smem = mop.k_cols <= 2048u;
    if (use_smem) {
        for (var i = tid; i < mop.k_cols; i += 256u) {
            smem_x[i] = state[mop.x_off + i];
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
                        let gx = mop.x_off + xj;
                        acc0 += f0 * state[gx + 0u] + f1 * state[gx + 1u] + f2 * state[gx + 2u] + f3 * state[gx + 3u];
                    }
                    if (bs > 1u) {
                        let gx1 = BATCH_STRIDE + mop.x_off + xj;
                        acc1 += f0 * state[gx1 + 0u] + f1 * state[gx1 + 1u] + f2 * state[gx1 + 2u] + f3 * state[gx1 + 3u];
                    }
                    if (bs > 2u) {
                        let gx2 = 2u * BATCH_STRIDE + mop.x_off + xj;
                        acc2 += f0 * state[gx2 + 0u] + f1 * state[gx2 + 1u] + f2 * state[gx2 + 2u] + f3 * state[gx2 + 3u];
                    }
                    if (bs > 3u) {
                        let gx3 = 3u * BATCH_STRIDE + mop.x_off + xj;
                        acc3 += f0 * state[gx3 + 0u] + f1 * state[gx3 + 1u] + f2 * state[gx3 + 2u] + f3 * state[gx3 + 3u];
                    }
                }
            }
        }

        let s0 = subgroupAdd(acc0);
        if (sg_size == 32u) {
            if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s0; }
            workgroupBarrier();
            if (lane == 0u && mg < mop.total_rows) { state[mop.y_offs[t_idx] + local_m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
        } else {
            if (lane == 0u && mg < mop.total_rows) { state[mop.y_offs[t_idx] + local_m] = s0; }
        }
        if (bs > 1u) {
            let s1 = subgroupAdd(acc1);
            if (sg_size == 32u) {
                if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s1; }
                workgroupBarrier();
                if (lane == 0u && mg < mop.total_rows) { state[BATCH_STRIDE + mop.y_offs[t_idx] + local_m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
            } else {
                if (lane == 0u && mg < mop.total_rows) { state[BATCH_STRIDE + mop.y_offs[t_idx] + local_m] = s1; }
            }
        }
        if (bs > 2u) {
            let s2 = subgroupAdd(acc2);
            if (sg_size == 32u) {
                if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s2; }
                workgroupBarrier();
                if (lane == 0u && mg < mop.total_rows) { state[2u * BATCH_STRIDE + mop.y_offs[t_idx] + local_m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
            } else {
                if (lane == 0u && mg < mop.total_rows) { state[2u * BATCH_STRIDE + mop.y_offs[t_idx] + local_m] = s2; }
            }
        }
        if (bs > 3u) {
            let s3 = subgroupAdd(acc3);
            if (sg_size == 32u) {
                if (lane == 0u || lane == 32u) { sg_red[sub_id * 2u + (lane >> 5u)] = s3; }
                workgroupBarrier();
                if (lane == 0u && mg < mop.total_rows) { state[3u * BATCH_STRIDE + mop.y_offs[t_idx] + local_m] = sg_red[sub_id * 2u] + sg_red[sub_id * 2u + 1u]; }
            } else {
                if (lane == 0u && mg < mop.total_rows) { state[3u * BATCH_STRIDE + mop.y_offs[t_idx] + local_m] = s3; }
            }
        }
    }
}
