// GPU-resident FWHT + E8_HIGH / E8_MED 8-expert batched MoE kernels

struct ExpertGpuMeta {
    slab_idx: u32,
    e8_off: u32,
    ms_off: u32,
    rs_off: u32,
    csr_rc_off: u32,
    csr_ent_off: u32,
    csr_vals_off: u32,
    packed24: u32,
    col_bits: u32,
    csr_prefix_off: u32,
    _pad1: u32,
    _pad2: u32,
};

struct MoeOp {
    tensor_base: u32,    // index in expert_metas (e.g. (layer*2 + proj) * 256)
    m_rows: u32,
    k_cols: u32,
    is_high: u32,        // 1 = E8_HIGH, 0 = E8_MED
    signs_off: u32,      // offset in expert_aux
    x_off: u32,          // input offset in state
    x_rot_off: u32,      // rotated input offset in state
    y_off: u32,          // output offset in state
    sh_out_off: u32,     // shared_expert output offset in state (for down_proj)
    top8_idx_off: u32,   // offset in top8_idx (8 u32s)
    top8_w_off: u32,     // offset in state (8 f32s)
    sub_gain_low: f32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> expert_metas: array<ExpertGpuMeta>;
@group(0) @binding(2) var<storage, read> expert_aux: array<u32>;
@group(0) @binding(3) var<storage, read> top8_idx: array<u32>;
@group(0) @binding(4) var<uniform> op: MoeOp;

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

override E8_DIRECT_SLAB: bool = false;
override E8_QUANT_MODE: u32 = 0u; // 0 = op.is_high, 1 = HIGH, 2 = MED
override E8_MED_LUT: bool = false;

fn read_slab_u32(slab: u32, word_idx: u32) -> u32 {
    if (E8_DIRECT_SLAB) { return slab0[word_idx]; }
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

fn read_u8(slab: u32, byte_off: u32) -> u32 {
    let w = read_slab_u32(slab, byte_off >> 2u);
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_u16(slab: u32, byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    let w0 = read_slab_u32(slab, wi);
    if ((byte_off & 3u) <= 2u) {
        return (w0 >> sh) & 0xFFFFu;
    }
    let w1 = read_slab_u32(slab, wi + 1u);
    return ((w0 >> 24u) & 0xFFu) | ((w1 & 0xFFu) << 8u);
}

fn read_u24(slab: u32, byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    let w0 = read_slab_u32(slab, wi);
    if ((byte_off & 3u) <= 1u) {
        return (w0 >> sh) & 0xFFFFFFu;
    }
    let w1 = read_slab_u32(slab, wi + 1u);
    return ((w0 >> sh) | (w1 << (32u - sh))) & 0xFFFFFFu;
}

fn read_u32_unaligned(slab: u32, byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let rem = byte_off & 3u;
    let w0 = read_slab_u32(slab, wi);
    if (rem == 0u) { return w0; }
    let w1 = read_slab_u32(slab, wi + 1u);
    return (w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u));
}

fn f16_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

fn mul_hi_u32(a: u32, b: u32) -> u32 {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    return p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
}

fn divmod5(v_in: u32, q_rem: ptr<function, u32>) -> u32 {
    let q = mul_hi_u32(v_in, 0xCCCCCCCDu) >> 2u;
    *q_rem = v_in - q * 5u;
    return q;
}

fn lookup_med_digits(code: u32) -> u32 {
    // floor(2^23 / 625) = 13421. The product fits in u32 for 18-bit
    // codes, and the estimate can be low by at most one.
    let approx = (code * 13421u) >> 23u;
    let rem = code - approx * 625u;
    let adjust = u32(rem >= 625u);
    let hi = approx + adjust;
    let lo = rem - adjust * 625u;
    return expert_aux[lo] | (expert_aux[hi] << 12u);
}

fn get_micro_scale_q(slab: u32, ms_off: u32, m: u32, g: u32, n_groups: u32) -> f32 {
    let idx = m * n_groups + g;
    let quad = idx >> 2u;
    let rem = idx & 3u;
    let p24 = read_u24(slab, ms_off + quad * 3u);
    let q_s = (p24 >> (rem * 6u)) & 0x3Fu;
    return f32(q_s) + 1.0;
}

const BATCH_STRIDE: u32 = 128000u;
const OFF_E8_PAIR_ROUTES: u32 = 1560592u;
override E8_PAIR_ROUTES: bool = false;
var<workgroup> smem: array<f32, 2048>;

// wid.x = expert/vector index, wid.y = batch index (0..bs-1)
@compute @workgroup_size(256, 1, 1)
fn fwht_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let k = op.k_cols;
    let b_off = wid.y * BATCH_STRIDE;
    let bx = b_off + op.x_off + wid.x * k;
    let by = b_off + op.x_rot_off + wid.x * k;
    let inv_sqrt_k = inverseSqrt(f32(k));

    // Specialization only used for the single gate input at B=2. Each slot
    // records its matching slot in the other position, or 8 for no match.
    if (E8_PAIR_ROUTES && tid < 8u) {
        let choice = top8_idx[op.top8_idx_off + wid.y * 8u + tid];
        let other = op.top8_idx_off + (1u - wid.y) * 8u;
        var peer = 8u;
        for (var slot = 0u; slot < 8u; slot += 1u) {
            if (top8_idx[other + slot] == choice) {
                peer = slot;
                break;
            }
        }
        state[OFF_E8_PAIR_ROUTES + wid.y * 8u + tid] = f32(peer);
    }

    for (var i = tid; i < k; i += 256u) {
        smem[i] = state[bx + i] * bitcast<f32>(expert_aux[op.signs_off + i]);
    }
    workgroupBarrier();

    var h = 1u;
    let half_k = k >> 1u;
    loop {
        if (h >= k) { break; }
        for (var p = tid; p < half_k; p += 256u) {
            let blk = p / h;
            let off = p % h;
            let i0 = blk * (2u * h) + off;
            let i1 = i0 + h;
            let u = smem[i0];
            let v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        workgroupBarrier();
        h = h << 1u;
    }

    for (var i = tid; i < k; i += 256u) {
        state[by + i] = smem[i] * inv_sqrt_k;
    }
}

var<workgroup> red: array<f32, 64>;
override E8_SHUFFLE_REDUCE: bool = false;

// Keep the original tree (32, 16, 8, 4, 2, 1). Only the first pair
// exchanges across waves on Wave32; the remaining levels stay in registers.
fn sum_expert_row(acc: f32, tid: u32, sg_size: u32) -> f32 {
    if (E8_SHUFFLE_REDUCE && (sg_size == 32u || sg_size == 64u)) {
        var sum = acc;
        if (sg_size == 32u) {
            red[tid] = sum;
            workgroupBarrier();
            sum += red[tid ^ 32u];
        } else {
            sum += subgroupShuffleXor(sum, 32u);
        }
        sum += subgroupShuffleXor(sum, 16u);
        sum += subgroupShuffleXor(sum, 8u);
        sum += subgroupShuffleXor(sum, 4u);
        sum += subgroupShuffleXor(sum, 2u);
        sum += subgroupShuffleXor(sum, 1u);
        return sum;
    }

    red[tid] = acc;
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
    if (tid == 0u) { return red[0] + red[1]; }
    return 0.0;
}

fn high_dot(c: u32, a: vec4<f32>, b: vec4<f32>, xsum: f32) -> f32 {
    let q0 = c & 7u;
    let q1 = (c >> 3u) & 7u;
    let q2 = (c >> 6u) & 7u;
    let q3 = (c >> 9u) & 7u;
    let q4 = (c >> 12u) & 7u;
    let q5 = (c >> 15u) & 7u;
    let q6 = (c >> 18u) & 7u;
    let q7_hi = (c >> 21u) & 3u;
    let q7 = (q7_hi << 1u) | ((q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6) & 1u);
    let h = f32((c >> 23u) & 1u) * 0.5 - 4.0;
    return f32(q0)*a.x + f32(q1)*a.y + f32(q2)*a.z + f32(q3)*a.w
         + f32(q4)*b.x + f32(q5)*b.y + f32(q6)*b.z + f32(q7)*b.w + h * xsum;
}

fn add_expert_csr(em: ExpertGpuMeta, m: u32, x_base: u32, dense: f32) -> f32 {
    let slab = em.slab_idx;
    var total = dense;
    if (em.packed24 == 1u) {
        let counts = read_u32_unaligned(slab, em.csr_rc_off + (m & ~3u));
        let shift = (m & 3u) * 8u;
        let prior = counts & ((1u << shift) - 1u);
        let csr_prefix = expert_aux[em.csr_prefix_off + (m >> 2u)]
                       + (prior & 0xFFu) + ((prior >> 8u) & 0xFFu) + (prior >> 16u);
        let cnt = (counts >> shift) & 0xFFu;
        let col_mask = (1u << em.col_bits) - 1u;
        let val_shift = 16u - (24u - em.col_bits);
        for (var i = 0u; i < cnt; i += 1u) {
            let e24 = read_u24(slab, em.csr_ent_off + (csr_prefix + i) * 3u);
            let col = e24 & col_mask;
            let fbits = (e24 >> em.col_bits) << val_shift;
            total += f16_to_f32(fbits) * state[x_base + col];
        }
    } else {
        let start = read_u32_unaligned(slab, em.csr_rc_off + m * 4u);
        let end = read_u32_unaligned(slab, em.csr_rc_off + (m + 1u) * 4u);
        for (var i = start; i < end; i += 1u) {
            let col = read_u16(slab, em.csr_ent_off + i * 2u);
            let fbits = read_u16(slab, em.csr_vals_off + i * 2u);
            total += f16_to_f32(fbits) * state[x_base + col];
        }
    }
    return total;
}

fn eval_expert_row(em: ExpertGpuMeta, m: u32, tid: u32, sg_size: u32, x_base: u32, xr_base: u32) -> f32 {
    let slab = em.slab_idx;
    var acc: f32 = 0.0;

    if (E8_QUANT_MODE == 1u || (E8_QUANT_MODE == 0u && op.is_high == 1u)) {
        let n_blocks = op.k_cols >> 3u;
        let n_groups = op.k_cols >> 4u;
        let row_scale = f16_to_f32(read_u16(slab, em.rs_off + m * 2u)) / 64.0;
        let row_e8_off = em.e8_off + m * n_blocks * 3u;

        for (var b = tid; b < n_blocks; b += 64u) {
            let c = read_u24(slab, row_e8_off + b * 3u);
            let x0 = xr_base + b * 8u;
            let v0 = state[x0 + 0u]; let v1 = state[x0 + 1u];
            let v2 = state[x0 + 2u]; let v3 = state[x0 + 3u];
            let v4 = state[x0 + 4u]; let v5 = state[x0 + 5u];
            let v6 = state[x0 + 6u]; let v7 = state[x0 + 7u];
            let xsum = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
            let bdot = high_dot(c, vec4(v0, v1, v2, v3), vec4(v4, v5, v6, v7), xsum);
            acc += bdot * get_micro_scale_q(slab, em.ms_off, m, b >> 1u, n_groups) * row_scale;
        }
    } else {
        let n_pairs = op.k_cols >> 4u;
        let n_groups = op.k_cols >> 5u;
        let row_scale = f16_to_f32(read_u16(slab, em.rs_off + m * 2u)) / 64.0;
        let row_e8_off = em.e8_off + m * n_pairs * 5u;

        for (var pr = tid; pr < n_pairs; pr += 64u) {
            let base = row_e8_off + pr * 5u;
            let lo32 = read_u32_unaligned(slab, base);
            let b4 = read_u8(slab, base + 4u);

            let c0 = lo32 & 0xFFFFFu;
            let c1 = (lo32 >> 20u) | (b4 << 12u);

            var dot_pair: f32 = 0.0;
            for (var sub = 0u; sub < 2u; sub += 1u) {
                let c = select(c0, c1, sub == 1u);
                var v = c & 0x3FFFFu;
                var q0: u32; var q1: u32; var q2: u32; var q3: u32;
                var q4: u32; var q5: u32; var q6: u32;
                var q7_hi: u32;
                if (E8_MED_LUT) {
                    let digits = lookup_med_digits(v);
                    q0 = digits & 7u; q1 = (digits >> 3u) & 7u;
                    q2 = (digits >> 6u) & 7u; q3 = (digits >> 9u) & 7u;
                    q4 = (digits >> 12u) & 7u; q5 = (digits >> 15u) & 7u;
                    q6 = (digits >> 18u) & 7u; q7_hi = digits >> 21u;
                } else {
                    v = divmod5(v, &q0); v = divmod5(v, &q1);
                    v = divmod5(v, &q2); v = divmod5(v, &q3);
                    v = divmod5(v, &q4); v = divmod5(v, &q5);
                    q7_hi = divmod5(v, &q6);
                }
                let q7 = (q7_hi << 1u) | ((q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6) & 1u);
                let h = f32((c >> 18u) & 1u) * 0.5 - 2.0;
                let sub_mult = select(1.0, op.sub_gain_low, ((c >> 19u) & 1u) == 1u);

                let x0 = xr_base + (pr * 2u + sub) * 8u;
                let v0 = state[x0 + 0u]; let v1 = state[x0 + 1u];
                let v2 = state[x0 + 2u]; let v3 = state[x0 + 3u];
                let v4 = state[x0 + 4u]; let v5 = state[x0 + 5u];
                let v6 = state[x0 + 6u]; let v7 = state[x0 + 7u];
                let xsum = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
                let bdot = f32(q0)*v0 + f32(q1)*v1 + f32(q2)*v2 + f32(q3)*v3
                         + f32(q4)*v4 + f32(q5)*v5 + f32(q6)*v6 + f32(q7)*v7 + h * xsum;
                dot_pair += bdot * sub_mult;
            }
            acc += dot_pair * get_micro_scale_q(slab, em.ms_off, m, pr >> 1u, n_groups) * row_scale;
        }
    }

    let total = sum_expert_row(acc, tid, sg_size);
    if (tid == 0u) {
        return add_expert_csr(em, m, x_base, total);
    }
    return total;
}

// dispatch(m_rows=1024, 8, bs) -> writes gate_up outputs for all 8 selected experts
@compute @workgroup_size(64, 1, 1)
fn e8_moe_gate_up_8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let m = wid.x;
    let e = wid.y;
    let b = wid.z;
    if (m >= op.m_rows || e >= 8u) { return; }
    let b_off = b * BATCH_STRIDE;
    let eidx = top8_idx[b * 8u + op.top8_idx_off + e];
    let em = expert_metas[op.tensor_base + eidx];
    let val = eval_expert_row(em, m, lid.x, sg_size, b_off + op.x_off, b_off + op.x_rot_off);
    if (lid.x == 0u) {
        state[b_off + op.y_off + e * op.m_rows + m] = val;
    }
}

// dispatch(m_rows=2048, 8, bs) -> writes down_proj[e, m] to y_off + 2048 + e * 2048 + m
@compute @workgroup_size(64, 1, 1)
fn e8_moe_down_8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let m = wid.x;
    let e = wid.y;
    let b = wid.z;
    if (m >= op.m_rows || e >= 8u) { return; }
    let b_off = b * BATCH_STRIDE;
    let eidx = top8_idx[b * 8u + op.top8_idx_off + e];
    let em = expert_metas[op.tensor_base + eidx];
    let x_e = b_off + op.x_off + e * op.k_cols;
    let xr_e = b_off + op.x_rot_off + e * op.k_cols;
    let v = eval_expert_row(em, m, lid.x, sg_size, x_e, xr_e);
    if (lid.x == 0u) {
        state[b_off + op.y_off + 2048u + e * op.m_rows + m] = state[b_off + op.top8_w_off + e] * v;
    }
}

// Direct-slab B=2 experiment. Share packed weight loads and decoding for a
// common expert. Per-token dots and CSR still follow the scalar FP32 order.
struct PairCode {
    a: vec4<f32>,
    b: vec4<f32>,
    bias: f32,
    gain: f32,
};

fn pair_code(c: u32) -> PairCode {
    var digits = c & 0x7FFFFFu;
    var bias = f32((c >> 23u) & 1u) * 0.5 - 4.0;
    var gain = 1.0;
    if (E8_QUANT_MODE == 2u) {
        digits = lookup_med_digits(c & 0x3FFFFu);
        bias = f32((c >> 18u) & 1u) * 0.5 - 2.0;
        gain = select(1.0, op.sub_gain_low, ((c >> 19u) & 1u) == 1u);
    }
    let q0 = digits & 7u;
    let q1 = (digits >> 3u) & 7u;
    let q2 = (digits >> 6u) & 7u;
    let q3 = (digits >> 9u) & 7u;
    let q4 = (digits >> 12u) & 7u;
    let q5 = (digits >> 15u) & 7u;
    let q6 = (digits >> 18u) & 7u;
    let q7 = ((digits >> 21u) << 1u) | ((q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6) & 1u);
    return PairCode(vec4(f32(q0), f32(q1), f32(q2), f32(q3)),
                    vec4(f32(q4), f32(q5), f32(q6), f32(q7)), bias, gain);
}

fn pair_rotated_dot(w: PairCode, x: u32) -> f32 {
    let v0 = state[x];      let v1 = state[x + 1u];
    let v2 = state[x + 2u]; let v3 = state[x + 3u];
    let v4 = state[x + 4u]; let v5 = state[x + 5u];
    let v6 = state[x + 6u]; let v7 = state[x + 7u];
    let xsum = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
    return w.a.x * v0 + w.a.y * v1 + w.a.z * v2 + w.a.w * v3
         + w.b.x * v4 + w.b.y * v5 + w.b.z * v6 + w.b.w * v7 + w.bias * xsum;
}

var<workgroup> pair_red: array<vec2<f32>, 64>;

fn eval_pair_dense(em: ExpertGpuMeta, m: u32, tid: u32, xr0: u32, xr1: u32) -> f32 {
    let slab = em.slab_idx;
    let row_scale = f16_to_f32(read_u16(slab, em.rs_off + m * 2u)) / 64.0;
    var acc = vec2<f32>(0.0);
    if (E8_QUANT_MODE == 1u) {
        let n_blocks = op.k_cols >> 3u;
        let n_groups = op.k_cols >> 4u;
        let row = em.e8_off + m * n_blocks * 3u;
        for (var b = tid; b < n_blocks; b += 64u) {
            let w = pair_code(read_u24(slab, row + b * 3u));
            let x = b * 8u;
            let dots = vec2(pair_rotated_dot(w, xr0 + x), pair_rotated_dot(w, xr1 + x));
            acc += dots * get_micro_scale_q(slab, em.ms_off, m, b >> 1u, n_groups) * row_scale;
        }
    } else {
        let n_pairs = op.k_cols >> 4u;
        let n_groups = op.k_cols >> 5u;
        let row = em.e8_off + m * n_pairs * 5u;
        for (var pr = tid; pr < n_pairs; pr += 64u) {
            let base = row + pr * 5u;
            let lo32 = read_u32_unaligned(slab, base);
            let b4 = read_u8(slab, base + 4u);
            let c0 = lo32 & 0xFFFFFu;
            let c1 = (lo32 >> 20u) | (b4 << 12u);
            var dots = vec2<f32>(0.0);
            for (var sub = 0u; sub < 2u; sub += 1u) {
                let w = pair_code(select(c0, c1, sub == 1u));
                let x = (pr * 2u + sub) * 8u;
                dots += vec2(pair_rotated_dot(w, xr0 + x), pair_rotated_dot(w, xr1 + x)) * w.gain;
            }
            acc += dots * get_micro_scale_q(slab, em.ms_off, m, pr >> 1u, n_groups) * row_scale;
        }
    }

    pair_red[tid] = acc;
    workgroupBarrier();
    for (var s = 32u; s >= 2u; s >>= 1u) {
        if (tid < s) { pair_red[tid] += pair_red[tid + s]; }
        workgroupBarrier();
    }
    if (tid < 2u) { return pair_red[0u][tid] + pair_red[1u][tid]; }
    return 0.0;
}

override E8_PAIR_DOWN: bool = false;
var<workgroup> e8_peer_slot: u32;

fn pair_input_base(b: u32, e: u32) -> u32 {
    return b * BATCH_STRIDE + select(0u, e * op.k_cols, E8_PAIR_DOWN);
}

fn write_pair_slot(b: u32, e: u32, row: u32, val: f32) {
    let base = b * BATCH_STRIDE;
    if (E8_PAIR_DOWN) {
        state[base + op.y_off + 2048u + e * op.m_rows + row] = state[base + op.top8_w_off + e] * val;
    } else {
        state[base + op.y_off + e * op.m_rows + row] = val;
    }
}

@compute @workgroup_size(64, 1, 1)
fn e8_moe_pair_8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let m = wid.x;
    let e = wid.y;
    let b = wid.z;
    let tid = lid.x;
    if (tid == 0u) { e8_peer_slot = u32(state[OFF_E8_PAIR_ROUTES + b * 8u + e]); }
    let peer = workgroupUniformLoad(&e8_peer_slot);
    if (b == 1u && peer < 8u) { return; } // The lane-0 workgroup writes both slots.

    let em = expert_metas[op.tensor_base + top8_idx[op.top8_idx_off + b * 8u + e]];
    let base = pair_input_base(b, e);
    if (peer < 8u) {
        let peer_base = pair_input_base(1u, peer);
        let dense = eval_pair_dense(em, m, tid, base + op.x_rot_off, peer_base + op.x_rot_off);
        if (tid < 2u) {
            let x = select(base, peer_base, tid == 1u) + op.x_off;
            // One scalar CSR stream per token; the original accumulation and
            // top-8 slot order are unchanged.
            let val = add_expert_csr(em, m, x, dense);
            write_pair_slot(tid, select(e, peer, tid == 1u), m, val);
        }
    } else {
        let val = eval_expert_row(em, m, tid, sg_size, base + op.x_off, base + op.x_rot_off);
        if (tid == 0u) { write_pair_slot(b, e, m, val); }
    }
}

var<workgroup> red4: array<vec4<f32>, 64>;

fn high_down_term(em: ExpertGpuMeta, m: u32, block: u32, a: vec4<f32>, b: vec4<f32>, xsum: f32) -> f32 {
    let slab = em.slab_idx;
    let row_scale = f16_to_f32(read_u16(slab, em.rs_off + m * 2u)) / 64.0;
    let c = read_u24(slab, em.e8_off + (m * 64u + block) * 3u);
    let micro = get_micro_scale_q(slab, em.ms_off, m, block >> 1u, 32u);
    return 0.0 + high_dot(c, a, b, xsum) * micro * row_scale;
}

// Direct E8_HIGH down projections with k=512 and m divisible by four.
// Each lane owns one block and reuses its rotated input for four independent rows.
@compute @workgroup_size(64, 1, 1)
fn e8_moe_down_high_tile4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m0 = wid.x * 4u;
    let e = wid.y;
    let b = wid.z;
    let tid = lid.x;
    let b_off = b * BATCH_STRIDE;
    let eidx = top8_idx[b * 8u + op.top8_idx_off + e];
    let em = expert_metas[op.tensor_base + eidx];
    let x0 = b_off + op.x_rot_off + e * 512u + tid * 8u;
    let a = vec4(state[x0], state[x0 + 1u], state[x0 + 2u], state[x0 + 3u]);
    let v = vec4(state[x0 + 4u], state[x0 + 5u], state[x0 + 6u], state[x0 + 7u]);
    let xsum = a.x + a.y + a.z + a.w + v.x + v.y + v.z + v.w;
    red4[tid] = vec4(
        high_down_term(em, m0, tid, a, v, xsum),
        high_down_term(em, m0 + 1u, tid, a, v, xsum),
        high_down_term(em, m0 + 2u, tid, a, v, xsum),
        high_down_term(em, m0 + 3u, tid, a, v, xsum),
    );
    // Each vector component follows the original 64-lane reduction tree.
    workgroupBarrier();
    if (tid < 32u) { red4[tid] += red4[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { red4[tid] += red4[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { red4[tid] += red4[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { red4[tid] += red4[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { red4[tid] += red4[tid + 2u]; }
    workgroupBarrier();

    if (tid < 4u) {
        let m = m0 + tid;
        let dense = red4[0u][tid] + red4[1u][tid];
        let val = add_expert_csr(em, m, b_off + op.x_off + e * 512u, dense);
        state[b_off + op.y_off + 2048u + e * op.m_rows + m] = state[b_off + op.top8_w_off + e] * val;
    }
}

// dispatch(8, bs, 1) -> reduces 8 experts + sh_out -> y_off[0..2048]
@compute @workgroup_size(256, 1, 1)
fn moe_reduce_8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    let b_off = gid.y * BATCH_STRIDE;
    if (m >= op.m_rows) { return; }
    var acc = state[b_off + op.sh_out_off + m];
    for (var e = 0u; e < 8u; e += 1u) {
        acc += state[b_off + op.y_off + 2048u + e * op.m_rows + m];
    }
    state[b_off + op.y_off + m] = acc;
}
