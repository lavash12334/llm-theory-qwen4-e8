struct E8Params {
    m_rows: u32,
    k_cols: u32,
    e8_off: u32,
    ms_off: u32,
    rs_off: u32,
    csr_rc_off: u32,
    csr_ent_off: u32,
    col_bits: u32,
    sub_gain_low: f32,
    packed24: u32,
    csr_vals_off: u32,
    y_off: u32,
    x_off: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
};

@group(0) @binding(0) var<uniform> p: E8Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x_rot: array<f32>;
@group(0) @binding(3) var<storage, read> x_scaled: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;

var<workgroup> red: array<f32, 64>;

fn read_u8(byte_off: u32) -> u32 {
    let w = weights[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_u16(byte_off: u32) -> u32 {
    return read_u8(byte_off) | (read_u8(byte_off + 1u) << 8u);
}

fn read_u24(byte_off: u32) -> u32 {
    return read_u8(byte_off) | (read_u8(byte_off + 1u) << 8u) | (read_u8(byte_off + 2u) << 16u);
}

fn read_u32_unaligned(byte_off: u32) -> u32 {
    return read_u16(byte_off) | (read_u16(byte_off + 2u) << 16u);
}

fn f16_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

// Exact unsigned 32x32 -> high 32 bits for divmod5_magic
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

fn get_micro_scale_q(m: u32, g: u32, n_groups: u32) -> f32 {
    let idx = m * n_groups + g;
    let quad = idx >> 2u;
    let rem = idx & 3u;
    let p24 = read_u24(p.ms_off + quad * 3u);
    let q_s = (p24 >> (rem * 6u)) & 0x3Fu;
    return f32(q_s) + 1.0;
}

fn eval_block20(c: u32, blk_idx: u32) -> f32 {
    var v = c & 0x3FFFFu;
    var q0: u32; var q1: u32; var q2: u32; var q3: u32;
    var q4: u32; var q5: u32; var q6: u32;
    v = divmod5(v, &q0);
    v = divmod5(v, &q1);
    v = divmod5(v, &q2);
    v = divmod5(v, &q3);
    v = divmod5(v, &q4);
    v = divmod5(v, &q5);
    let q7_hi = divmod5(v, &q6);
    let q7_lsb = (q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6) & 1u;
    let q7 = (q7_hi << 1u) | q7_lsb;

    let h = f32((c >> 18u) & 1u) * 0.5 - 2.0;
    let sub_mult = select(1.0, p.sub_gain_low, ((c >> 19u) & 1u) == 1u);

    let x0 = p.x_off + blk_idx * 8u;
    let v0 = x_rot[x0 + 0u];
    let v1 = x_rot[x0 + 1u];
    let v2 = x_rot[x0 + 2u];
    let v3 = x_rot[x0 + 3u];
    let v4 = x_rot[x0 + 4u];
    let v5 = x_rot[x0 + 5u];
    let v6 = x_rot[x0 + 6u];
    let v7 = x_rot[x0 + 7u];
    let xsum = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;

    let bdot = f32(q0) * v0 + f32(q1) * v1 + f32(q2) * v2 + f32(q3) * v3
             + f32(q4) * v4 + f32(q5) * v5 + f32(q6) * v6 + f32(q7) * v7
             + h * xsum;
    return bdot * sub_mult;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = wid.x;
    if (m >= p.m_rows) { return; }
    let tid = lid.x;

    let n_pairs = p.k_cols >> 4u; // 1 pair = 2 blocks = 16 elements = 5 bytes
    let n_groups = p.k_cols >> 5u; // scale_group = 32 -> 4 blocks = 2 pairs/group
    let row_scale = f16_to_f32(read_u16(p.rs_off + m * 2u)) / 64.0;
    let row_e8_off = p.e8_off + m * n_pairs * 5u;

    var acc: f32 = 0.0;
    for (var pr = tid; pr < n_pairs; pr += 64u) {
        let base = row_e8_off + pr * 5u;
        let b0 = read_u8(base + 0u);
        let b1 = read_u8(base + 1u);
        let b2 = read_u8(base + 2u);
        let b3 = read_u8(base + 3u);
        let b4 = read_u8(base + 4u);

        let c0 = b0 | (b1 << 8u) | ((b2 & 0x0Fu) << 16u);
        let c1 = (b2 >> 4u) | (b3 << 4u) | (b4 << 12u);

        let dot0 = eval_block20(c0, pr * 2u);
        let dot1 = eval_block20(c1, pr * 2u + 1u);

        let g = pr >> 1u;
        let sc = get_micro_scale_q(m, g, n_groups) * row_scale;
        acc += (dot0 + dot1) * sc;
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

    if (tid == 0u) {
        var total = red[0] + red[1];

        if (p.packed24 == 1u) {
            var prefix: u32 = 0u;
            for (var r = 0u; r < m; r += 1u) {
                prefix += read_u8(p.csr_rc_off + r);
            }
            let cnt = read_u8(p.csr_rc_off + m);
            let col_mask = (1u << p.col_bits) - 1u;
            let val_shift = 16u - (24u - p.col_bits);

            for (var i = 0u; i < cnt; i += 1u) {
                let e24 = read_u24(p.csr_ent_off + (prefix + i) * 3u);
                let col = e24 & col_mask;
                let fbits = (e24 >> p.col_bits) << val_shift;
                total += f16_to_f32(fbits) * x_scaled[p.x_off + col];
            }
        } else {
            let start = read_u32_unaligned(p.csr_rc_off + m * 4u);
            let end = read_u32_unaligned(p.csr_rc_off + (m + 1u) * 4u);
            for (var i = start; i < end; i += 1u) {
                let col = read_u16(p.csr_ent_off + i * 2u);
                let fbits = read_u16(p.csr_vals_off + i * 2u);
                total += f16_to_f32(fbits) * x_scaled[p.x_off + col];
            }
        }

        y_out[p.y_off + m] = total;
    }
}
