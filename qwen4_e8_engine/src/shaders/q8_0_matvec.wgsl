struct Q8Params {
    m_rows: u32,
    k_cols: u32,
    scales_off: u32,
    quants_off: u32,
    y_off: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> p: Q8Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> red: array<f32, 64>;

fn read_u8(byte_off: u32) -> u32 {
    let w = weights[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_u16(byte_off: u32) -> u32 {
    return read_u8(byte_off) | (read_u8(byte_off + 1u) << 8u);
}

fn f16_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = wid.x;
    if (m >= p.m_rows) { return; }
    let tid = lid.x;

    let blocks_per_row = p.k_cols >> 5u; // / 32
    let row_blk_base = m * blocks_per_row;

    var acc: f32 = 0.0;
    for (var b = tid; b < blocks_per_row; b += 64u) {
        let blk_idx = row_blk_base + b;
        let sc = f16_to_f32(read_u16(p.scales_off + blk_idx * 2u));
        let q_base = p.quants_off + blk_idx * 32u;
        let x_base = b * 32u;

        var bdot: f32 = 0.0;
        for (var j = 0u; j < 8u; j += 1u) {
            let word = weights[(q_base >> 2u) + j];
            let i0 = i32(word << 24u) >> 24u;
            let i1 = i32((word >> 8u) << 24u) >> 24u;
            let i2 = i32((word >> 16u) << 24u) >> 24u;
            let i3 = i32((word >> 24u) << 24u) >> 24u;
            let xj = x_base + j * 4u;
            bdot += f32(i0) * x_in[xj + 0u]
                  + f32(i1) * x_in[xj + 1u]
                  + f32(i2) * x_in[xj + 2u]
                  + f32(i3) * x_in[xj + 3u];
        }
        acc += bdot * sc;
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
        y_out[p.y_off + m] = red[0] + red[1];
    }
}
