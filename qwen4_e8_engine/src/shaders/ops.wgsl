// Core elementwise, norm, RoPE, SwiGLU, and GQA attention kernels for Qwen4-35B-A3B

struct NormParams {
    n: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> np_u: NormParams;
@group(0) @binding(1) var<storage, read> x_vec: array<f32>;
@group(0) @binding(2) var<storage, read> w_fp16: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_vec: array<f32>;

var<workgroup> smem_sum: array<f32, 256>;

fn read_f16_from_u32(idx: u32) -> f32 {
    let word = w_fp16[idx >> 1u];
    let bits = select(word & 0xFFFFu, word >> 16u, (idx & 1u) == 1u);
    return unpack2x16float(bits).x;
}

@compute @workgroup_size(256, 1, 1)
fn rmsnorm_f16w(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var s: f32 = 0.0;
    for (var i = tid; i < np_u.n; i += 256u) {
        let v = x_vec[i];
        s += v * v;
    }
    smem_sum[tid] = s;
    workgroupBarrier();

    if (tid < 128u) { smem_sum[tid] += smem_sum[tid + 128u]; }
    workgroupBarrier();
    if (tid < 64u)  { smem_sum[tid] += smem_sum[tid + 64u]; }
    workgroupBarrier();
    if (tid < 32u)  { smem_sum[tid] += smem_sum[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u)  { smem_sum[tid] += smem_sum[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u)   { smem_sum[tid] += smem_sum[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u)   { smem_sum[tid] += smem_sum[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u)   { smem_sum[tid] += smem_sum[tid + 2u]; }
    workgroupBarrier();

    let rms_inv = inverseSqrt((smem_sum[0] + smem_sum[1]) / f32(np_u.n) + np_u.eps);
    for (var i = tid; i < np_u.n; i += 256u) {
        out_vec[i] = x_vec[i] * rms_inv * read_f16_from_u32(i);
    }
}

struct SwigluParams {
    half_n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sw_u: SwigluParams;
@group(0) @binding(1) var<storage, read> gate_up: array<f32>;
@group(0) @binding(2) var<storage, read_write> sw_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sw_u.half_n) { return; }
    let g = gate_up[i];
    let u = gate_up[i + sw_u.half_n];
    let sig = 1.0 / (1.0 + exp(-g));
    sw_out[i] = (g * sig) * u;
}
