struct FwhtParams {
    k: u32,
    inv_sqrt_k: f32,
    x_off: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: FwhtParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> signs: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_out: array<f32>;

var<workgroup> smem: array<f32, 2048>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let k = params.k;

    for (var i = tid; i < k; i += 256u) {
        smem[i] = x_in[params.x_off + i] * signs[i];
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
        x_out[params.x_off + i] = smem[i] * params.inv_sqrt_k;
    }
}
