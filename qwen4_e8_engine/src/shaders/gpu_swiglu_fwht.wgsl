// Down CSR still uses the separately stored SwiGLU
// result; signs and the normalized FWHT apply only to the second output.
struct FusionOp {
    gate_up_off: u32,
    unrotated_off: u32,
    rotated_off: u32,
    signs_off: u32,
    k: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> signs: array<u32>;
@group(0) @binding(2) var<uniform> op: FusionOp;

const BATCH_STRIDE: u32 = 128000u;
var<workgroup> smem: array<f32, 512>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

// Same grid as down FWHT: (8 expert slots, B token lanes, 1), k = 512.
@compute @workgroup_size(256, 1, 1)
fn swiglu_fwht_down(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let k = op.k;
    let b_off = wid.y * BATCH_STRIDE;
    let src = b_off + op.gate_up_off + wid.x * (2u * k);
    let bx = b_off + op.unrotated_off + wid.x * k;
    let by = b_off + op.rotated_off + wid.x * k;
    let inv_sqrt_k = inverseSqrt(f32(k));
    for (var i = tid; i < k; i += 256u) {
        let g = state[src + i];
        let u = state[src + k + i];
        let act = silu(g) * u;
        state[bx + i] = act;
        smem[i] = act * bitcast<f32>(signs[op.signs_off + i]);
    }
    workgroupBarrier();

    // Copy the existing FP32 butterfly, including operand order and barriers.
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
