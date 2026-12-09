// Opt-in verifier variant of deltanet_ssm; appended to gpu_layers.wgsl.
// One lane owns both v elements of a packed word for every k. A full head
// would take 32 KiB before Q/K/RMS scratch, so keep 120 of 128 rows in LDS.
const DN_SSM_TILE_ROWS: u32 = 120u;
var<workgroup> dn_ssm_tile: array<u32, DN_SSM_TILE_ROWS * 64u>;
var<workgroup> dn_ssm_rms: array<f32, 64>;

fn dn_ssm_pair(k: u32, vp: u32, s_base: u32) -> vec2<u32> {
    if (k < DN_SSM_TILE_ROWS) {
        let i = k * 64u + vp;
        return vec2<u32>(dn_ssm_tile[i], dn_ssm_tile[i + 64u]);
    }
    let i = s_base + k * 64u;
    return vec2<u32>(linear_state[i], linear_state[i + 64u]);
}

@compute @workgroup_size(64, 1, 1)
fn deltanet_ssm_retain(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let vh = wid.x;
    let vp = lid.x;
    let v0 = vp * 2u;
    let v1 = v0 + 1u;
    let kh = vh >> 1u;
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));
    let snap_count = u32(state[OFF_SNAPSHOT_COUNT]);
    let s_base = (op.p7 + vh * 16384u + v0) >> 1u;

    // Each lane initializes and later reads only its own column. Q/K and
    // RMS reductions have separate scratch and their usual barriers.
    for (var k = 0u; k < DN_SSM_TILE_ROWS; k += 1u) {
        dn_ssm_tile[k * 64u + vp] = linear_state[s_base + k * 64u];
    }

    for (var b = 0u; b < bs; b += 1u) {
        let b_off = b * BATCH_STRIDE;
        let q0 = state[b_off + op.p0 + kh * 128u + v0];
        let q1 = state[b_off + op.p0 + kh * 128u + v1];
        let k0 = state[b_off + op.p0 + 2048u + kh * 128u + v0];
        let k1 = state[b_off + op.p0 + 2048u + kh * 128u + v1];
        let vv0 = state[b_off + op.p0 + 4096u + vh * 128u + v0];
        let vv1 = state[b_off + op.p0 + 4096u + vh * 128u + v1];

        sm128_q[vp] = q0 * q0 + q1 * q1;
        sm128_k[vp] = k0 * k0 + k1 * k1;
        workgroupBarrier();
        if (vp < 32u) { sm128_q[vp] += sm128_q[vp + 32u]; sm128_k[vp] += sm128_k[vp + 32u]; } workgroupBarrier();
        if (vp < 16u) { sm128_q[vp] += sm128_q[vp + 16u]; sm128_k[vp] += sm128_k[vp + 16u]; } workgroupBarrier();
        if (vp < 8u)  { sm128_q[vp] += sm128_q[vp + 8u];  sm128_k[vp] += sm128_k[vp + 8u];  } workgroupBarrier();
        if (vp < 4u)  { sm128_q[vp] += sm128_q[vp + 4u];  sm128_k[vp] += sm128_k[vp + 4u];  } workgroupBarrier();
        if (vp < 2u)  { sm128_q[vp] += sm128_q[vp + 2u];  sm128_k[vp] += sm128_k[vp + 2u];  } workgroupBarrier();

        let inv_q = inverseSqrt(sm128_q[0] + sm128_q[1] + 1e-6) * inverseSqrt(128.0);
        let inv_k = inverseSqrt(sm128_k[0] + sm128_k[1] + 1e-6);
        workgroupBarrier();

        sm128_q[v0] = q0 * inv_q;
        sm128_q[v1] = q1 * inv_q;
        sm128_k[v0] = k0 * inv_k;
        sm128_k[v1] = k1 * inv_k;
        workgroupBarrier();

        let beta_t = sigmoid(state[b_off + op.p2 + vh]);
        let g_t = -exp(read_fp_f32(op.p4 + vh)) * softplus(state[b_off + op.p3 + vh] + read_fp_f32(op.p5 + vh));
        let decay_t = exp(g_t);

        var kv_mem0: f32 = 0.0;
        var kv_mem1: f32 = 0.0;
        for (var k = 0u; k < 128u; k += 2u) {
            let pairs = dn_ssm_pair(k, vp, s_base);
            let p0 = unpack2x16float(pairs.x);
            let p1 = unpack2x16float(pairs.y);
            let kk0 = sm128_k[k + 0u];
            let kk1 = sm128_k[k + 1u];
            kv_mem0 += p0.x * kk0 + p1.x * kk1;
            kv_mem1 += p0.y * kk0 + p1.y * kk1;
        }
        kv_mem0 *= decay_t;
        kv_mem1 *= decay_t;

        let delta0 = (vv0 - kv_mem0) * beta_t;
        let delta1 = (vv1 - kv_mem1) * beta_t;
        var out0: f32 = 0.0;
        var out1: f32 = 0.0;
        let save_snap = b < snap_count;
        let snap_base = b * arrayLength(&linear_state);
        let last = b + 1u == bs;
        for (var k = 0u; k < 128u; k += 2u) {
            let i0 = s_base + (k + 0u) * 64u;
            let i1 = s_base + (k + 1u) * 64u;
            let pairs = dn_ssm_pair(k, vp, s_base);
            let p0 = unpack2x16float(pairs.x);
            let p1 = unpack2x16float(pairs.y);
            let kk0 = sm128_k[k + 0u];
            let kk1 = sm128_k[k + 1u];
            let s0x = p0.x * decay_t + kk0 * delta0;
            let s0y = p0.y * decay_t + kk0 * delta1;
            let s1x = p1.x * decay_t + kk1 * delta0;
            let s1y = p1.y * decay_t + kk1 * delta1;
            // Keep exactly the words used by rollback, including rounding
            // after each position. The output still uses the unrounded f32s.
            let pk0 = pack2x16float(vec2<f32>(s0x, s0y));
            let pk1 = pack2x16float(vec2<f32>(s1x, s1y));
            if (!last && k < DN_SSM_TILE_ROWS) {
                let tile_i = k * 64u + vp;
                dn_ssm_tile[tile_i] = pk0;
                dn_ssm_tile[tile_i + 64u] = pk1;
            } else {
                linear_state[i0] = pk0;
                linear_state[i1] = pk1;
            }
            if (save_snap) {
                linear_state_snap[snap_base + i0] = pk0;
                linear_state_snap[snap_base + i1] = pk1;
            }
            let qq0 = sm128_q[k + 0u];
            let qq1 = sm128_q[k + 1u];
            out0 += s0x * qq0 + s1x * qq1;
            out1 += s0y * qq0 + s1y * qq1;
        }

        // Same ordered RMS reduction, without overwriting Q while another
        // wave might still be reading it.
        dn_ssm_rms[vp] = out0 * out0 + out1 * out1;
        workgroupBarrier();
        if (vp < 32u) { dn_ssm_rms[vp] += dn_ssm_rms[vp + 32u]; } workgroupBarrier();
        if (vp < 16u) { dn_ssm_rms[vp] += dn_ssm_rms[vp + 16u]; } workgroupBarrier();
        if (vp < 8u)  { dn_ssm_rms[vp] += dn_ssm_rms[vp + 8u];  } workgroupBarrier();
        if (vp < 4u)  { dn_ssm_rms[vp] += dn_ssm_rms[vp + 4u];  } workgroupBarrier();
        if (vp < 2u)  { dn_ssm_rms[vp] += dn_ssm_rms[vp + 2u];  } workgroupBarrier();

        let inv_n = inverseSqrt((dn_ssm_rms[0] + dn_ssm_rms[1]) / 128.0 + 1e-6);
        let z0 = state[b_off + op.p1 + vh * 128u + v0];
        let z1 = state[b_off + op.p1 + vh * 128u + v1];
        state[b_off + OFF_ATTN_CORE + vh * 128u + v0] = (out0 * inv_n * read_fp_f32(op.p6 + v0)) * sigmoid(z0);
        state[b_off + OFF_ATTN_CORE + vh * 128u + v1] = (out1 * inv_n * read_fp_f32(op.p6 + v1)) * sigmoid(z1);
        workgroupBarrier();
    }
}
