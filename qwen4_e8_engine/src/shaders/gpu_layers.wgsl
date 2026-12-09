// GPU-resident layer ops for Qwen4-35B-A3B:
// Hyper-connections, PLE layer 1, Gated DeltaNet (30 layers), GQA + partial RoPE (10 layers),
// Router Top-8, SwiGLU, and Shared Expert gating.

struct LayerOp {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> fp_weights: array<u32>;
@group(0) @binding(2) var<storage, read_write> kv_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> linear_state: array<u32>;
@group(0) @binding(4) var<storage, read_write> top8_idx: array<u32>;
@group(0) @binding(5) var<uniform> op: LayerOp;
@group(0) @binding(6) var<storage, read_write> linear_state_snap: array<u32>;

const BATCH_STRIDE: u32 = 128000u;
const OFF_BATCH_SIZE: u32 = BATCH_STRIDE - 2u;
const OFF_SNAPSHOT_COUNT: u32 = OFF_BATCH_SIZE + 1u;
const OFF_ATTN_CORE: u32 = 62788u;
const KV_ONLY: u32 = 0xffffffffu;

fn read_fp_f32(idx: u32) -> f32 {
    let w = fp_weights[idx >> 1u];
    let bits = select(w & 0xFFFFu, w >> 16u, (idx & 1u) == 1u);
    return unpack2x16float(bits).x;
}

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn softplus(x: f32) -> f32 { return select(log(1.0 + exp(x)), x, x > 20.0); }

var<workgroup> sm256: array<f32, 256>;
var<workgroup> sm128_q: array<f32, 128>;
var<workgroup> sm128_k: array<f32, 128>;
var<workgroup> sm_idx: array<u32, 256>;

// 1) hc_norm_div: p0=hyper_off, p1=normed_off, p2=normed_div_off, p3=hc_norm_w_off
// dispatch(4, 1, 1) -> 4 groups of 2048
@compute @workgroup_size(256, 1, 1)
fn hc_norm_div(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    let b_off = wid.y * BATCH_STRIDE;
    let tid = lid.x;
    let base = c * 2048u;
    let do_add = op.p4 != 0u;
    let inj_w = select(0.0, state[b_off + op.p6 + c], do_add);

    var ss: f32 = 0.0;
    for (var i = tid; i < 2048u; i += 256u) {
        var v = state[b_off + op.p0 + base + i];
        if (do_add) {
            v += state[b_off + op.p5 + i] * inj_w;
            state[b_off + op.p0 + base + i] = v;
        }
        ss += v * v;
    }
    sm256[tid] = ss;
    workgroupBarrier();
    if (tid < 128u) { sm256[tid] += sm256[tid + 128u]; } workgroupBarrier();
    if (tid < 64u)  { sm256[tid] += sm256[tid + 64u]; }  workgroupBarrier();
    if (tid < 32u)  { sm256[tid] += sm256[tid + 32u]; }  workgroupBarrier();
    if (tid < 16u)  { sm256[tid] += sm256[tid + 16u]; }  workgroupBarrier();
    if (tid < 8u)   { sm256[tid] += sm256[tid + 8u]; }   workgroupBarrier();
    if (tid < 4u)   { sm256[tid] += sm256[tid + 4u]; }   workgroupBarrier();
    if (tid < 2u)   { sm256[tid] += sm256[tid + 2u]; }   workgroupBarrier();

    let inv = inverseSqrt((sm256[0] + sm256[1]) / 2048.0 + 1e-6);
    for (var i = tid; i < 2048u; i += 256u) {
        let val = state[b_off + op.p0 + base + i] * inv * (1.0 + read_fp_f32(op.p3 + base + i));
        state[b_off + op.p1 + base + i] = val;
        state[b_off + op.p2 + base + i] = val * 0.25;
    }
}

// 2) silu_inplace: p0=off, p1=len. dispatch((len+255)/256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn silu_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < op.p1) {
        state[op.p0 + i] = silu(state[op.p0 + i]);
    }
}

// 3) hc_mix: p0=normed_off, p1=up_off, p2=mixed_off, p3=inj_off, p4=use_combine
// dispatch(8, bs, 1) -> 2048 elements
@compute @workgroup_size(256, 1, 1)
fn hc_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let b_off = gid.y * BATCH_STRIDE;
    if (i < 2048u) {
        var acc: f32 = 0.0;
        for (var c = 0u; c < 4u; c += 1u) {
            let idx = b_off + c * 2048u + i;
            acc += sigmoid(state[op.p1 + idx]) * state[op.p0 + idx];
        }
        state[b_off + op.p2 + i] = acc * 0.25;
    }
    if (op.p4 == 1u && i < 4u) {
        state[b_off + op.p3 + i] = 2.0 * sigmoid(state[b_off + op.p3 + i] * 0.25);
    }
}

// 4) hyper_add: p0=hyper_off, p1=block_out_off, p2=inj_off
// dispatch(8, 4, 1)
@compute @workgroup_size(256, 1, 1)
fn hyper_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let c = gid.y;
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));
    if (i < 2048u && c < 4u) {
        for (var b = 0u; b < bs; b += 1u) {
            let b_off = b * BATCH_STRIDE;
            state[b_off + op.p0 + c * 2048u + i] += state[b_off + op.p1 + i] * state[b_off + op.p2 + c];
        }
    }
}

// 5) ple_layer_1_combine:
// p0=hyper_off, p1=k_raw_off, p2=val_off, p3=nk_w_off, p4=nq_w_off, p5=nc_w_off, p6=conv_w_off, p7=ple_conv_state_off_in_linear
// Uses sm256 for reductions. dispatch(4, 1, 1) -> 1 workgroup per hc stream (2048 elems)
@compute @workgroup_size(256, 1, 1)
fn ple_layer_1_combine(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    let tid = lid.x;
    let base = c * 2048u;
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));
    let snap_count = u32(state[OFF_SNAPSHOT_COUNT]);

    for (var b = 0u; b < bs; b += 1u) {
        let b_off = b * BATCH_STRIDE;

        // norm_key & norm_query & dot
        var ss_k: f32 = 0.0;
        var ss_q: f32 = 0.0;
        for (var i = tid; i < 2048u; i += 256u) {
            let kv = state[b_off + op.p1 + base + i];
            let qv = state[b_off + op.p0 + base + i];
            ss_k += kv * kv;
            ss_q += qv * qv;
        }
        sm256[tid] = ss_k; workgroupBarrier();
        if (tid < 128u) { sm256[tid] += sm256[tid + 128u]; } workgroupBarrier();
        if (tid < 64u)  { sm256[tid] += sm256[tid + 64u]; }  workgroupBarrier();
        if (tid < 32u)  { sm256[tid] += sm256[tid + 32u]; }  workgroupBarrier();
        if (tid < 16u)  { sm256[tid] += sm256[tid + 16u]; }  workgroupBarrier();
        if (tid < 8u)   { sm256[tid] += sm256[tid + 8u]; }   workgroupBarrier();
        if (tid < 4u)   { sm256[tid] += sm256[tid + 4u]; }   workgroupBarrier();
        if (tid < 2u)   { sm256[tid] += sm256[tid + 2u]; }   workgroupBarrier();
        let inv_k = inverseSqrt((sm256[0] + sm256[1]) / 2048.0 + 1e-6);
        workgroupBarrier();

        sm256[tid] = ss_q; workgroupBarrier();
        if (tid < 128u) { sm256[tid] += sm256[tid + 128u]; } workgroupBarrier();
        if (tid < 64u)  { sm256[tid] += sm256[tid + 64u]; }  workgroupBarrier();
        if (tid < 32u)  { sm256[tid] += sm256[tid + 32u]; }  workgroupBarrier();
        if (tid < 16u)  { sm256[tid] += sm256[tid + 16u]; }  workgroupBarrier();
        if (tid < 8u)   { sm256[tid] += sm256[tid + 8u]; }   workgroupBarrier();
        if (tid < 4u)   { sm256[tid] += sm256[tid + 4u]; }   workgroupBarrier();
        if (tid < 2u)   { sm256[tid] += sm256[tid + 2u]; }   workgroupBarrier();
        let inv_q = inverseSqrt((sm256[0] + sm256[1]) / 2048.0 + 1e-6);
        workgroupBarrier();

        var dot: f32 = 0.0;
        for (var i = tid; i < 2048u; i += 256u) {
            let kn = state[b_off + op.p1 + base + i] * inv_k * (1.0 + read_fp_f32(op.p3 + base + i));
            let qn = state[b_off + op.p0 + base + i] * inv_q * (1.0 + read_fp_f32(op.p4 + base + i));
            dot += kn * qn;
        }
        sm256[tid] = dot; workgroupBarrier();
        if (tid < 128u) { sm256[tid] += sm256[tid + 128u]; } workgroupBarrier();
        if (tid < 64u)  { sm256[tid] += sm256[tid + 64u]; }  workgroupBarrier();
        if (tid < 32u)  { sm256[tid] += sm256[tid + 32u]; }  workgroupBarrier();
        if (tid < 16u)  { sm256[tid] += sm256[tid + 16u]; }  workgroupBarrier();
        if (tid < 8u)   { sm256[tid] += sm256[tid + 8u]; }   workgroupBarrier();
        if (tid < 4u)   { sm256[tid] += sm256[tid + 4u]; }   workgroupBarrier();
        if (tid < 2u)   { sm256[tid] += sm256[tid + 2u]; }   workgroupBarrier();
        let g0 = (sm256[0] + sm256[1]) * inverseSqrt(2048.0);
        let sg = sigmoid(sqrt(max(abs(g0), 1e-6)) * sign(g0));
        workgroupBarrier();

        // norm_conv
        var ss_c: f32 = 0.0;
        for (var i = tid; i < 2048u; i += 256u) {
            let gv = sg * state[b_off + op.p2 + i];
            ss_c += gv * gv;
        }
        sm256[tid] = ss_c; workgroupBarrier();
        if (tid < 128u) { sm256[tid] += sm256[tid + 128u]; } workgroupBarrier();
        if (tid < 64u)  { sm256[tid] += sm256[tid + 64u]; }  workgroupBarrier();
        if (tid < 32u)  { sm256[tid] += sm256[tid + 32u]; }  workgroupBarrier();
        if (tid < 16u)  { sm256[tid] += sm256[tid + 16u]; }  workgroupBarrier();
        if (tid < 8u)   { sm256[tid] += sm256[tid + 8u]; }   workgroupBarrier();
        if (tid < 4u)   { sm256[tid] += sm256[tid + 4u]; }   workgroupBarrier();
        if (tid < 2u)   { sm256[tid] += sm256[tid + 2u]; }   workgroupBarrier();
        let inv_c = inverseSqrt((sm256[0] + sm256[1]) / 2048.0 + 1e-6);

        let hc_hidden = 8192u;
        let st_base = op.p7;
        let snap_base = b * arrayLength(&linear_state);
        for (var i = tid * 2u; i < 2048u; i += 512u) {
            let ch = base + i;
            let ch1 = ch + 1u;
            let gv0 = sg * state[b_off + op.p2 + i];
            let gv1 = sg * state[b_off + op.p2 + i + 1u];
            let gn0 = gv0 * inv_c * (1.0 + read_fp_f32(op.p5 + ch));
            let gn1 = gv1 * inv_c * (1.0 + read_fp_f32(op.p5 + ch1));

            let s0 = unpack2x16float(linear_state[(st_base + 0u * hc_hidden + ch) >> 1u]);
            let s1 = unpack2x16float(linear_state[(st_base + 3u * hc_hidden + ch) >> 1u]);
            let s2 = unpack2x16float(linear_state[(st_base + 6u * hc_hidden + ch) >> 1u]);
            let cw0 = op.p6 + ch * 4u;
            let cw1 = op.p6 + ch1 * 4u;
            let acc0 = s0.x * read_fp_f32(cw0 + 0u) + s1.x * read_fp_f32(cw0 + 1u)
                     + s2.x * read_fp_f32(cw0 + 2u) + gn0 * read_fp_f32(cw0 + 3u);
            let acc1 = s0.y * read_fp_f32(cw1 + 0u) + s1.y * read_fp_f32(cw1 + 1u)
                     + s2.y * read_fp_f32(cw1 + 2u) + gn1 * read_fp_f32(cw1 + 3u);
            state[b_off + op.p0 + ch] += gv0 + silu(acc0);
            state[b_off + op.p0 + ch1] += gv1 + silu(acc1);

            for (var k = 0u; k < 8u; k += 1u) {
                let v_shift = linear_state[(st_base + (k + 1u) * hc_hidden + ch) >> 1u];
                linear_state[(st_base + k * hc_hidden + ch) >> 1u] = v_shift;
                if (b < snap_count) {
                    linear_state_snap[snap_base + ((st_base + k * hc_hidden + ch) >> 1u)] = v_shift;
                }
            }
            let v_new = pack2x16float(vec2<f32>(gn0, gn1));
            linear_state[(st_base + 8u * hc_hidden + ch) >> 1u] = v_new;
            if (b < snap_count) {
                linear_state_snap[snap_base + ((st_base + 8u * hc_hidden + ch) >> 1u)] = v_new;
            }
        }
        workgroupBarrier();
    }
}

// 6) deltanet_conv1d: p0=qkv_raw_off, p1=qkv_out_off, p2=conv_w_off, p3=conv_state_off
// dispatch(16, 1, 1) -> 4096 pairs = 8192 channels
@compute @workgroup_size(256, 1, 1)
fn deltanet_conv1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x * 2u;
    if (ch >= 8192u) { return; }
    let ch1 = ch + 1u;
    let conv_dim = 8192u;
    let st = op.p3;
    let bs = max(1u, u32(state[OFF_BATCH_SIZE]));
    let snap_count = u32(state[OFF_SNAPSHOT_COUNT]);
    let cw0 = op.p2 + ch * 4u;
    let cw1 = op.p2 + ch1 * 4u;
    let i0 = (st + 0u * conv_dim + ch) >> 1u;
    let i1 = (st + 1u * conv_dim + ch) >> 1u;
    let i2 = (st + 2u * conv_dim + ch) >> 1u;

    for (var b = 0u; b < bs; b += 1u) {
        let b_off = b * BATCH_STRIDE;
        let raw0 = state[b_off + op.p0 + ch];
        let raw1 = state[b_off + op.p0 + ch1];
        let w0 = linear_state[i0];
        let w1 = linear_state[i1];
        let w2 = linear_state[i2];
        let s0 = unpack2x16float(w0);
        let s1 = unpack2x16float(w1);
        let s2 = unpack2x16float(w2);
        let acc0 = s0.x * read_fp_f32(cw0 + 0u) + s1.x * read_fp_f32(cw0 + 1u)
                 + s2.x * read_fp_f32(cw0 + 2u) + raw0 * read_fp_f32(cw0 + 3u);
        let acc1 = s0.y * read_fp_f32(cw1 + 0u) + s1.y * read_fp_f32(cw1 + 1u)
                 + s2.y * read_fp_f32(cw1 + 2u) + raw1 * read_fp_f32(cw1 + 3u);
        state[b_off + op.p1 + ch] = silu(acc0);
        state[b_off + op.p1 + ch1] = silu(acc1);

        let w_new = pack2x16float(vec2<f32>(raw0, raw1));
        linear_state[i0] = w1;
        linear_state[i1] = w2;
        linear_state[i2] = w_new;
        if (b < snap_count) {
            let snap_base = b * arrayLength(&linear_state);
            linear_state_snap[snap_base + i0] = w1;
            linear_state_snap[snap_base + i1] = w2;
            linear_state_snap[snap_base + i2] = w_new;
        }
    }
}

// 7) deltanet_ssm: 32 workgroups (1 per v_head), 64 threads (2 v-elems per thread -> race-free f16!)
@compute @workgroup_size(64, 1, 1)
fn deltanet_ssm(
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
            let p0 = unpack2x16float(linear_state[s_base + (k + 0u) * 64u]);
            let p1 = unpack2x16float(linear_state[s_base + (k + 1u) * 64u]);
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
        for (var k = 0u; k < 128u; k += 2u) {
            let i0 = s_base + (k + 0u) * 64u;
            let i1 = s_base + (k + 1u) * 64u;
            let p0 = unpack2x16float(linear_state[i0]);
            let p1 = unpack2x16float(linear_state[i1]);
            let kk0 = sm128_k[k + 0u];
            let kk1 = sm128_k[k + 1u];
            let s0x = p0.x * decay_t + kk0 * delta0;
            let s0y = p0.y * decay_t + kk0 * delta1;
            let s1x = p1.x * decay_t + kk1 * delta0;
            let s1y = p1.y * decay_t + kk1 * delta1;
            let pk0 = pack2x16float(vec2<f32>(s0x, s0y));
            let pk1 = pack2x16float(vec2<f32>(s1x, s1y));
            linear_state[i0] = pk0;
            linear_state[i1] = pk1;
            if (save_snap) {
                linear_state_snap[snap_base + i0] = pk0;
                linear_state_snap[snap_base + i1] = pk1;
            }
            let qq0 = sm128_q[k + 0u];
            let qq1 = sm128_q[k + 1u];
            out0 += s0x * qq0 + s1x * qq1;
            out1 += s0y * qq0 + s1y * qq1;
        }

        // RMSNormGated (sigmoid)
        sm128_q[vp] = out0 * out0 + out1 * out1;
        workgroupBarrier();
        if (vp < 32u) { sm128_q[vp] += sm128_q[vp + 32u]; } workgroupBarrier();
        if (vp < 16u) { sm128_q[vp] += sm128_q[vp + 16u]; } workgroupBarrier();
        if (vp < 8u)  { sm128_q[vp] += sm128_q[vp + 8u];  } workgroupBarrier();
        if (vp < 4u)  { sm128_q[vp] += sm128_q[vp + 4u];  } workgroupBarrier();
        if (vp < 2u)  { sm128_q[vp] += sm128_q[vp + 2u];  } workgroupBarrier();

        let inv_n = inverseSqrt((sm128_q[0] + sm128_q[1]) / 128.0 + 1e-6);
        let z0 = state[b_off + op.p1 + vh * 128u + v0];
        let z1 = state[b_off + op.p1 + vh * 128u + v1];
        // Q and K are shared by multiple heads. Never overwrite them in this dispatch.
        state[b_off + OFF_ATTN_CORE + vh * 128u + v0] = (out0 * inv_n * read_fp_f32(op.p6 + v0)) * sigmoid(z0);
        state[b_off + OFF_ATTN_CORE + vh * 128u + v1] = (out1 * inv_n * read_fp_f32(op.p6 + v1)) * sigmoid(z1);
        workgroupBarrier();
    }
}

// 8) full_attn_qk_rope: 18 workgroups (0..15 = Q, 16..17 = K), 256 threads (head_dim=256)
// With p0=KV_ONLY, dispatch only the 2 key heads to populate the prefix cache.
// p0=q_gate_off, p1=k_off, p2=v_off, p3=q_norm_w_off, p4=k_norm_w_off, p5=kv_layer_base, p6=pos, p7=q_out_off
@compute @workgroup_size(256, 1, 1)
fn full_attn_qk_rope(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x + select(0u, 16u, op.p0 == KV_ONLY);
    let b = wid.y;
    let b_off = b * BATCH_STRIDE;
    let pos_b = op.p6 + b;
    let d = lid.x;
    let is_k = h >= 16u;
    let nw = select(read_fp_f32(op.p3 + d), read_fp_f32(op.p4 + d), is_k);
    var raw: f32;
    if (is_k) {
        raw = state[b_off + op.p1 + (h - 16u) * 256u + d];
    } else {
        raw = state[b_off + op.p0 + h * 512u + d];
    }

    sm256[d] = raw * raw;
    workgroupBarrier();
    if (d < 128u) { sm256[d] += sm256[d + 128u]; } workgroupBarrier();
    if (d < 64u)  { sm256[d] += sm256[d + 64u];  } workgroupBarrier();
    if (d < 32u)  { sm256[d] += sm256[d + 32u];  } workgroupBarrier();
    if (d < 16u)  { sm256[d] += sm256[d + 16u];  } workgroupBarrier();
    if (d < 8u)   { sm256[d] += sm256[d + 8u];   } workgroupBarrier();
    if (d < 4u)   { sm256[d] += sm256[d + 4u];   } workgroupBarrier();
    if (d < 2u)   { sm256[d] += sm256[d + 2u];   } workgroupBarrier();

    let inv = inverseSqrt((sm256[0] + sm256[1]) / 256.0 + 1e-6);
    let normed = raw * inv * (1.0 + nw);
    workgroupBarrier(); // All waves must read the RMS before reusing the reduction array.
    sm256[d] = normed;
    workgroupBarrier();

    var rot = normed;
    if (d < 64u) {
        let pair_i = d & 31u;
        let inv_freq = 1.0 / pow(10000000.0, f32(2u * pair_i) / 64.0);
        let angle = f32(pos_b) * inv_freq;
        let cos_a = cos(angle);
        let sin_a = sin(angle);
        if (d < 32u) {
            rot = sm256[d] * cos_a - sm256[d + 32u] * sin_a;
        } else {
            rot = sm256[d] * cos_a + sm256[d - 32u] * sin_a;
        }
    }

    if (!is_k) {
        state[b_off + op.p7 + h * 256u + d] = rot;
    } else {
        let kh = h - 16u;
        let k_off = op.p5 + (pos_b * 2u + kh) * 256u + d;
        let v_off = op.p5 + 262144u + (pos_b * 2u + kh) * 256u + d;
        kv_cache[k_off] = rot;
        kv_cache[v_off] = state[b_off + op.p2 + kh * 256u + d];
    }
}

var<workgroup> attn_products: array<f32, 2048>; // Up to 8 waves x 256 K coordinates.
var<workgroup> attn_scores: array<f32, 512>;

fn load_kv4(base: u32, d: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(kv_cache[base + d.x], kv_cache[base + d.y],
                     kv_cache[base + d.z], kv_cache[base + d.w]);
}

fn load_state4(base: u32, d: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(state[base + d.x], state[base + d.y], state[base + d.z], state[base + d.w]);
}

fn store_attn_products(base: u32, d: vec4<u32>, v: vec4<f32>) {
    attn_products[base + d.x] = v.x;
    attn_products[base + d.y] = v.y;
    attn_products[base + d.z] = v.z;
    attn_products[base + d.w] = v.w;
}

// 9) Tile scores over the waves, with two barriers per tile, not nine per
// context token. Match the original FP32 dot tree and serial softmax order.
@compute @workgroup_size(256, 1, 1)
fn full_attn_gqa(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let qh = wid.x;
    let b = wid.y;
    let b_off = b * BATCH_STRIDE;
    let seq_b = op.p3 + b;
    let kvh = qh >> 3u;
    let wave = lid.x / sg_size;
    let n_waves = 256u / sg_size;
    let p_base = wave * 256u;
    let d0 = vec4<u32>(lane) + vec4<u32>(0u, 1u, 2u, 3u) * sg_size;
    let d1 = d0 + vec4<u32>(4u * sg_size);
    let q_base = b_off + op.p0 + qh * 256u;
    let q0 = load_state4(q_base, d0);
    var q1 = vec4<f32>(0.0);
    if (sg_size == 32u) { q1 = load_state4(q_base, d1); }

    let kv_base = op.p2 + kvh * 256u;
    let scaling = inverseSqrt(256.0);
    for (var tile = 0u; tile < seq_b; tile += n_waves) {
        let t = tile + wave;
        if (t < seq_b) {
            let k_base = kv_base + t * 512u;
            // A workgroup store keeps each multiply rounded before the adds.
            store_attn_products(p_base, d0, q0 * load_kv4(k_base, d0));
            if (sg_size == 32u) {
                store_attn_products(p_base, d1, q1 * load_kv4(k_base, d1));
            }
        }
        workgroupBarrier();
        if (t < seq_b) {
            let p = p_base + lane;
            var sum = (attn_products[p] + attn_products[p + 128u])
                    + (attn_products[p + 64u] + attn_products[p + 192u]);
            if (sg_size == 32u) {
                sum += (attn_products[p + 32u] + attn_products[p + 160u])
                     + (attn_products[p + 96u] + attn_products[p + 224u]);
            } else {
                sum += subgroupShuffleXor(sum, 32u);
            }
            sum += subgroupShuffleXor(sum, 16u);
            sum += subgroupShuffleXor(sum, 8u);
            sum += subgroupShuffleXor(sum, 4u);
            sum += subgroupShuffleXor(sum, 2u);
            sum += subgroupShuffleXor(sum, 1u);
            if (lane == 0u) { attn_scores[t] = sum * scaling; }
        }
        workgroupBarrier();
    }

    let d = lid.x;
    var max_s: f32 = -1e30;
    var sum_exp: f32 = 0.0;
    var out_d: f32 = 0.0;
    for (var t = 0u; t < seq_b; t += 1u) {
        let score = attn_scores[t];
        let new_max = max(max_s, score);
        let alpha = exp(max_s - new_max);
        let beta = exp(score - new_max);
        let v_off = kv_base + 262144u + t * 512u + d;
        out_d = out_d * alpha + beta * kv_cache[v_off];
        sum_exp = sum_exp * alpha + beta;
        max_s = new_max;
    }
    let gate_val = state[b_off + op.p1 + qh * 512u + 256u + d];
    state[b_off + op.p4 + qh * 256u + d] = (out_d / max(sum_exp, 1e-12)) * sigmoid(gate_val);
}

// 10) router_topk_8: 1 x bs workgroups of 256 threads
@compute @workgroup_size(256, 1, 1)
fn router_topk_8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let b = wid.y;
    let b_off = b * BATCH_STRIDE;
    let val = state[b_off + op.p0 + tid];
    sm256[tid] = val;
    workgroupBarrier();

    var mx: f32 = val;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            sm256[tid] = max(sm256[tid], sm256[tid + s]);
        }
        workgroupBarrier();
    }
    mx = sm256[0];
    workgroupBarrier();

    let e_val = exp(val - mx);
    sm256[tid] = e_val;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            sm256[tid] += sm256[tid + s];
        }
        workgroupBarrier();
    }
    let prob = e_val / max(sm256[0], 1e-12);
    workgroupBarrier();

    sm256[tid] = prob;
    sm_idx[tid] = tid;
    workgroupBarrier();

    if (tid == 0u) {
        var top_sum: f32 = 0.0;
        for (var k = 0u; k < 8u; k += 1u) {
            var best_i = 0u;
            var best_p = -1.0;
            for (var j = 0u; j < 256u; j += 1u) {
                if (sm256[j] > best_p) {
                    best_p = sm256[j];
                    best_i = j;
                }
            }
            top8_idx[b * 8u + op.p2 + k] = best_i;
            state[b_off + op.p1 + k] = best_p;
            top_sum += best_p;
            sm256[best_i] = -2.0;
        }
        let inv_sum = 1.0 / max(top_sum, 1e-12);
        for (var k = 0u; k < 8u; k += 1u) {
            state[b_off + op.p1 + k] *= inv_sum;
        }
    }
}

// 11) swiglu_batch: p0=in_off, p1=out_off, p2=half_n (512), p3=stride_in (1024)
// dispatch((half_n+255)/256, n_batch, bs)
@compute @workgroup_size(256, 1, 1)
fn swiglu_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let b = gid.y;
    let batch_off = gid.z * BATCH_STRIDE;
    if (i < op.p2) {
        let g = state[batch_off + op.p0 + b * op.p3 + i];
        let u = state[batch_off + op.p0 + b * op.p3 + op.p2 + i];
        state[batch_off + op.p1 + b * op.p2 + i] = silu(g) * u;
    }
}

// 12) sh_swiglu: p0=gate_off, p1=up_off, p2=act_off, p3=n (512)
// dispatch(2, bs, 1)
@compute @workgroup_size(256, 1, 1)
fn sh_swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let b_off = gid.y * BATCH_STRIDE;
    if (i < op.p3) {
        state[b_off + op.p2 + i] = silu(state[b_off + op.p0 + i]) * state[b_off + op.p1 + i];
    }
}

// 13) sh_scale: p0=sh_out_off, p1=sh_g_logit_off, p2=n (2048)
// dispatch(8, bs, 1)
@compute @workgroup_size(256, 1, 1)
fn sh_scale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let b_off = gid.y * BATCH_STRIDE;
    if (i < op.p2) {
        state[b_off + op.p0 + i] *= sigmoid(state[b_off + op.p1]);
    }
}

// 14) MTP input norms: one RMS over embedding [2048], one over the complete
// pre-mixer residual [4*2048]. p6 selects the first source lane of the target batch.
@compute @workgroup_size(256, 1, 1)
fn mtp_pre_fc(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let b_off = wid.y * BATCH_STRIDE;
    let is_embedding = wid.x == 0u;
    let n = select(8192u, 2048u, is_embedding);
    let src = select(b_off + op.p3 + op.p6 * BATCH_STRIDE, b_off + op.p0, is_embedding);
    let dst = b_off + select(op.p5, op.p1, is_embedding);
    let weights = select(op.p4, op.p2, is_embedding);

    var ss: f32 = 0.0;
    for (var i = tid; i < n; i += 256u) {
        let v = state[src + i];
        ss += v * v;
    }
    sm256[tid] = ss;
    workgroupBarrier();
    if (tid < 128u) { sm256[tid] += sm256[tid + 128u]; } workgroupBarrier();
    if (tid < 64u)  { sm256[tid] += sm256[tid + 64u]; }  workgroupBarrier();
    if (tid < 32u)  { sm256[tid] += sm256[tid + 32u]; }  workgroupBarrier();
    if (tid < 16u)  { sm256[tid] += sm256[tid + 16u]; }  workgroupBarrier();
    if (tid < 8u)   { sm256[tid] += sm256[tid + 8u]; }   workgroupBarrier();
    if (tid < 4u)   { sm256[tid] += sm256[tid + 4u]; }   workgroupBarrier();
    if (tid < 2u)   { sm256[tid] += sm256[tid + 2u]; }   workgroupBarrier();
    let inv = inverseSqrt((sm256[0] + sm256[1]) / f32(n) + 1e-6);
    for (var i = tid; i < n; i += 256u) {
        state[dst + i] = state[src + i] * inv * (1.0 + read_fp_f32(weights + i));
    }
}
