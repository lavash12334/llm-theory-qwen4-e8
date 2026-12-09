// Opt-in dense attention using the paged layout in gpu_runner/paged_kv.rs.
// [page][layer][token][K0 V0 K1 V1]; per vector: 64 packed int8 words,
// then four words of fp16 scale pairs. One positive scale per 32 values.
struct LayerOp {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> fp_weights: array<u32>;
@group(0) @binding(2) var<storage, read_write> pages: array<u32>;
@group(0) @binding(5) var<uniform> op: LayerOp;

override PAGE_WORDS: u32;
override QSA_WRITE: bool = false;
override QSA_Q4: bool = false;
const PAGE_TOKENS: u32 = 64u;
const VECTOR_WORDS: u32 = 68u;
const ROW_WORDS: u32 = 4u * VECTOR_WORDS;
const BATCH_STRIDE: u32 = 128000u;
const KV_ONLY: u32 = 0xffffffffu;

fn row_base(layer: u32, pos: u32) -> u32 {
    return (pos / PAGE_TOKENS) * PAGE_WORDS + layer + (pos % PAGE_TOKENS) * ROW_WORDS;
}

fn fp16(idx: u32) -> f32 {
    let pair = unpack2x16float(fp_weights[idx >> 1u]);
    return pair[idx & 1u];
}

var<workgroup> norm: array<f32, 256>;
var<workgroup> key: array<f32, 256>;
var<workgroup> scales: array<f32, 16>;

fn kv_input(plane: u32, d: u32, value_base: u32) -> f32 {
    if (plane == 0u) { return key[d]; }
    return state[value_base + d];
}

// Same RMSNorm and partial RoPE as full_attn_qk_rope. Store only rotated K
// and raw V as Q8_0; Q stays f32. Dispatch 18 x B, or 2 x B in MTP cache-only.
@compute @workgroup_size(256)
fn paged_q8_qk_rope(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x + select(0u, 16u, op.p0 == KV_ONLY);
    let b_off = wid.y * BATCH_STRIDE;
    let pos = op.p6 + wid.y;
    let d = lid.x;
    let is_k = h >= 16u;
    let nw = fp16(select(op.p3, op.p4, is_k) + d);
    var raw: f32;
    if (is_k) {
        raw = state[b_off + op.p1 + (h - 16u) * 256u + d];
    } else {
        raw = state[b_off + op.p0 + h * 512u + d];
    }

    norm[d] = raw * raw;
    workgroupBarrier();
    if (d < 128u) { norm[d] += norm[d + 128u]; } workgroupBarrier();
    if (d < 64u)  { norm[d] += norm[d + 64u];  } workgroupBarrier();
    if (d < 32u)  { norm[d] += norm[d + 32u];  } workgroupBarrier();
    if (d < 16u)  { norm[d] += norm[d + 16u];  } workgroupBarrier();
    if (d < 8u)   { norm[d] += norm[d + 8u];   } workgroupBarrier();
    if (d < 4u)   { norm[d] += norm[d + 4u];   } workgroupBarrier();
    if (d < 2u)   { norm[d] += norm[d + 2u];   } workgroupBarrier();

    let inv = inverseSqrt((norm[0] + norm[1]) / 256.0 + 1e-6);
    let normalized = raw * inv * (1.0 + nw);
    workgroupBarrier();
    norm[d] = normalized;
    workgroupBarrier();

    var rot = normalized;
    if (d < 64u) {
        let angle = f32(pos) * (1.0 / pow(10000000.0, f32(2u * (d & 31u)) / 64.0));
        if (d < 32u) {
            rot = norm[d] * cos(angle) - norm[d + 32u] * sin(angle);
        } else {
            rot = norm[d] * cos(angle) + norm[d - 32u] * sin(angle);
        }
    }

    if (!is_k) {
        state[b_off + op.p7 + h * 256u + d] = rot;
        return;
    }

    let kh = h - 16u;
    // QSA captures a bounded batch; RoPE still uses the logical position.
    let dst = select(row_base(op.p5, pos), wid.y * ROW_WORDS, QSA_WRITE) + kh * (2u * VECTOR_WORDS);
    let value_base = b_off + op.p2 + kh * 256u;
    key[d] = rot;
    workgroupBarrier();
    if (d < 16u) {
        let plane = d >> 3u;
        let first = (d & 7u) * 32u;
        if (QSA_Q4) {
            // Q4_0 uses the signed largest-magnitude value divided by -8.
            // Keep expanded quants in the same GPU layout as normal Q8 KV.
            var peak = 0.0;
            for (var i = 0u; i < 32u; i++) {
                let v = kv_input(plane, first + i, value_base);
                if (abs(v) > abs(peak)) { peak = v; }
            }
            scales[d] = peak / -8.0;
        } else {
            var amax = 0.0;
            for (var i = 0u; i < 32u; i++) {
                amax = max(amax, abs(kv_input(plane, first + i, value_base)));
            }
            scales[d] = amax / 127.0;
        }
    }
    workgroupBarrier();
    if (d < 128u) {
        let plane = d >> 6u;
        let word = d & 63u;
        let first = word * 4u;
        let scale = scales[d >> 3u];
        let x = vec4<f32>(kv_input(plane, first, value_base), kv_input(plane, first + 1u, value_base),
                          kv_input(plane, first + 2u, value_base), kv_input(plane, first + 3u, value_base));
        var rounded: vec4<f32>;
        if (QSA_Q4) {
            let inv = select(1.0 / scale, 0.0, scale == 0.0);
            rounded = clamp(floor(x * inv + vec4<f32>(0.5)), vec4<f32>(-8.0), vec4<f32>(7.0));
        } else {
            let q = x / select(scale, 1.0, scale == 0.0);
            rounded = sign(q) * min(vec4<f32>(127.0), floor(abs(q) + vec4<f32>(0.5)));
        }
        pages[dst + plane * VECTOR_WORDS + word] = pack4xI8(vec4<i32>(rounded));
    }
    if (d < 8u) {
        let scale_off = (d >> 2u) * VECTOR_WORDS + 64u + (d & 3u);
        pages[dst + scale_off] = pack2x16float(vec2<f32>(scales[d * 2u], scales[d * 2u + 1u]));
    }
}

fn load_q8x4(base: u32, word: u32) -> vec4<f32> {
    let scale_pair = unpack2x16float(pages[base + 64u + (word >> 4u)]);
    return vec4<f32>(unpack4xI8(pages[base + word])) * scale_pair[(word >> 3u) & 1u];
}

fn load_f32x4(base: u32, word: u32) -> vec4<f32> {
    let i = base + word * 4u;
    return vec4<f32>(state[i], state[i + 1u], state[i + 2u], state[i + 3u]);
}

// MAX_DENSE_SEQ on the host guards this validation kernel; this is not QSA.
var<workgroup> scores: array<f32, 2048>;
var<workgroup> max_by_wave: array<f32, 256>;
var<workgroup> sum_by_wave: array<f32, 256>;

@compute @workgroup_size(256)
fn paged_q8_gqa(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let qh = wid.x;
    let b_off = wid.y * BATCH_STRIDE;
    let seq = op.p3 + wid.y; // Do not attend to later (including rejected) lanes.
    let kh_off = (qh >> 3u) * (2u * VECTOR_WORDS);
    let q_base = b_off + op.p0 + qh * 256u;
    let d = lid.x;
    let wave = d / sg_size;
    let n_waves = 256u / sg_size;
    let q0 = load_f32x4(q_base, lane);
    var q1 = vec4<f32>(0.0);
    if (sg_size == 32u) { q1 = load_f32x4(q_base, lane + 32u); }

    for (var t = wave; t < seq; t += n_waves) {
        let kb = row_base(op.p2, t) + kh_off;
        var product = dot(q0, load_q8x4(kb, lane));
        if (sg_size == 32u) {
            product += dot(q1, load_q8x4(kb, lane + 32u));
        } else if (sg_size < 32u) {
            for (var w = lane + sg_size; w < 64u; w += sg_size) {
                product += dot(load_f32x4(q_base, w), load_q8x4(kb, w));
            }
        }
        let score = subgroupAdd(product) * 0.0625;
        if (lane == 0u) { scores[t] = score; }
    }
    workgroupBarrier();

    var local_max = -1e30;
    for (var t = d; t < seq; t += 256u) { local_max = max(local_max, scores[t]); }
    let wave_max = subgroupMax(local_max);
    if (lane == 0u) { max_by_wave[wave] = wave_max; }
    workgroupBarrier();
    var max_score = max_by_wave[0];
    for (var w = 1u; w < n_waves; w++) { max_score = max(max_score, max_by_wave[w]); }

    var local_sum = 0.0;
    for (var t = d; t < seq; t += 256u) {
        let weight = exp(scores[t] - max_score);
        scores[t] = weight;
        local_sum += weight;
    }
    let wave_sum = subgroupAdd(local_sum);
    if (lane == 0u) { sum_by_wave[wave] = wave_sum; }
    workgroupBarrier();

    if (d < 64u) {
        var sum_exp = sum_by_wave[0];
        for (var w = 1u; w < n_waves; w++) { sum_exp += sum_by_wave[w]; }
        var v = vec4<f32>(0.0);
        for (var t = 0u; t < seq; t++) {
            let vb = row_base(op.p2, t) + kh_off + VECTOR_WORDS;
            v += scores[t] * load_q8x4(vb, d);
        }
        let g = load_f32x4(b_off + op.p1 + qh * 512u + 256u, d);
        let y = (v / max(sum_exp, 1e-12)) / (vec4<f32>(1.0) + exp(-g));
        let dst = b_off + op.p4 + qh * 256u + d * 4u;
        state[dst] = y.x;
        state[dst + 1u] = y.y;
        state[dst + 2u] = y.z;
        state[dst + 3u] = y.w;
    }
}
