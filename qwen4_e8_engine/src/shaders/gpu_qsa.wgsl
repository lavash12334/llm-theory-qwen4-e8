// Appended to gpu_paged_kv.wgsl for the shared Q8_0 format and QK packer.
// A list contains only causal, selected rows in ascending logical order.
const QSA_ROWS: u32 = 2051u;
const QSA_LIST_WORDS: u32 = QSA_ROWS + 1u;
override QSA_DENSE: bool = false; // the entire causal prefix is resident in logical order
override QSA_V_PREFETCH: bool = false;
@group(0) @binding(6) var<storage, read> selected_slots: array<u32>;
var<workgroup> qsa_scores: array<f32, 2051>;
var<workgroup> qsa_slot_pairs: array<u32, 1026>;

fn qsa_slot(map: u32, t: u32) -> u32 {
    if (QSA_DENSE) { return op.p2 + t; }
    if (QSA_V_PREFETCH) { return (qsa_slot_pairs[t >> 1u] >> ((t & 1u) * 16u)) & 0xffffu; }
    return selected_slots[map + 1u + t];
}

fn qsa_v_base(map: u32, t: u32, kh_off: u32) -> u32 {
    return qsa_slot(map, t) * ROW_WORDS + kh_off + VECTOR_WORDS;
}

@compute @workgroup_size(256)
fn qsa_gqa(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) d: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let qh = wid.x;
    let map = wid.y * QSA_LIST_WORDS;
    var token_lane = wid.y;
    var seq: u32;
    if (QSA_DENSE) { seq = op.p3 + wid.y + 1u; }
    else {
        // Sparse lanes may execute in cache-reuse order, with the original
        // logical position and the original ascending list of causal slots.
        let header = selected_slots[map];
        seq = header & 0xffffu;
        token_lane = header >> 16u;
    }
    if (QSA_V_PREFETCH && !QSA_DENSE) {
        // Cache the map so each K/V read can find its slot without a
        // dependent VRAM read. All physical slot numbers fit in 16 bits.
        for (var t = d * 2u; t < seq; t += 512u) {
            let lo = selected_slots[map + 1u + t];
            var hi = 0u;
            if (t + 1u < seq) { hi = selected_slots[map + 2u + t]; }
            qsa_slot_pairs[t >> 1u] = lo | (hi << 16u);
        }
        workgroupBarrier();
    }
    let b_off = token_lane * BATCH_STRIDE;
    let kh_off = (qh >> 3u) * (2u * VECTOR_WORDS);
    let q_base = b_off + op.p0 + qh * 256u;
    let wave = d / sg_size;
    let n_waves = 256u / sg_size;
    let q0 = load_f32x4(q_base, lane);
    var q1 = vec4<f32>(0.0);
    if (sg_size == 32u) { q1 = load_f32x4(q_base, lane + 32u); }

    for (var t = wave; t < seq; t += n_waves) {
        let kb = qsa_slot(map, t) * ROW_WORDS + kh_off;
        var product = dot(q0, load_q8x4(kb, lane));
        if (sg_size == 32u) {
            product += dot(q1, load_q8x4(kb, lane + 32u));
        } else if (sg_size < 32u) {
            for (var w = lane + sg_size; w < 64u; w += sg_size) {
                product += dot(load_f32x4(q_base, w), load_q8x4(kb, w));
            }
        }
        let score = subgroupAdd(product) * 0.0625;
        if (lane == 0u) { qsa_scores[t] = score; }
    }
    workgroupBarrier();

    var local_max = -1e30;
    for (var t = d; t < seq; t += 256u) { local_max = max(local_max, qsa_scores[t]); }
    let wave_max = subgroupMax(local_max);
    if (lane == 0u) { max_by_wave[wave] = wave_max; }
    workgroupBarrier();
    var max_score = max_by_wave[0];
    for (var w = 1u; w < n_waves; w++) { max_score = max(max_score, max_by_wave[w]); }

    var local_sum = 0.0;
    for (var t = d; t < seq; t += 256u) {
        let weight = exp(qsa_scores[t] - max_score);
        qsa_scores[t] = weight;
        local_sum += weight;
    }
    let wave_sum = subgroupAdd(local_sum);
    if (lane == 0u) { sum_by_wave[wave] = wave_sum; }
    workgroupBarrier();

    if (d < 64u) {
        var sum_exp = sum_by_wave[0];
        for (var w = 1u; w < n_waves; w++) { sum_exp += sum_by_wave[w]; }
        var v = vec4<f32>(0.0);
        var t = 0u;
        if (QSA_V_PREFETCH) {
            // Issue independent loads before the dependent FP32 adds, but
            // do not split or reassociate the ascending-row accumulation.
            for (; t + 3u < seq; t += 4u) {
                let v0 = load_q8x4(qsa_v_base(map, t, kh_off), d);
                let v1 = load_q8x4(qsa_v_base(map, t + 1u, kh_off), d);
                let v2 = load_q8x4(qsa_v_base(map, t + 2u, kh_off), d);
                let v3 = load_q8x4(qsa_v_base(map, t + 3u, kh_off), d);
                v += qsa_scores[t] * v0;
                v += qsa_scores[t + 1u] * v1;
                v += qsa_scores[t + 2u] * v2;
                v += qsa_scores[t + 3u] * v3;
            }
        }
        for (; t < seq; t++) {
            v += qsa_scores[t] * load_q8x4(qsa_v_base(map, t, kh_off), d);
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
