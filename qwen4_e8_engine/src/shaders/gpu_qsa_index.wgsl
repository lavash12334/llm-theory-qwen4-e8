// Text-only QSA index. KV payload is separate: these kernels read the compact
// index in VRAM, never the full-resolution attention cache in system RAM.
struct IndexOp {
    pos: u32, projection: u32, q_norm: u32, k_norm: u32,
    ring_base: u32, key_base: u32, score_stride: u32, list_stride: u32,
    lists: u32, src: u32, dst: u32, pad: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> norms: array<u32>;
@group(0) @binding(2) var<storage, read_write> raw_ring: array<f32>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> candidates: array<u32>;
@group(0) @binding(6) var<uniform> op: IndexOp;

const DIM: u32 = 128u;
const HEADS: u32 = 4u;
const GROUP: u32 = 4u;
const RING: u32 = 19u; // Three open rows + up to sixteen new prefill lanes.
const BATCH_STRIDE: u32 = 128000u;
const KEY_WORDS: u32 = 34u; // 128 int8s, then four fp16 scales.
const SCORE_TILE: u32 = 8u;
const SORT_TILE: u32 = 1024u;
const TOP: u32 = 512u;
const INVALID: u32 = 0xffffffffu;

fn raw_offset(pos: u32) -> u32 {
    return op.ring_base + (pos % RING) * DIM;
}

// Run after the existing 640x2048 Q8 projection. Stage all lanes before
// pooling; a closing group may read committed rows or earlier verifier lanes.
@compute @workgroup_size(128)
fn qsa_stage_raw(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    raw_ring[raw_offset(op.pos + wid.y) + d] = state[wid.y * BATCH_STRIDE + op.projection + HEADS * DIM + d];
}

var<workgroup> norm: array<f32, 128>;
var<workgroup> vector: array<f32, 128>;
var<workgroup> scales: array<f32, 4>;

fn fp16(i: u32) -> f32 {
    return unpack2x16float(norms[i >> 1u])[i & 1u];
}

@compute @workgroup_size(128)
fn qsa_prepare(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    var pos = op.pos + wid.y;
    let is_key = wid.x == HEADS;
    let q_offset = wid.y * BATCH_STRIDE + op.projection + wid.x * DIM + d;
    var raw: f32;
    if (is_key) {
        if ((pos + 1u) % GROUP != 0u) { return; }
        pos -= GROUP - 1u;
        // Pool raw K before normalization, using RoPE at the first row.
        raw = 0.25 * (raw_ring[raw_offset(pos) + d] + raw_ring[raw_offset(pos + 1u) + d]
                    + raw_ring[raw_offset(pos + 2u) + d] + raw_ring[raw_offset(pos + 3u) + d]);
    } else {
        raw = state[q_offset];
    }

    norm[d] = raw * raw;
    workgroupBarrier();
    for (var step = 64u; step >= 2u; step /= 2u) {
        if (d < step) { norm[d] += norm[d + step]; }
        workgroupBarrier();
    }
    let x = raw * inverseSqrt((norm[0] + norm[1]) / 128.0 + 1e-6)
        * (1.0 + fp16(select(op.q_norm, op.k_norm, is_key) + d));
    vector[d] = x;
    workgroupBarrier();

    // Text shares main-attention RoPE: 64 rotary dimensions, half-split.
    var rot = x;
    if (d < 64u) {
        let angle = f32(pos) * (1.0 / pow(10000000.0, f32(d & 31u) / 32.0));
        if (d < 32u) {
            rot = x * cos(angle) - vector[d + 32u] * sin(angle);
        } else {
            rot = x * cos(angle) + vector[d - 32u] * sin(angle);
        }
    }
    if (!is_key) {
        state[q_offset] = rot;
        return;
    }

    workgroupBarrier();
    vector[d] = rot;
    workgroupBarrier();
    if (d < 4u) {
        var amax = 0.0;
        for (var i = 0u; i < 32u; i++) { amax = max(amax, abs(vector[32u * d + i])); }
        scales[d] = amax / 127.0;
    }
    workgroupBarrier();
    let dst = op.key_base + (pos / GROUP) * KEY_WORDS;
    if (d < 32u) {
        let i = 4u * d;
        let scale = scales[d >> 3u];
        let q = vec4<f32>(vector[i], vector[i + 1u], vector[i + 2u], vector[i + 3u]) / select(scale, 1.0, scale == 0.0);
        let rounded = sign(q) * min(vec4<f32>(127.0), floor(abs(q) + vec4<f32>(0.5)));
        keys[dst + d] = pack4xI8(vec4<i32>(rounded));
    }
    if (d < 2u) {
        keys[dst + 32u + d] = pack2x16float(vec2<f32>(scales[d * 2u], scales[d * 2u + 1u]));
    }
}

fn q4(base: u32, word: u32) -> vec4<f32> {
    let j = base + 4u * word;
    return vec4<f32>(state[j], state[j + 1u], state[j + 2u], state[j + 3u]);
}

fn key4(base: u32, word: u32) -> vec4<f32> {
    let scales = unpack2x16float(keys[base + 32u + (word >> 4u)]);
    return vec4<f32>(unpack4xI8(keys[base + word])) * scales[(word >> 3u) & 1u];
}

fn visible_groups(lane: u32) -> u32 {
    return (op.pos + lane + 1u) / GROUP;
}

@compute @workgroup_size(128)
fn qsa_score(
    @builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32,
    @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) sg_size: u32,
) {
    let query = wid.y * BATCH_STRIDE + op.projection;
    let score_base = wid.y * op.score_stride;
    let first = wid.x * SCORE_TILE;
    let last = min(first + SCORE_TILE, visible_groups(wid.y));
    for (var g = first + d / sg_size; g < last; g += 128u / sg_size) {
        let key = op.key_base + g * KEY_WORDS;
        var acc = vec4<f32>(0.0);
        for (var w = lane; w < DIM / 4u; w += sg_size) {
            let k = key4(key, w);
            acc += vec4<f32>(dot(q4(query, w), k), dot(q4(query + DIM, w), k),
                            dot(q4(query + 2u * DIM, w), k), dot(q4(query + 3u * DIM, w), k));
        }
        let sum = vec4<f32>(subgroupAdd(acc.x), subgroupAdd(acc.y), subgroupAdd(acc.z), subgroupAdd(acc.w));
        let s = dot(max(sum, vec4<f32>(0.0)), vec4<f32>(1.0)) * 0.08838834764831845;
        if (lane == 0u) { scores[score_base + g] = s; }
    }
}

struct Pick { group_id: u32, score: f32 };

fn precedes(a: Pick, b: Pick) -> bool {
    // Invalid (future/padding) is after every real group, including score 0.
    if (a.group_id == INVALID) { return false; }
    return b.group_id == INVALID || a.score > b.score || (a.score == b.score && a.group_id < b.group_id);
}

var<workgroup> tile: array<Pick, 1024>;

@compute @workgroup_size(256)
fn qsa_sort_tiles(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let score_base = wid.y * op.score_stride;
    for (var i = d; i < SORT_TILE; i += 256u) {
        let group_id = wid.x * SORT_TILE + i;
        if (group_id < visible_groups(wid.y)) {
            tile[i] = Pick(group_id, scores[score_base + group_id]);
        } else {
            tile[i] = Pick(INVALID, 0.0);
        }
    }
    workgroupBarrier();
    for (var span = 2u; span <= SORT_TILE; span *= 2u) {
        for (var step = span / 2u; step > 0u; step /= 2u) {
            for (var i = d; i < SORT_TILE / 2u; i += 256u) {
                let a = (i / step) * (2u * step) + i % step;
                let b = a + step;
                let x = tile[a];
                let y = tile[b];
                if (select(precedes(x, y), precedes(y, x), (a & span) == 0u)) {
                    tile[a] = y;
                    tile[b] = x;
                }
            }
            workgroupBarrier();
        }
    }
    let dst = op.dst + wid.y * op.list_stride + wid.x * TOP;
    for (var i = d; i < TOP; i += 256u) { candidates[dst + i] = tile[i].group_id; }
}

fn read_pick(base: u32, i: u32, score_base: u32) -> Pick {
    let group_id = candidates[base + i];
    if (group_id == INVALID) { return Pick(INVALID, 0.0); }
    return Pick(group_id, scores[score_base + group_id]);
}

// Merge the sorted prefixes in pairs, keeping only their best 512. A group's
// prefix cannot improve by discarding any candidate above it in its own list.
@compute @workgroup_size(256)
fn qsa_merge_top(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let lane_base = wid.y * op.list_stride;
    let score_base = wid.y * op.score_stride;
    let a = op.src + lane_base + 2u * wid.x * TOP;
    let b = a + TOP;
    let dst = op.dst + lane_base + wid.x * TOP;
    for (var rank = d; rank < TOP; rank += 256u) {
        if (2u * wid.x + 1u >= op.lists) {
            candidates[dst + rank] = candidates[a + rank];
        } else {
            // Find the co-rank: how many of the first `rank` belong to A.
            var lo = 0u;
            var hi = rank;
            while (lo < hi) {
                let mid = (lo + hi) / 2u;
                if (precedes(read_pick(a, mid, score_base), read_pick(b, rank - mid - 1u, score_base))) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            let x = read_pick(a, lo, score_base);
            let y = read_pick(b, rank - lo, score_base);
            candidates[dst + rank] = select(x.group_id, y.group_id, precedes(y, x));
        }
    }
}
