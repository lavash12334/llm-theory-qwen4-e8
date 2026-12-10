// Convert the score-ranked top-k to the existing GQA slot-list ABI. The
// pool stores all 4096 resident rows in logical order, not in score order.
struct MapOp {
    q: u32, gate: u32, slot_base: u32, pos: u32,
    out: u32, selection_base: u32, list_stride: u32, pad: u32,
};
@group(0) @binding(0) var<storage, read> candidates: array<u32>;
@group(0) @binding(1) var<storage, read_write> slots: array<u32>;
@group(0) @binding(2) var<uniform> op: MapOp;

const GROUP: u32 = 4u;
const TOP: u32 = 512u;
const MAP_WORDS: u32 = GROUP * TOP + GROUP;
const MASK_WORDS: u32 = 32u; // 4096 / 4 groups, 32 bits per word.
const THREADS: u32 = 128u;
var<workgroup> picked: array<atomic<u32>, MASK_WORDS>;

@compute @workgroup_size(THREADS)
fn qsa_resident_map(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let visible = op.pos + wid.y + 1u;
    let groups = visible / GROUP;
    let map = wid.y * MAP_WORDS;
    // A batch can straddle 2052. The shorter lanes see their whole causal
    // prefix, irrespective of the other lanes' top-k or any old scratch data.
    if (groups <= TOP) {
        if (d == 0u) { slots[map] = (wid.y << 16u) | visible; }
        for (var i = d; i < visible; i += THREADS) { slots[map + 1u + i] = op.slot_base + i; }
        return;
    }

    if (d < MASK_WORDS) { atomicStore(&picked[d], 0u); }
    workgroupBarrier();
    let selection = op.selection_base + wid.y * op.list_stride;
    for (var i = d; i < TOP; i += THREADS) {
        let group_id = candidates[selection + i];
        if (group_id < groups) { atomicOr(&picked[group_id >> 5u], 1u << (group_id & 31u)); }
    }
    workgroupBarrier();
    if (d < MASK_WORDS) {
        // Bucket prefix lengths, then increasing bit order within the bucket.
        var rank = 0u;
        for (var i = 0u; i < d; i++) { rank += countOneBits(atomicLoad(&picked[i])); }
        var bits = atomicLoad(&picked[d]);
        while (bits != 0u) {
            let start = ((d << 5u) + firstTrailingBit(bits)) * GROUP;
            for (var k = 0u; k < GROUP; k++) {
                slots[map + 1u + rank * GROUP + k] = op.slot_base + start + k;
            }
            rank++;
            bits &= bits - 1u;
        }
    }
    if (d == 0u) {
        let tail = visible % GROUP;
        slots[map] = (wid.y << 16u) | (TOP * GROUP + tail);
        for (var i = 0u; i < tail; i++) { slots[map + 1u + TOP * GROUP + i] = op.slot_base + groups * GROUP + i; }
    }
}
