// Standalone MTP experiment, never used by --serve. Cache rows contain the
// exact FP32 bits produced by the CPU embedding lookup, not lm_head weights.
override SHORTLIST_ROWS: u32 = 0u;
override STOP_A: u32;
override STOP_B: u32;
override EMBED_OFF: u32;
const CACHE_ROWS: u32 = 16u;
const HIDDEN: u32 = 2048u;
const HIT: u32 = 0u;
const MISS: u32 = 1u;
const STOP: u32 = 2u;

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> argmax_out: array<u32>;
@group(0) @binding(2) var<storage, read> cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

var<workgroup> cache_row: u32;

@compute @workgroup_size(256)
fn mtp_chain_gather(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x == 0u) {
        let raw = argmax_out[0];
        var id = raw;
        if (SHORTLIST_ROWS != 0u && raw >= SHORTLIST_ROWS) {
            id = select(STOP_B, STOP_A, raw == SHORTLIST_ROWS);
        }
        var row = CACHE_ROWS;
        var status = MISS;
        if (id == STOP_A || id == STOP_B) {
            status = STOP;
        } else {
            for (var i = 0u; i < CACHE_ROWS; i += 1u) {
                if (cache[i] == id) {
                    row = i;
                    status = HIT;
                    break;
                }
            }
        }
        result[0] = id;
        result[1] = status;
        cache_row = row;
    }
    workgroupBarrier();
    // This prototype still executes d3 into scratch on a stop or miss, using
    // the existing input. There is no valid d3 proposal unless status == HIT.
    if (cache_row < CACHE_ROWS) {
        for (var i = lid.x; i < HIDDEN; i += 256u) {
            state[EMBED_OFF + i] = bitcast<f32>(cache[CACHE_ROWS + cache_row * HIDDEN + i]);
        }
    }
}
