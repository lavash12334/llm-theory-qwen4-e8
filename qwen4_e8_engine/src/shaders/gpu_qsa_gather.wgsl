// Each upload record is one destination slot followed by exactly one selected
// Q8 KV row. The host deduplicates across verifier lanes and sends only misses.
const ROW_WORDS: u32 = 272u;
@group(0) @binding(0) var<storage, read> upload: array<u32>;
@group(0) @binding(1) var<storage, read_write> hot: array<u32>;

@compute @workgroup_size(128)
fn qsa_scatter_misses(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let record = wid.x * (1u + ROW_WORDS);
    let slot = upload[record] * ROW_WORDS;
    for (var w = d; w < ROW_WORDS; w += 128u) { hot[slot + w] = upload[record + 1u + w]; }
}
