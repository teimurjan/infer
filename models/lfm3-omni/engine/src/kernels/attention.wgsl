// Causal attention of LFM3 with grouped keys and a sigmoid gate per head:
// out[t][h] = sigmoid(gate[t][h]) * sum over visible keys j of softmax_j(q[t][h] . k[j][h / group] * scale) * v[j][h / group].
// Without the gate (gated = 0) it is the attention of the LFM2 speech encoder, whose heads have 96 values.
// With causal = 0 every query sees every key: the bidirectional attention of the depth decoder over its 12 slots.
// Key j is visible to the query at position p if j <= p, and with a window w also p - j < w (the sliding layers).
// The keys go by in chunks of 128 with a running maximum and a running total (online softmax).

// The sizes. Rust writes them once, before the first run.
struct Shape {
    // Query tokens.
    rows: u32,
    // Query heads, 16.
    heads: u32,
    // Key and value heads, 4. Query head h uses key head h / (heads / kv_heads).
    kv_heads: u32,
    // 0: no window. Otherwise the number of keys that a query sees, its own included.
    window: u32,
    // 1 / sqrt(head_dim), as the bits of an f32.
    scale_bits: u32,
    // Values per head, at most 128: 128 in LFM3, 96 in its speech encoder.
    head_dim: u32,
    // 1: multiply each head by sigmoid(gate). 0: no gate, and `gate` is not read.
    gated: u32,
    // 1: a query sees only the keys at its position and before. 0: it sees every key.
    causal: u32,
}

// The sizes. "uniform" is a small read-only buffer that every invocation reads.
// Where this run starts. The CPU writes it before each run (memory.rs). Query row r is at position start + r,
// and keys 0 to keys - 1 exist: the earlier tokens and the new ones.
struct Step {
    start: u32,
    keys: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<uniform> step: Step;
// The queries after their norm and rotation: [rows][heads][head_dim].
@group(0) @binding(2) var<storage, read> query: array<f32>;
// The memory of keys, after their norm and rotation, by position: [capacity][kv_heads][head_dim].
@group(0) @binding(3) var<storage, read> key: array<f32>;
// The memory of values, by position: [capacity][kv_heads][head_dim].
@group(0) @binding(4) var<storage, read> value: array<f32>;
// gate_proj before the sigmoid: [rows][heads].
@group(0) @binding(5) var<storage, read> gate: array<f32>;
// The output: [rows][heads][head_dim], the input of o_proj.
@group(0) @binding(6) var<storage, read_write> output: array<f32>;

// Lanes per workgroup, and the most values per head. Lanes past head_dim score keys but own no output value.
const LANES: u32 = 128u;
// Keys per chunk: one per lane.
const CHUNK: u32 = 128u;
// The query of this workgroup, read once.
var<workgroup> query_row: array<f32, 128>;
// The scores of the chunk, and whether each key of the chunk is visible.
var<workgroup> scores: array<f32, 128>;
var<workgroup> visible: array<u32, 128>;
// exp(score - running maximum) of each key of the chunk, 0 for keys that are not visible.
var<workgroup> weights: array<f32, 128>;

// One workgroup per query row and head. Lane d < head_dim owns value d of the output.
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.x;
    let head = group.y;
    let kv_head = head / (shape.heads / shape.kv_heads);
    let position = step.start + row;
    let scale = bitcast<f32>(shape.scale_bits);
    // Copy the query row into workgroup memory, one value per lane. Lanes past head_dim hold 0.
    let owns_value = lane < shape.head_dim;
    query_row[lane] = select(0.0, query[(row * shape.heads + head) * shape.head_dim + min(lane, shape.head_dim - 1u)], owns_value);
    // The running maximum, total and weighted sum. All lanes keep the same maximum and total.
    var largest = -3.4e38;
    var total = 0.0;
    var sum = 0.0;
    // The loop count depends only on the key count of the step, the same for every lane, so every lane reaches every barrier.
    for (var start = 0u; start < step.keys; start += CHUNK) {
        // Wait until the query row is there, or the last chunk is done.
        workgroupBarrier();
        // Lane l scores key start + l, if it exists and is visible.
        let key_index = start + lane;
        var seen = key_index < step.keys && (shape.causal == 0u || key_index <= position);
        if (shape.window != 0u && seen) {
            seen = position - key_index < shape.window;
        }
        var score = 0.0;
        if (seen) {
            let base = (key_index * shape.kv_heads + kv_head) * shape.head_dim;
            for (var d = 0u; d < shape.head_dim; d++) {
                score += query_row[d] * key[base + d];
            }
            score *= scale;
        }
        scores[lane] = score;
        visible[lane] = select(0u, 1u, seen);
        workgroupBarrier();
        // The new maximum over the visible keys of the chunk.
        var new_largest = largest;
        for (var j = 0u; j < CHUNK; j++) {
            if (visible[j] == 1u) {
                new_largest = max(new_largest, scores[j]);
            }
        }
        // The weight of this lane's key. A key that is not visible weighs 0.
        weights[lane] = select(0.0, exp(score - new_largest), seen);
        // Moves the old total and sum to the new maximum. While nothing is visible yet, both are 0 and stay 0.
        let rescale = exp(largest - new_largest);
        largest = new_largest;
        workgroupBarrier();
        // Add the chunk to the total and to this lane's value of the sum.
        var chunk_total = 0.0;
        var chunk_sum = 0.0;
        for (var j = 0u; j < CHUNK; j++) {
            let weight = weights[j];
            if (weight != 0.0) {
                chunk_total += weight;
                // Lanes past head_dim read the last value of the head, and never write it below.
                chunk_sum += weight * value[((start + j) * shape.kv_heads + kv_head) * shape.head_dim + min(lane, shape.head_dim - 1u)];
            }
        }
        total = total * rescale + chunk_total;
        sum = sum * rescale + chunk_sum;
    }
    // Finish the softmax, then gate the head: torch.sigmoid(gate_proj(x)), or 1 without a gate.
    let gated = select(1.0, 1.0 / (1.0 + exp(-gate[row * shape.heads + head])), shape.gated == 1u);
    if (owns_value) {
        output[(row * shape.heads + head) * shape.head_dim + lane] = sum / total * gated;
    }
}
