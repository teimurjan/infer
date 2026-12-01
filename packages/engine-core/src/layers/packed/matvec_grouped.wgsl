// output[column] = bias[column] + sum over groups g of scale[column][g] * sum over k in g of input[k] * level[column][k],
// for one input row: the matrix-vector product of a word step. The weights are 4-bit with one float16 scale per 32 values,
// so 16 bytes (one vec4<u32>) hold exactly one group. 64 invocations share one output column: each reads whole groups,
// neighbors read neighbor bytes, and the 64 partial sums are added in workgroup memory.
// linear_grouped.wgsl is the kernel for more rows.

// The sizes of this layer. Rust writes them once, before the dispatch.
struct Shape {
    // Input rows. Always 1 for this kernel.
    rows: u32,
    // Values in the input row, a multiple of 32.
    in_features: u32,
    // Values in the output row.
    out_features: u32,
    // Bits per packed weight. Always 4 for this kernel.
    bits: u32,
    // u32 words in one packed weight row: in_features / 8.
    row_words: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The input row, 4 values per vec4: [in_features / 4].
@group(0) @binding(1) var<storage, read> input: array<vec4<f32>>;
// The packed weights, one group of 32 values per vec4<u32>: [out_features][in_features / 32].
@group(0) @binding(2) var<storage, read> weight: array<vec4<u32>>;
// The float16 scales, [out_features][in_features / 32], two per word, the even one in the low 16 bits.
@group(0) @binding(3) var<storage, read> scale: array<u32>;
// One bias per output column.
@group(0) @binding(4) var<storage, read> bias: array<f32>;
// The output row: [out_features].
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

// Invocations that share one output column. Rust's LANES in packed/matvec.rs must match.
const LANES: u32 = 64u;
// Output columns per workgroup: 256 invocations / 64. Rust's COLUMNS in packed/matvec.rs must match.
const COLUMNS: u32 = 4u;
// The partial sums of the 256 invocations.
var<workgroup> partial: array<f32, 256>;

// The dot product of the 8 values of one packed word with 8 input values, x0 and x1.
fn word_dot(word: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    // bitcast makes the word signed, so extractBits copies the top bit of each 4-bit field upward: 0b1111 is -1.
    let bits = bitcast<i32>(word);
    // Value i of the word sits at bits 4i to 4i + 3, as python/group_quant.py packs it.
    let low = vec4<f32>(f32(extractBits(bits, 0u, 4u)), f32(extractBits(bits, 4u, 4u)), f32(extractBits(bits, 8u, 4u)), f32(extractBits(bits, 12u, 4u)));
    let high = vec4<f32>(f32(extractBits(bits, 16u, 4u)), f32(extractBits(bits, 20u, 4u)), f32(extractBits(bits, 24u, 4u)), f32(extractBits(bits, 28u, 4u)));
    return dot(low, x0) + dot(high, x1);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    // Which of the 4 columns of this workgroup, and which of its 64 lanes.
    let lane = local % LANES;
    let column = workgroup.x * COLUMNS + local / LANES;
    // Groups of 32 values in one row.
    let groups = shape.row_words / 4u;
    var sum = 0.0;
    // The last workgroup can hold columns past the end. They add nothing, but still take part in the barriers below.
    if (column < shape.out_features) {
        // Lane l takes groups l, l + 64, l + 128, and so on.
        for (var group = lane; group < groups; group += LANES) {
            let place = column * groups + group;
            let words = weight[place];
            // The first of the 8 input vec4s of this group.
            let x = group * 8u;
            let group_sum = word_dot(words.x, input[x], input[x + 1u]) + word_dot(words.y, input[x + 2u], input[x + 3u])
                + word_dot(words.z, input[x + 4u], input[x + 5u]) + word_dot(words.w, input[x + 6u], input[x + 7u]);
            // The scale of this group. unpack2x16float gives the low half first.
            sum += group_sum * unpack2x16float(scale[place / 2u])[place % 2u];
        }
    }
    partial[local] = sum;
    // Halve the partial sums of each column until one is left: 64, 32, ..., 1.
    for (var step = LANES / 2u; step > 0u; step /= 2u) {
        // Wait until every lane wrote its sum of the last round.
        workgroupBarrier();
        if (lane < step) {
            partial[local] += partial[local + step];
        }
    }
    // Lane 0 wrote the total itself in the last round, so it needs no barrier to read it.
    if (lane == 0u && column < shape.out_features) {
        output[column] = partial[local] + bias[column];
    }
}
