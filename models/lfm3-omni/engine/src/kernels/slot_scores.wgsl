// The scores of the depth decoder: scores[i][c] = sum over d of normed[i][d] * norm[i][d] * table[i][c][d], the tied
// output of each codebook, as Lfm3OmniCodebookEmbedding.logits: F.linear(embedding_norm(hidden), embedding.weight).
// `normed` is the RMSNorm of each slot with a weight of 1; the norm weight of each codebook is applied here.
// The tables are float32 (bits 0) or packed (code_tables.rs).

struct Shape {
    slots: u32,
    width: u32,
    codes: u32,
    // Bits per packed value: 4 or 8, or 0 for float32 tables.
    bits: u32,
    // u32 words in one table row.
    row_words: u32,
    // Scales per row of packed tables.
    groups: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The slots after the RMSNorm without weight: [slots][width].
@group(0) @binding(1) var<storage, read> normed: array<f32>;
// The norm weight of each codebook: [slots][width].
@group(0) @binding(2) var<storage, read> norms: array<f32>;
// The tables of all codebooks, [slots x codes][row_words]: packed words, or the bits of float32 values.
@group(0) @binding(3) var<storage, read> tables: array<u32>;
// The float16 scales of packed tables, [slots x codes][groups], two per word, the even one in the low 16 bits.
@group(0) @binding(4) var<storage, read> scale: array<u32>;
// The scores: [slots][codes].
@group(0) @binding(5) var<storage, read_write> scores: array<f32>;

// The input value `value` of slot `start / width`: weight * (x * scale), in the order of Lfm3RMSNorm.
fn input(start: u32, value: u32) -> f32 {
    return norms[start + value] * normed[start + value];
}

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation scores one code of one slot: one table row.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.slots * shape.codes) {
        return;
    }
    let slot = index / shape.codes;
    let row = index * shape.row_words;
    let start = slot * shape.width;
    var sum = 0.0;
    if (shape.bits == 0u) {
        for (var value = 0u; value < shape.width; value++) {
            // bitcast keeps the 32 bits, so the u32 word is the float32 value again.
            sum += input(start, value) * bitcast<f32>(tables[row + value]);
        }
    } else {
        // Values in one word, and words in one scale group. code_tables.rs checks that a group holds whole words.
        let per_word = 32u / shape.bits;
        let group_words = shape.width / shape.groups / per_word;
        for (var word = 0u; word < shape.row_words; word++) {
            // A signed word, so extractBits copies the top bit of each field upward: 0b1111 is -1.
            let packed = bitcast<i32>(tables[row + word]);
            // The scale of this word's group. unpack2x16float gives the low half first.
            let place = index * shape.groups + word / group_words;
            let group_scale = unpack2x16float(scale[place / 2u])[place % 2u];
            for (var part = 0u; part < per_word; part++) {
                let level = extractBits(packed, part * shape.bits, shape.bits);
                sum += input(start, word * per_word + part) * (f32(level) * group_scale);
            }
        }
    }
    scores[index] = sum;
}
