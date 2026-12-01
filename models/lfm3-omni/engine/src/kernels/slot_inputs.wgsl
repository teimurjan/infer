// The input of the depth decoder, added in place to the projected hidden state [slots][width]: slot i gets the
// embedding of its code in table i, or the mask embedding while its code is hidden, as Lfm3OmniDepthDecoder.forward:
// depth_in + where(masked, mask_embedding, code_embeds). The tables are float32 (bits 0) or packed (code_tables.rs).

struct Shape {
    // Slots, one per codebook: 12.
    slots: u32,
    // Values in one slot: 1024.
    width: u32,
    // Codes in one table: 2017.
    codes: u32,
    // Bits per packed value: 4 or 8, or 0 for float32 tables.
    bits: u32,
    // u32 words in one table row.
    row_words: u32,
    // Scales per row of packed tables.
    groups: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The code of each slot, then 1 for each hidden slot and 0 for each known one: [2][slots]. The CPU writes it before each pass.
@group(0) @binding(1) var<storage, read> frame: array<u32>;
@group(0) @binding(2) var<storage, read> mask_embedding: array<f32>;
// The tables of all codebooks, [slots x codes][row_words]: packed words, or the bits of float32 values.
@group(0) @binding(3) var<storage, read> tables: array<u32>;
// The float16 scales of packed tables, [slots x codes][groups], two per word, the even one in the low 16 bits.
@group(0) @binding(4) var<storage, read> scale: array<u32>;
// The projected hidden state, changed in place: [slots][width].
@group(0) @binding(5) var<storage, read_write> slots: array<f32>;

// Value `column` of table row `row`.
fn table_value(row: u32, column: u32) -> f32 {
    if (shape.bits == 0u) {
        // bitcast keeps the 32 bits, so the u32 word is the float32 value again.
        return bitcast<f32>(tables[row * shape.row_words + column]);
    }
    // The bit where this value starts inside its packed row.
    let first_bit = column * shape.bits;
    // A signed word, so extractBits copies the top bit of the field upward: 0b1111 is -1.
    let level = extractBits(bitcast<i32>(tables[row * shape.row_words + first_bit / 32u]), first_bit % 32u, shape.bits);
    // The scale of the group of this column. unpack2x16float gives the low half first.
    let place = row * shape.groups + column / (shape.width / shape.groups);
    return f32(level) * unpack2x16float(scale[place / 2u])[place % 2u];
}

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation adds one value.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.slots * shape.width) {
        return;
    }
    let slot = index / shape.width;
    let value = index % shape.width;
    let code = frame[slot];
    if (frame[shape.slots + slot] == 1u) {
        slots[index] += mask_embedding[value];
    } else {
        slots[index] += table_value(slot * shape.codes + code, value);
    }
}
