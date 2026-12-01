// The rows of the packed token table for the token ids of one run: output[t][c] = level[id_t][c] * scale[id_t][group of c].
// The table is in the format of python/group_quant.py: one row of packed integers per token, and `groups` float16 scales
// per row. The result is the same float32 value as PyTorch's rounded table, so the rows match exactly.

// The sizes. Rust writes them once, before the first run.
struct Shape {
    // Token ids in this run.
    rows: u32,
    // Values in one row, 2048 in LFM3.
    width: u32,
    // Bits per packed value: 4 or 8.
    bits: u32,
    // u32 words in one packed row.
    row_words: u32,
    // Scales per row.
    groups: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The token ids of this run. The CPU writes them before each run.
@group(0) @binding(1) var<storage, read> ids: array<u32>;
// The packed rows of the whole table: [tokens][row_words].
@group(0) @binding(2) var<storage, read> words: array<u32>;
// The float16 scales, [tokens][groups], two per word, the even one in the low 16 bits.
@group(0) @binding(3) var<storage, read> scale: array<u32>;
// The token rows: [rows][width].
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation writes one value: row t, column c.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.rows * shape.width) {
        return;
    }
    let column = index % shape.width;
    let token = ids[index / shape.width];
    // The bit where this value starts inside its packed row.
    let first_bit = column * shape.bits;
    // bitcast keeps the bits and makes the word signed, so extractBits copies the top bit of the field upward: 0b1111 is -1.
    let word = bitcast<i32>(words[token * shape.row_words + first_bit / 32u]);
    let level = extractBits(word, first_bit % 32u, shape.bits);
    // The scale of the group of this column. unpack2x16float gives the low half first.
    let place = token * shape.groups + column / (shape.width / shape.groups);
    let group_scale = unpack2x16float(scale[place / 2u])[place % 2u];
    output[index] = f32(level) * group_scale;
}
