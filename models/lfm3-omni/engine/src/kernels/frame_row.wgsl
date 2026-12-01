// The next input of the language model after a speech frame: the sum of the rows of its 12 codes in the packed
// codebook_embedding, output[c] = sum over k of level[rows[k]][c] * scale[rows[k]][group of c]. The table is in the format
// of python/group_quant.py, as token_rows.wgsl reads it: one row of packed integers per code, `groups` float16 scales per row.

// The sizes. Rust writes them once.
struct Shape {
    // Values in one row, 2048 in LFM3.
    width: u32,
    // Rows to add, 12 in LFM3.
    count: u32,
    // Bits per packed value: 4 or 8.
    bits: u32,
    // u32 words in one packed row.
    row_words: u32,
    // Scales per row.
    groups: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The table rows to add: codebook x 2017 + code. The CPU writes them before each frame.
@group(0) @binding(1) var<storage, read> rows: array<u32>;
// The packed rows of the whole table: [rows][row_words].
@group(0) @binding(2) var<storage, read> words: array<u32>;
// The float16 scales, [rows][groups], two per word, the even one in the low 16 bits.
@group(0) @binding(3) var<storage, read> scale: array<u32>;
// The sum: [width].
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation writes one column of the sum, adding the rows in codebook order.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let column = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (column >= shape.width) {
        return;
    }
    // The bit where this column starts inside a packed row, and the place of its scale inside the scales of a row.
    let first_bit = column * shape.bits;
    let group = column / (shape.width / shape.groups);
    var sum = 0.0;
    for (var k = 0u; k < shape.count; k++) {
        let row = rows[k];
        // A signed word, so extractBits copies the top bit of the field upward: 0b1111 is -1.
        let word = bitcast<i32>(words[row * shape.row_words + first_bit / 32u]);
        let level = extractBits(word, first_bit % 32u, shape.bits);
        // unpack2x16float gives the low half first.
        let place = row * shape.groups + group;
        sum += f32(level) * unpack2x16float(scale[place / 2u])[place % 2u];
    }
    output[column] = sum;
}
