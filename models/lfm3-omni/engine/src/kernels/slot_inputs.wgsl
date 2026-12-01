// The input of the depth decoder, added in place to the projected hidden state [slots][width]: slot i gets the
// embedding of its code in table i, or the mask embedding while its code is hidden, as Lfm3OmniDepthDecoder.forward:
// depth_in + where(masked, mask_embedding, code_embeds).

struct Shape {
    // Slots, one per codebook: 12.
    slots: u32,
    // Values in one slot: 1024.
    width: u32,
    // Codes in one table: 2017.
    codes: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The code of each slot, then 1 for each hidden slot and 0 for each known one: [2][slots]. The CPU writes it before each pass.
@group(0) @binding(1) var<storage, read> frame: array<u32>;
@group(0) @binding(2) var<storage, read> mask_embedding: array<f32>;
// The tables of all codebooks: [slots][codes][width].
@group(0) @binding(3) var<storage, read> tables: array<f32>;
// The projected hidden state, changed in place: [slots][width].
@group(0) @binding(4) var<storage, read_write> slots: array<f32>;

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
        slots[index] += tables[(slot * shape.codes + code) * shape.width + value];
    }
}
