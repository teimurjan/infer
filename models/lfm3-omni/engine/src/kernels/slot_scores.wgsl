// The scores of the depth decoder: scores[i][c] = sum over d of normed[i][d] * norm[i][d] * table[i][c][d], the tied
// output of each codebook, as Lfm3OmniCodebookEmbedding.logits: F.linear(embedding_norm(hidden), embedding.weight).
// `normed` is the RMSNorm of each slot with a weight of 1; the norm weight of each codebook is applied here.

struct Shape {
    slots: u32,
    width: u32,
    codes: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The slots after the RMSNorm without weight: [slots][width].
@group(0) @binding(1) var<storage, read> normed: array<f32>;
// The norm weight of each codebook: [slots][width].
@group(0) @binding(2) var<storage, read> norms: array<f32>;
// The tables of all codebooks: [slots][codes][width].
@group(0) @binding(3) var<storage, read> tables: array<f32>;
// The scores: [slots][codes].
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation scores one code of one slot.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.slots * shape.codes) {
        return;
    }
    let slot = index / shape.codes;
    let row = index * shape.width;
    let start = slot * shape.width;
    var sum = 0.0;
    for (var value = 0u; value < shape.width; value++) {
        // weight * (x * scale), in the order of Lfm3RMSNorm, then the product with the table row.
        sum += norms[start + value] * normed[start + value] * tables[row + value];
    }
    scores[index] = sum;
}
