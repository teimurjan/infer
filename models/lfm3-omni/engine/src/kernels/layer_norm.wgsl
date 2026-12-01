// out[r][c] = (x[r][c] - mean) / sqrt(variance + eps) * weight[c] + bias[c], one row at a time, as nn.LayerNorm.
// The mean and the variance are over the values of one row.

struct Shape {
    // Rows, one per token.
    rows: u32,
    // Values in one row.
    width: u32,
    // eps, as the bits of an f32.
    eps_bits: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The input rows: [rows][width].
@group(0) @binding(1) var<storage, read> input: array<f32>;
// One scale and one shift per value of a row.
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
// The output rows, in the same layout as the input.
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's LANES in layer_norm.rs must match.
const LANES: u32 = 256u;
// The partial sums of the lanes.
var<workgroup> partial: array<f32, 256>;

// The sum over the lanes of `value`, the same in every lane after the call. Every lane must call it.
fn workgroup_sum(lane: u32, value: f32) -> f32 {
    partial[lane] = value;
    // Halve the number of partial sums until one is left: 256, 128, ..., 1.
    for (var step = LANES / 2u; step > 0u; step /= 2u) {
        workgroupBarrier();
        if (lane < step) {
            partial[lane] += partial[lane + step];
        }
    }
    workgroupBarrier();
    let total = partial[0];
    // Wait until every lane read the total, so the next call can write `partial` again.
    workgroupBarrier();
    return total;
}

// One workgroup per row.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = group.x * shape.width;
    // The mean of the row.
    var sum = 0.0;
    for (var column = lane; column < shape.width; column += LANES) {
        sum += input[start + column];
    }
    let mean = workgroup_sum(lane, sum) / f32(shape.width);
    // The variance of the row, from the mean, as torch computes it (the biased variance).
    var squares = 0.0;
    for (var column = lane; column < shape.width; column += LANES) {
        let centered = input[start + column] - mean;
        squares += centered * centered;
    }
    let scale = inverseSqrt(workgroup_sum(lane, squares) / f32(shape.width) + bitcast<f32>(shape.eps_bits));
    for (var column = lane; column < shape.width; column += LANES) {
        output[start + column] = (input[start + column] - mean) * scale * weight[column] + bias[column];
    }
}
