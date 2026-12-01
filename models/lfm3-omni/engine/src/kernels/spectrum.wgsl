// The spectrum of each row of the codec decoder: the row holds the log magnitudes of the bins, then their angles,
// [rows][stride], with `stride` at least 2 x bins (decoder.lin has 2 rows of zeros at the end). The output holds the
// real parts, then the imaginary parts, [rows][2 x bins], as torch.polar(log_magnitude.exp(), angle).

struct Shape {
    rows: u32,
    // Frequency bins: n_fft / 2 + 1 = 641.
    bins: u32,
    // Values in one input row: 1284.
    stride: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation makes one bin of one row.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.rows * shape.bins) {
        return;
    }
    let row = index / shape.bins;
    let bin = index % shape.bins;
    let source = row * shape.stride;
    let magnitude = exp(input[source + bin]);
    let angle = input[source + shape.bins + bin];
    let place = row * 2u * shape.bins;
    output[place + bin] = magnitude * cos(angle);
    output[place + shape.bins + bin] = magnitude * sin(angle);
}
