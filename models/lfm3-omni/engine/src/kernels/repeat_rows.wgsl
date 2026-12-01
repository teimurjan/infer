// output[r][c] = input[r / factor][c]: each row repeated `factor` times, as F.interpolate with mode "nearest-exact"
// from n rows to factor x n rows (row o reads row floor((o + 0.5) / factor) = o / factor).

struct Shape {
    // Rows of the output.
    rows: u32,
    width: u32,
    factor: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation writes one value.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.rows * shape.width) {
        return;
    }
    let row = index / shape.width;
    output[index] = input[(row / shape.factor) * shape.width + index % shape.width];
}
