// output[column][row] = input[row][column]: a [rows][columns] matrix becomes [columns][rows].

struct Shape {
    rows: u32,
    columns: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation moves one value. Its index counts along the output.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.rows * shape.columns) {
        return;
    }
    // Output row `column`, output column `row`.
    let column = index / shape.rows;
    let row = index % shape.rows;
    output[index] = input[row * shape.columns + column];
}
