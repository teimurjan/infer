// target[i] += source[i]: the residual add of the LFM2 speech encoder, hidden = hidden + branch.

@group(0) @binding(0) var<storage, read_write> target_values: array<f32>;
@group(0) @binding(1) var<storage, read> source: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation adds one value.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= arrayLength(&target_values)) {
        return;
    }
    target_values[index] += source[index];
}
