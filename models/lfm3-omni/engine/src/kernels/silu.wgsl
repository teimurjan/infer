// values[i] = silu(values[i]) = values[i] / (1 + exp(-values[i])), in place, as nn.SiLU.

@group(0) @binding(0) var<storage, read_write> values: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation changes one value.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= arrayLength(&values)) {
        return;
    }
    let value = values[index];
    values[index] = value / (1.0 + exp(-value));
}
