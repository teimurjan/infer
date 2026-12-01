// values[i] = gelu(values[i]) = 0.5 x (1 + erf(x / sqrt(2))), in place, as nn.GELU() without approximation.
// WGSL has no erf, so erf comes from formula 7.1.26 of Abramowitz and Stegun, whose error is at most 1.5e-7.

@group(0) @binding(0) var<storage, read_write> values: array<f32>;

// erf(x) for any x: erf(-x) = -erf(x), and for x >= 0, 1 - (a1 t + a2 t^2 + ... + a5 t^5) exp(-x^2) with t = 1 / (1 + p x).
fn erf(x: f32) -> f32 {
    let size = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * size);
    let polynomial = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - polynomial * exp(-size * size));
}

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
    // 0.70710678 is 1 / sqrt(2).
    values[index] = 0.5 * value * (1.0 + erf(value * 0.70710678));
}
