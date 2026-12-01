// The windowed frames of the codec: frame[r][n] = window[n] * irfft(spectrum[r])[n], as torch.fft.irfft(spec, n_fft,
// norm="backward") * window. irfft(X)[n] = (Re X_0 + (-1)^n Re X_half + 2 sum over 0 < k < half of
// (Re X_k cos(2 pi k n / N) - Im X_k sin(2 pi k n / N))) / N. The imaginary parts of bin 0 and bin N / 2 are not used.
// The cos and sin of 2 pi j / N come from tables that Rust makes, read at j = k n mod N.

struct Shape {
    rows: u32,
    // n_fft: 1280. The spectrum has n_fft / 2 + 1 bins.
    size: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The real parts, then the imaginary parts, of each row: [rows][2][size / 2 + 1].
@group(0) @binding(1) var<storage, read> spectrum: array<f32>;
// cos and sin of 2 pi j / size, for j from 0 to size - 1.
@group(0) @binding(2) var<storage, read> cos_table: array<f32>;
@group(0) @binding(3) var<storage, read> sin_table: array<f32>;
// The Hann window of the codec: [size].
@group(0) @binding(4) var<storage, read> window: array<f32>;
// The windowed frames: [rows][size].
@group(0) @binding(5) var<storage, read_write> frames: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation makes one sample of one frame.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.rows * shape.size) {
        return;
    }
    let row = index / shape.size;
    let sample = index % shape.size;
    let half = shape.size / 2u;
    let bins = half + 1u;
    let real = row * 2u * bins;
    let imaginary = real + bins;
    // Bin 0 and bin half count once. (-1)^n for bin half.
    var sum = spectrum[real] + select(spectrum[real + half], -spectrum[real + half], sample % 2u == 1u);
    var middle = 0.0;
    for (var bin = 1u; bin < half; bin++) {
        let place = (bin * sample) % shape.size;
        middle += spectrum[real + bin] * cos_table[place] - spectrum[imaginary + bin] * sin_table[place];
    }
    sum += 2.0 * middle;
    frames[index] = sum / f32(shape.size) * window[sample];
}
