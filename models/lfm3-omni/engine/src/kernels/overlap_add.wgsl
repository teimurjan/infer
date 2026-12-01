// The waveform of the codec from its windowed frames: each frame starts `hop` samples after the one before, the
// overlapping samples add up (F.fold), and the sum is divided by the same sum of the squared window (the envelope).
// The first and last `trim` samples of the fold are dropped, as LiquidCodecModel.decode does without a stream.

struct Shape {
    // Frames, and samples of one frame (the window).
    frames: u32,
    size: u32,
    hop: u32,
    trim: u32,
    // Samples of the output: (frames - 1) x hop + size - 2 x trim.
    samples: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The windowed frames: [frames][size].
@group(0) @binding(1) var<storage, read> frames: array<f32>;
@group(0) @binding(2) var<storage, read> window: array<f32>;
// The waveform: [samples].
@group(0) @binding(3) var<storage, read_write> audio: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation makes one sample of the waveform.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.samples) {
        return;
    }
    // The place of this sample in the fold, before the trim.
    let place = index + shape.trim;
    var sum = 0.0;
    var envelope = 0.0;
    // Frame f covers places f x hop to f x hop + size - 1. The last frame that starts at or before this place:
    let last = min(shape.frames - 1u, place / shape.hop);
    for (var frame = 0u; frame <= last; frame++) {
        let offset = i32(place) - i32(frame * shape.hop);
        if (offset < i32(shape.size)) {
            sum += frames[frame * shape.size + u32(offset)];
            let weight = window[u32(offset)];
            envelope += weight * weight;
        }
    }
    audio[index] = sum / envelope;
}
