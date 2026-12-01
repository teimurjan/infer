// A 3 x 3 convolution with stride 2 and padding 1 over [channels][height][width], with a bias, as the nn.Conv2d layers of
// Lfm3OmniDownsampler. depthwise = 1: each output channel reads its own input channel (groups = channels).
// depthwise = 0: every output channel reads the one input channel (conv_in, 1 input channel).

struct Shape {
    // Output channels.
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    // 1: depthwise. 0: one input channel for all.
    depthwise: u32,
}

@group(0) @binding(0) var<uniform> shape: Shape;
// The input: [input channels][in_height][in_width].
@group(0) @binding(1) var<storage, read> input: array<f32>;
// The weights: [channels][3][3].
@group(0) @binding(2) var<storage, read> weight: array<f32>;
// One bias per output channel.
@group(0) @binding(3) var<storage, read> bias: array<f32>;
// The output: [channels][out_height][out_width].
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// Invocations per workgroup. Rust's WORKGROUP_SIZE in kernels/mod.rs must match.
@compute @workgroup_size(256)
// Each invocation writes one output value.
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    let plane = shape.out_height * shape.out_width;
    // The last workgroup can stick out past the end. Those invocations do nothing.
    if (index >= shape.channels * plane) {
        return;
    }
    let channel = index / plane;
    let y = (index % plane) / shape.out_width;
    let x = index % shape.out_width;
    // The input channel of this output channel.
    let source = select(0u, channel, shape.depthwise == 1u);
    var sum = bias[channel];
    for (var ky = 0u; ky < 3u; ky++) {
        // The input row under this tap: 2y - 1 + ky. Rows outside the input are the zero padding.
        let row = i32(2u * y + ky) - 1;
        if (row < 0 || row >= i32(shape.in_height)) {
            continue;
        }
        for (var kx = 0u; kx < 3u; kx++) {
            let column = i32(2u * x + kx) - 1;
            if (column < 0 || column >= i32(shape.in_width)) {
                continue;
            }
            sum += weight[channel * 9u + ky * 3u + kx] * input[(source * shape.in_height + u32(row)) * shape.in_width + u32(column)];
        }
    }
    output[index] = sum;
}
