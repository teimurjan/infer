// Lfm3OmniDownsampler: three 3 x 3 convolutions with stride 2 over the (mel, time) plane, so 128 mel bins and 8 frames
// become 16 x 256 values, and a last 1 x 1 convolution makes the 768 values of one encoder row:
// conv_in (1 to 256 channels), SiLU; conv_mid (depthwise), lin_mid (1 x 1), SiLU; conv_end (depthwise), lin_end (1 x 1), SiLU;
// lin_out (4096 to 768). The engine runs one recording, so every frame is valid and the padding mask changes nothing.

// Our GPU connection, kernels, our error type, buffers, layers and weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::layers::{Conv1x1Shape, LayerShape, LinearShape, bind_matrix_into};
use engine_core::memory::GpuBuffer;
use engine_core::weights::{GpuWeights, WeightBuffers};

// The kernels of LFM3.
use crate::kernels::{StrideConvShape, bind_silu, bind_stride_conv, bind_transpose};
// The mel bins of the features.
use super::features::MEL_BINS;

// Channels of the convolutions, and values of one encoder row.
const CHANNELS: u32 = 256;
const WIDTH: u32 = 768;

// The downsampler bound for `frames` feature frames. Its output holds one row of 768 values per token.
pub struct Downsampler {
    dispatches: Vec<Dispatch>,
    _kernels: Vec<BoundKernel>,
    _buffers: Vec<GpuBuffer>,
    output: GpuBuffer,
    tokens: u32,
}

impl Downsampler {
    // Bind every step from `features` [128][frames] with the downsample.* weights of `weights` (weights/speech_in.bin).
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, frames: u32, features: &wgpu::Buffer) -> Result<Self, EngineError> {
        let float = |name: &str| weights.float(gpu, &format!("downsample.{name}"));
        let first = StrideConvShape { channels: CHANNELS, height: MEL_BINS as u32, width: frames, depthwise: false };
        let [height_1, width_1] = first.output_size();
        let middle = StrideConvShape { channels: CHANNELS, height: height_1, width: width_1, depthwise: true };
        let [height_2, width_2] = middle.output_size();
        let last = StrideConvShape { channels: CHANNELS, height: height_2, width: width_2, depthwise: true };
        let [height_3, tokens] = last.output_size();
        // One buffer for each size of the plane. The 1 x 1 convolutions write into the second buffer of the same size.
        let plane = |label: &str, height: u32, width: u32| gpu.empty_storage_buffer(label, (CHANNELS * height * width) as usize);
        let (after_in, after_mid, mixed_mid, after_end, mixed_end) = (plane("conv_in", height_1, width_1), plane("conv_mid", height_2, width_2), plane("lin_mid", height_2, width_2), plane("conv_end", height_3, tokens), plane("lin_end", height_3, tokens));
        // lin_out reads one row of 16 x 256 values per token, so the [4096][tokens] plane is turned over first.
        let rows = gpu.empty_storage_buffer("downsampler rows", (CHANNELS * height_3 * tokens) as usize);
        let output = gpu.empty_storage_buffer("downsampled", (tokens * WIDTH) as usize);
        let conv = |shape: StrideConvShape, name: &str, input: &wgpu::Buffer, output: &wgpu::Buffer| -> Result<BoundKernel, EngineError> {
            bind_stride_conv(gpu, shape, input, float(&format!("{name}.weight"))?.buffer.buffer(), float(&format!("{name}.bias"))?.buffer.buffer(), output)
        };
        let mix = |name: &str, [height, width]: [u32; 2], input: &wgpu::Buffer, output: &wgpu::Buffer| -> Result<BoundKernel, EngineError> {
            let shape = LayerShape::Conv1x1(Conv1x1Shape { in_channels: CHANNELS, out_channels: CHANNELS, height, width });
            bind_matrix_into(gpu, &shape, input, weights.matrix(gpu, &format!("downsample.{name}.weight"))?.matrix, float(&format!("{name}.bias"))?.buffer.buffer(), output)
        };
        let kernels = vec![
            conv(first, "conv_in", features, &after_in)?,
            bind_silu(gpu, CHANNELS * height_1 * width_1, &after_in)?,
            conv(middle, "conv_mid", &after_in, &after_mid)?,
            mix("lin_mid", [height_2, width_2], &after_mid, &mixed_mid)?,
            bind_silu(gpu, CHANNELS * height_2 * width_2, &mixed_mid)?,
            conv(last, "conv_end", &mixed_mid, &after_end)?,
            mix("lin_end", [height_3, tokens], &after_end, &mixed_end)?,
            bind_silu(gpu, CHANNELS * height_3 * tokens, &mixed_end)?,
            bind_transpose(gpu, [CHANNELS * height_3, tokens], &mixed_end, &rows)?,
            bind_matrix_into(gpu, &LayerShape::Linear(LinearShape { rows: tokens, in_features: CHANNELS * height_3, out_features: WIDTH }), &rows, weights.matrix(gpu, "downsample.lin_out.weight")?.matrix, float("lin_out.bias")?.buffer.buffer(), &output)?,
        ];
        let dispatches = kernels.iter().flat_map(|kernel| kernel.dispatches().iter().cloned()).collect();
        Ok(Self { dispatches, _kernels: kernels, _buffers: vec![after_in, after_mid, mixed_mid, after_end, mixed_end, rows], output, tokens })
    }

    // Every dispatch in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // The rows [tokens][768].
    pub fn output(&self) -> &GpuBuffer {
        &self.output
    }

    // One token per 8 frames, rounded up.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
}
