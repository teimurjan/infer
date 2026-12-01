// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The shared workgroup size.
use super::WORKGROUP_SIZE;

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("stride_conv.wgsl");

// The sizes of one stride-2 convolution. `depthwise` false means one input channel for every output channel.
#[derive(Clone, Copy)]
pub struct StrideConvShape {
    pub channels: u32,
    pub height: u32,
    pub width: u32,
    pub depthwise: bool,
}

impl StrideConvShape {
    // The output height and width: (size - 1) / 2 + 1, as nn.Conv2d with kernel 3, stride 2 and padding 1.
    pub fn output_size(&self) -> [u32; 2] {
        [(self.height - 1) / 2 + 1, (self.width - 1) / 2 + 1]
    }
}

// Bind one convolution from `input` to `output`, with `weight` [channels][3][3] and `bias` [channels].
pub fn bind_stride_conv(gpu: &Gpu, shape: StrideConvShape, input: &wgpu::Buffer, weight: &wgpu::Buffer, bias: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    let [out_height, out_width] = shape.output_size();
    // The field order of the Shape struct in stride_conv.wgsl.
    let sizes = gpu.uniform_buffer("stride_conv shape", &[shape.channels, shape.height, shape.width, out_height, out_width, u32::from(shape.depthwise)]);
    let values = shape.channels * out_height * out_width;
    let dispatch = Dispatch::new(gpu, "stride_conv", SHADER, &[&sizes, input, weight, bias, output], [values.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("stride_conv", u64::from(values)))?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
