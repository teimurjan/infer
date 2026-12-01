// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("layer_norm.wgsl");
// The eps of nn.LayerNorm when the model does not set one.
pub const LAYER_NORM_EPS: f32 = 1e-5;

// Bind the LayerNorm of `rows` rows of `width` values from `input` into `output`, with `weight` and `bias` [width].
pub fn bind_layer_norm(gpu: &Gpu, [rows, width]: [u32; 2], input: &wgpu::Buffer, weight: &wgpu::Buffer, bias: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    // The field order of the Shape struct in layer_norm.wgsl.
    let sizes = gpu.uniform_buffer("layer_norm shape", &[rows, width, LAYER_NORM_EPS.to_bits()]);
    // One workgroup per row. Each row is read three times and written once.
    let work = Work::f32_values("layer_norm", 4 * u64::from(rows * width));
    let dispatch = Dispatch::new(gpu, "layer_norm", SHADER, &[&sizes, input, weight, bias, output], [rows, 1, 1], work)?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
