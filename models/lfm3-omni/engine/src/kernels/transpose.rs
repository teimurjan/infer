// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The shared workgroup size.
use super::WORKGROUP_SIZE;

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("transpose.wgsl");

// Bind the transpose of `input` [rows][columns] into `output` [columns][rows].
pub fn bind_transpose(gpu: &Gpu, [rows, columns]: [u32; 2], input: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    // The field order of the Shape struct in transpose.wgsl.
    let sizes = gpu.uniform_buffer("transpose shape", &[rows, columns]);
    let values = rows * columns;
    let dispatch = Dispatch::new(gpu, "transpose", SHADER, &[&sizes, input, output], [values.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("transpose", 2 * u64::from(values)))?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
