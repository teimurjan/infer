// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The shared workgroup size.
use super::WORKGROUP_SIZE;

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("gelu.wgsl");

// Bind GELU on every value of `values`, which holds exactly `count` values.
pub fn bind_gelu(gpu: &Gpu, count: u32, values: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    let dispatch = Dispatch::new(gpu, "gelu", SHADER, &[values], [count.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("gelu", 2 * u64::from(count)))?;
    Ok(BoundKernel::new(vec![dispatch], Vec::new()))
}
