// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The shared workgroup size.
use super::WORKGROUP_SIZE;

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("add.wgsl");

// Bind `target` += `source` for the `count` values of `target`. `source` holds at least as many.
pub fn bind_add(gpu: &Gpu, count: u32, target: &wgpu::Buffer, source: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    let dispatch = Dispatch::new(gpu, "add", SHADER, &[target, source], [count.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("add", 3 * u64::from(count)))?;
    Ok(BoundKernel::new(vec![dispatch], Vec::new()))
}
