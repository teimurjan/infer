// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The code tables, and the shared workgroup size.
use super::{CodeTables, WORKGROUP_SIZE};

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("slot_scores.wgsl");

// Bind the scores [slots][codes] from `normed` [slots][width], `norms` [slots][width] and `tables` [slots x codes][width].
pub fn bind_slot_scores(gpu: &Gpu, [slots, width, codes]: [u32; 3], normed: &wgpu::Buffer, norms: &wgpu::Buffer, tables: &CodeTables, scores: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    // The field order of the Shape struct in slot_scores.wgsl.
    let [bits, row_words, groups] = tables.fields;
    let sizes = gpu.uniform_buffer("slot_scores shape", &[slots, width, codes, bits, row_words, groups]);
    let count = slots * codes;
    // Each score reads one table row: the tables are the work.
    let work = Work::f32_values("slot_scores", u64::from(count) * u64::from(width));
    let dispatch = Dispatch::new(gpu, "slot_scores", SHADER, &[&sizes, normed, norms, tables.words, tables.scale, scores], [count.div_ceil(WORKGROUP_SIZE), 1, 1], work)?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
