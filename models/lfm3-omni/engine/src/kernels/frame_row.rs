// The sum of the packed codebook_embedding rows of one speech frame, on the GPU.

// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The packed table, as the token rows read it, and the shared workgroup size.
use super::{PackedTable, WORKGROUP_SIZE};

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("frame_row.wgsl");
// Bits in one packed word.
const WORD_BITS: u32 = 32;

// Bind the sum of `count` rows of `table`: the row numbers in `rows`, the sum into `output` [width].
pub fn bind_frame_row(gpu: &Gpu, table: &PackedTable, count: u32, rows: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    // Each scale must cover the same number of whole values.
    if table.groups == 0 || !table.width.is_multiple_of(table.groups) {
        return Err(EngineError::ScaleGroups { groups: table.groups, rule: "but each group of the frame table must hold the same number of values" });
    }
    let bits = table.bits.value();
    // Each packed row starts on a word.
    let row_words = (table.width * bits).div_ceil(WORD_BITS);
    // The field order of the Shape struct in frame_row.wgsl.
    let sizes = gpu.uniform_buffer("frame_row shape", &[table.width, count, bits, row_words, table.groups]);
    let dispatch = Dispatch::new(gpu, "frame_row", SHADER, &[&sizes, rows, table.words, table.scale, output], [table.width.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("frame_row", u64::from(table.width * count)))?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
