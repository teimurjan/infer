// Our GPU connection, a kernel with its buffers, our error type, and the bit width of packed weights.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::weights::WeightBits;

// The shared workgroup size.
use super::WORKGROUP_SIZE;

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("token_rows.wgsl");
// Bits in one packed word.
const WORD_BITS: u32 = 32;

// A packed token table on the GPU: its words, its scales, and their format.
pub struct PackedTable<'a> {
    pub words: &'a wgpu::Buffer,
    pub scale: &'a wgpu::Buffer,
    pub bits: WeightBits,
    // Scales per row.
    pub groups: u32,
    // Values in one row.
    pub width: u32,
}

// Bind the unpacking of `rows` token rows: the ids in `ids`, the rows into `output` [rows][width].
pub fn bind_token_rows(gpu: &Gpu, rows: u32, table: &PackedTable, ids: &wgpu::Buffer, output: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
    // Each scale must cover the same number of whole values.
    if table.groups == 0 || !table.width.is_multiple_of(table.groups) {
        return Err(EngineError::ScaleGroups { groups: table.groups, rule: "but each group of the token table must hold the same number of values" });
    }
    let bits = table.bits.value();
    // Each packed row starts on a word.
    let row_words = (table.width * bits).div_ceil(WORD_BITS);
    // The field order of the Shape struct in token_rows.wgsl.
    let sizes = gpu.uniform_buffer("token_rows shape", &[rows, table.width, bits, row_words, table.groups]);
    let values = rows * table.width;
    let dispatch = Dispatch::new(gpu, "token_rows", SHADER, &[&sizes, ids, table.words, table.scale, output], [values.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("token_rows", u64::from(values)))?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
