// Our GPU connection, a kernel with its buffers, and our error type.
use engine_core::dispatch::{BoundKernel, Dispatch, Work};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;

// The code tables, and the shared workgroup size.
use super::{CodeTables, WORKGROUP_SIZE};

// The WGSL source, copied into the program when it compiles.
const SHADER: &str = include_str!("slot_inputs.wgsl");

// The buffers of the slot inputs.
pub struct SlotBuffers<'a> {
    // [codes][masked] of the frame, 2 x slots u32 values.
    pub frame: &'a wgpu::Buffer,
    pub mask_embedding: &'a wgpu::Buffer,
    // [slots x codes][width], float32 or packed.
    pub tables: &'a CodeTables<'a>,
    // [slots][width], changed in place.
    pub slots: &'a wgpu::Buffer,
}

// Bind the slot inputs of `slots` slots of `width` values, with tables of `codes` codes.
pub fn bind_slot_inputs(gpu: &Gpu, [slots, width, codes]: [u32; 3], buffers: &SlotBuffers) -> Result<BoundKernel, EngineError> {
    // The field order of the Shape struct in slot_inputs.wgsl.
    let [bits, row_words, groups] = buffers.tables.fields;
    let sizes = gpu.uniform_buffer("slot_inputs shape", &[slots, width, codes, bits, row_words, groups]);
    let values = slots * width;
    let bindings = [&sizes, buffers.frame, buffers.mask_embedding, buffers.tables.words, buffers.tables.scale, buffers.slots];
    let dispatch = Dispatch::new(gpu, "slot_inputs", SHADER, &bindings, [values.div_ceil(WORKGROUP_SIZE), 1, 1], Work::f32_values("slot_inputs", 3 * u64::from(values)))?;
    Ok(BoundKernel::new(vec![dispatch], vec![sizes]))
}
