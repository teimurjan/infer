// The code tables of the depth decoder, [12 x 2017][1024], as slot_inputs.wgsl and slot_scores.wgsl read them: float32,
// or packed in the format of python/group_quant.py. A float32 table binds its words again in the place of the scales,
// because every binding needs a buffer. Its 99,127,296 bytes fit one binding.

// Our error type and the forms of a weight matrix.
use engine_core::error::EngineError;
use engine_core::weights::Matrix;

// Bits in one packed word.
const WORD_BITS: u32 = 32;

// The buffers and the format of the tables.
pub struct CodeTables<'a> {
    // The packed words, or the float32 values as u32 bits: [rows][row_words].
    pub words: &'a wgpu::Buffer,
    // The float16 scales, [rows][groups], or `words` again for a float32 table.
    pub scale: &'a wgpu::Buffer,
    // The Shape fields of the kernels: bits per value (0 for float32), u32 words in one row, scales per row.
    pub fields: [u32; 3],
}

// The tables of `matrix`, whose rows hold `width` values.
pub fn code_tables<'a>(matrix: &'a Matrix<'_>, width: u32) -> Result<CodeTables<'a>, EngineError> {
    match matrix {
        Matrix::Float(weight) => Ok(CodeTables { words: weight.buffer(), scale: weight.buffer(), fields: [0, width, 1] }),
        Matrix::Packed { words, scale, bits, groups } => {
            // Each scale must cover the same number of whole words, so the values of one word share one scale.
            let per_word = WORD_BITS / bits.value();
            if *groups == 0 || !width.is_multiple_of(*groups) || !(width / *groups).is_multiple_of(per_word) {
                return Err(EngineError::ScaleGroups { groups: *groups, rule: "but each group of the code tables must hold the same number of whole words" });
            }
            Ok(CodeTables { words, scale, fields: [bits.value(), (width * bits.value()).div_ceil(WORD_BITS), *groups] })
        }
    }
}
