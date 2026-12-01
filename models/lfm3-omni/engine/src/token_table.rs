// The token table of LFM3, which is also the output layer (tie_word_embeddings), in one of two forms, and the token rows
// of a run. A float32 table (1,048,576,000 bytes) is too large for one GPU buffer, so its rows are read on the CPU from the
// file. A packed table fits one buffer, so the GPU unpacks its rows and the CPU only writes the token ids.

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::bytes::f32_from_le_bytes;
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::GpuBuffer;
use engine_core::weights::{GpuWeights, Matrix, WeightBuffers, WeightSource};

// The unpacking kernel of a packed table.
use crate::kernels::{PackedTable, bind_token_rows};

// The name of the token table in the weight files.
pub const TOKEN_TABLE: &str = "embed_tokens.weight";

// The two forms of the table.
pub enum TokenTable<'a, S: WeightSource> {
    // float32 in a file on the CPU (weights/embed.bin).
    Float(&'a S),
    // Packed, already on the GPU (weights/embed_q4.bin, loaded with load_to_gpu).
    Packed(&'a GpuWeights),
}

// The token rows of runs of `rows` tokens, written into one buffer.
pub enum TokenRows<'a, S: WeightSource> {
    // The CPU reads each row from the float32 file and writes it into the buffer.
    Cpu { table: &'a S },
    // The CPU writes the ids, and the kernel unpacks the rows into the buffer in the same submit as the model.
    Gpu { ids: GpuBuffer, kernel: BoundKernel, tokens: usize },
}

impl<'a, S: WeightSource> TokenTable<'a, S> {
    // Bind the token rows of runs of `rows` tokens into `hidden` [rows][width].
    pub fn bind_rows(&self, gpu: &Gpu, rows: u32, hidden: &wgpu::Buffer) -> Result<TokenRows<'a, S>, EngineError> {
        match self {
            Self::Float(table) => Ok(TokenRows::Cpu { table }),
            Self::Packed(weights) => {
                let table = weights.matrix(gpu, TOKEN_TABLE)?;
                let Matrix::Packed { words, scale, bits, groups } = table.matrix else {
                    return Err(EngineError::WeightDtype { name: TOKEN_TABLE.to_string(), dtype: "float32, but this form needs a packed table".to_string() });
                };
                let width = table.shape[1] as u32;
                // One u32 id per row. The buffer helper counts 4-byte values.
                let ids = gpu.empty_storage_buffer("token ids", rows as usize);
                let kernel = bind_token_rows(gpu, rows, &PackedTable { words, scale, bits, groups, width }, &ids, hidden)?;
                Ok(TokenRows::Gpu { ids, kernel, tokens: table.shape[0] })
            }
        }
    }
}

impl<S: WeightSource> TokenRows<'_, S> {
    // Make the rows of `ids` ready for the next submit: rows written into `hidden`, or written ids for the kernel of
    // `dispatches`, which was bound to `hidden` already.
    pub fn write(&self, gpu: &Gpu, ids: &[u32], hidden: &wgpu::Buffer) -> Result<(), EngineError> {
        match self {
            Self::Cpu { table } => {
                gpu.write_f32(hidden, &token_rows(*table, ids)?);
                Ok(())
            }
            Self::Gpu { ids: buffer, tokens, .. } => {
                // An id past the table would make the kernel read the rows of another tensor.
                if let Some(&id) = ids.iter().find(|&&id| id as usize >= *tokens) {
                    return Err(EngineError::WeightShape { name: TOKEN_TABLE.to_string(), shape: vec![*tokens], expected: format!("a token id below {tokens}, not {id}") });
                }
                gpu.write_u32(buffer, ids);
                Ok(())
            }
        }
    }

    // The dispatches to run first in the submit of the model: none for CPU rows, the unpacking for GPU rows.
    pub fn dispatches(&self) -> &[Dispatch] {
        match self {
            Self::Cpu { .. } => &[],
            Self::Gpu { kernel, .. } => kernel.dispatches(),
        }
    }
}

// The token rows of `ids` from the float32 token table, on the CPU: [ids.len()][width].
pub fn token_rows(table: &impl WeightSource, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
    let rows = ids.iter().map(|&id| table.read_row(TOKEN_TABLE, id as usize).map(|bytes| f32_from_le_bytes(&bytes)));
    Ok(rows.collect::<Result<Vec<_>, EngineError>>()?.concat())
}
