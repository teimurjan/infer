// The end of the language model: the final RMSNorm (embedding_norm) and the output layer, which shares its weights
// with the token table (tie_word_embeddings). The weights go to the GPU once, and every run binds to them.

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::dispatch::BoundKernel;
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::{GpuBuffer, MemoryCategory};
use engine_core::weights::{Matrix, WeightBits, WeightBuffer, WeightBuffers, WeightSource};

// The norm kernel, the linear layer, and the forms of the token table.
use crate::kernels::{NormMode, bind_rms_norm};
use crate::linear::bind_linear_matrix;
use crate::token_table::{TOKEN_TABLE, TokenTable};

// The final RMSNorm.
const FINAL_NORM: &str = "embedding_norm.weight";
// Tokens per chunk of a float32 output layer. One chunk is 16000 x 2048 x 4 = 131,072,000 bytes, under the 128 MiB
// (134,217,728 bytes) that one storage binding may hold with the default WebGPU limits. A 4-bit table is one chunk.
const CHUNK_TOKENS: usize = 16_000;

// One part of the output layer: float32 rows uploaded for it, or the packed table of the weights on the GPU.
enum Chunk<'a> {
    Float(GpuBuffer),
    Packed { words: &'a wgpu::Buffer, scale: &'a wgpu::Buffer, bits: WeightBits, groups: u32 },
}

impl Chunk<'_> {
    // The matrix of this part, for the linear kernel.
    fn matrix(&self) -> Matrix<'_> {
        match self {
            Self::Float(buffer) => Matrix::Float(WeightBuffer::Borrowed(buffer)),
            Self::Packed { words, scale, bits, groups } => Matrix::Packed { words, scale, bits: *bits, groups: *groups },
        }
    }
}

// The final norm weight and the output layer in parts, on the GPU.
pub struct OutputLayer<'a> {
    width: u32,
    norm: WeightBuffer<'a>,
    // Each part of the token table, and its number of tokens.
    chunks: Vec<(Chunk<'a>, u32)>,
}

// The output layer bound to one run: its kernels and the score buffer of each part.
pub struct BoundOutput {
    pub kernels: Vec<BoundKernel>,
    // The scores of each part, [rows][part tokens], and the number of tokens of the part.
    pub scores: Vec<(GpuBuffer, u32)>,
}

impl<'a> OutputLayer<'a> {
    // The final norm and the token table of `table`: a float32 file is copied to the GPU in chunks, a packed table on the
    // GPU is used where it is.
    pub fn new<S: WeightSource>(gpu: &Gpu, table: &TokenTable<'a, S>) -> Result<Self, EngineError> {
        match table {
            TokenTable::Float(source) => {
                let norm = source.read(FINAL_NORM)?;
                let width = norm.shape[0] as u32;
                let full = source.read(TOKEN_TABLE)?;
                let chunks = full.bytes.chunks(CHUNK_TOKENS * width as usize * 4).enumerate().map(|(index, chunk)| {
                    let tokens = (chunk.len() / (width as usize * 4)) as u32;
                    (Chunk::Float(gpu.storage_buffer_from_bytes(&format!("output layer chunk {index}"), chunk, MemoryCategory::Weights)), tokens)
                }).collect();
                Ok(Self { width, norm: WeightBuffer::Owned(gpu.storage_buffer_from_bytes(FINAL_NORM, &norm.bytes, MemoryCategory::Weights)), chunks })
            }
            TokenTable::Packed(weights) => {
                let norm = weights.float(gpu, FINAL_NORM)?;
                let matrix = weights.matrix(gpu, TOKEN_TABLE)?;
                let Matrix::Packed { words, scale, bits, groups } = matrix.matrix else {
                    return Err(EngineError::WeightDtype { name: TOKEN_TABLE.to_string(), dtype: "float32, but this form needs a packed table".to_string() });
                };
                Ok(Self { width: norm.shape[0] as u32, norm: norm.buffer, chunks: vec![(Chunk::Packed { words, scale, bits, groups }, matrix.shape[0] as u32)] })
            }
        }
    }

    // Values in one row.
    pub fn width(&self) -> u32 {
        self.width
    }

    // The final norm of `rows` rows of `hidden` into `normed`.
    pub fn bind_norm(&self, gpu: &Gpu, rows: u32, hidden: &wgpu::Buffer, normed: &wgpu::Buffer) -> Result<BoundKernel, EngineError> {
        bind_rms_norm(gpu, rows, self.width, hidden, self.norm.buffer(), normed, NormMode::Write)
    }

    // The scores of every token for `rows` normed rows of `input`.
    pub fn bind_scores(&self, gpu: &Gpu, rows: u32, input: &wgpu::Buffer) -> Result<BoundOutput, EngineError> {
        let mut kernels = Vec::new();
        let mut scores = Vec::new();
        for (index, (chunk, tokens)) in self.chunks.iter().enumerate() {
            let output = gpu.empty_storage_buffer(&format!("scores chunk {index}"), (rows * tokens) as usize);
            kernels.push(bind_linear_matrix(gpu, "output layer", chunk.matrix(), [*tokens, self.width], rows, input, &output)?);
            scores.push((output, *tokens));
        }
        Ok(BoundOutput { kernels, scores })
    }
}

// The scores of row `row` of a bound output layer, read back from its parts.
pub async fn read_scores(gpu: &Gpu, scores: &[(GpuBuffer, u32)], row: usize) -> Result<Vec<f32>, EngineError> {
    let mut all = Vec::new();
    for (buffer, tokens) in scores {
        let values = gpu.read_f32(buffer).await?;
        let tokens = *tokens as usize;
        all.extend_from_slice(&values[row * tokens..(row + 1) * tokens]);
    }
    Ok(all)
}
