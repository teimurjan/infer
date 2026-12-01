// The table of the next input after a speech frame, codebook_embedding [12 x 2017][2048], in one of two forms, as the
// token table is. The float32 table (198,279,168 bytes) is larger than one GPU binding may be, so the CPU reads and adds
// its rows from the file. A packed table fits one binding, so the GPU adds its rows and the CPU only writes the row numbers.

// Our GPU connection, a kernel with its buffers, the timed submit, our error type, buffers, and the weights.
use engine_core::bytes::f32_from_le_bytes;
use engine_core::dispatch::BoundKernel;
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::GpuBuffer;
use engine_core::submit::submit_within_limit;
use engine_core::weights::{GpuWeights, Matrix, WeightBuffers, WeightSource};

// The sum kernel, and the sizes of a frame.
use crate::kernels::{PackedTable, bind_frame_row};
use crate::speech::{CODEBOOKS, CODES};

// The name of the table in weights/speech_out*.bin.
const FRAME_TABLE: &str = "codebook_embedding.weight";

// The two forms of the table.
pub enum FrameTable<'a, S: WeightSource> {
    // float32 in a file on the CPU (weights/speech_out.bin).
    Float(&'a S),
    // Packed, already on the GPU (weights/speech_out_q8.bin, loaded with load_to_gpu).
    Packed(&'a GpuWeights),
}

// The next input of a run of frames, written into one row buffer.
pub(super) enum FrameRows<'a, S: WeightSource> {
    // The CPU adds the rows from the float32 file and writes the sum.
    Cpu { table: &'a S },
    // The CPU writes the row numbers, and the kernel adds the rows.
    Gpu { rows: GpuBuffer, kernel: BoundKernel },
}

impl<'a, S: WeightSource> FrameTable<'a, S> {
    // Bind the sum of a frame into `output` [width].
    pub(super) fn bind_rows(&self, gpu: &Gpu, width: u32, output: &wgpu::Buffer) -> Result<FrameRows<'a, S>, EngineError> {
        match self {
            Self::Float(table) => Ok(FrameRows::Cpu { table }),
            Self::Packed(weights) => {
                let table = weights.matrix(gpu, FRAME_TABLE)?;
                if table.shape[..] != [(CODEBOOKS * CODES) as usize, width as usize] {
                    return Err(EngineError::WeightShape { name: FRAME_TABLE.to_string(), shape: table.shape.clone(), expected: format!("[{}, {width}]", CODEBOOKS * CODES) });
                }
                let Matrix::Packed { words, scale, bits, groups } = table.matrix else {
                    return Err(EngineError::WeightDtype { name: FRAME_TABLE.to_string(), dtype: "float32, but this form needs a packed table".to_string() });
                };
                // The 12 row numbers of a frame. The buffer helper counts 4-byte values.
                let rows = gpu.empty_storage_buffer("frame code rows", CODEBOOKS as usize);
                let kernel = bind_frame_row(gpu, &PackedTable { words, scale, bits, groups, width }, CODEBOOKS, &rows, output)?;
                Ok(FrameRows::Gpu { rows, kernel })
            }
        }
    }
}

impl<S: WeightSource> FrameRows<'_, S> {
    // Write the sum of the rows of `codes` into `output`, the buffer of bind_rows. Codebook i holds rows i x 2017 to
    // i x 2017 + 2016, so each code must be below 2017.
    pub(super) async fn write(&self, gpu: &Gpu, codes: &[u32; 12], output: &wgpu::Buffer) -> Result<(), EngineError> {
        if let Some(&code) = codes.iter().find(|&&code| code >= CODES) {
            return Err(EngineError::TensorLength { tensor: "frame code", actual: code as usize, expected: CODES as usize });
        }
        let rows = codes.iter().enumerate().map(|(codebook, &code)| codebook as u32 * CODES + code);
        match self {
            Self::Cpu { table } => {
                let mut sum: Vec<f32> = Vec::new();
                for row in rows {
                    let values = f32_from_le_bytes(&table.read_row(FRAME_TABLE, row as usize)?);
                    if sum.is_empty() {
                        sum = values;
                    } else {
                        sum.iter_mut().zip(values).for_each(|(total, value)| *total += value);
                    }
                }
                gpu.write_f32(output, &sum);
                Ok(())
            }
            Self::Gpu { rows: buffer, kernel } => {
                gpu.write_u32(buffer, &rows.collect::<Vec<u32>>());
                // The submit gives its time, which a frame does not need.
                submit_within_limit(gpu, "frame row", kernel.dispatches()).await?;
                Ok(())
            }
        }
    }
}
