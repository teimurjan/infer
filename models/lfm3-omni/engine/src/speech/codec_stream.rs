// The codec decoder for a stream of frames: the frames arrive in chunks, and each chunk gives the samples that no later
// frame changes, as LiquidCodecModel.decode does with a LiquidCodecStreamingCache. The LFM3 model keeps its keys,
// values and convolution history in one StackMemory, so a chunk sees the rows of the chunks before it. The overlap-add
// runs on the CPU: it holds back the last 960 samples of each chunk, which the next frames still add to.

// Our GPU connection, our error type, the float reader, and the weights.
use engine_core::bytes::f32_from_le_bytes;
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::weights::GpuWeights;

// The windowed frames of a chunk, the codec settings, and the memory of the LFM3 model.
use super::codec::{CodecFront, FFT_SIZE, FRAME_STACK, HOP, SETTINGS, TRIM, run_in_parts};
use crate::stack::StackMemory;

// The samples that a chunk holds back for the next one: the overlap of the last window, 2 x TRIM.
const TAIL: usize = 2 * TRIM as usize;

// The overlap-add of the stream, on the CPU.
struct OverlapAdd {
    // The window of the inverse FFT (decoder.istft.window).
    window: Vec<f32>,
    // The held-back samples and envelope of the last chunk.
    carry: Option<(Vec<f32>, Vec<f32>)>,
    // True after the first chunk, whose first TRIM samples are dropped.
    started: bool,
}

impl OverlapAdd {
    // The ready samples of a chunk of windowed frames [rows][FFT_SIZE], or with `finish` the end of the stream.
    fn push(&mut self, windowed: &[f32], finish: bool) -> Vec<f32> {
        let size = FFT_SIZE as usize;
        let hop = HOP as usize;
        let rows = windowed.len() / size;
        // F.fold of the frames and of the squared window. Without frames, the fold is TAIL zeros, as decode makes it.
        let length = if rows == 0 { TAIL } else { (rows - 1) * hop + size };
        let (mut audio, mut envelope) = (vec![0.0f32; length], vec![0.0f32; length]);
        for (row, frame) in windowed.chunks(size).enumerate() {
            for (offset, (&value, &weight)) in frame.iter().zip(&self.window).enumerate() {
                audio[row * hop + offset] += value;
                envelope[row * hop + offset] += weight * weight;
            }
        }
        // The held-back samples of the last chunk add to the start of this one.
        if let Some((carry_audio, carry_envelope)) = self.carry.take() {
            audio.iter_mut().zip(&carry_audio).for_each(|(sample, carried)| *sample += carried);
            envelope.iter_mut().zip(&carry_envelope).for_each(|(sample, carried)| *sample += carried);
        }
        // The first TRIM samples of the stream are dropped.
        let first = if self.started { 0 } else { TRIM as usize };
        self.started = true;
        // The end keeps its last TRIM samples out; a chunk holds its last TAIL samples back.
        let end = if finish { length - TRIM as usize } else { length - TAIL };
        if !finish {
            self.carry = Some((audio[end..].to_vec(), envelope[end..].to_vec()));
        }
        audio[first..end].iter().zip(&envelope[first..end]).map(|(sample, weight)| sample / weight).collect()
    }
}

// The codec decoder of one stream.
pub struct CodecStream {
    // The keys, values and convolution history of the LFM3 model.
    memory: StackMemory,
    // The bound chunks, by their number of frames. Chunks of the same size share one binding.
    chunks: Vec<(usize, CodecFront)>,
    // The rows of the LFM3 model that earlier chunks filled.
    rows_done: u32,
    overlap: OverlapAdd,
}

impl CodecStream {
    // A new stream of up to `max_frames` frames, with the codec.* weights of `weights`.
    pub async fn new(gpu: &Gpu, weights: &GpuWeights, max_frames: u32) -> Result<Self, EngineError> {
        let memory = StackMemory::new(gpu, weights, &SETTINGS, max_frames * FRAME_STACK)?;
        let window = f32_from_le_bytes(&weights.read_back(gpu, "codec.decoder.istft.window").await?);
        Ok(Self { memory, chunks: Vec::new(), rows_done: 0, overlap: OverlapAdd { window, carry: None, started: false } })
    }

    // Decode the next `frames`, and give the samples that are ready: 1920 per frame, less the held-back ones.
    // A chunk of one frame or more has 6 rows or more, more than the TRIM samples that the first chunk drops.
    pub async fn push(&mut self, gpu: &Gpu, weights: &GpuWeights, frames: &[[u32; 12]]) -> Result<Vec<f32>, EngineError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let rows = frames.len() as u32 * FRAME_STACK;
        // A chunk past the memory fails here, before any binding.
        self.memory.set_step(gpu, self.rows_done, rows)?;
        let index = match self.chunks.iter().position(|(size, _)| *size == frames.len()) {
            Some(index) => index,
            None => {
                self.chunks.push((frames.len(), CodecFront::bind(gpu, weights, frames.len() as u32, Some(&self.memory))?));
                self.chunks.len() - 1
            }
        };
        let front = &self.chunks[index].1;
        front.write_codes(gpu, frames);
        run_in_parts(gpu, front.dispatches()).await?;
        let windowed = gpu.read_f32(front.windowed()).await?;
        self.rows_done += rows;
        Ok(self.overlap.push(&windowed, false))
    }

    // The last samples of the stream, which the last chunk held back.
    pub fn finish(&mut self) -> Vec<f32> {
        self.overlap.push(&[], true)
    }
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::{FFT_SIZE, OverlapAdd};

    // The fold of 4 rows in one chunk and in two chunks of 2 rows gives the same samples, 320 per row. A real chunk has
    // 6 rows per frame; a chunk needs at least 2 rows, more than the TRIM samples that the first chunk drops.
    #[test]
    fn chunks_add_up_to_the_whole_fold() {
        let size = FFT_SIZE as usize;
        // A window of all ones, and rows whose values tell their row and place apart.
        let window = vec![1.0; size];
        let frames: Vec<f32> = (0..4 * size).map(|index| index as f32 * 0.001).collect();
        let whole = {
            let mut overlap = OverlapAdd { window: window.clone(), carry: None, started: false };
            let mut samples = overlap.push(&frames, false);
            samples.extend(overlap.push(&[], true));
            samples
        };
        let mut overlap = OverlapAdd { window, carry: None, started: false };
        let mut samples = overlap.push(&frames[..2 * size], false);
        samples.extend(overlap.push(&frames[2 * size..], false));
        samples.extend(overlap.push(&[], true));
        assert_eq!(whole.len(), 4 * 320);
        assert_eq!(samples.len(), whole.len());
        // The chunks add the held-back samples in another order, so the last bit of a float can differ.
        let largest = samples.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(largest <= 1e-5, "largest difference {largest:e}");
    }
}
