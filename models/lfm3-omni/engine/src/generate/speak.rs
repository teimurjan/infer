// The speech frames of an answer in generation_mode="audio", as Lfm3OmniForConditionalGeneration.generate makes them.
// The prompt ends with <|audio_start|>. For each frame, the depth decoder reads the last hidden state of the language
// model and reveals the 12 codebooks in 3 passes of 4, in the order of the frame. Each revealed code is the best score
// after the repetition penalty of the last 64 frames of its codebook. The sum of the 12 rows of codebook_embedding is
// the next input of the language model. A frame with the code 2016 ends the speech.

// Our GPU connection, the timed submit, our error type, buffers, and the weights.
use engine_core::bytes::f32_from_le_bytes;
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::submit::submit_within_limit;
use engine_core::weights::WeightSource;

// The generator, its input rows, and the depth decoder.
use super::{Generator, PromptInput};
use crate::speech::{CODES, DepthDecoder};

// The code of the end frame (audio_eos_code in config.json).
pub const AUDIO_EOS: u32 = 2016;
// Codebooks revealed by each pass of the depth decoder (maskgit_schedule in config.json).
const PASS_CODEBOOKS: usize = 4;
// Frames of the repetition history of each codebook (audio_repetition_window of generation_config.json).
const REPETITION_WINDOW: usize = 64;
// The name of the table of the next input, [12 x 2017][2048], in weights/speech_out.bin.
const FRAME_TABLE: &str = "codebook_embedding.weight";

// The frames of a spoken answer.
pub struct Speech {
    // The 12 codes of each frame, without the end frame.
    pub frames: Vec<[u32; 12]>,
    // True if the speech ended with an end frame, false if it stopped at the most frames.
    pub ended: bool,
}

impl<'a, S: WeightSource> Generator<'a, S> {
    // Speak the answer to `prompt` (which ends with <|audio_start|>), with up to `max_frames` frames. `depth` must be bound
    // to `last_hidden()`. `frame_table` holds the codebook embedding in float32 on the CPU. `order_of(frame)` gives the
    // order of the 12 codebooks of a frame. `on_frame(frame, hidden)` sees the hidden state that each frame starts from.
    pub async fn speak(&self, gpu: &Gpu, prompt: &[u32], depth: &DepthDecoder, frame_table: &impl WeightSource, repetition_penalty: f32, max_frames: usize, mut order_of: impl FnMut(usize) -> [u32; 12], mut on_frame: impl FnMut(usize, &[f32])) -> Result<Speech, EngineError> {
        self.read_prompt(gpu, prompt).await?;
        let word = self.bind(gpu, 1)?;
        let row = gpu.empty_storage_buffer("frame row", self.output.width() as usize);
        let mut frames: Vec<[u32; 12]> = Vec::new();
        for frame in 0..max_frames {
            on_frame(frame, &gpu.read_f32(&self.last_hidden).await?);
            let order = order_of(frame);
            let history = &frames[frames.len().saturating_sub(REPETITION_WINDOW)..];
            let codes = sample_frame(gpu, depth, &order, history, repetition_penalty).await?;
            if codes.contains(&AUDIO_EOS) {
                return Ok(Speech { frames, ended: true });
            }
            frames.push(codes);
            // The next input: the sum of the rows of the 12 codes, at the position after the prompt and the earlier frames.
            gpu.write_f32(&row, &frame_row(frame_table, &codes)?);
            word.run(gpu, &self.memory, PromptInput::Rows { rows: &row, count: 1, first: 0 }, (prompt.len() + frame) as u32).await?;
            self.keep_last_hidden(gpu, &word);
        }
        Ok(Speech { frames, ended: false })
    }
}

// The 12 codes of one frame: 3 passes of the depth decoder, each revealing the next 4 codebooks of `order`.
async fn sample_frame(gpu: &Gpu, depth: &DepthDecoder, order: &[u32; 12], history: &[[u32; 12]], repetition_penalty: f32) -> Result<[u32; 12], EngineError> {
    let mut codes = [0u32; 12];
    let mut revealed = [false; 12];
    for pick in order.chunks(PASS_CODEBOOKS) {
        let masked: Vec<bool> = revealed.iter().map(|&known| !known).collect();
        depth.write_frame(gpu, &codes, &masked)?;
        submit_within_limit(gpu, "depth decoder", depth.dispatches()).await?;
        let scores = gpu.read_f32(depth.scores()).await?;
        // Every codebook of the pick reads the scores of the same pass, as sample_audio_frame does.
        for &codebook in pick {
            let index = codebook as usize;
            let mut row = scores[index * CODES as usize..(index + 1) * CODES as usize].to_vec();
            penalize(&mut row, history.iter().map(|frame| frame[index]), repetition_penalty);
            codes[index] = best(&row);
        }
        for &codebook in pick {
            revealed[codebook as usize] = true;
        }
    }
    Ok(codes)
}

// The repetition penalty of RepetitionPenaltyLogitsProcessor: each code seen in the history, once however often,
// has its score divided by `penalty` if positive and multiplied by it if negative.
fn penalize(scores: &mut [f32], history: impl Iterator<Item = u32>, penalty: f32) {
    let mut seen = vec![false; scores.len()];
    for code in history {
        let index = code as usize;
        if index < scores.len() && !seen[index] {
            seen[index] = true;
            scores[index] = if scores[index] < 0.0 { scores[index] * penalty } else { scores[index] / penalty };
        }
    }
}

// The code with the best score. The first one wins a tie, as torch.argmax does.
fn best(scores: &[f32]) -> u32 {
    let (index, _) = scores.iter().enumerate().fold((0, f32::MIN), |best, (index, &score)| if score > best.1 { (index, score) } else { best });
    index as u32
}

// The next input of the language model: the sum of the rows of the 12 codes, codebook i at rows i x 2017 to i x 2017 + 2016.
fn frame_row(table: &impl WeightSource, codes: &[u32; 12]) -> Result<Vec<f32>, EngineError> {
    let mut sum: Vec<f32> = Vec::new();
    for (codebook, &code) in codes.iter().enumerate() {
        let row = f32_from_le_bytes(&table.read_row(FRAME_TABLE, codebook * CODES as usize + code as usize)?);
        if sum.is_empty() {
            sum = row;
        } else {
            sum.iter_mut().zip(row).for_each(|(total, value)| *total += value);
        }
    }
    Ok(sum)
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::penalize;

    // A positive score is divided and a negative one multiplied, once per code, as RepetitionPenaltyLogitsProcessor does.
    #[test]
    fn penalty_divides_positive_and_multiplies_negative_scores() {
        let mut scores = vec![2.4, -1.0, 0.5];
        penalize(&mut scores, [0, 1, 0].into_iter(), 1.2);
        assert_eq!(scores, vec![2.0, -1.2, 0.5]);
    }
}
