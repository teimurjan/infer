// The word-by-word loop: the whole prompt in one run, then one run per new token, with greedy choice (the token with
// the best score), as generation_config.json asks (do_sample false, repetition_penalty 1.0).

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::dispatch::{Dispatch, encode_runs};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::GpuBuffer;
use engine_core::weights::{GpuWeights, WeightSource};

// The model, its memory, its output layer and its token table.
use crate::language_model::LanguageModel;
use crate::memory::Memory;
use crate::output_layer::OutputLayer;
use crate::token_table::TokenTable;

// The two tokens that end an answer (eos_token_id in generation_config.json): <|im_end|> and <|text_end|>.
pub const STOP_IDS: [u32; 2] = [124900, 125014];

// Everything a conversation needs: the weights, the output layer, the memory, and the buffer of the token row of each word.
pub struct Generator<'a, S: WeightSource> {
    layers: &'a GpuWeights,
    table: TokenTable<'a, S>,
    output: OutputLayer<'a>,
    memory: Memory,
    word_row: GpuBuffer,
}

impl<'a, S: WeightSource> Generator<'a, S> {
    // Upload the output layer and make the memory for up to `capacity` positions.
    pub fn new(gpu: &Gpu, layers: &'a GpuWeights, table: TokenTable<'a, S>, capacity: u32) -> Result<Self, EngineError> {
        let output = OutputLayer::new(gpu, &table)?;
        let memory = Memory::new(gpu, capacity);
        let word_row = gpu.empty_storage_buffer("word row", output.width() as usize);
        Ok(Self { layers, table, output, memory, word_row })
    }

    // Answer `prompt` with up to `max_new` tokens. `on_step` sees the scores of each step before its token is chosen.
    // Returns the answer, its stop token included.
    pub async fn generate(&self, gpu: &Gpu, prompt: &[u32], max_new: usize, mut on_step: impl FnMut(usize, &[f32])) -> Result<Vec<u32>, EngineError> {
        // The prompt: one run of every prompt row, bound for this length. The token rows come first in the same submit.
        let rows = prompt.len() as u32;
        let hidden = gpu.empty_storage_buffer("prompt rows", (rows * self.output.width()) as usize);
        let prompt_rows = self.table.bind_rows(gpu, rows, &hidden)?;
        let model = LanguageModel::bind(gpu, self.layers, &self.output, &self.memory, rows, &hidden)?;
        prompt_rows.write(gpu, prompt)?;
        self.memory.set_step(gpu, 0, rows)?;
        gpu.queue.submit([encode_runs(gpu, &in_order(prompt_rows.dispatches(), model.dispatches()), 1)]);
        let mut scores = model.scores(gpu).await?;
        // One run per new token, with the model and the token row bound once for 1 row.
        let word_rows = self.table.bind_rows(gpu, 1, &self.word_row)?;
        let word = LanguageModel::bind(gpu, self.layers, &self.output, &self.memory, 1, &self.word_row)?;
        let word_dispatches = in_order(word_rows.dispatches(), word.dispatches());
        let mut answer = Vec::new();
        for step in 0..max_new {
            on_step(step, &scores);
            let token = best(&scores);
            answer.push(token);
            if STOP_IDS.contains(&token) || step + 1 == max_new {
                break;
            }
            // The new token is at position rows + step.
            self.memory.set_step(gpu, rows + step as u32, 1)?;
            word_rows.write(gpu, &[token])?;
            gpu.queue.submit([encode_runs(gpu, &word_dispatches, 1)]);
            scores = word.scores(gpu).await?;
        }
        Ok(answer)
    }
}

// The dispatches of the token rows, then those of the model, for one submit.
fn in_order(rows: &[Dispatch], model: &[Dispatch]) -> Vec<Dispatch> {
    rows.iter().chain(model).cloned().collect()
}

// The token with the best score. The first one wins a tie, as torch.argmax does.
fn best(scores: &[f32]) -> u32 {
    let (index, _) = scores.iter().enumerate().fold((0, f32::MIN), |best, (index, &score)| if score > best.1 { (index, score) } else { best });
    index as u32
}
