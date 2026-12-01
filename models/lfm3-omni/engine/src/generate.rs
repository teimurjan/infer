// The word-by-word loop: the prompt in runs of up to PROMPT_CHUNK_ROWS tokens, then one run per new token, with greedy
// choice (the token with the best score), as generation_config.json asks (do_sample false, repetition_penalty 1.0).
// Every submit is timed and must stay under the project limit of engine-core.

// A clock that works natively and in the browser.
use web_time::Instant;

// Our GPU connection, the timed submit, our error type, buffers, and the weights.
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::GpuBuffer;
use engine_core::submit::submit_within_limit;
use engine_core::weights::{GpuWeights, WeightSource};

// The model, its memory, its output layer and its token table.
use crate::language_model::LanguageModel;
use crate::memory::Memory;
use crate::output_layer::OutputLayer;
use crate::token_table::{TokenRows, TokenTable};

// The two tokens that end an answer (eos_token_id in generation_config.json): <|im_end|> and <|text_end|>.
pub const STOP_IDS: [u32; 2] = [124900, 125014];
// Prompt tokens per run. A run of all 353 prompt tokens would take seconds on the iPhone, so the prompt goes in parts.
const PROMPT_CHUNK_ROWS: u32 = 32;

// The model bound for runs of `rows` tokens, with the buffer of its token rows.
struct Run<'a, S: WeightSource> {
    rows: u32,
    hidden: GpuBuffer,
    token_rows: TokenRows<'a, S>,
    model: LanguageModel,
}

impl<'a, S: WeightSource> Run<'a, S> {
    // Bind the token rows and the model for runs of `rows` tokens.
    fn bind(gpu: &Gpu, layers: &GpuWeights, table: &TokenTable<'a, S>, output: &OutputLayer, memory: &Memory, rows: u32) -> Result<Self, EngineError> {
        let hidden = gpu.empty_storage_buffer("token rows", (rows * output.width()) as usize);
        let token_rows = table.bind_rows(gpu, rows, &hidden)?;
        let model = LanguageModel::bind(gpu, layers, output, memory, rows, &hidden)?;
        Ok(Self { rows, hidden, token_rows, model })
    }

    // Run the tokens `ids` at positions `start` on, one timed submit per group of layers. The token rows go first.
    async fn run(&self, gpu: &Gpu, memory: &Memory, ids: &[u32], start: u32) -> Result<(), EngineError> {
        memory.set_step(gpu, start, self.rows)?;
        self.token_rows.write(gpu, ids, &self.hidden)?;
        for (index, group) in self.model.submits().iter().enumerate() {
            let first = if index == 0 { self.token_rows.dispatches() } else { &[] };
            submit_within_limit(gpu, &format!("language model part {index}"), &[first, group].concat()).await?;
        }
        Ok(())
    }
}

// What one answer measured, besides its tokens.
pub struct Timings {
    // Seconds of the whole prompt, with its submits and the read-back of its scores.
    pub prompt_seconds: f64,
    // Seconds of each new token after the first: its run and the read-back of its scores.
    pub word_seconds: Vec<f64>,
}

// Everything a conversation needs: the weights, the output layer and the memory.
pub struct Generator<'a, S: WeightSource> {
    layers: &'a GpuWeights,
    table: TokenTable<'a, S>,
    output: OutputLayer<'a>,
    memory: Memory,
}

impl<'a, S: WeightSource> Generator<'a, S> {
    // Upload the output layer and make the memory for up to `capacity` positions.
    pub fn new(gpu: &Gpu, layers: &'a GpuWeights, table: TokenTable<'a, S>, capacity: u32) -> Result<Self, EngineError> {
        let output = OutputLayer::new(gpu, &table)?;
        let memory = Memory::new(gpu, capacity);
        Ok(Self { layers, table, output, memory })
    }

    // Answer `prompt` with up to `max_new` tokens. `on_step` sees the scores of each step before its token is chosen.
    // Returns the answer, its stop token included, and its timings.
    pub async fn generate(&self, gpu: &Gpu, prompt: &[u32], max_new: usize, on_step: impl FnMut(usize, &[f32])) -> Result<(Vec<u32>, Timings), EngineError> {
        let started = Instant::now();
        let scores = self.read_prompt(gpu, prompt).await?;
        let prompt_seconds = started.elapsed().as_secs_f64();
        let (answer, word_seconds) = self.answer_words(gpu, prompt.len() as u32, scores, max_new, on_step).await?;
        Ok((answer, Timings { prompt_seconds, word_seconds }))
    }

    // Run the prompt into the memory, in full chunks and then the rest. Returns the scores of the first answer token.
    pub async fn read_prompt(&self, gpu: &Gpu, prompt: &[u32]) -> Result<Vec<f32>, EngineError> {
        let chunk = PROMPT_CHUNK_ROWS.min(prompt.len() as u32);
        let full = self.bind(gpu, chunk)?;
        let rest = prompt.len() as u32 % chunk;
        let last = if rest == 0 { None } else { Some(self.bind(gpu, rest)?) };
        let mut last_run = &full;
        for (index, ids) in prompt.chunks(chunk as usize).enumerate() {
            last_run = if ids.len() as u32 == chunk { &full } else { last.as_ref().ok_or(EngineError::EmptyInput)? };
            last_run.run(gpu, &self.memory, ids, index as u32 * chunk).await?;
        }
        last_run.model.scores(gpu).await
    }

    // Choose up to `max_new` tokens, one run each, after `start` positions of the memory, from the scores of the first one.
    // `on_step` sees the scores of each step before its token is chosen. Returns the tokens and the seconds of each run.
    pub async fn answer_words(&self, gpu: &Gpu, start: u32, mut scores: Vec<f32>, max_new: usize, mut on_step: impl FnMut(usize, &[f32])) -> Result<(Vec<u32>, Vec<f64>), EngineError> {
        let word = self.bind(gpu, 1)?;
        let mut answer = Vec::new();
        let mut word_seconds = Vec::new();
        for step in 0..max_new {
            on_step(step, &scores);
            let token = best(&scores);
            answer.push(token);
            if STOP_IDS.contains(&token) || step + 1 == max_new {
                break;
            }
            // The new token is at position start + step.
            let started = Instant::now();
            word.run(gpu, &self.memory, &[token], start + step as u32).await?;
            scores = word.model.scores(gpu).await?;
            word_seconds.push(started.elapsed().as_secs_f64());
        }
        Ok((answer, word_seconds))
    }

    // The model and its token rows for runs of `rows` tokens.
    fn bind(&self, gpu: &Gpu, rows: u32) -> Result<Run<'a, S>, EngineError> {
        Run::bind(gpu, self.layers, &self.table, &self.output, &self.memory, rows)
    }
}

// The token with the best score. The first one wins a tie, as torch.argmax does.
fn best(scores: &[f32]) -> u32 {
    let (index, _) = scores.iter().enumerate().fold((0, f32::MIN), |best, (index, &score)| if score > best.1 { (index, score) } else { best });
    index as u32
}
