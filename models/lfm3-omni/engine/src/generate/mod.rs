// The word-by-word loop: the prompt in runs of up to PROMPT_CHUNK_ROWS tokens, then one run per new token, with greedy
// choice (the token with the best score), as generation_config.json asks (do_sample false, repetition_penalty 1.0).
// Every submit is timed and must stay under the project limit of engine-core.

// A clock that works natively and in the browser.
use web_time::Instant;

// Our GPU connection, the timed submit, our error type, buffers, and the weights.
use engine_core::dispatch::encode_runs;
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
// Bytes of one float32 value.
const F32_BYTES: u64 = 4;

// The input rows of a run: token ids, whose rows come from the token table, or rows that are on the GPU already,
// [tokens][width], for a prompt with audio rows in it or for one speech frame. A run of rows reads `count` rows from row `first` on.
#[derive(Clone, Copy)]
pub enum PromptInput<'b> {
    Ids(&'b [u32]),
    Rows { rows: &'b wgpu::Buffer, count: u32, first: u32 },
}

impl PromptInput<'_> {
    // Tokens in the prompt.
    fn len(&self) -> u32 {
        match self {
            Self::Ids(ids) => ids.len() as u32,
            Self::Rows { count, .. } => *count,
        }
    }
}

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

    // Run prompt tokens `start` to `start + rows` of `input` (or the one word of `input`) at their positions, one timed
    // submit per group of layers. Token rows from ids go first in the first submit. Rows of the GPU are copied in before.
    async fn run(&self, gpu: &Gpu, memory: &Memory, input: PromptInput<'_>, start: u32) -> Result<(), EngineError> {
        memory.set_step(gpu, start, self.rows)?;
        let token_dispatches = match input {
            PromptInput::Ids(ids) => {
                self.token_rows.write(gpu, ids, &self.hidden)?;
                self.token_rows.dispatches()
            }
            PromptInput::Rows { rows, first, .. } => {
                // The rows of this run, copied into the buffer that the model reads. The queue runs it before the submits below.
                let row_bytes = self.hidden.size() / u64::from(self.rows);
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                encoder.copy_buffer_to_buffer(rows, u64::from(first) * row_bytes, &self.hidden, 0, self.hidden.size());
                gpu.queue.submit([encoder.finish()]);
                &[]
            }
        };
        for (index, group) in self.model.submits().iter().enumerate() {
            let first = if index == 0 { token_dispatches } else { &[] };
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

// Everything a conversation needs: the weights, the output layer, the memory, and the last row of the last run.
pub struct Generator<'a, S: WeightSource> {
    layers: &'a GpuWeights,
    table: TokenTable<'a, S>,
    output: OutputLayer<'a>,
    memory: Memory,
    last_hidden: GpuBuffer,
}

impl<'a, S: WeightSource> Generator<'a, S> {
    // Upload the output layer and make the memory for up to `capacity` positions.
    pub fn new(gpu: &Gpu, layers: &'a GpuWeights, table: TokenTable<'a, S>, capacity: u32) -> Result<Self, EngineError> {
        let output = OutputLayer::new(gpu, &table)?;
        let memory = Memory::new(gpu, capacity);
        let last_hidden = gpu.empty_storage_buffer("last hidden of the conversation", output.width() as usize);
        Ok(Self { layers, table, output, memory, last_hidden })
    }

    // The last row of the last run after the final norm, [width]. The depth decoder binds to it.
    pub fn last_hidden(&self) -> &GpuBuffer {
        &self.last_hidden
    }

    // Copy the last row of `run` into last_hidden. The queue runs it after the submits of the run.
    fn keep_last_hidden(&self, gpu: &Gpu, run: &Run<'a, S>) {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(run.model.last_row(), 0, &self.last_hidden, 0, self.last_hidden.size());
        gpu.queue.submit([encoder.finish()]);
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

    // Run the prompt of token ids into the memory. Returns the scores of the first answer token.
    pub async fn read_prompt(&self, gpu: &Gpu, prompt: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.read_input(gpu, PromptInput::Ids(prompt)).await
    }

    // Run a prompt whose `<|audio|>` tokens (`audio_token`) take the rows of `audio` [audio_rows][width], in place of the
    // rows of the token table, as masked_scatter in Lfm3OmniModel.forward. The audio tokens must be one span.
    pub async fn read_prompt_with_audio(&self, gpu: &Gpu, prompt: &[u32], audio_token: u32, audio: &wgpu::Buffer, audio_rows: u32) -> Result<Vec<f32>, EngineError> {
        let first = audio_span(prompt, audio_token, audio_rows)?;
        // The rows of every prompt token, from the token table.
        let count = prompt.len() as u32;
        let rows = gpu.empty_storage_buffer("prompt rows", (count * self.output.width()) as usize);
        let token_rows = self.table.bind_rows(gpu, count, &rows)?;
        token_rows.write(gpu, prompt, &rows)?;
        gpu.queue.submit([encode_runs(gpu, token_rows.dispatches(), 1)]);
        // The audio rows over the rows of their placeholders.
        let row_bytes = u64::from(self.output.width()) * F32_BYTES;
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(audio, 0, &rows, u64::from(first) * row_bytes, u64::from(audio_rows) * row_bytes);
        gpu.queue.submit([encoder.finish()]);
        self.read_input(gpu, PromptInput::Rows { rows: &rows, count, first: 0 }).await
    }

    // Run `input` into the memory, in full chunks and then the rest. Returns the scores of the first answer token.
    async fn read_input(&self, gpu: &Gpu, input: PromptInput<'_>) -> Result<Vec<f32>, EngineError> {
        let length = input.len();
        let chunk = PROMPT_CHUNK_ROWS.min(length);
        let full = self.bind(gpu, chunk)?;
        let rest = length % chunk;
        let last = if rest == 0 { None } else { Some(self.bind(gpu, rest)?) };
        let mut last_run = &full;
        for start in (0..length).step_by(chunk as usize) {
            let rows = chunk.min(length - start);
            last_run = if rows == chunk { &full } else { last.as_ref().ok_or(EngineError::EmptyInput)? };
            // The ids of this chunk, or the rows of the same buffer from row `start` on.
            let part = match input {
                PromptInput::Ids(ids) => PromptInput::Ids(&ids[start as usize..(start + rows) as usize]),
                PromptInput::Rows { rows: buffer, first, .. } => PromptInput::Rows { rows: buffer, count: rows, first: first + start },
            };
            last_run.run(gpu, &self.memory, part, start).await?;
        }
        self.keep_last_hidden(gpu, last_run);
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
            word.run(gpu, &self.memory, PromptInput::Ids(&[token]), start + step as u32).await?;
            self.keep_last_hidden(gpu, &word);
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

// The first position of the `<|audio|>` tokens of `prompt`. They must be one span of `audio_rows` tokens.
fn audio_span(prompt: &[u32], audio_token: u32, audio_rows: u32) -> Result<u32, EngineError> {
    let positions: Vec<usize> = prompt.iter().enumerate().filter(|(_, id)| **id == audio_token).map(|(position, _)| position).collect();
    if positions.len() != audio_rows as usize {
        return Err(EngineError::TensorLength { tensor: "audio tokens of the prompt", actual: positions.len(), expected: audio_rows as usize });
    }
    let first = positions.first().copied().unwrap_or(0);
    // One span: position i of the list is first + i.
    if positions.iter().enumerate().any(|(index, &position)| position != first + index) {
        return Err(EngineError::WeightLayout("the audio tokens of the prompt are not one span".to_string()));
    }
    Ok(first as u32)
}

// speak.rs: the speech frames of an answer, with the depth decoder.
mod speak;
// frame_table.rs: the next input after a speech frame, from the float32 or the packed codebook embedding.
mod frame_table;
pub use frame_table::FrameTable;

pub use speak::{AUDIO_EOS, Speaker, Speech};

// The token with the best score. The first one wins a tie, as torch.argmax does.
fn best(scores: &[f32]) -> u32 {
    let (index, _) = scores.iter().enumerate().fold((0, f32::MIN), |best, (index, &score)| if score > best.1 { (index, score) } else { best });
    index as u32
}
