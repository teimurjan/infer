// The speech input on the GPU: the downsampler, the 17 encoder layers with the final norm, and the projector, bound for
// the features of one recording. Its output is one row of the language model per audio token.

// Our GPU connection, the timed submit, our error type, buffers, and the weights.
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::{GpuBuffer, MemoryCategory};
use engine_core::submit::submit_within_limit;
use engine_core::weights::GpuWeights;

// The parts of the speech input.
use super::{Downsampler, Encoder, Projector};

// The layers of the encoder.
const ENCODER_LAYERS: usize = 17;
// Dispatches per submit. The encoder has 240 dispatches for 17 layers, so a submit holds about 3 of its layers. Every
// submit must stay under the project limit on the iPhone.
const DISPATCHES_PER_SUBMIT: usize = 40;

// The speech input bound for one recording.
pub struct SpeechInput {
    _features: GpuBuffer,
    downsampler: Downsampler,
    encoder: Encoder,
    projector: Projector,
}

impl SpeechInput {
    // Bind every part for `features` [128][frames] (log_mel), with the weights of a speech file.
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, frames: u32, features: &[f32]) -> Result<Self, EngineError> {
        let input = gpu.storage_buffer_from("features", features, MemoryCategory::Activations);
        let downsampler = Downsampler::bind(gpu, weights, frames, &input)?;
        let tokens = downsampler.tokens();
        let encoder = Encoder::bind(gpu, weights, tokens, downsampler.output(), 0..ENCODER_LAYERS, true)?;
        let projector = Projector::bind(gpu, weights, tokens, encoder.output())?;
        Ok(Self { _features: input, downsampler, encoder, projector })
    }

    // Run every part, in timed submits of DISPATCHES_PER_SUBMIT dispatches. The GPU runs submits in order.
    pub async fn run(&self, gpu: &Gpu) -> Result<(), EngineError> {
        let dispatches = [self.downsampler.dispatches(), self.encoder.dispatches(), self.projector.dispatches()].concat();
        for (index, part) in dispatches.chunks(DISPATCHES_PER_SUBMIT).enumerate() {
            submit_within_limit(gpu, &format!("speech input part {index}"), part).await?;
        }
        Ok(())
    }

    // The audio rows of the language model, [tokens][2048].
    pub fn rows(&self) -> &GpuBuffer {
        self.projector.output()
    }

    // The audio tokens: one per 8 feature frames.
    pub fn tokens(&self) -> u32 {
        self.downsampler.tokens()
    }
}
