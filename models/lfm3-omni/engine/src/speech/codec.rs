// The decoder half of LiquidCodec: the 12 codes of each speech frame become 1920 samples of 24 kHz sound.
// On the CPU, each code splits into 4 numbers by the levels of the quantizer (FSQ). On the GPU: quantizer.project_out
// (48 to 256), from_quantizer (256 to 512), each frame repeated 6 times, an LFM3 model of 8 layers with the sandwich
// norm, decoder.lin (512 to 1282: the log magnitude and the angle of 641 bins), the inverse real FFT of 1280 samples
// with the Hann window, and the overlap-add with a hop of 320 samples, divided by the envelope of the window.
// CodecFront makes the windowed frames; CodecDecoder adds the overlap-add on the GPU for a whole answer, and
// codec_stream.rs does it chunk after chunk on the CPU.

// Our GPU connection, kernels, our error type, buffers, layers and weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::layers::{LayerShape, LinearShape, bind_matrix_into};
use engine_core::memory::{GpuBuffer, MemoryCategory};
use engine_core::submit::submit_within_limit;
use engine_core::weights::{GpuWeights, WeightBuffers};

// The kernels of LFM3 and the shared stack of layers.
use crate::kernels::{InverseRfftBuffers, bind_inverse_rfft, bind_overlap_add, bind_repeat_rows, bind_spectrum};
use crate::stack::{AttentionNames, Stack, StackMemory, StackSettings};

// The levels of each of the 4 numbers of a code (fsq_levels of audio_tokenizer/config.json).
const LEVELS: [u32; 4] = [8, 7, 6, 6];
// Codebooks of a frame (n_q).
const CODEBOOKS: usize = 12;
// Rows of the LFM3 model per speech frame (stft_frame_stack).
pub(super) const FRAME_STACK: u32 = 6;
// The inverse FFT: n_fft and win_length 1280, hop_length 320.
pub(super) const FFT_SIZE: u32 = 1280;
pub(super) const HOP: u32 = 320;
// The samples that the decoder drops at each end: (win_length - hop_length) / 2.
pub(super) const TRIM: u32 = (FFT_SIZE - HOP) / 2;
// The width of the LFM3 model (encoder_dim).
const WIDTH: u32 = 512;
// Dispatches per submit. Every submit must stay under the project limit on the iPhone.
const DISPATCHES_PER_SUBMIT: usize = 40;

// The layer types of lfm_config: sliding_attention in layers 2, 4 and 6, conv in the others.
const ATTENTION_LAYERS: [bool; 8] = [false, false, true, false, true, false, true, false];

// lfm_config of configuration_liquid_codec.py with decoder_window 30: 8 query heads and 2 key heads of 64 values,
// RoPE theta 1e6 on all pairs, the gate and the norms per head of LFM3, and the sandwich norm.
pub(super) const SETTINGS: StackSettings = StackSettings {
    prefix: "codec.decoder.lfm.",
    attention_layers: &ATTENTION_LAYERS,
    heads: 8,
    kv_heads: 2,
    head_dim: 64,
    window: 30,
    causal: true,
    rope_theta: 1_000_000.0,
    names: AttentionNames { query: "q_proj", key: "k_proj", value: "v_proj", output: "o_proj", query_norm: "q_norm", key_norm: "k_norm", gate: Some("gate_proj") },
    final_norm: "embedding_norm.weight",
    sandwich: true,
};

// The 48 numbers of one frame, as LiquidCodecQuantizer.decode: number j of a code is
// ((code / (L0 x ... x L(j-1))) mod Lj - Lj / 2) / (Lj / 2), with integer division, codebook after codebook.
pub fn frame_latents(codes: &[u32; 12]) -> Vec<f32> {
    let mut latents = Vec::with_capacity(CODEBOOKS * LEVELS.len());
    for &code in codes {
        let mut basis = 1;
        for &level in &LEVELS {
            let half = (level / 2) as f32;
            latents.push(((code / basis % level) as f32 - half) / half);
            basis *= level;
        }
    }
    latents
}

// The codes of `frames` frames to their windowed frames [frames x 6][1280], before the overlap-add.
pub(super) struct CodecFront {
    dispatches: Vec<Dispatch>,
    _kernels: Vec<BoundKernel>,
    stack: Stack,
    _buffers: Vec<GpuBuffer>,
    latents: GpuBuffer,
    rows: GpuBuffer,
    windowed: GpuBuffer,
}

impl CodecFront {
    // Bind every step for `frames` frames, with the codec.* weights of `weights`. Without `memory`, the LFM3 model sees
    // only these frames; with it, the frames follow the earlier rows of the memory.
    pub(super) fn bind(gpu: &Gpu, weights: &GpuWeights, frames: u32, memory: Option<&StackMemory>) -> Result<Self, EngineError> {
        let float = |name: &str| weights.float(gpu, &format!("codec.{name}"));
        let matrix = |name: &str| weights.matrix(gpu, &format!("codec.{name}"));
        let stacked = frames * FRAME_STACK;
        let latent_width = (CODEBOOKS * LEVELS.len()) as u32;
        let buffer = |label: &str, count: u32| gpu.empty_storage_buffer(label, count as usize);
        let latents = buffer("codec latents", frames * latent_width);
        let projected = buffer("codec projected", frames * 256);
        let rows = buffer("codec rows", frames * WIDTH);
        let hidden = buffer("codec hidden", stacked * WIDTH);
        let bins = FFT_SIZE / 2 + 1;
        // decoder.lin has 2 rows of zeros at the end (export_speech_out.py), so its output rows are a multiple of 4.
        let lin_rows = weights.matrix(gpu, "codec.decoder.lin.weight")?.shape[0] as u32;
        let raw = buffer("codec raw spectrum", stacked * lin_rows);
        let spectrum = buffer("codec spectrum", stacked * 2 * bins);
        let windowed = buffer("codec frames", stacked * FFT_SIZE);
        // cos and sin of 2 pi j / 1280, in float64, then float32.
        let angles: Vec<(f64, f64)> = (0..FFT_SIZE).map(|step| (std::f64::consts::TAU * f64::from(step) / f64::from(FFT_SIZE)).sin_cos()).collect();
        let cos_table = gpu.storage_buffer_from("codec cos", &angles.iter().map(|(_, cos)| *cos as f32).collect::<Vec<_>>(), MemoryCategory::Weights);
        let sin_table = gpu.storage_buffer_from("codec sin", &angles.iter().map(|(sin, _)| *sin as f32).collect::<Vec<_>>(), MemoryCategory::Weights);
        let window = float("decoder.istft.window")?;
        let linear = |rows: u32, in_features: u32, out_features: u32| LayerShape::Linear(LinearShape { rows, in_features, out_features });
        let mut kernels = vec![
            bind_matrix_into(gpu, &linear(frames, latent_width, 256), &latents, matrix("quantizer.project_out.weight")?.matrix, float("quantizer.project_out.bias")?.buffer.buffer(), &projected)?,
            bind_matrix_into(gpu, &linear(frames, 256, WIDTH), &projected, matrix("from_quantizer.weight")?.matrix, float("from_quantizer.bias")?.buffer.buffer(), &rows)?,
            bind_repeat_rows(gpu, [stacked, WIDTH, FRAME_STACK], &rows, &hidden)?,
        ];
        let stack = match memory {
            Some(memory) => Stack::bind_in(gpu, weights, &SETTINGS, stacked, &hidden, memory)?,
            None => Stack::bind(gpu, weights, &SETTINGS, stacked, &hidden, 0..ATTENTION_LAYERS.len(), true)?,
        };
        kernels.extend([
            bind_matrix_into(gpu, &linear(stacked, WIDTH, lin_rows), stack.output(), matrix("decoder.lin.weight")?.matrix, float("decoder.lin.bias")?.buffer.buffer(), &raw)?,
            bind_spectrum(gpu, [stacked, bins, lin_rows], &raw, &spectrum)?,
            bind_inverse_rfft(gpu, [stacked, FFT_SIZE], &InverseRfftBuffers { spectrum: &spectrum, cos_table: &cos_table, sin_table: &sin_table, window: window.buffer.buffer(), frames: &windowed })?,
        ]);
        let mut dispatches: Vec<Dispatch> = kernels[..3].iter().flat_map(|kernel| kernel.dispatches().iter().cloned()).collect();
        dispatches.extend(stack.dispatches().iter().cloned());
        dispatches.extend(kernels[3..].iter().flat_map(|kernel| kernel.dispatches().iter().cloned()));
        Ok(Self { dispatches, _kernels: kernels, stack, _buffers: vec![hidden, projected, raw, spectrum, cos_table, sin_table], latents, rows, windowed })
    }

    // Write the latents of the frames, one row of 12 codes per frame, for the next run.
    pub(super) fn write_codes(&self, gpu: &Gpu, frames: &[[u32; 12]]) {
        let latents: Vec<f32> = frames.iter().flat_map(frame_latents).collect();
        gpu.write_f32(&self.latents, &latents);
    }

    // Every dispatch in run order.
    pub(super) fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // The windowed frames, [frames x 6][1280].
    pub(super) fn windowed(&self) -> &GpuBuffer {
        &self.windowed
    }
}

// Run `dispatches` in timed submits of DISPATCHES_PER_SUBMIT dispatches. The GPU runs submits in order.
pub(super) async fn run_in_parts(gpu: &Gpu, dispatches: &[Dispatch]) -> Result<(), EngineError> {
    for (index, part) in dispatches.chunks(DISPATCHES_PER_SUBMIT).enumerate() {
        submit_within_limit(gpu, &format!("codec part {index}"), part).await?;
    }
    Ok(())
}

// The codec decoder bound for `frames` speech frames, with the overlap-add on the GPU.
pub struct CodecDecoder {
    dispatches: Vec<Dispatch>,
    front: CodecFront,
    _overlap: BoundKernel,
    audio: GpuBuffer,
}

impl CodecDecoder {
    // Bind every step for `frames` frames, with the codec.* weights of `weights` (weights/speech_out.bin).
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, frames: u32) -> Result<Self, EngineError> {
        let front = CodecFront::bind(gpu, weights, frames, None)?;
        let stacked = frames * FRAME_STACK;
        let audio = gpu.empty_storage_buffer("codec audio", ((stacked - 1) * HOP + FFT_SIZE - 2 * TRIM) as usize);
        let window = weights.float(gpu, "codec.decoder.istft.window")?;
        let overlap = bind_overlap_add(gpu, [stacked, FFT_SIZE, HOP, TRIM], [front.windowed(), window.buffer.buffer(), &audio])?;
        let dispatches = front.dispatches().iter().chain(overlap.dispatches()).cloned().collect();
        Ok(Self { dispatches, front, _overlap: overlap, audio })
    }

    // Write the latents of the frames, one row of 12 codes per frame, for the next run.
    pub fn write_codes(&self, gpu: &Gpu, frames: &[[u32; 12]]) {
        self.front.write_codes(gpu, frames);
    }

    // Every dispatch in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // Run every dispatch, in timed submits of DISPATCHES_PER_SUBMIT dispatches. The GPU runs submits in order.
    pub async fn run(&self, gpu: &Gpu) -> Result<(), EngineError> {
        run_in_parts(gpu, &self.dispatches).await
    }

    // The rows after from_quantizer, [frames][512].
    pub fn rows(&self) -> &GpuBuffer {
        &self.front.rows
    }

    // The output of the LFM3 model after its final norm, [frames x 6][512].
    pub fn hidden(&self) -> &GpuBuffer {
        self.front.stack.output()
    }

    // The waveform, [frames x 1920].
    pub fn audio(&self) -> &GpuBuffer {
        &self.audio
    }
}

// The waveform of `frames` (12 codes each), with the codec.* weights of `weights`: 1920 samples per frame at 24 kHz.
pub async fn decode_frames(gpu: &Gpu, weights: &GpuWeights, frames: &[[u32; 12]]) -> Result<Vec<f32>, EngineError> {
    if frames.is_empty() {
        return Ok(Vec::new());
    }
    let codec = CodecDecoder::bind(gpu, weights, frames.len() as u32)?;
    codec.write_codes(gpu, frames);
    codec.run(gpu).await?;
    gpu.read_f32(codec.audio()).await
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::frame_latents;

    // Code 0 is the lowest level of each number, and the code 8 x 7 x 6 x 6 - 1 = 2015 the highest.
    #[test]
    fn latents_of_the_lowest_and_highest_codes() {
        let low = frame_latents(&[0; 12]);
        assert_eq!(&low[..4], &[-1.0, -1.0, -1.0, -1.0]);
        let high = frame_latents(&[2015; 12]);
        // Level 8: 7 - 4 = 3, / 4. Level 7: 6 - 3 = 3, / 3. Level 6: 5 - 3 = 2, / 3.
        assert_eq!(&high[..4], &[0.75, 1.0, 2.0 / 3.0, 2.0 / 3.0]);
    }
}
