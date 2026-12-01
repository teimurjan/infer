// The audio encoder of LFM3-Omni after its downsampler: an LFM2 model of 17 layers and width 768, then its final norm
// (embedding_norm). It runs once over the rows of a whole recording, so every row is at positions 0 to rows - 1, and the
// memory of each layer holds exactly these rows. Each layer: hidden += branch(operator_norm(hidden)), then
// hidden += w2(silu(w1(n)) * w3(n)) with n = ffn_norm(hidden). The branch is a short convolution of 3 taps, or attention
// with 8 query heads and 4 key heads of 96 values, a norm per head, full RoPE, and a window of 32 positions.

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::{GpuBuffer, MemoryCategory};
use engine_core::weights::{GpuWeights, WeightBuffers};

// The kernels and the parts that LFM3 shares with it.
use crate::feed_forward::{Residual, bind_feed_forward, bind_residual};
use crate::kernels::{AttentionBuffers, AttentionShape, ConvBuffers, ConvShape, NormMode, RopeShape, RopeTables, bind_attention, bind_rms_norm, bind_rope, bind_short_conv};
use crate::linear::bind_linear;
use crate::rope_table::rope_table;

// The layer types of audio_encoder_config.text_config in config.json: true for full_attention, false for conv.
const ATTENTION_LAYERS: [bool; 17] = [false, false, true, false, false, true, false, false, true, false, false, true, false, false, true, true, true];
// Values per head, query heads and key heads, from the config: 768 / 8 = 96.
const HEAD_DIM: u32 = 96;
const HEADS: u32 = 8;
const KV_HEADS: u32 = 4;
// The positions that one query sees, its own included (sliding_window of audio_encoder_config).
const WINDOW: u32 = 32;
// rope_parameters.rope_theta of the encoder.
const ROPE_THETA: f32 = 1_000_000.0;
// The name prefix of the encoder weights in weights/speech_in.bin.
const PREFIX: &str = "lfm.";

// The encoder bound for `rows` rows, from `hidden` [rows][768], which it changes in place, into `output` [rows][768].
pub struct Encoder {
    dispatches: Vec<Dispatch>,
    _kernels: Vec<BoundKernel>,
    _buffers: Vec<GpuBuffer>,
    output: GpuBuffer,
}

impl Encoder {
    // Bind the layers `layers` (for example 0..17 for all of them) over `hidden`, and the final norm into the output if
    // `final_norm`. The tests bind one layer at a time.
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, rows: u32, hidden: &wgpu::Buffer, layers: std::ops::Range<usize>, final_norm: bool) -> Result<Self, EngineError> {
        let width = weights.float(gpu, &format!("{PREFIX}embedding_norm.weight"))?.shape[0] as u32;
        // The step of every layer: start at position 0, with `rows` positions.
        let step = gpu.uniform_buffer("encoder step", &[0, rows]);
        // The rotary tables of all positions: every one of the 48 pairs of a head turns.
        let table = rope_table(rows, HEAD_DIM / 2, HEAD_DIM, ROPE_THETA);
        let cos = gpu.storage_buffer_from("encoder rope cos", &table.cos, MemoryCategory::Activations);
        let sin = gpu.storage_buffer_from("encoder rope sin", &table.sin, MemoryCategory::Activations);
        let buffer = |label: &str, columns: u32| gpu.empty_storage_buffer(label, (rows * columns) as usize);
        let (normed, branch, mixed, bcx) = (buffer("normed", width), buffer("branch", width), buffer("mixed", width), buffer("bcx", 3 * width));
        let (query_raw, query) = (buffer("query raw", HEADS * HEAD_DIM), buffer("query", HEADS * HEAD_DIM));
        let (key_raw, keys, values) = (buffer("key raw", KV_HEADS * HEAD_DIM), buffer("keys", KV_HEADS * HEAD_DIM), buffer("values", KV_HEADS * HEAD_DIM));
        let history = buffer("history", width);
        let output = buffer("encoded", width);
        let mut kernels = Vec::new();
        let mut wide = Vec::new();
        for index in layers {
            let prefix = format!("{PREFIX}layers.{index}.");
            let name = |part: &str| format!("{prefix}{part}.weight");
            let float = |part: &str| weights.float(gpu, &name(part));
            kernels.push(bind_rms_norm(gpu, rows, width, hidden, float("operator_norm")?.buffer.buffer(), &normed, NormMode::Write)?);
            if ATTENTION_LAYERS[index] {
                let rope = |heads: u32| RopeShape { rows, heads, head_dim: HEAD_DIM, angles: HEAD_DIM / 2 };
                let tables = RopeTables { cos: &cos, sin: &sin };
                let shape = AttentionShape { rows, capacity: rows, heads: HEADS, kv_heads: KV_HEADS, window: WINDOW, head_dim: HEAD_DIM };
                kernels.extend([
                    bind_linear(gpu, weights, &name("self_attn.q_proj"), rows, &normed, &query_raw)?,
                    bind_linear(gpu, weights, &name("self_attn.k_proj"), rows, &normed, &key_raw)?,
                    // The whole run is in the memory at once, so the values go straight to their place.
                    bind_linear(gpu, weights, &name("self_attn.v_proj"), rows, &normed, &values)?,
                    bind_rms_norm(gpu, rows * HEADS, HEAD_DIM, &query_raw, float("self_attn.q_layernorm")?.buffer.buffer(), &query, NormMode::Write)?,
                    bind_rms_norm(gpu, rows * KV_HEADS, HEAD_DIM, &key_raw, float("self_attn.k_layernorm")?.buffer.buffer(), &keys, NormMode::Write)?,
                    bind_rope(gpu, &rope(HEADS), &step, &query, &tables)?,
                    bind_rope(gpu, &rope(KV_HEADS), &step, &keys, &tables)?,
                    bind_attention(gpu, &shape, &AttentionBuffers { step: &step, query: &query, keys: &keys, values: &values, gate: None, output: &mixed })?,
                    bind_linear(gpu, weights, &name("self_attn.out_proj"), rows, &mixed, &branch)?,
                ]);
            } else {
                let taps = float("conv.conv")?;
                let kernel = taps.shape[2] as u32;
                kernels.extend([
                    bind_linear(gpu, weights, &name("conv.in_proj"), rows, &normed, &bcx)?,
                    bind_short_conv(gpu, &ConvShape { rows, width, kernel }, &ConvBuffers { step: &step, bcx: &bcx, history: &history, taps: taps.buffer.buffer(), output: &mixed })?,
                    bind_linear(gpu, weights, &name("conv.out_proj"), rows, &mixed, &branch)?,
                ]);
            }
            kernels.push(bind_residual(gpu, weights, &prefix, Residual::Plain, [rows, width], hidden, &branch)?);
            let (feed_forward, buffers) = bind_feed_forward(gpu, weights, &prefix, rows, hidden, &normed, &branch, Residual::Plain)?;
            kernels.extend(feed_forward);
            wide.extend(buffers);
        }
        if final_norm {
            kernels.push(bind_rms_norm(gpu, rows, width, hidden, weights.float(gpu, &format!("{PREFIX}embedding_norm.weight"))?.buffer.buffer(), &output, NormMode::Write)?);
        }
        let dispatches = kernels.iter().flat_map(|kernel| kernel.dispatches().iter().cloned()).collect();
        let buffers = [vec![step, cos, sin, normed, branch, mixed, bcx, query_raw, query, key_raw, keys, values, history], wide].into_iter().flatten().collect();
        Ok(Self { dispatches, _kernels: kernels, _buffers: buffers, output })
    }

    // Every dispatch in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // The rows after the final norm, [rows][768].
    pub fn output(&self) -> &GpuBuffer {
        &self.output
    }
}
