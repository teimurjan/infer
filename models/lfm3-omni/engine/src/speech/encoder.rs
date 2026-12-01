// The audio encoder of LFM3-Omni after its downsampler: an LFM2 model of 17 layers and width 768, then its final norm
// (embedding_norm), as a stack of stack.rs. The branch of a layer is a short convolution of 3 taps, or attention with
// 8 query heads and 4 key heads of 96 values, a norm per head, full RoPE, no gate, and a causal window of 32 positions.

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::dispatch::Dispatch;
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::GpuBuffer;
use engine_core::weights::GpuWeights;

// The shared stack of layers.
use crate::stack::{AttentionNames, Stack, StackSettings};

// The layer types of audio_encoder_config.text_config in config.json: true for full_attention, false for conv.
const ATTENTION_LAYERS: [bool; 17] = [false, false, true, false, false, true, false, false, true, false, false, true, false, false, true, true, true];

// The encoder of config.json: 768 / 8 = 96 values per head, the window of sliding_window, rope_theta 1e6.
const SETTINGS: StackSettings = StackSettings {
    prefix: "lfm.",
    attention_layers: &ATTENTION_LAYERS,
    heads: 8,
    kv_heads: 4,
    head_dim: 96,
    window: 32,
    causal: true,
    rope_theta: 1_000_000.0,
    names: AttentionNames { query: "q_proj", key: "k_proj", value: "v_proj", output: "out_proj", query_norm: "q_layernorm", key_norm: "k_layernorm", gate: None },
    final_norm: "embedding_norm.weight",
    sandwich: false,
};

// The encoder bound for `rows` rows, from `hidden` [rows][768], which it changes in place, into `output` [rows][768].
pub struct Encoder(Stack);

impl Encoder {
    // Bind the layers `layers` (for example 0..17 for all of them) over `hidden`, and the final norm into the output if
    // `final_norm`. The tests bind one layer at a time.
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, rows: u32, hidden: &wgpu::Buffer, layers: std::ops::Range<usize>, final_norm: bool) -> Result<Self, EngineError> {
        Ok(Self(Stack::bind(gpu, weights, &SETTINGS, rows, hidden, layers, final_norm)?))
    }

    // Every dispatch in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        self.0.dispatches()
    }

    // The rows after the final norm, [rows][768].
    pub fn output(&self) -> &GpuBuffer {
        self.0.output()
    }
}
