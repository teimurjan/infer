// Lfm3OmniDepthDecoder: the scores of the 12 codebooks of one speech frame, from the last hidden state of the language
// model. depth_linear (2048 to 12 x 1024) gives one slot per codebook. Each slot adds the embedding of its code, or the
// mask embedding while its code is hidden. A bidirectional LFM3 model of 3 attention layers and its final norm run over
// the 12 slots, and each codebook scores its 2017 codes with its own norm and its own table (tied).
// The decoder is bound once to the hidden state, and runs once per pass: the CPU writes the codes and the mask first.

// Our GPU connection, kernels, our error type, buffers, layers and weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::layers::{LayerShape, LinearShape, bind_matrix_into};
use engine_core::memory::{GpuBuffer, MemoryCategory};
use engine_core::weights::{GpuWeights, WeightBuffers};

// The kernels of LFM3 and the shared stack of layers.
use crate::kernels::{NormMode, SlotBuffers, bind_rms_norm, bind_slot_inputs, bind_slot_scores, code_tables};
use crate::stack::{AttentionNames, Stack, StackSettings};

// Codebooks of a frame, values of a slot, and codes of a codebook (config.json: num_codebooks, depth_config.hidden_size, codebook_size).
pub const CODEBOOKS: u32 = 12;
const WIDTH: u32 = 1024;
pub const CODES: u32 = 2017;
// The layers of depth_config: three full_attention layers.
const ATTENTION_LAYERS: [bool; 3] = [true, true, true];

// depth_config of config.json: 32 query heads and 8 key heads of 32 values, RoPE theta 1e6 on all pairs, no window,
// and the attention over the slots is bidirectional.
const SETTINGS: StackSettings = StackSettings {
    prefix: "depth.model.",
    attention_layers: &ATTENTION_LAYERS,
    heads: 32,
    kv_heads: 8,
    head_dim: 32,
    window: 0,
    causal: false,
    rope_theta: 1_000_000.0,
    names: AttentionNames { query: "q_proj", key: "k_proj", value: "v_proj", output: "o_proj", query_norm: "q_norm", key_norm: "k_norm", gate: Some("gate_proj") },
    final_norm: "embedding_norm.weight",
    sandwich: false,
};

// The depth decoder bound to one hidden state.
pub struct DepthDecoder {
    dispatches: Vec<Dispatch>,
    _kernels: Vec<BoundKernel>,
    _stack: Stack,
    _buffers: Vec<GpuBuffer>,
    frame: GpuBuffer,
    scores: GpuBuffer,
}

impl DepthDecoder {
    // Bind every step to `hidden` [2048], with the depth.* weights of `weights` (weights/speech_out.bin).
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, hidden: &wgpu::Buffer) -> Result<Self, EngineError> {
        let float = |name: &str| weights.float(gpu, &format!("depth.{name}"));
        let linear = weights.matrix(gpu, "depth.depth_linear.weight")?;
        let in_features = linear.shape[1] as u32;
        let slots = gpu.empty_storage_buffer("depth slots", (CODEBOOKS * WIDTH) as usize);
        // The codes, then the mask, of one pass. The buffer helper counts 4-byte values.
        let frame = gpu.empty_storage_buffer("depth frame", (2 * CODEBOOKS) as usize);
        let normed = gpu.empty_storage_buffer("depth normed", (CODEBOOKS * WIDTH) as usize);
        let ones = gpu.storage_buffer_from("depth unit norm", &vec![1.0; WIDTH as usize], MemoryCategory::Weights);
        let scores = gpu.empty_storage_buffer("depth scores", (CODEBOOKS * CODES) as usize);
        // The 12 code tables as one table [12 x 2017][1024], float32 or packed.
        let tables = weights.matrix(gpu, "depth.code_tables")?;
        if tables.shape[..] != [(CODEBOOKS * CODES) as usize, WIDTH as usize] {
            return Err(EngineError::WeightShape { name: "depth.code_tables".to_string(), shape: tables.shape.clone(), expected: format!("[{}, {WIDTH}]", CODEBOOKS * CODES) });
        }
        let tables = code_tables(&tables.matrix, WIDTH)?;
        let shape = [CODEBOOKS, WIDTH, CODES];
        let mut kernels = vec![
            bind_matrix_into(gpu, &LayerShape::Linear(LinearShape { rows: 1, in_features, out_features: CODEBOOKS * WIDTH }), hidden, linear.matrix, float("depth_linear.bias")?.buffer.buffer(), &slots)?,
            bind_slot_inputs(gpu, shape, &SlotBuffers { frame: &frame, mask_embedding: float("mask_embedding")?.buffer.buffer(), tables: &tables, slots: &slots })?,
        ];
        let stack = Stack::bind(gpu, weights, &SETTINGS, CODEBOOKS, &slots, 0..ATTENTION_LAYERS.len(), true)?;
        kernels.extend([
            bind_rms_norm(gpu, CODEBOOKS, WIDTH, stack.output(), &ones, &normed, NormMode::Write)?,
            bind_slot_scores(gpu, shape, &normed, float("code_norms")?.buffer.buffer(), &tables, &scores)?,
        ]);
        let mut dispatches: Vec<Dispatch> = kernels[..2].iter().flat_map(|kernel| kernel.dispatches().iter().cloned()).collect();
        dispatches.extend(stack.dispatches().iter().cloned());
        dispatches.extend(kernels[2..].iter().flat_map(|kernel| kernel.dispatches().iter().cloned()));
        Ok(Self { dispatches, _kernels: kernels, _stack: stack, _buffers: vec![slots, normed, ones], frame, scores })
    }

    // Write the codes and the mask of the next pass. A masked slot's code is not read.
    pub fn write_frame(&self, gpu: &Gpu, codes: &[u32], masked: &[bool]) -> Result<(), EngineError> {
        if codes.len() != CODEBOOKS as usize || masked.len() != CODEBOOKS as usize {
            return Err(EngineError::TensorLength { tensor: "depth frame", actual: codes.len().max(masked.len()), expected: CODEBOOKS as usize });
        }
        // A code past the table would read the table of the next codebook.
        if let Some(&code) = codes.iter().zip(masked).find(|(code, hidden)| !**hidden && **code >= CODES).map(|(code, _)| code) {
            return Err(EngineError::TensorLength { tensor: "depth code", actual: code as usize, expected: CODES as usize });
        }
        let values: Vec<u32> = codes.iter().copied().chain(masked.iter().map(|&hidden| u32::from(hidden))).collect();
        gpu.write_u32(&self.frame, &values);
        Ok(())
    }

    // Every dispatch of one pass, in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // The scores of the last pass, [12][2017].
    pub fn scores(&self) -> &GpuBuffer {
        &self.scores
    }
}
