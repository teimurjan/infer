// A stack of LFM2 or LFM3 layers, run over a whole short sequence at once: the audio encoder (17 LFM2 layers over the
// rows of a recording), the depth decoder (3 LFM3 layers over the 12 slots of a frame), and the decoder of the codec
// (8 LFM3 layers with the sandwich norm over 6 rows per speech frame).
// Stack::bind runs every row at positions 0 to rows - 1, with a memory that holds exactly these rows. Stack::bind_in runs
// the rows from the start position of a StackMemory that the caller keeps, so a stream of runs (the codec, chunk after
// chunk) sees the earlier rows, as a cache of the official model does. Each layer:
// hidden += branch(operator_norm(hidden)), then hidden += w2(silu(w1(n)) * w3(n)) with n = ffn_norm(hidden).
// With the sandwich norm, each branch is normed again before the add (post_operator_norm, post_ffn_norm).
// The branch is a short convolution, or attention with a norm per head and RoPE on all pairs.

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::{GpuBuffer, MemoryCategory};
use engine_core::weights::{GpuWeights, WeightBuffers};

// The kernels and the parts that LFM3 shares with it.
use crate::feed_forward::{Residual, bind_feed_forward, bind_residual};
use crate::kernels::{AttentionBuffers, AttentionShape, ConvBuffers, ConvShape, NormMode, RopeShape, RopeTables, Target, bind_attention, bind_copy_rows, bind_rms_norm, bind_rope, bind_short_conv};
use crate::linear::bind_linear;
use crate::rope_table::rope_table;

// The weight names of the attention branch, after "<prefix>layers.<i>.self_attn.".
pub struct AttentionNames {
    pub query: &'static str,
    pub key: &'static str,
    pub value: &'static str,
    pub output: &'static str,
    pub query_norm: &'static str,
    pub key_norm: &'static str,
    // The gate per head of LFM3, or None for LFM2.
    pub gate: Option<&'static str>,
}

// The settings of a stack.
pub struct StackSettings {
    // The start of every weight name, for example "lfm.".
    pub prefix: &'static str,
    // For each layer: true for attention, false for a short convolution.
    pub attention_layers: &'static [bool],
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    // The positions that one query sees, its own included, or 0 for all of them.
    pub window: u32,
    // True: a query sees only the positions before it. False: every position.
    pub causal: bool,
    pub rope_theta: f32,
    pub names: AttentionNames,
    // The weight of the final norm, after the prefix.
    pub final_norm: &'static str,
    // True: each branch is normed again before the add (use_sandwich_norm of LFM3).
    pub sandwich: bool,
}

// What one layer keeps between runs.
enum LayerKeep {
    // h of every position: [capacity][width].
    Conv { history: GpuBuffer },
    // The keys and values of every position: [capacity][kv_heads][head_dim] each.
    Attention { keys: GpuBuffer, values: GpuBuffer },
}

// The memory of a stack for up to `capacity` rows: what each layer keeps, the step buffer and the rotary tables.
pub struct StackMemory {
    capacity: u32,
    // [start, rows after the run]: where the next run starts, and the positions that exist after it.
    step: GpuBuffer,
    cos: GpuBuffer,
    sin: GpuBuffer,
    layers: Vec<LayerKeep>,
}

impl StackMemory {
    // An empty memory of every layer of `settings`, for up to `capacity` rows.
    pub fn new(gpu: &Gpu, weights: &GpuWeights, settings: &StackSettings, capacity: u32) -> Result<Self, EngineError> {
        let width = weights.float(gpu, &format!("{}{}", settings.prefix, settings.final_norm))?.shape[0] as u32;
        let rows = |label: &str, columns: u32| gpu.empty_storage_buffer(label, (capacity * columns) as usize);
        let layers = settings.attention_layers.iter().map(|&attention| {
            let kv = settings.kv_heads * settings.head_dim;
            if attention { LayerKeep::Attention { keys: rows("stack keys", kv), values: rows("stack values", kv) } } else { LayerKeep::Conv { history: rows("stack history", width) } }
        }).collect();
        // The rotary tables of all positions: every pair of a head turns.
        let table = rope_table(capacity, settings.head_dim / 2, settings.head_dim, settings.rope_theta);
        let cos = gpu.storage_buffer_from("stack rope cos", &table.cos, MemoryCategory::Activations);
        let sin = gpu.storage_buffer_from("stack rope sin", &table.sin, MemoryCategory::Activations);
        Ok(Self { capacity, step: gpu.writable_uniform_buffer("stack step", &[0, 0]), cos, sin, layers })
    }

    // Before a run of `rows` rows from position `start`: tell the kernels where it starts.
    pub fn set_step(&self, gpu: &Gpu, start: u32, rows: u32) -> Result<(), EngineError> {
        // A position past the memory would write outside its buffers.
        if start + rows > self.capacity {
            return Err(EngineError::TooManyValues { count: (start + rows) as usize, max: self.capacity as usize });
        }
        gpu.write_u32(&self.step, &[start, start + rows]);
        Ok(())
    }
}

// A stack bound for `rows` rows, from `hidden` [rows][width], which it changes in place, into `output` [rows][width].
pub struct Stack {
    dispatches: Vec<Dispatch>,
    _kernels: Vec<BoundKernel>,
    _buffers: Vec<GpuBuffer>,
    // The memory of Stack::bind. Stack::bind_in uses the memory of the caller.
    _memory: Option<StackMemory>,
    output: GpuBuffer,
}

impl Stack {
    // Bind the layers `layers` over `hidden`, and the final norm into the output if `final_norm`, with a memory of just
    // these rows at positions 0 to rows - 1. The tests bind one layer at a time.
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, settings: &StackSettings, rows: u32, hidden: &wgpu::Buffer, layers: std::ops::Range<usize>, final_norm: bool) -> Result<Self, EngineError> {
        let memory = StackMemory::new(gpu, weights, settings, rows)?;
        memory.set_step(gpu, 0, rows)?;
        // The run is the whole memory, so the new keys and values are written straight into it.
        let mut stack = Self::bind_layers(gpu, weights, settings, rows, hidden, layers, final_norm, &memory, true)?;
        stack._memory = Some(memory);
        Ok(stack)
    }

    // Bind every layer and the final norm for runs of `rows` rows from the start position of `memory`, which the caller
    // keeps and moves with set_step before each run.
    pub fn bind_in(gpu: &Gpu, weights: &GpuWeights, settings: &StackSettings, rows: u32, hidden: &wgpu::Buffer, memory: &StackMemory) -> Result<Self, EngineError> {
        Self::bind_layers(gpu, weights, settings, rows, hidden, 0..settings.attention_layers.len(), true, memory, false)
    }

    // The layers of Stack::bind and Stack::bind_in. With `direct`, the run starts at position 0 and fills the memory, so
    // the keys and values go straight into it; otherwise they are copied to their positions after the start.
    #[allow(clippy::too_many_arguments)]
    fn bind_layers(gpu: &Gpu, weights: &GpuWeights, settings: &StackSettings, rows: u32, hidden: &wgpu::Buffer, layers: std::ops::Range<usize>, final_norm: bool, memory: &StackMemory, direct: bool) -> Result<Self, EngineError> {
        let prefix = settings.prefix;
        let width = weights.float(gpu, &format!("{prefix}{}", settings.final_norm))?.shape[0] as u32;
        let (heads, kv_heads, head_dim) = (settings.heads, settings.kv_heads, settings.head_dim);
        let (step, cos, sin) = (&memory.step, &memory.cos, &memory.sin);
        let buffer = |label: &str, columns: u32| gpu.empty_storage_buffer(label, (rows * columns) as usize);
        let (normed, branch, mixed, bcx) = (buffer("normed", width), buffer("branch", width), buffer("mixed", heads * head_dim), buffer("bcx", 3 * width));
        let (query_raw, query) = (buffer("query raw", heads * head_dim), buffer("query", heads * head_dim));
        let (key_raw, key, value) = (buffer("key raw", kv_heads * head_dim), buffer("key", kv_heads * head_dim), buffer("value", kv_heads * head_dim));
        let gate = buffer("gate", heads);
        let output = buffer("stack output", width);
        let mut kernels = Vec::new();
        let mut wide = Vec::new();
        // How each branch joins the hidden state.
        let (branch_residual, ffn_residual) = if settings.sandwich { (Residual::PostNorm("post_operator_norm"), Residual::PostNorm("post_ffn_norm")) } else { (Residual::Plain, Residual::Plain) };
        for index in layers {
            let layer = format!("{prefix}layers.{index}.");
            let name = |part: &str| format!("{layer}{part}.weight");
            let float = |part: &str| weights.float(gpu, &name(part));
            let attention_name = |part: &str| format!("self_attn.{part}");
            kernels.push(bind_rms_norm(gpu, rows, width, hidden, float("operator_norm")?.buffer.buffer(), &normed, NormMode::Write)?);
            if let LayerKeep::Attention { keys, values } = &memory.layers[index] {
                let names = &settings.names;
                let rope = |heads: u32| RopeShape { rows, heads, head_dim, angles: head_dim / 2 };
                let tables = RopeTables { cos, sin };
                let shape = AttentionShape { rows, capacity: memory.capacity, heads, kv_heads, window: settings.window, head_dim, causal: settings.causal };
                // Where the new keys and values are made: straight in the memory, or in buffers of this run.
                let (new_key, new_value) = if direct { (&**keys, &**values) } else { (&*key, &*value) };
                kernels.extend([
                    bind_linear(gpu, weights, &name(&attention_name(names.query)), rows, &normed, &query_raw)?,
                    bind_linear(gpu, weights, &name(&attention_name(names.key)), rows, &normed, &key_raw)?,
                    bind_linear(gpu, weights, &name(&attention_name(names.value)), rows, &normed, new_value)?,
                    bind_rms_norm(gpu, rows * heads, head_dim, &query_raw, float(&attention_name(names.query_norm))?.buffer.buffer(), &query, NormMode::Write)?,
                    bind_rms_norm(gpu, rows * kv_heads, head_dim, &key_raw, float(&attention_name(names.key_norm))?.buffer.buffer(), new_key, NormMode::Write)?,
                    bind_rope(gpu, &rope(heads), step, &query, &tables)?,
                    bind_rope(gpu, &rope(kv_heads), step, new_key, &tables)?,
                ]);
                if !direct {
                    // Copy the new rows of keys and values into the memory, at their positions after the start.
                    let store = |source: &wgpu::Buffer, target: &wgpu::Buffer| bind_copy_rows(gpu, [rows, kv_heads * head_dim, 0], Target::AtStart, step, source, target);
                    kernels.extend([store(&key, keys)?, store(&value, values)?]);
                }
                if let Some(gate_name) = names.gate {
                    kernels.push(bind_linear(gpu, weights, &name(&attention_name(gate_name)), rows, &normed, &gate)?);
                }
                let gate = names.gate.map(|_| &*gate);
                kernels.extend([
                    bind_attention(gpu, &shape, &AttentionBuffers { step, query: &query, keys, values, gate, output: &mixed })?,
                    bind_linear(gpu, weights, &name(&attention_name(names.output)), rows, &mixed, &branch)?,
                ]);
            } else if let LayerKeep::Conv { history } = &memory.layers[index] {
                let taps = float("conv.conv")?;
                let kernel = taps.shape[2] as u32;
                kernels.extend([
                    bind_linear(gpu, weights, &name("conv.in_proj"), rows, &normed, &bcx)?,
                    bind_short_conv(gpu, &ConvShape { rows, width, kernel }, &ConvBuffers { step, bcx: &bcx, history, taps: taps.buffer.buffer(), output: &mixed })?,
                    bind_linear(gpu, weights, &name("conv.out_proj"), rows, &mixed, &branch)?,
                ]);
            }
            kernels.push(bind_residual(gpu, weights, &layer, branch_residual, [rows, width], hidden, &branch)?);
            let (feed_forward, buffers) = bind_feed_forward(gpu, weights, &layer, rows, hidden, &normed, &branch, ffn_residual)?;
            kernels.extend(feed_forward);
            wide.extend(buffers);
        }
        if final_norm {
            kernels.push(bind_rms_norm(gpu, rows, width, hidden, weights.float(gpu, &format!("{prefix}{}", settings.final_norm))?.buffer.buffer(), &output, NormMode::Write)?);
        }
        let dispatches = kernels.iter().flat_map(|kernel| kernel.dispatches().iter().cloned()).collect();
        let buffers = [vec![normed, branch, mixed, bcx, query_raw, query, key_raw, key, value, gate], wide].into_iter().flatten().collect();
        Ok(Self { dispatches, _kernels: kernels, _buffers: buffers, _memory: None, output })
    }

    // Every dispatch in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // The rows after the final norm, [rows][width].
    pub fn output(&self) -> &GpuBuffer {
        &self.output
    }
}
