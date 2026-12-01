// Lfm3OmniProjector: the rows of the audio encoder [rows][768] become rows of the language model [rows][2048]:
// LayerNorm (768), linear_1 (768 to 2048), GELU, linear_2 (2048 to 2048), each linear with a bias.

// Our GPU connection, kernels, our error type, buffers, layers and weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::layers::{LayerShape, LinearShape, bind_matrix_into};
use engine_core::memory::GpuBuffer;
use engine_core::weights::{GpuWeights, WeightBuffers};

// The kernels of LFM3.
use crate::kernels::{bind_gelu, bind_layer_norm};

// The projector bound for `rows` rows.
pub struct Projector {
    dispatches: Vec<Dispatch>,
    _kernels: Vec<BoundKernel>,
    _buffers: Vec<GpuBuffer>,
    output: GpuBuffer,
}

impl Projector {
    // Bind the projector from `input` [rows][768] with the projector.* weights of `weights` (weights/speech_in.bin).
    pub fn bind(gpu: &Gpu, weights: &GpuWeights, rows: u32, input: &wgpu::Buffer) -> Result<Self, EngineError> {
        let float = |name: &str| weights.float(gpu, &format!("projector.{name}"));
        let norm_weight = float("layer_norm.weight")?;
        let width = norm_weight.shape[0] as u32;
        let first = weights.matrix(gpu, "projector.linear_1.weight")?;
        let out_width = first.shape[0] as u32;
        let normed = gpu.empty_storage_buffer("projector normed", (rows * width) as usize);
        let hidden = gpu.empty_storage_buffer("projector hidden", (rows * out_width) as usize);
        let output = gpu.empty_storage_buffer("audio rows", (rows * out_width) as usize);
        let linear = |in_features: u32| LayerShape::Linear(LinearShape { rows, in_features, out_features: out_width });
        let kernels = vec![
            bind_layer_norm(gpu, [rows, width], input, norm_weight.buffer.buffer(), float("layer_norm.bias")?.buffer.buffer(), &normed)?,
            bind_matrix_into(gpu, &linear(width), &normed, first.matrix, float("linear_1.bias")?.buffer.buffer(), &hidden)?,
            bind_gelu(gpu, rows * out_width, &hidden)?,
            bind_matrix_into(gpu, &linear(out_width), &hidden, weights.matrix(gpu, "projector.linear_2.weight")?.matrix, float("linear_2.bias")?.buffer.buffer(), &output)?,
        ];
        let dispatches = kernels.iter().flat_map(|kernel| kernel.dispatches().iter().cloned()).collect();
        Ok(Self { dispatches, _kernels: kernels, _buffers: vec![normed, hidden], output })
    }

    // Every dispatch in run order.
    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    // The rows of the language model, [rows][2048].
    pub fn output(&self) -> &GpuBuffer {
        &self.output
    }
}
