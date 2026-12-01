// The language model of LFM3-Omni-2B for one run of `rows` new tokens: the 24 layers, the final norm, and the
// scores of the token after the last new row. The memory of earlier tokens holds what the layers need from earlier runs.

// Our GPU connection, kernels, our error type, buffers, and the weights.
use engine_core::dispatch::{BoundKernel, Dispatch};
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::memory::GpuBuffer;
use engine_core::weights::GpuWeights;

// The layers, their kinds, the copy kernel, the memory and the output layer.
use crate::attention_layer::AttentionLayer;
use crate::config::{LAYER_KINDS, LayerKind};
use crate::conv_layer::ConvLayer;
use crate::kernels::{Target, bind_copy_rows};
use crate::memory::Memory;
use crate::output_layer::{OutputLayer, read_scores};

// One layer of either kind.
enum Layer {
    Conv(ConvLayer),
    Attention(AttentionLayer),
}

// The most weight bytes that the layers of one submit read. iOS loses the device when one submit runs near 0.5 s, so a
// run goes to the GPU in parts. A 4-bit layer reads about 32 to 36 MB, so a submit holds 2 of them. A float32 layer reads
// about 244 MB, so it has a submit of its own: with 2 of them, the submits on the Mac took up to 313 ms.
const SUBMIT_WEIGHT_BYTES: u64 = 80_000_000;

// The language model, bound for runs of `rows` new tokens.
pub struct LanguageModel {
    // The dispatches of each submit, in run order: whole layers up to SUBMIT_WEIGHT_BYTES each, and the output layer in the last one.
    submits: Vec<Vec<Dispatch>>,
    // The layers and kernels that own the bind groups and buffers of the dispatches.
    _layers: Vec<Layer>,
    _kernels: Vec<BoundKernel>,
    // The final hidden rows [rows][width], the last of them alone, and the scores of each chunk of the output layer.
    last_hidden: GpuBuffer,
    last_row: GpuBuffer,
    scores: Vec<(GpuBuffer, u32)>,
}

impl LanguageModel {
    // Bind the 24 layers from `layers`, the memory and the output layer for runs of `rows` new tokens.
    // `hidden` holds the token rows of each run and is changed in place.
    pub fn bind(gpu: &Gpu, layers: &GpuWeights, output: &OutputLayer, memory: &Memory, rows: u32, hidden: &wgpu::Buffer) -> Result<Self, EngineError> {
        let bound = LAYER_KINDS.iter().enumerate().map(|(index, kind)| Ok(match kind {
            LayerKind::Conv => Layer::Conv(ConvLayer::bind(gpu, layers, index, rows, hidden, memory)?),
            LayerKind::Full | LayerKind::Sliding => Layer::Attention(AttentionLayer::bind(gpu, layers, index, rows, hidden, memory)?),
        })).collect::<Result<Vec<_>, EngineError>>()?;
        // The final norm of every row, then the last row alone, then the scores of the next token from it.
        let width = output.width();
        let last_hidden = gpu.empty_storage_buffer("last hidden", (rows * width) as usize);
        let last_row = gpu.empty_storage_buffer("last row", width as usize);
        let mut kernels = vec![
            output.bind_norm(gpu, rows, hidden, &last_hidden)?,
            bind_copy_rows(gpu, [1, width, rows - 1], Target::Row(0), memory.step(), &last_hidden, &last_row)?,
        ];
        let scores = output.bind_scores(gpu, 1, &last_row)?;
        kernels.extend(scores.kernels);
        // The dispatches of each layer, in groups that read at most SUBMIT_WEIGHT_BYTES. A layer above it is a group alone.
        let mut submits: Vec<Vec<Dispatch>> = Vec::new();
        let mut group_bytes = 0;
        for (index, layer) in bound.iter().enumerate() {
            let bytes = layers.bytes_of_prefix(&format!("layers.{index}."));
            if submits.is_empty() || group_bytes + bytes > SUBMIT_WEIGHT_BYTES {
                submits.push(Vec::new());
                group_bytes = 0;
            }
            group_bytes += bytes;
            submits.last_mut().ok_or(EngineError::EmptyInput)?.extend(match layer {
                Layer::Conv(layer) => layer.dispatches(),
                Layer::Attention(layer) => layer.dispatches(),
            });
        }
        // The final norm and the output layer join the last group.
        submits.last_mut().ok_or(EngineError::EmptyInput)?.extend(kernels.iter().flat_map(|kernel| kernel.dispatches().iter().cloned()));
        Ok(Self { submits, _layers: bound, _kernels: kernels, last_hidden, last_row, scores: scores.scores })
    }

    // The dispatches of each submit, in run order.
    pub fn submits(&self) -> &[Vec<Dispatch>] {
        &self.submits
    }

    // Every dispatch in run order, for one submit on the Mac.
    pub fn dispatches(&self) -> Vec<Dispatch> {
        self.submits.concat()
    }

    // The final hidden rows [rows][width], after the final norm.
    pub fn last_hidden(&self) -> &wgpu::Buffer {
        &self.last_hidden
    }

    // The last row of the run after the final norm, [width]: the input of the output layer and of the depth decoder.
    pub fn last_row(&self) -> &GpuBuffer {
        &self.last_row
    }

    // The scores of every token of the vocabulary for the token after the last row of the run.
    pub async fn scores(&self, gpu: &Gpu) -> Result<Vec<f32>, EngineError> {
        read_scores(gpu, &self.scores, 0).await
    }
}
