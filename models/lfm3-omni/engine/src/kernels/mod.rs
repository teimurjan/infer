// The kernels of LFM3 that engine-core does not have. Each binds its buffers once and gives a kernel ready to record.
// The kernels that depend on the position read it from the step buffer of memory.rs, so one bound kernel serves
// every word of an answer.

// rms_norm.rs: RMSNorm of each row, or RMSNorm added to the residual stream.
mod rms_norm;
// short_conv.rs: the gated causal convolution of the short convolution layers, over their history.
mod short_conv;
// swiglu.rs: silu(gate) * up of the feed-forward layer.
mod swiglu;
// rope.rs: rotary positions of the queries and keys.
mod rope;
// attention.rs: causal attention with grouped keys and a gate per head, over the memory of keys and values.
mod attention;
// copy_rows.rs: rows of one buffer into another, for the memory of keys and values and for the last row.
mod copy_rows;
// token_rows.rs: the rows of the packed token table for the token ids of a run.
mod token_rows;
// frame_row.rs: the sum of the codebook_embedding rows of a speech frame, the next input of the language model.
mod frame_row;
// stride_conv.rs: the 3 x 3 convolutions with stride 2 of the speech downsampler.
mod stride_conv;
// silu.rs: SiLU in place.
mod silu;
// transpose.rs: a matrix [rows][columns] into [columns][rows].
mod transpose;
// add.rs: one buffer added to another, the residual add of the speech encoder.
mod add;
// layer_norm.rs and gelu.rs: the LayerNorm and the GELU of the audio projector.
mod layer_norm;
mod gelu;
// slot_inputs.rs and slot_scores.rs: the input and the scores of the depth decoder over its 12 slots, from the code
// tables of code_tables.rs.
mod code_tables;
mod slot_inputs;
mod slot_scores;
// codec_kernels.rs: the row repeat, the spectrum, the inverse real FFT and the overlap-add of the codec waveform.
mod codec_kernels;

pub use attention::{AttentionBuffers, AttentionShape, HEAD_DIM, bind_attention};
pub use copy_rows::{Target, bind_copy_rows};
pub use rms_norm::{NormMode, bind_rms_norm};
pub use rope::{RopeShape, RopeTables, bind_rope};
pub use short_conv::{ConvBuffers, ConvShape, bind_short_conv};
pub use swiglu::bind_swiglu;
pub use token_rows::{PackedTable, bind_token_rows};
pub use frame_row::bind_frame_row;
pub use stride_conv::{StrideConvShape, bind_stride_conv};
pub use silu::bind_silu;
pub use transpose::bind_transpose;
pub use add::bind_add;
pub use layer_norm::bind_layer_norm;
pub use gelu::bind_gelu;
pub use code_tables::{CodeTables, code_tables};
pub use slot_inputs::{SlotBuffers, bind_slot_inputs};
pub use slot_scores::bind_slot_scores;
pub use codec_kernels::{InverseRfftBuffers, bind_inverse_rfft, bind_overlap_add, bind_repeat_rows, bind_spectrum};

// Invocations per workgroup of the element kernels. Their .wgsl files have @workgroup_size(256).
const WORKGROUP_SIZE: u32 = 256;
