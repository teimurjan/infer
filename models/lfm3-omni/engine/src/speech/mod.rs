// The speech input of LFM3-Omni: the features of a recording, and the parts of the audio encoder.

// features.rs: the 128 log-mel features of a 16 kHz recording, on the CPU.
mod features;
// downsampler.rs: the three stride-2 convolutions that make one row of 768 values per 8 feature frames.
mod downsampler;

pub use downsampler::Downsampler;
pub use features::{MEL_BINS, MEL_FILTERS, frame_count, log_mel};
