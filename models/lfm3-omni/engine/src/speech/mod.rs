// The speech input of LFM3-Omni: the features of a recording, and the parts of the audio encoder.

// features.rs: the 128 log-mel features of a 16 kHz recording, on the CPU.
mod features;
// downsampler.rs: the three stride-2 convolutions that make one row of 768 values per 8 feature frames.
mod downsampler;
// encoder.rs: the 17 LFM2 layers of the audio encoder and its final norm.
mod encoder;
// projector.rs: the audio rows of the language model from the encoder rows.
mod projector;
// input.rs: every GPU part of the speech input together, run in timed submits.
mod input;
// depth.rs: the depth decoder, the scores of the 12 codebooks of one speech frame.
mod depth;
// codec.rs: the decoder half of the codec, from the codes of the frames to the 24 kHz waveform.
mod codec;
// codec_stream.rs: the same decoder for frames that arrive in chunks.
mod codec_stream;

pub use downsampler::Downsampler;
pub use encoder::Encoder;
pub use projector::Projector;
pub use input::SpeechInput;
pub use depth::{CODEBOOKS, CODES, DepthDecoder};
pub use codec::{CodecDecoder, decode_frames, frame_latents};
pub use codec_stream::CodecStream;
pub use features::{MEL_BINS, MEL_FILTERS, frame_count, log_mel};

// The token id of <|audio|>, the placeholder of one audio row in the prompt (audio_token_id in config.json).
pub const AUDIO_TOKEN: u32 = 125031;
