// The features of Lfm3OmniFeatureExtractor: the power spectrum of each window of 400 samples (a Hann window, one window
// every 160 samples, no centering), 128 slaney mel filters, log10 with a floor of -12, then (x + 4) / 4.
// It runs on the CPU in float64: a 3.4 s recording has 337 windows, a few million multiply-adds.

// Our error type.
use engine_core::error::EngineError;

// Samples in one window, and the frequency bins of its spectrum.
const N_FFT: usize = 400;
const BINS: usize = N_FFT / 2 + 1;
// Samples from one window to the next: 10 ms at 16 kHz.
const HOP: usize = 160;
// Mel bins per frame.
pub const MEL_BINS: usize = 128;
// The name of the mel filters [201][128] in weights/speech_in.bin.
pub const MEL_FILTERS: &str = "mel_filters";
// The smallest log10 value, and the normalization of processor_config.json.
const LOG_FLOOR: f64 = -12.0;
const OFFSET: f64 = 4.0;
const DIVISOR: f64 = 4.0;

// The frames of a recording of `samples` samples. The extractor pads the end with zeros up to a whole window.
pub fn frame_count(samples: usize) -> usize {
    // The padded length, as pad_length: at least one window, then whole hops after it.
    let padded = if samples < N_FFT { N_FFT } else { samples + (HOP - (samples - N_FFT) % HOP) % HOP };
    1 + (padded - N_FFT) / HOP
}

// The features of `waveform` (16 kHz, from -1 to 1) with `filters` [201][128]: [128][frames], as input_features.
pub fn log_mel(waveform: &[f32], filters: &[f32]) -> Result<Vec<f32>, EngineError> {
    if filters.len() != BINS * MEL_BINS {
        return Err(EngineError::TensorLength { tensor: "mel filters", actual: filters.len(), expected: BINS * MEL_BINS });
    }
    let frames = frame_count(waveform.len());
    // torch.hann_window(400), which is periodic: 0.5 - 0.5 cos(2 pi n / 400).
    let window: Vec<f64> = (0..N_FFT).map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos()).collect();
    // cos and sin of 2 pi k n / 400 for every bin k and sample n, once for all frames.
    let angles: Vec<(f64, f64)> = (0..BINS * N_FFT).map(|index| (std::f64::consts::TAU * ((index / N_FFT) * (index % N_FFT) % N_FFT) as f64 / N_FFT as f64).sin_cos()).collect();
    let mut features = vec![0.0; MEL_BINS * frames];
    let mut power = vec![0.0; BINS];
    for frame in 0..frames {
        // The windowed samples of this frame. Samples past the end are the zero padding.
        let windowed: Vec<f64> = (0..N_FFT).map(|n| window[n] * f64::from(waveform.get(frame * HOP + n).copied().unwrap_or(0.0))).collect();
        // |X_k|^2 of each bin: the squared real and imaginary parts of the sum over the window.
        for (bin, value) in power.iter_mut().enumerate() {
            let (sin_sum, cos_sum) = windowed.iter().zip(&angles[bin * N_FFT..(bin + 1) * N_FFT]).fold((0.0, 0.0), |(s, c), (x, (sin, cos))| (s + x * sin, c + x * cos));
            *value = sin_sum * sin_sum + cos_sum * cos_sum;
        }
        // Each mel bin is a weighted sum of the bins, then log10 with the floor, then the normalization.
        for mel in 0..MEL_BINS {
            let energy: f64 = power.iter().enumerate().map(|(bin, value)| f64::from(filters[bin * MEL_BINS + mel]) * value).sum();
            features[mel * frames + frame] = ((energy.log10().max(LOG_FLOOR) + OFFSET) / DIVISOR) as f32;
        }
    }
    Ok(features)
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::frame_count;

    // The frame count of pad_length and num_frames in feature_extraction_lfm3_omni.py.
    #[test]
    fn frames_of_a_recording() {
        // The golden recording: 54101 samples are 337 frames.
        assert_eq!(frame_count(54101), 337);
        // A recording shorter than one window is one frame.
        assert_eq!(frame_count(10), 1);
        // Exactly one window, and one sample more, which pads to a second frame.
        assert_eq!(frame_count(400), 1);
        assert_eq!(frame_count(401), 2);
    }
}
