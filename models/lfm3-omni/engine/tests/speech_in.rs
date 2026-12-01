// The speech input against the official PyTorch model: the features of the recording, the downsampler of the audio
// encoder, each of its 17 layers, the whole encoder with its final norm, the projector, and the whole spoken question
// through the float32 language model. Each part starts from the golden input, so each check measures that part alone.
// It needs `uv run python/dump_speech_golden.py` and `uv run python/export_speech_in.py`, and for the whole question
// weights/layers.bin and weights/embed.bin.

// The shared helpers of the tests.
mod common;

use compare::safetensors::read_tensors;
use common::{model_folder, run_and_compare};
use engine_core::bytes::f32_from_le_bytes;
use engine_core::gpu::Gpu;
use engine_core::memory::MemoryCategory;
use engine_core::weights::{GpuWeights, WeightFile, WeightSource, load_to_gpu};
use lfm3_engine::speech::{AUDIO_TOKEN, Downsampler, Encoder, MEL_FILTERS, Projector, SpeechInput, frame_count, log_mel};
use lfm3_engine::{Generator, TokenTable};

// The largest difference we accept in the features. The golden features reach 1.76, and the first run differed by 5.2e-5:
// PyTorch computes the spectrum in float32 and the engine in float64. A wrong window or filter changes them far more.
const FEATURE_TOLERANCE: f32 = 1e-4;
// The largest difference we accept after the downsampler. Its golden rows reach 0.46, and the first run differed by 2.2e-6.
const DOWNSAMPLE_TOLERANCE: f32 = 1e-4;
// The largest difference we accept after one encoder layer, and after the whole encoder with its final norm.
const LAYER_TOLERANCE: f32 = 1e-3;
const ENCODER_TOLERANCE: f32 = 1e-3;
// The largest difference we accept after the projector.
const PROJECTOR_TOLERANCE: f32 = 1e-3;
// The largest difference we accept in the scores of the first answer token, the same as the language model test.
const SCORE_TOLERANCE: f32 = 1e-3;
// The layers of the encoder.
const ENCODER_LAYERS: usize = 17;
// The memory of the language model: the 65 prompt tokens and the answer.
const CAPACITY: u32 = 128;
// The longest answer, as in dump_speech_golden.py.
const MAX_NEW_TOKENS: usize = 16;

// The values and the shape of golden/speech/<name>.safetensors.
fn speech_golden(name: &str) -> (Vec<f32>, Vec<usize>) {
    set_golden("speech", name)
}

// The values and the shape of golden/<set>/<name>.safetensors.
fn set_golden(set: &str, name: &str) -> (Vec<f32>, Vec<usize>) {
    let path = model_folder().join(format!("golden/{set}/{name}.safetensors"));
    let tensor = read_tensors(&path).unwrap_or_else(|error| panic!("{}: {error}. Run python/dump_speech_golden.py first.", path.display())).remove(0);
    (tensor.values, tensor.shape)
}

// The largest difference of two slices of the same length, and the largest value of the second.
fn compare(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(actual.len(), expected.len(), "the lengths must match");
    let largest = actual.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    (largest, expected.iter().map(|value| value.abs()).fold(0.0, f32::max))
}

#[test]
fn features_match_pytorch() {
    let (waveform, _) = speech_golden("waveform");
    let (expected, shape) = speech_golden("input_features");
    let weights = WeightFile::open(&model_folder().join("weights/speech_in.bin")).unwrap_or_else(|error| panic!("{error}. Run python/export_speech_in.py first."));
    let filters = f32_from_le_bytes(&weights.read(MEL_FILTERS).unwrap_or_else(|error| panic!("{error}")).bytes);
    let features = log_mel(&waveform, &filters).unwrap_or_else(|error| panic!("{error}"));
    println!("samples: {}, frames: {} (golden {:?})", waveform.len(), frame_count(waveform.len()), shape);
    let (largest, biggest) = compare(&features, &expected);
    println!("features: largest difference from PyTorch {largest:e}, largest value {biggest}");
    // `<=` is false for NaN, so a NaN also fails.
    assert!(largest <= FEATURE_TOLERANCE, "largest difference {largest:e} is above {FEATURE_TOLERANCE:e}");
}

#[test]
fn downsampler_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let weights = load_to_gpu(&gpu, &model_folder().join("weights/speech_in.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let (features, shape) = speech_golden("input_features");
        let (expected, expected_shape) = speech_golden("downsampled");
        let input = gpu.storage_buffer_from("features", &features, MemoryCategory::Activations);
        let downsampler = Downsampler::bind(&gpu, &weights, shape[1] as u32, &input).unwrap_or_else(|error| panic!("{error}"));
        println!("frames: {}, tokens: {} (golden {:?})", shape[1], downsampler.tokens(), expected_shape);
        let largest = run_and_compare(&gpu, "downsampler", downsampler.dispatches(), downsampler.output(), &expected).await;
        assert!(largest <= DOWNSAMPLE_TOLERANCE, "largest difference {largest:e} is above {DOWNSAMPLE_TOLERANCE:e}");
    });
}

#[test]
fn encoder_layers_match_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let weights = load_to_gpu(&gpu, &model_folder().join("weights/speech_in.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let mut failures = Vec::new();
        for layer in 0..ENCODER_LAYERS {
            // encoder_hidden_<i> is the input of layer i, and encoder_hidden_<i + 1> its output.
            let (input, shape) = speech_golden(&format!("encoder_hidden_{layer:02}"));
            let (expected, _) = speech_golden(&format!("encoder_hidden_{:02}", layer + 1));
            let hidden = gpu.storage_buffer_from("hidden", &input, MemoryCategory::Activations);
            let encoder = Encoder::bind(&gpu, &weights, shape[0] as u32, &hidden, layer..layer + 1, false).unwrap_or_else(|error| panic!("{error}"));
            let largest = run_and_compare(&gpu, &format!("encoder layer {layer}"), encoder.dispatches(), &hidden, &expected).await;
            // `<=` is false for NaN, so a NaN also fails.
            if !(largest <= LAYER_TOLERANCE) {
                failures.push(format!("layer {layer}: {largest:e}"));
            }
        }
        assert!(failures.is_empty(), "largest difference above {LAYER_TOLERANCE:e}: {failures:?}");
    });
}

#[test]
fn encoder_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let weights = load_to_gpu(&gpu, &model_folder().join("weights/speech_in.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let (input, shape) = speech_golden("downsampled");
        let (expected, _) = speech_golden("encoded");
        let hidden = gpu.storage_buffer_from("hidden", &input, MemoryCategory::Activations);
        let encoder = Encoder::bind(&gpu, &weights, shape[0] as u32, &hidden, 0..ENCODER_LAYERS, true).unwrap_or_else(|error| panic!("{error}"));
        println!("encoder: {} dispatches", encoder.dispatches().len());
        let largest = run_and_compare(&gpu, "encoder", encoder.dispatches(), encoder.output(), &expected).await;
        assert!(largest <= ENCODER_TOLERANCE, "largest difference {largest:e} is above {ENCODER_TOLERANCE:e}");
    });
}

#[test]
fn projector_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let weights = load_to_gpu(&gpu, &model_folder().join("weights/speech_in.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let (input, shape) = speech_golden("encoded");
        let (expected, _) = speech_golden("audio_rows");
        let rows = gpu.storage_buffer_from("encoded", &input, MemoryCategory::Activations);
        let projector = Projector::bind(&gpu, &weights, shape[0] as u32, &rows).unwrap_or_else(|error| panic!("{error}"));
        let largest = run_and_compare(&gpu, "projector", projector.dispatches(), projector.output(), &expected).await;
        assert!(largest <= PROJECTOR_TOLERANCE, "largest difference {largest:e} is above {PROJECTOR_TOLERANCE:e}");
    });
}

#[test]
fn spoken_question_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let folder = model_folder().join("weights");
        let table = WeightFile::open(&folder.join("embed.bin")).unwrap_or_else(|error| panic!("{error}"));
        let layers = load_to_gpu(&gpu, &folder.join("layers.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        check_spoken_question(&gpu, "speech_in.bin", &layers, TokenTable::Float(&table), "speech").await;
    });
}

// The same with the weights of the iPhone: the speech input at 8 bits and the language model at 4 bits, against the
// golden set of PyTorch with the same rounded weights.
#[test]
fn spoken_question_at_low_bits_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let folder = model_folder().join("weights");
        let table = load_to_gpu(&gpu, &folder.join("embed_q4.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let layers = load_to_gpu(&gpu, &folder.join("layers_q4.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        check_spoken_question(&gpu, "speech_in_q8.bin", &layers, TokenTable::<WeightFile>::Packed(&table), "speech_q8_q4").await;
    });
}

// The whole spoken question of golden/<set>: the features of its recording, the downsampler, the encoder and the
// projector of weights/<speech_file>, then the language model with the audio rows in the prompt. The scores of the
// first answer token and the answer must match the set.
async fn check_spoken_question(gpu: &Gpu, speech_file: &str, layers: &GpuWeights, table: TokenTable<'_, WeightFile>, set: &str) {
    let speech = load_to_gpu(gpu, &model_folder().join("weights").join(speech_file)).await.unwrap_or_else(|error| panic!("{error}"));
    let (waveform, _) = set_golden(set, "waveform");
    // The mel filters are float32 in every speech file. The test reads them back from the GPU.
    let filters = f32_from_le_bytes(&speech.read_back(gpu, MEL_FILTERS).await.unwrap_or_else(|error| panic!("{error}")));
    let features = log_mel(&waveform, &filters).unwrap_or_else(|error| panic!("{error}"));
    let frames = frame_count(waveform.len()) as u32;
    let input = SpeechInput::bind(gpu, &speech, frames, &features).unwrap_or_else(|error| panic!("{error}"));
    input.run(gpu).await.unwrap_or_else(|error| panic!("{error}"));
    let tokens = input.tokens();
    let generator = Generator::new(gpu, layers, table, CAPACITY).unwrap_or_else(|error| panic!("{error}"));
    let (prompt, _) = set_golden(set, "prompt_ids");
    let prompt: Vec<u32> = prompt.iter().map(|&id| id as u32).collect();
    let scores = generator.read_prompt_with_audio(gpu, &prompt, AUDIO_TOKEN, input.rows(), tokens).await.unwrap_or_else(|error| panic!("{error}"));
    let (expected_scores, _) = set_golden(set, "next_scores");
    let (largest, biggest) = compare(&scores, &expected_scores);
    println!("{set}: frames: {frames}, audio rows: {tokens}, prompt tokens: {}", prompt.len());
    println!("{set}: next scores: largest difference from PyTorch {largest:e}, largest value {biggest}");
    let (answer, _) = generator.answer_words(gpu, prompt.len() as u32, scores, MAX_NEW_TOKENS, |_, _| {}).await.unwrap_or_else(|error| panic!("{error}"));
    let (expected, _) = set_golden(set, "answer_ids");
    let expected: Vec<u32> = expected.iter().map(|&id| id as u32).collect();
    println!("{set}: answer ids: {answer:?}, PyTorch: {expected:?}");
    assert!(largest <= SCORE_TOLERANCE, "largest score difference {largest:e} is above {SCORE_TOLERANCE:e}");
    assert_eq!(answer, expected, "the answer must be the PyTorch answer");
}
