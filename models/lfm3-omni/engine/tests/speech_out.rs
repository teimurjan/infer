// The speech output against the official PyTorch model: the depth decoder on the 3 passes of the first frame of
// golden/speech_out, each with the hidden state of the frame, the codes known so far and the mask of the hidden ones,
// and the whole row of frames with the float32 language model, in the codebook order of each frame.
// It needs `uv run python/dump_speech_out_golden.py` and `uv run python/export_speech_out.py`, and for the frames
// weights/layers.bin and weights/embed.bin.

// The shared helpers of the tests.
mod common;

use compare::safetensors::read_tensors;
use common::{model_folder, run_and_compare};
use engine_core::gpu::Gpu;
use engine_core::memory::MemoryCategory;
use engine_core::weights::{WeightFile, load_to_gpu};
use lfm3_engine::speech::{CODEBOOKS, CODES, DepthDecoder};
use lfm3_engine::{Generator, TokenTable};

// The largest score difference we accept in a pass of the depth decoder.
const TOLERANCE: f32 = 1e-3;
// Values of one hidden state of the language model.
const HIDDEN: usize = 2048;
// The largest difference we accept in the hidden state that a frame starts from.
const HIDDEN_TOLERANCE: f32 = 1e-3;
// The repetition penalty and the most frames of dump_speech_out_golden.py.
const REPETITION_PENALTY: f32 = 1.2;
const MAX_FRAMES: usize = 64;
// The memory of the language model: the prompt, <|audio_start|> and the frames.
const CAPACITY: u32 = 128;

// The values and the shape of golden/speech_out/<name>.safetensors.
fn golden(name: &str) -> (Vec<f32>, Vec<usize>) {
    let path = model_folder().join(format!("golden/speech_out/{name}.safetensors"));
    let tensor = read_tensors(&path).unwrap_or_else(|error| panic!("{}: {error}. Run python/dump_speech_out_golden.py first.", path.display())).remove(0);
    (tensor.values, tensor.shape)
}

#[test]
fn depth_decoder_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let weights = load_to_gpu(&gpu, &model_folder().join("weights/speech_out.bin")).await.unwrap_or_else(|error| panic!("{error}. Run python/export_speech_out.py first."));
        let (hidden, _) = golden("frame_hidden");
        let (codes, _) = golden("first_depth_codes");
        let (masked, _) = golden("first_depth_masked");
        let (scores, _) = golden("first_depth_scores");
        let input = gpu.storage_buffer_from("frame hidden", &hidden[..HIDDEN], MemoryCategory::Activations);
        let decoder = DepthDecoder::bind(&gpu, &weights, &input).unwrap_or_else(|error| panic!("{error}"));
        let slots = CODEBOOKS as usize;
        let size = slots * CODES as usize;
        let mut failures = Vec::new();
        for pass in 0..3 {
            let pass_codes: Vec<u32> = codes[pass * slots..(pass + 1) * slots].iter().map(|&code| code as u32).collect();
            let pass_masked: Vec<bool> = masked[pass * slots..(pass + 1) * slots].iter().map(|&value| value != 0.0).collect();
            decoder.write_frame(&gpu, &pass_codes, &pass_masked).unwrap_or_else(|error| panic!("{error}"));
            println!("pass {pass}: hidden codebooks {}", pass_masked.iter().filter(|&&hidden| hidden).count());
            let largest = run_and_compare(&gpu, &format!("depth pass {pass}"), decoder.dispatches(), decoder.scores(), &scores[pass * size..(pass + 1) * size]).await;
            // `<=` is false for NaN, so a NaN also fails.
            if !(largest <= TOLERANCE) {
                failures.push(format!("pass {pass}: {largest:e}"));
            }
        }
        println!("dispatches per pass: {}", decoder.dispatches().len());
        assert!(failures.is_empty(), "largest score difference above {TOLERANCE:e}: {failures:?}");
    });
}

#[test]
fn speech_frames_match_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let folder = model_folder().join("weights");
        let speech = load_to_gpu(&gpu, &folder.join("speech_out.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let frame_table = WeightFile::open(&folder.join("speech_out.bin")).unwrap_or_else(|error| panic!("{error}"));
        let table = WeightFile::open(&folder.join("embed.bin")).unwrap_or_else(|error| panic!("{error}"));
        let layers = load_to_gpu(&gpu, &folder.join("layers.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let generator = Generator::new(&gpu, &layers, TokenTable::Float(&table), CAPACITY).unwrap_or_else(|error| panic!("{error}"));
        let depth = DepthDecoder::bind(&gpu, &speech, generator.last_hidden()).unwrap_or_else(|error| panic!("{error}"));
        // The prompt and the <|audio_start|> that generate appends: the first answer id.
        let ids = |name: &str| golden(name).0.iter().map(|&id| id as u32).collect::<Vec<u32>>();
        let mut prompt = ids("prompt_ids");
        prompt.push(ids("answer_ids")[0]);
        let (orders, _) = golden("frame_orders");
        let (hidden, _) = golden("frame_hidden");
        let (codes, codes_shape) = golden("frame_codes");
        let slots = CODEBOOKS as usize;
        let mut hidden_differences = Vec::new();
        // The golden orders end with the end frame. A frame past them takes the order 0 to 11.
        let speech_answer = generator.speak(&gpu, &prompt, &depth, &frame_table, REPETITION_PENALTY, MAX_FRAMES, |frame| {
            std::array::from_fn(|index| orders.get(frame * slots + index).map_or(index as u32, |&order| order as u32))
        }, |frame, actual| {
            // A frame past the golden frames has no hidden state to compare. The checks of the frames below report it.
            if let Some(expected) = hidden.get(frame * HIDDEN..(frame + 1) * HIDDEN) {
                hidden_differences.push(actual.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
            }
        }).await.unwrap_or_else(|error| panic!("{error}"));
        let expected: Vec<[u32; 12]> = (0..codes_shape[0]).map(|frame| std::array::from_fn(|index| codes[frame * slots + index] as u32)).collect();
        let largest = hidden_differences.iter().copied().fold(0.0, f32::max);
        println!("prompt tokens: {}, frames: {} (PyTorch {}), ended: {}", prompt.len(), speech_answer.frames.len(), expected.len(), speech_answer.ended);
        println!("hidden state of each frame: largest difference from PyTorch {largest:e} over {} frames", hidden_differences.len());
        let same = speech_answer.frames.iter().zip(&expected).filter(|(a, b)| a == b).count();
        println!("frames with the same 12 codes as PyTorch: {same} of {}", expected.len());
        assert!(largest <= HIDDEN_TOLERANCE, "largest hidden difference {largest:e} is above {HIDDEN_TOLERANCE:e}");
        assert!(speech_answer.ended, "the speech must end with an end frame");
        assert_eq!(speech_answer.frames, expected, "the frames must be the PyTorch frames");
    });
}
