// The speech output against the official PyTorch model: the depth decoder on the 3 passes of the first frame of
// golden/speech_out, each with the hidden state of the frame, the codes known so far and the mask of the hidden ones.
// It needs `uv run python/dump_speech_out_golden.py` and `uv run python/export_speech_out.py`.

// The shared helpers of the tests.
mod common;

use compare::safetensors::read_tensors;
use common::{model_folder, run_and_compare};
use engine_core::gpu::Gpu;
use engine_core::memory::MemoryCategory;
use engine_core::weights::load_to_gpu;
use lfm3_engine::speech::{CODEBOOKS, CODES, DepthDecoder};

// The largest score difference we accept in a pass of the depth decoder.
const TOLERANCE: f32 = 1e-3;
// Values of one hidden state of the language model.
const HIDDEN: usize = 2048;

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
