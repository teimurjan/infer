// The word-by-word loop against the official PyTorch model: a prompt of 353 tokens, longer than the 256-token window of
// the sliding layers, and a greedy answer. Every step's scores and every token must match the golden set.
// Two forms of the weights: float32 against golden/loop, with the token rows read on the CPU, and 4 bits with one scale per
// 32 values against golden/loop_q4, which PyTorch made with the same rounded weights, with the token rows unpacked on the GPU.
// It needs `uv run python/dump_loop_golden.py`, the same with `--bits 4 --group 32`, and in weights/: layers.bin and
// embed.bin, and layers_q4.bin and embed_q4.bin (`uv run python/export_weights.py layers_q4 layers. --bits 4 --group 32`,
// and the same with `embed_q4 embed`).

// The shared helpers of the tests.
mod common;

// Instant measures the time per word on this machine.
use std::time::Instant;

use compare::safetensors::read_tensors;
use common::model_folder;
use engine_core::gpu::Gpu;
use engine_core::weights::{GpuWeights, WeightFile, load_to_gpu};
use lfm3_engine::{Generator, TokenTable};

// The largest score difference we accept at any step. The prompt pass of the 32-token golden differed by 5.1e-5.
// A longer prompt and 23 more passes add rounding, so the tolerance is the same 1e-3 as the language model test.
const SCORE_TOLERANCE: f32 = 1e-3;
// The memory holds the prompt and the answer: 353 + 24 = 377 positions, rounded up.
const CAPACITY: u32 = 512;

// The values of golden/<set>/<name>.safetensors, and their shape.
fn loop_golden(set: &str, name: &str) -> (Vec<f32>, Vec<usize>) {
    let path = model_folder().join("golden").join(set).join(format!("{name}.safetensors"));
    let tensor = read_tensors(&path).unwrap_or_else(|error| panic!("{}: {error}. Run python/dump_loop_golden.py first.", path.display())).remove(0);
    (tensor.values, tensor.shape)
}

// The weights of weights/<name> on the GPU.
async fn gpu_weights(gpu: &Gpu, name: &str) -> GpuWeights {
    load_to_gpu(gpu, &model_folder().join("weights").join(name)).await.unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn float_answer_matches_pytorch_word_by_word() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let table = WeightFile::open(&model_folder().join("weights/embed.bin")).unwrap_or_else(|error| panic!("{error}"));
        check_answer(&gpu, &gpu_weights(&gpu, "layers.bin").await, TokenTable::Float(&table), "loop").await;
    });
}

#[test]
fn four_bit_answer_matches_pytorch_word_by_word() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let table = gpu_weights(&gpu, "embed_q4.bin").await;
        println!("loop_q4: token table {table}");
        check_answer(&gpu, &gpu_weights(&gpu, "layers_q4.bin").await, TokenTable::<WeightFile>::Packed(&table), "loop_q4").await;
    });
}

// Run the loop with `layers` and `table` and compare every step with golden/<set>.
async fn check_answer(gpu: &Gpu, layers: &GpuWeights, table: TokenTable<'_, WeightFile>, set: &str) {
    let (prompt, _) = loop_golden(set, "prompt_ids");
    let prompt: Vec<u32> = prompt.iter().map(|&id| id as u32).collect();
    let (expected, _) = loop_golden(set, "answer_ids");
    let expected: Vec<u32> = expected.iter().map(|&id| id as u32).collect();
    let (step_scores, shape) = loop_golden(set, "step_scores");
    let vocabulary = shape[1];
    // The generator with its memory.
    println!("{set}: layers {layers}");
    let generator = Generator::new(gpu, layers, table, CAPACITY).unwrap_or_else(|error| panic!("{error}"));
    // The largest score difference of each step, against the PyTorch scores of the same step.
    let mut differences = Vec::new();
    // When each step's scores arrived. The time between two steps is the time of one word, with its scores read back.
    let mut arrivals = Vec::new();
    let answer = generator.generate(gpu, &prompt, expected.len(), |step, scores| {
        arrivals.push(Instant::now());
        let golden = &step_scores[step * vocabulary..(step + 1) * vocabulary];
        differences.push(scores.iter().zip(golden).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
    }).await.unwrap_or_else(|error| panic!("{error}"));
    println!("prompt tokens: {}, answer tokens: {}", prompt.len(), answer.len());
    // Step 0 is the prompt, so the words are the steps after it.
    let word_seconds = arrivals.last().zip(arrivals.first()).map(|(last, first)| (*last - *first).as_secs_f64() / (arrivals.len() - 1).max(1) as f64);
    println!("mean time per word after the prompt, on this machine: {:.1} ms", word_seconds.unwrap_or(0.0) * 1000.0);
    println!("largest score difference per step: {:?}", differences.iter().map(|value| format!("{value:.1e}")).collect::<Vec<_>>());
    let largest = differences.iter().copied().fold(0.0, f32::max);
    println!("largest score difference of all steps: {largest:e}");
    println!("same answer as PyTorch: {}", answer == expected);
    assert_eq!(answer, expected, "the answer must be the PyTorch answer");
    // `<=` is false for NaN, so a NaN also fails.
    assert!(largest <= SCORE_TOLERANCE, "largest score difference {largest:e} is above {SCORE_TOLERANCE:e}");
}
