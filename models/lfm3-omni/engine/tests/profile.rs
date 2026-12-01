// The time of each kernel in 10 words after the bread prompt, with the 4-bit weights. The prompt runs first, without the
// profiler, so the table holds the word runs only. The 10 words must be the first 10 of golden/loop_q4.
// It needs the files of tests/generate.rs.

// The shared helpers of the tests.
mod common;

use compare::safetensors::read_tensors;
use common::model_folder;
use engine_core::gpu::Gpu;
use engine_core::profile::{best_mode, start_profile};
use engine_core::weights::{WeightFile, load_to_gpu};
use lfm3_engine::{Generator, TokenTable};

// Words in the profile.
const WORDS: usize = 10;
// The memory holds the prompt and the words.
const CAPACITY: u32 = 512;

// The token ids of golden/loop_q4/<name>.safetensors.
fn golden_ids(name: &str) -> Vec<u32> {
    let path = model_folder().join(format!("golden/loop_q4/{name}.safetensors"));
    read_tensors(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display())).remove(0).values.iter().map(|&id| id as u32).collect()
}

// A measurement, not a check of numbers, so `cargo test` skips it. Its copy benchmark failed the 250 ms limit after the
// float32 tests of the same run (412.0 and 1076.6 ms). Run it alone: `cargo test --release --test profile -- --ignored --nocapture`.
#[test]
#[ignore]
fn profile_ten_words() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let table = load_to_gpu(&gpu, &model_folder().join("weights/embed_q4.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let layers = load_to_gpu(&gpu, &model_folder().join("weights/layers_q4.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let generator = Generator::new(&gpu, &layers, TokenTable::<WeightFile>::Packed(&table), CAPACITY).unwrap_or_else(|error| panic!("{error}"));
        let prompt = golden_ids("prompt_ids");
        let scores = generator.read_prompt(&gpu, &prompt).await.unwrap_or_else(|error| panic!("{error}"));
        // The copy benchmark gives the door number of the table, then every later submit is timed per kernel.
        println!("{}", start_profile(&gpu, best_mode(&gpu)).await.unwrap_or_else(|error| panic!("{error}")));
        let (answer, word_seconds) = generator.answer_words(&gpu, prompt.len() as u32, scores, WORDS, |_, _| {}).await.unwrap_or_else(|error| panic!("{error}"));
        let table = gpu.take_profile().expect("the profile started above").table();
        println!("{table}");
        println!("words: {}, runs: {}, seconds of the runs with the profiler: {:.3}", answer.len(), word_seconds.len(), word_seconds.iter().sum::<f64>());
        let expected = golden_ids("answer_ids");
        assert_eq!(answer, expected[..WORDS], "the words must be the first {WORDS} of the PyTorch answer");
    });
}
