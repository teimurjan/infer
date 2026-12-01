// The speech output against the official PyTorch model: the depth decoder on the 3 passes of the first frame of
// golden/speech_out, each with the hidden state of the frame, the codes known so far and the mask of the hidden ones,
// the whole spoken answer with the float32 language model, in the codebook order of each frame, from the prompt to the
// waveform of the codec, and the codec alone from the golden codes. The spoken answer also runs at low bits: the
// speech output at 8 bits and the language model at 4 bits, against golden/speech_out_q8_q4.
// It needs `uv run python/dump_speech_out_golden.py` (also with `--speech-bits 8 --text-bits 4`) and
// `uv run python/export_speech_out.py` (also with `--bits 8`), and for the frames weights/layers.bin and weights/embed.bin,
// or weights/layers_q4.bin and weights/embed_q4.bin.

// The shared helpers of the tests.
mod common;

use compare::safetensors::read_tensors;
use common::{model_folder, run_and_compare};
use engine_core::gpu::Gpu;
use engine_core::memory::MemoryCategory;
use engine_core::weights::{GpuWeights, WeightFile, load_to_gpu};
use lfm3_engine::speech::{CODEBOOKS, CODES, CodecDecoder, CodecStream, DepthDecoder, decode_frames};
use lfm3_engine::{FrameTable, Generator, TokenTable};

// The largest score difference we accept in a pass of the depth decoder.
const TOLERANCE: f32 = 1e-3;
// Values of one hidden state of the language model.
const HIDDEN: usize = 2048;
// The largest difference we accept in the waveform of the codec, whose samples reach 0.67.
const WAVEFORM_TOLERANCE: f32 = 1e-3;
// The largest difference we accept in the steps of the codec before the waveform.
const CODEC_TOLERANCE: f32 = 1e-3;
// The largest difference we accept in the hidden state that a frame starts from.
const HIDDEN_TOLERANCE: f32 = 1e-3;
// The repetition penalty and the most frames of dump_speech_out_golden.py.
const REPETITION_PENALTY: f32 = 1.2;
const MAX_FRAMES: usize = 64;
// The memory of the language model: the prompt, <|audio_start|> and the frames.
const CAPACITY: u32 = 128;

// The rate of the codec output.
const OUTPUT_RATE: u32 = 24_000;

// Write `samples` (from -1 to 1) as a 16-bit mono WAV file of OUTPUT_RATE: a 44-byte header, then the samples.
fn write_wav(path: &std::path::Path, samples: &[f32]) {
    let data: Vec<u8> = samples.iter().flat_map(|&sample| ((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
    let mut bytes = Vec::with_capacity(44 + data.len());
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    // The format block: its 16 bytes, PCM (1), 1 channel, the rate, bytes per second, bytes per sample (2), bits per sample (16).
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&[1u16.to_le_bytes(), 1u16.to_le_bytes()].concat());
    bytes.extend_from_slice(&[OUTPUT_RATE.to_le_bytes(), (OUTPUT_RATE * 2).to_le_bytes()].concat());
    bytes.extend_from_slice(&[2u16.to_le_bytes(), 16u16.to_le_bytes()].concat());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

// The values and the shape of golden/speech_out/<name>.safetensors.
fn golden(name: &str) -> (Vec<f32>, Vec<usize>) {
    set_golden("speech_out", name)
}

// The values and the shape of golden/<set>/<name>.safetensors.
fn set_golden(set: &str, name: &str) -> (Vec<f32>, Vec<usize>) {
    let path = model_folder().join(format!("golden/{set}/{name}.safetensors"));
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
fn spoken_answer_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let folder = model_folder().join("weights");
        let table = WeightFile::open(&folder.join("embed.bin")).unwrap_or_else(|error| panic!("{error}"));
        let layers = load_to_gpu(&gpu, &folder.join("layers.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        check_spoken_answer(&gpu, "speech_out.bin", &layers, TokenTable::Float(&table), "speech_out").await;
    });
}

// The weight files of the phone: the speech output at 8 bits, the language model and its token table at 4 bits.
#[test]
fn spoken_answer_at_low_bits_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let folder = model_folder().join("weights");
        let table = load_to_gpu(&gpu, &folder.join("embed_q4.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let layers = load_to_gpu(&gpu, &folder.join("layers_q4.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        check_spoken_answer(&gpu, "speech_out_q8.bin", &layers, TokenTable::<WeightFile>::Packed(&table), "speech_out_q8_q4").await;
    });
}

// Speak the answer of golden/<set> with weights/<speech_file>, `layers` and `table`, in the codebook orders of the set,
// and compare the hidden state of each frame, the codes and the waveform with the set.
async fn check_spoken_answer(gpu: &Gpu, speech_file: &str, layers: &GpuWeights, table: TokenTable<'_, WeightFile>, set: &str) {
    let golden = |name: &str| set_golden(set, name);
    let folder = model_folder().join("weights");
    let speech = load_to_gpu(gpu, &folder.join(speech_file)).await.unwrap_or_else(|error| panic!("{error}. Run python/export_speech_out.py first."));
    // The packed codebook embedding goes with the packed token table, as on the phone. The float32 one is read on the CPU.
    let packed = matches!(table, TokenTable::Packed(_));
    let frame_file = (!packed).then(|| WeightFile::open(&folder.join(speech_file)).unwrap_or_else(|error| panic!("{error}")));
    let frame_table = frame_file.as_ref().map_or(FrameTable::Packed(&speech), FrameTable::Float);
    let generator = Generator::new(gpu, layers, table, CAPACITY).unwrap_or_else(|error| panic!("{error}"));
    let depth = DepthDecoder::bind(gpu, &speech, generator.last_hidden()).unwrap_or_else(|error| panic!("{error}"));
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
    let started = std::time::Instant::now();
    let speech_answer = generator.speak(gpu, &prompt, &depth, frame_table, REPETITION_PENALTY, MAX_FRAMES, |frame| {
        std::array::from_fn(|index| orders.get(frame * slots + index).map_or(index as u32, |&order| order as u32))
    }, |frame, actual| {
        // A frame past the golden frames has no hidden state to compare. The checks of the frames below report it.
        if let Some(expected) = hidden.get(frame * HIDDEN..(frame + 1) * HIDDEN) {
            hidden_differences.push(actual.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
        }
    }).await.unwrap_or_else(|error| panic!("{error}"));
    let speak_seconds = started.elapsed().as_secs_f64();
    // The waveform of the frames of the engine.
    let started = std::time::Instant::now();
    let audio = decode_frames(gpu, &speech, &speech_answer.frames).await.unwrap_or_else(|error| panic!("{error}"));
    let codec_seconds = started.elapsed().as_secs_f64();
    let (waveform, _) = golden("waveform");
    let waveform_difference = if audio.len() == waveform.len() { audio.iter().zip(&waveform).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) } else { f32::INFINITY };
    let expected: Vec<[u32; 12]> = (0..codes_shape[0]).map(|frame| std::array::from_fn(|index| codes[frame * slots + index] as u32)).collect();
    let largest = hidden_differences.iter().copied().fold(0.0, f32::max);
    println!("prompt tokens: {}, frames: {} (PyTorch {}), ended: {}", prompt.len(), speech_answer.frames.len(), expected.len(), speech_answer.ended);
    println!("hidden state of each frame: largest difference from PyTorch {largest:e} over {} frames", hidden_differences.len());
    let same = speech_answer.frames.iter().zip(&expected).filter(|(a, b)| a == b).count();
    println!("frames with the same 12 codes as PyTorch: {same} of {}", expected.len());
    println!("waveform: {} samples (PyTorch {}), largest difference from PyTorch {waveform_difference:e}", audio.len(), waveform.len());
    println!("on this machine: prompt and frames {:.0} ms ({:.1} ms per frame), codec {:.0} ms, for {:.2} s of speech", speak_seconds * 1000.0, speak_seconds * 1000.0 / speech_answer.frames.len().max(1) as f64, codec_seconds * 1000.0, audio.len() as f64 / f64::from(OUTPUT_RATE));
    assert!(largest <= HIDDEN_TOLERANCE, "largest hidden difference {largest:e} is above {HIDDEN_TOLERANCE:e}");
    assert!(speech_answer.ended, "the speech must end with an end frame");
    assert_eq!(speech_answer.frames, expected, "the frames must be the PyTorch frames");
    assert!(waveform_difference <= WAVEFORM_TOLERANCE, "largest waveform difference {waveform_difference:e} is above {WAVEFORM_TOLERANCE:e}");
}

#[test]
fn codec_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let weights = load_to_gpu(&gpu, &model_folder().join("weights/speech_out.bin")).await.unwrap_or_else(|error| panic!("{error}"));
        let (codes, shape) = golden("frame_codes");
        let slots = CODEBOOKS as usize;
        let frames: Vec<[u32; 12]> = (0..shape[0]).map(|frame| std::array::from_fn(|index| codes[frame * slots + index] as u32)).collect();
        let codec = CodecDecoder::bind(&gpu, &weights, frames.len() as u32).unwrap_or_else(|error| panic!("{error}"));
        codec.write_codes(&gpu, &frames);
        let (waveform, _) = golden("waveform");
        let largest = run_and_compare(&gpu, "codec waveform", codec.dispatches(), codec.audio(), &waveform).await;
        let mut failures = Vec::new();
        for (name, buffer) in [("codec_rows", codec.rows()), ("codec_hidden", codec.hidden())] {
            let (expected, _) = golden(name);
            let actual = gpu.read_f32(buffer).await.unwrap_or_else(|error| panic!("{error}"));
            let step = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("{name}: largest difference from PyTorch {step:e}");
            // `<=` is false for NaN, so a NaN also fails.
            if !(step <= CODEC_TOLERANCE) {
                failures.push(format!("{name}: {step:e}"));
            }
        }
        // The waveform of the engine, to listen to next to golden/speech_out/answer.wav.
        let audio = gpu.read_f32(codec.audio()).await.unwrap_or_else(|error| panic!("{error}"));
        let path = model_folder().join("golden/speech_out/engine_answer.wav");
        write_wav(&path, &audio);
        println!("frames: {}, samples: {} (PyTorch {}), dispatches: {}; written: {}", frames.len(), audio.len(), waveform.len(), codec.dispatches().len(), path.display());
        assert!(failures.is_empty(), "largest difference above {CODEC_TOLERANCE:e}: {failures:?}");
        assert!(largest <= WAVEFORM_TOLERANCE, "largest waveform difference {largest:e} is above {WAVEFORM_TOLERANCE:e}");
    });
}

// The codec in chunks of 1, 4 and 7 frames, again and again, against the whole waveform of PyTorch: the stream must give
// the same samples, as LiquidCodecModel.decode with a streaming cache does. Float32 and the 8-bit file.
#[test]
fn codec_stream_matches_pytorch() {
    pollster::block_on(async {
        let gpu = Gpu::new().await.unwrap_or_else(|error| panic!("{error}"));
        let mut failures = Vec::new();
        for (file, set) in [("speech_out.bin", "speech_out"), ("speech_out_q8.bin", "speech_out_q8_q4")] {
            let weights = load_to_gpu(&gpu, &model_folder().join("weights").join(file)).await.unwrap_or_else(|error| panic!("{error}"));
            let (codes, shape) = set_golden(set, "frame_codes");
            let slots = CODEBOOKS as usize;
            let frames: Vec<[u32; 12]> = (0..shape[0]).map(|frame| std::array::from_fn(|index| codes[frame * slots + index] as u32)).collect();
            let mut stream = CodecStream::new(&gpu, &weights, frames.len() as u32).await.unwrap_or_else(|error| panic!("{error}"));
            let (mut audio, mut lengths, mut next) = (Vec::new(), Vec::new(), 0);
            let started = std::time::Instant::now();
            for size in [1, 4, 7].into_iter().cycle() {
                if next == frames.len() {
                    break;
                }
                let end = (next + size).min(frames.len());
                let samples = stream.push(&gpu, &weights, &frames[next..end]).await.unwrap_or_else(|error| panic!("{error}"));
                lengths.push(samples.len());
                audio.extend(samples);
                next = end;
            }
            let last = stream.finish();
            lengths.push(last.len());
            audio.extend(last);
            let seconds = started.elapsed().as_secs_f64();
            let (waveform, _) = set_golden(set, "waveform");
            let largest = if audio.len() == waveform.len() { audio.iter().zip(&waveform).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) } else { f32::INFINITY };
            println!("{file}: {} frames in {} chunks, samples per chunk {lengths:?}; {} samples (PyTorch {}), largest difference from PyTorch {largest:e}; {:.0} ms on this machine", frames.len(), lengths.len() - 1, audio.len(), waveform.len(), seconds * 1000.0);
            // `<=` is false for NaN, so a NaN also fails.
            if !(largest <= WAVEFORM_TOLERANCE) {
                failures.push(format!("{file}: {largest:e}"));
            }
        }
        assert!(failures.is_empty(), "largest waveform difference above {WAVEFORM_TOLERANCE:e}: {failures:?}");
    });
}

