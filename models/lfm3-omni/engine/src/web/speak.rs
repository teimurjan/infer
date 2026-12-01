// The spoken answer for the page: the prompt, the speech frames of the depth decoder, and the waveform of the codec,
// with the packed files of the phone. The codec decodes the frames in chunks while the next frames are made, and each
// chunk of samples goes to the page at once, so the page can play it. Only the browser build has this module.

// Rc shares the GPU and the state with the promise.
use std::rc::Rc;

// Promise is a JavaScript Promise, Function a JavaScript function, Float32Array the samples for it. future_to_promise
// turns a Rust future into a Promise.
use wasm_bindgen_futures::future_to_promise;
use wasm_bindgen_futures::js_sys::{Float32Array, Function, Promise};
// wasm_bindgen marks what JavaScript can call. JsError is a JavaScript Error. JsValue is any JavaScript value.
use wasm_bindgen::prelude::{JsError, JsValue, wasm_bindgen};

// The weight bytes type of the token table forms, and a clock that works in the browser.
use engine_core::weights::WeightBytes;
use web_time::Instant;

// The engine of the page, its memory size and its error helper.
use super::{CAPACITY, Engine, to_js};
// The loop, the forms of the tables, the depth decoder and the codec stream.
use crate::generate::{FrameTable, Generator, Speaker};
use crate::speech::{CODEBOOKS, CodecStream, DepthDecoder};
use crate::token_table::TokenTable;

// The repetition penalty of the README for speech (generation_config.json), over the last 64 frames of each codebook.
const REPETITION_PENALTY: f32 = 1.2;

// One spoken answer, for the page.
#[wasm_bindgen]
pub struct SpokenAnswer {
    // The 12 codes of each frame, frame after frame, without the end frame.
    codes: Vec<u32>,
    // True if the speech ended with an end frame.
    ended: bool,
    // The waveform at 24 kHz, 1920 samples per frame.
    waveform: Vec<f32>,
    // Seconds of the prompt, of the frames after it, and of the codec chunks.
    prompt_seconds: f64,
    frames_seconds: f64,
    codec_seconds: f64,
    // The seconds from the start of the call to each chunk that went to the page.
    chunk_seconds: Vec<f64>,
}

// The fields that JavaScript can read. wasm-bindgen copies each one into JavaScript.
#[wasm_bindgen]
impl SpokenAnswer {
    // `spoken.codes`, a Uint32Array: [frames][12].
    #[wasm_bindgen(getter)]
    pub fn codes(&self) -> Vec<u32> {
        self.codes.clone()
    }

    // `spoken.ended`.
    #[wasm_bindgen(getter)]
    pub fn ended(&self) -> bool {
        self.ended
    }

    // `spoken.waveform`, a Float32Array at 24 kHz.
    #[wasm_bindgen(getter)]
    pub fn waveform(&self) -> Vec<f32> {
        self.waveform.clone()
    }

    // `spoken.promptSeconds`: the prompt, up to the hidden state of the first frame.
    #[wasm_bindgen(getter, js_name = promptSeconds)]
    pub fn prompt_seconds(&self) -> f64 {
        self.prompt_seconds
    }

    // `spoken.framesSeconds`: every frame after the prompt, the end frame included, without the codec chunks.
    #[wasm_bindgen(getter, js_name = framesSeconds)]
    pub fn frames_seconds(&self) -> f64 {
        self.frames_seconds
    }

    // `spoken.codecSeconds`: every codec chunk together.
    #[wasm_bindgen(getter, js_name = codecSeconds)]
    pub fn codec_seconds(&self) -> f64 {
        self.codec_seconds
    }

    // `spoken.chunkSeconds`, a Float64Array: the seconds from the start of the call to each chunk.
    #[wasm_bindgen(getter, js_name = chunkSeconds)]
    pub fn chunk_seconds(&self) -> Vec<f64> {
        self.chunk_seconds.clone()
    }
}

// The samples that went to the page so far, and when.
struct Delivered {
    waveform: Vec<f32>,
    chunk_seconds: Vec<f64>,
}

impl Delivered {
    // Hand `samples` to the page's `on_chunk`, and keep them for the whole waveform.
    fn send(&mut self, on_chunk: &Function, samples: Vec<f32>, started: Instant) -> Result<(), JsValue> {
        on_chunk.call1(&JsValue::NULL, &Float32Array::from(samples.as_slice()))?;
        self.chunk_seconds.push(started.elapsed().as_secs_f64());
        self.waveform.extend(samples);
        Ok(())
    }
}

#[wasm_bindgen]
impl Engine {
    // JavaScript: `await engine.answerAudio(layersName, tableName, speechName, promptIds, orders, maxFrames, firstChunk,
    // chunk, onChunk)`. Speak the answer to `promptIds`, which end with <|audio_start|>, with the loaded files
    // `layersName` and `tableName` (packed) and `speechName` (the packed speech output). `orders` holds the order of the
    // 12 codebooks of each frame, 12 numbers per frame; a frame past them takes the order 0 to 11. The codec decodes the
    // first `firstChunk` frames, then every `chunk` frames, and `onChunk(samples)` gets each chunk of 24 kHz samples (a
    // Float32Array) at once. The page must not load or free weights until the promise settles.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = answerAudio)]
    pub fn answer_audio(&self, layers_name: String, table_name: String, speech_name: String, prompt: Vec<u32>, orders: Vec<u32>, max_frames: u32, first_chunk: u32, chunk: u32, on_chunk: Function) -> Promise {
        let gpu = Rc::clone(&self.gpu);
        let state = Rc::clone(&self.state);
        future_to_promise(async move {
            let slots = CODEBOOKS as usize;
            check_orders(&orders, slots)?;
            if first_chunk == 0 || chunk == 0 {
                return Err(JsError::new("firstChunk and chunk must be 1 frame or more").into());
            }
            let state = state.borrow();
            let layers = state.get(&layers_name).map_err(to_js)?;
            let speech = state.get(&speech_name).map_err(to_js)?;
            let table = TokenTable::<WeightBytes>::Packed(state.get(&table_name).map_err(to_js)?);
            let generator = Generator::new(&gpu, layers, table, CAPACITY).map_err(to_js)?;
            let depth = DepthDecoder::bind(&gpu, speech, generator.last_hidden()).map_err(to_js)?;
            let started = Instant::now();
            let mut speaker = Speaker::start(&generator, &gpu, &prompt, &depth, FrameTable::<WeightBytes>::Packed(speech), REPETITION_PENALTY).await.map_err(to_js)?;
            let prompt_seconds = started.elapsed().as_secs_f64();
            let mut stream = CodecStream::new(&gpu, speech, max_frames).await.map_err(to_js)?;
            let mut delivered = Delivered { waveform: Vec::new(), chunk_seconds: Vec::new() };
            let (mut pending, mut size, mut codec_seconds) = (Vec::new(), first_chunk as usize, 0.0);
            for frame in 0..max_frames as usize {
                let order = std::array::from_fn(|index| orders.get(frame * slots + index).copied().unwrap_or(index as u32));
                let Some(codes) = speaker.next(&gpu, &order).await.map_err(to_js)? else { break };
                pending.push(codes);
                if pending.len() == size {
                    let codec_started = Instant::now();
                    let samples = stream.push(&gpu, speech, &pending).await.map_err(to_js)?;
                    codec_seconds += codec_started.elapsed().as_secs_f64();
                    delivered.send(&on_chunk, samples, started)?;
                    pending.clear();
                    size = chunk as usize;
                }
            }
            // The frames that did not fill a chunk, and the samples that the stream held back.
            let codec_started = Instant::now();
            let mut samples = stream.push(&gpu, speech, &pending).await.map_err(to_js)?;
            samples.extend(stream.finish());
            codec_seconds += codec_started.elapsed().as_secs_f64();
            delivered.send(&on_chunk, samples, started)?;
            let frames_seconds = started.elapsed().as_secs_f64() - prompt_seconds - codec_seconds;
            let spoken = speaker.into_speech();
            let codes = spoken.frames.concat();
            Ok(JsValue::from(SpokenAnswer { codes, ended: spoken.ended, waveform: delivered.waveform, prompt_seconds, frames_seconds, codec_seconds, chunk_seconds: delivered.chunk_seconds }))
        })
    }
}

// Fail fast on orders that are not whole frames, or a frame that is not 0 to `slots` - 1 once each.
fn check_orders(orders: &[u32], slots: usize) -> Result<(), JsValue> {
    let wrong = !orders.len().is_multiple_of(slots) || orders.chunks(slots).any(|order| {
        let mut seen = vec![false; slots];
        order.iter().any(|&codebook| (codebook as usize) >= slots || std::mem::replace(&mut seen[codebook as usize], true))
    });
    if wrong {
        return Err(JsError::new(&format!("orders must hold {slots} numbers per frame, each from 0 to {} once", slots - 1)).into());
    }
    Ok(())
}
