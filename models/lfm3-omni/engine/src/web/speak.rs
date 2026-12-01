// The spoken answer for the page: the prompt, the speech frames of the depth decoder, and the waveform of the codec,
// with the packed files of the phone. Only the browser build has this module.

// Rc shares the GPU and the state with the promise.
use std::rc::Rc;

// Promise is a JavaScript Promise. future_to_promise turns a Rust future into one.
use wasm_bindgen_futures::{future_to_promise, js_sys::Promise};
// wasm_bindgen marks what JavaScript can call. JsError is a JavaScript Error. JsValue is any JavaScript value.
use wasm_bindgen::prelude::{JsError, JsValue, wasm_bindgen};

// The weight bytes type of the token table forms, and a clock that works in the browser.
use engine_core::weights::WeightBytes;
use web_time::Instant;

// The engine of the page, its memory size and its error helper.
use super::{CAPACITY, Engine, to_js};
// The loop, the forms of the tables, the depth decoder and the codec.
use crate::generate::{FrameTable, Generator};
use crate::speech::{CODEBOOKS, DepthDecoder, decode_frames};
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
    // Seconds of the prompt, of the frames after it, and of the codec.
    prompt_seconds: f64,
    frames_seconds: f64,
    codec_seconds: f64,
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

    // `spoken.framesSeconds`: every frame after the prompt, the end frame included.
    #[wasm_bindgen(getter, js_name = framesSeconds)]
    pub fn frames_seconds(&self) -> f64 {
        self.frames_seconds
    }

    // `spoken.codecSeconds`: the waveform of the frames.
    #[wasm_bindgen(getter, js_name = codecSeconds)]
    pub fn codec_seconds(&self) -> f64 {
        self.codec_seconds
    }
}

#[wasm_bindgen]
impl Engine {
    // JavaScript: `await engine.answerAudio(layersName, tableName, speechName, promptIds, orders, maxFrames)`. Speak the
    // answer to `promptIds`, which end with <|audio_start|>, with the loaded files `layersName` and `tableName` (packed)
    // and `speechName` (the packed speech output). `orders` holds the order of the 12 codebooks of each frame, 12 numbers
    // per frame. A frame past them takes the order 0 to 11. The page must not load or free weights until the promise settles.
    #[wasm_bindgen(js_name = answerAudio)]
    pub fn answer_audio(&self, layers_name: String, table_name: String, speech_name: String, prompt: Vec<u32>, orders: Vec<u32>, max_frames: u32) -> Promise {
        let gpu = Rc::clone(&self.gpu);
        let state = Rc::clone(&self.state);
        future_to_promise(async move {
            let slots = CODEBOOKS as usize;
            check_orders(&orders, slots)?;
            let state = state.borrow();
            let layers = state.get(&layers_name).map_err(to_js)?;
            let speech = state.get(&speech_name).map_err(to_js)?;
            let table = TokenTable::<WeightBytes>::Packed(state.get(&table_name).map_err(to_js)?);
            let generator = Generator::new(&gpu, layers, table, CAPACITY).map_err(to_js)?;
            let depth = DepthDecoder::bind(&gpu, speech, generator.last_hidden()).map_err(to_js)?;
            let started = Instant::now();
            // The first frame starts when the prompt is done: its time is the prompt time.
            let mut prompt_seconds = 0.0;
            let order_of = |frame: usize| std::array::from_fn(|index| orders.get(frame * slots + index).copied().unwrap_or(index as u32));
            let on_frame = |frame: usize, _: &[f32]| {
                if frame == 0 {
                    prompt_seconds = started.elapsed().as_secs_f64();
                }
            };
            let spoken = generator.speak(&gpu, &prompt, &depth, FrameTable::<WeightBytes>::Packed(speech), REPETITION_PENALTY, max_frames as usize, order_of, on_frame).await.map_err(to_js)?;
            let frames_seconds = started.elapsed().as_secs_f64() - prompt_seconds;
            let started = Instant::now();
            let waveform = decode_frames(&gpu, speech, &spoken.frames).await.map_err(to_js)?;
            let codec_seconds = started.elapsed().as_secs_f64();
            let codes = spoken.frames.concat();
            Ok(JsValue::from(SpokenAnswer { codes, ended: spoken.ended, waveform, prompt_seconds, frames_seconds, codec_seconds }))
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
