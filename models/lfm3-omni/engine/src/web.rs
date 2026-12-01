// The engine for the page: one GPU connection, the weight files that JavaScript streams in, and the answer of a prompt.
// The spoken answer is in web/speak.rs, and the tokenizer in web/tokenizer.rs.
// Only the browser build has this module.

// RefCell lets the methods change the state through a shared handle.
use std::cell::RefCell;
// Rc shares the GPU and the state with the promises that the methods give to JavaScript.
use std::rc::Rc;

// Promise is a JavaScript Promise. future_to_promise turns a Rust future into one.
use wasm_bindgen_futures::{future_to_promise, js_sys::Promise};
// wasm_bindgen marks what JavaScript can call. JsError is a JavaScript Error. JsValue is any JavaScript value.
use wasm_bindgen::prelude::{JsError, JsValue, wasm_bindgen};

// Our GPU connection, our error type, and the weights.
use engine_core::error::EngineError;
use engine_core::gpu::Gpu;
use engine_core::profile::{best_mode, start_profile};
use engine_core::weights::{GpuWeights, WeightBytes, WeightUpload};
// A clock that works in the browser.
use web_time::Instant;

// The loop, the forms of the token table, and the speech input.
use crate::generate::Generator;
use crate::speech::{AUDIO_TOKEN, MEL_FILTERS, SpeechInput, frame_count, log_mel};
use crate::token_table::TokenTable;
// Turns the bytes of the mel filters into floats.
use engine_core::bytes::f32_from_le_bytes;

// speak.rs: the spoken answer, `engine.answerAudio`.
mod speak;
// tokenizer.rs: the text tokenizer, `new TextTokenizer(...)`.
mod tokenizer;

// The memory of earlier tokens holds this many positions: the prompt and the answer.
const CAPACITY: u32 = 1024;

// What the engine keeps between the calls of the page.
#[derive(Default)]
struct State {
    // The file that streams in now, and its name.
    upload: Option<(String, WeightUpload)>,
    // The finished files and their names.
    loaded: Vec<(String, GpuWeights)>,
}

impl State {
    // The loaded file `name`.
    fn get(&self, name: &str) -> Result<&GpuWeights, EngineError> {
        self.loaded.iter().find(|(loaded, _)| loaded == name).map(|(_, weights)| weights).ok_or_else(|| EngineError::MissingWeight(format!("the weight file {name}")))
    }
}

// One GPU connection that stays open while the page lives, with the weight files loaded so far.
#[wasm_bindgen]
pub struct Engine {
    gpu: Rc<Gpu>,
    state: Rc<RefCell<State>>,
}

// The answer to one prompt, for the page.
#[wasm_bindgen]
pub struct Answer {
    ids: Vec<u32>,
    // The largest difference of each step's scores from the expected scores, or nothing without expected scores.
    differences: Vec<f32>,
    prompt_seconds: f64,
    word_seconds: Vec<f64>,
    // The copy line and the kernel table of the words, or empty without a profile.
    profile: String,
    // Seconds of the features on the CPU and of the speech input on the GPU, or 0 for a prompt without speech.
    features_seconds: f64,
    speech_seconds: f64,
}

// The fields that JavaScript can read. wasm-bindgen copies each one into JavaScript.
#[wasm_bindgen]
impl Answer {
    // `answer.ids`, a Uint32Array: the answer tokens, the stop token included.
    #[wasm_bindgen(getter)]
    pub fn ids(&self) -> Vec<u32> {
        self.ids.clone()
    }

    // `answer.differences`, a Float32Array.
    #[wasm_bindgen(getter)]
    pub fn differences(&self) -> Vec<f32> {
        self.differences.clone()
    }

    // `answer.promptSeconds`.
    #[wasm_bindgen(getter, js_name = promptSeconds)]
    pub fn prompt_seconds(&self) -> f64 {
        self.prompt_seconds
    }

    // `answer.wordSeconds`, a Float64Array: the seconds of each new token after the first.
    #[wasm_bindgen(getter, js_name = wordSeconds)]
    pub fn word_seconds(&self) -> Vec<f64> {
        self.word_seconds.clone()
    }

    // `answer.profile`: the copy line and the kernel table of the words, or "" without a profile.
    #[wasm_bindgen(getter)]
    pub fn profile(&self) -> String {
        self.profile.clone()
    }

    // `answer.featuresSeconds`: the features of the recording on the CPU.
    #[wasm_bindgen(getter, js_name = featuresSeconds)]
    pub fn features_seconds(&self) -> f64 {
        self.features_seconds
    }

    // `answer.speechSeconds`: the downsampler, the encoder and the projector on the GPU.
    #[wasm_bindgen(getter, js_name = speechSeconds)]
    pub fn speech_seconds(&self) -> f64 {
        self.speech_seconds
    }
}

#[wasm_bindgen]
impl Engine {
    // JavaScript: `const engine = await Engine.open()`.
    pub async fn open() -> Result<Engine, JsError> {
        let gpu = Gpu::new().await?;
        Ok(Self { gpu: Rc::new(gpu), state: Rc::default() })
    }

    // JavaScript: `engine.beginWeights("layers_q4", indexText)`. Start a new file. An unfinished file is dropped.
    #[wasm_bindgen(js_name = beginWeights)]
    pub fn begin_weights(&self, name: String, index_json: &str) -> Result<(), JsError> {
        let upload = WeightUpload::begin(&self.gpu, index_json)?;
        self.state.borrow_mut().upload = Some((name, upload));
        Ok(())
    }

    // JavaScript: `if (engine.writeWeights(chunk)) await engine.settle()`. Write one chunk (a Uint8Array) into the GPU buffers.
    // True when the page must wait for the GPU before the next chunk.
    #[wasm_bindgen(js_name = writeWeights)]
    pub fn write_weights(&self, chunk: &[u8]) -> Result<bool, JsError> {
        let mut state = self.state.borrow_mut();
        let (_, upload) = state.upload.as_mut().ok_or_else(|| JsError::new("writeWeights before beginWeights"))?;
        Ok(upload.write(&self.gpu, chunk))
    }

    // JavaScript: `const line = engine.finishWeights()`. Check that every tensor arrived, and keep the file.
    #[wasm_bindgen(js_name = finishWeights)]
    pub fn finish_weights(&self) -> Result<String, JsError> {
        let mut state = self.state.borrow_mut();
        let (name, upload) = state.upload.take().ok_or_else(|| JsError::new("finishWeights before beginWeights"))?;
        let weights = upload.finish(&self.gpu)?;
        let line = format!("{name}: {weights}");
        state.loaded.push((name, weights));
        Ok(line)
    }

    // JavaScript: `engine.abortWeights()`. Drop the file that streams in now, and free its buffers.
    #[wasm_bindgen(js_name = abortWeights)]
    pub fn abort_weights(&self) {
        self.state.borrow_mut().upload = None;
    }

    // JavaScript: `engine.freeWeights()`. Free every loaded file.
    #[wasm_bindgen(js_name = freeWeights)]
    pub fn free_weights(&self) {
        self.state.borrow_mut().loaded.clear();
    }

    // JavaScript: `await engine.settle()`. Send the queued writes to the GPU and wait until they are done.
    pub fn settle(&self) -> Promise {
        let gpu = Rc::clone(&self.gpu);
        future_to_promise(async move { gpu.finish_uploads().await.map(|()| JsValue::UNDEFINED).map_err(to_js) })
    }

    // JavaScript: `engine.memoryReport()`. The live bytes of the engine's GPU buffers per category, one line each.
    #[wasm_bindgen(js_name = memoryReport)]
    pub fn memory_report(&self) -> String {
        self.gpu.memory_report().to_string()
    }

    // JavaScript: `engine.liveBytes()`. The bytes of every engine GPU buffer that exists now.
    #[wasm_bindgen(js_name = liveBytes)]
    pub fn live_bytes(&self) -> f64 {
        self.gpu.memory_report().total() as f64
    }

    // JavaScript: `engine.peakBytes()`. The most GPU bytes that existed at one time.
    #[wasm_bindgen(js_name = peakBytes)]
    pub fn peak_bytes(&self) -> f64 {
        self.gpu.peak_bytes() as f64
    }

    // JavaScript: `engine.takeLongestSubmit()`. The seconds of the longest submit since the last call.
    #[wasm_bindgen(js_name = takeLongestSubmit)]
    pub fn take_longest_submit(&self) -> f64 {
        self.gpu.take_longest_submit()
    }

    // JavaScript: `await engine.answer(layersName, tableName, promptIds, maxNew, expectedScores, profileWords)`. Answer the
    // prompt with the loaded files `layersName` and `tableName` (a packed token table). With expected scores ([steps][vocabulary],
    // or empty), each step's scores are compared with them. With profileWords, the profiler times every kernel of the word
    // runs, after the prompt. The page must not load or free weights until the promise settles.
    pub fn answer(&self, layers_name: String, table_name: String, prompt: Vec<u32>, max_new: u32, expected: Vec<f32>, profile_words: bool) -> Promise {
        let gpu = Rc::clone(&self.gpu);
        let state = Rc::clone(&self.state);
        future_to_promise(async move {
            let state = state.borrow();
            let layers = state.get(&layers_name).map_err(to_js)?;
            let table = TokenTable::<WeightBytes>::Packed(state.get(&table_name).map_err(to_js)?);
            let generator = Generator::new(&gpu, layers, table, CAPACITY).map_err(to_js)?;
            let started = Instant::now();
            let scores = generator.read_prompt(&gpu, &prompt).await.map_err(to_js)?;
            let prompt_seconds = started.elapsed().as_secs_f64();
            // The copy benchmark gives the door number of the table, then every later submit is timed per kernel.
            let door = if profile_words { start_profile(&gpu, best_mode(&gpu)).await.map_err(to_js)?.to_string() } else { String::new() };
            let mut differences = Vec::new();
            let (ids, word_seconds) = generator.answer_words(&gpu, prompt.len() as u32, scores, max_new as usize, |step, scores| {
                // The expected scores of this step, if the page gave enough of them.
                if let Some(golden) = expected.get(step * scores.len()..(step + 1) * scores.len()) {
                    differences.push(scores.iter().zip(golden).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
                }
            }).await.map_err(to_js)?;
            // Taking the profile also ends it.
            let profile = gpu.take_profile().map(|profile| format!("{door}\n{}", profile.table())).unwrap_or_default();
            Ok(JsValue::from(Answer { ids, differences, prompt_seconds, word_seconds, profile, features_seconds: 0.0, speech_seconds: 0.0 }))
        })
    }

    // JavaScript: `await engine.answerSpeech(layersName, tableName, speechName, waveform, promptIds, maxNew, expectedScores)`.
    // Answer a prompt with one spoken clip: `waveform` is the recording at 16 kHz (a Float32Array from -1 to 1), and
    // `promptIds` hold one <|audio|> token per audio row, as the processor makes them. With expected scores, each step's
    // scores are compared with them. The page must not load or free weights until the promise settles.
    #[wasm_bindgen(js_name = answerSpeech)]
    pub fn answer_speech(&self, layers_name: String, table_name: String, speech_name: String, waveform: Vec<f32>, prompt: Vec<u32>, max_new: u32, expected: Vec<f32>) -> Promise {
        let gpu = Rc::clone(&self.gpu);
        let state = Rc::clone(&self.state);
        future_to_promise(async move {
            let state = state.borrow();
            let speech = state.get(&speech_name).map_err(to_js)?;
            // The features of the recording, on the CPU, with the mel filters of the speech file.
            let filters = f32_from_le_bytes(&speech.read_back(&gpu, MEL_FILTERS).await.map_err(to_js)?);
            let started = Instant::now();
            let features = log_mel(&waveform, &filters).map_err(to_js)?;
            let features_seconds = started.elapsed().as_secs_f64();
            // The audio rows, on the GPU.
            let started = Instant::now();
            let input = SpeechInput::bind(&gpu, speech, frame_count(waveform.len()) as u32, &features).map_err(to_js)?;
            input.run(&gpu).await.map_err(to_js)?;
            let speech_seconds = started.elapsed().as_secs_f64();
            // The language model, with the audio rows in the places of the <|audio|> tokens.
            let layers = state.get(&layers_name).map_err(to_js)?;
            let table = TokenTable::<WeightBytes>::Packed(state.get(&table_name).map_err(to_js)?);
            let generator = Generator::new(&gpu, layers, table, CAPACITY).map_err(to_js)?;
            let started = Instant::now();
            let scores = generator.read_prompt_with_audio(&gpu, &prompt, AUDIO_TOKEN, input.rows(), input.tokens()).await.map_err(to_js)?;
            let prompt_seconds = started.elapsed().as_secs_f64();
            let mut differences = Vec::new();
            let (ids, word_seconds) = generator.answer_words(&gpu, prompt.len() as u32, scores, max_new as usize, |step, scores| {
                // The expected scores of this step, if the page gave enough of them.
                if let Some(golden) = expected.get(step * scores.len()..(step + 1) * scores.len()) {
                    differences.push(scores.iter().zip(golden).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
                }
            }).await.map_err(to_js)?;
            Ok(JsValue::from(Answer { ids, differences, prompt_seconds, word_seconds, profile: String::new(), features_seconds, speech_seconds }))
        })
    }
}

// An engine error as a JavaScript Error, for a rejected promise.
fn to_js(error: EngineError) -> JsValue {
    JsError::new(&error.to_string()).into()
}
