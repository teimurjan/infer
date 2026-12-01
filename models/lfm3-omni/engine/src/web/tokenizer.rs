// The tokenizer for the page. Only the browser build has this module.

// wasm_bindgen marks what JavaScript can call. JsError is a JavaScript Error.
use wasm_bindgen::prelude::{JsError, wasm_bindgen};

// The tokenizer and the prompt of speech synthesis.
use crate::tokenizer::{Tokenizer, speech_prompt};

// JavaScript: `const tokenizer = new TextTokenizer(vocabText, mergesText, addedText)`, with the text of
// weights/tokenizer_vocab.json, weights/tokenizer_merges.txt and weights/tokenizer_added.json.
#[wasm_bindgen]
pub struct TextTokenizer(Tokenizer);

#[wasm_bindgen]
impl TextTokenizer {
    // Read the three files. A wrong file becomes a JavaScript Error.
    #[wasm_bindgen(constructor)]
    pub fn new(vocab: &str, merges: &str, added: &str) -> Result<TextTokenizer, JsError> {
        Ok(Self(Tokenizer::new(vocab, merges, added)?))
    }

    // `tokenizer.encode(text)`: the ids of `text` as a Uint32Array. Added tokens in the text become their own ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsError> {
        Ok(self.0.encode(text)?)
    }

    // `tokenizer.speechPrompt(text)`: the prompt ids that speak `text`, for engine.answerAudio.
    #[wasm_bindgen(js_name = speechPrompt)]
    pub fn speech_prompt(&self, text: &str) -> Result<Vec<u32>, JsError> {
        Ok(self.0.encode(&speech_prompt(text))?)
    }
}
