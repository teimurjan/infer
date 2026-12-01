// The tokenizer of LFM3-Omni-2B (tokenizer.json of the checkpoint): the added tokens are cut out of the text first, the
// rest is split into pieces by the pattern of the pre-tokenizer, and each piece goes through byte-level byte pair
// encoding. The files come from python/export_tokenizer.py, which also checks that tokenizer.json has no other setting.

// added.rs cuts the text at the added tokens, such as <|im_start|>.
mod added;
// bpe.rs merges the bytes of one piece into vocabulary entries.
mod bpe;
// chat.rs writes the prompt of the chat template.
mod chat;

// The id of each vocabulary entry.
use std::collections::HashMap;

// The split pattern has a lookahead, which the regex crate does not have.
use fancy_regex::Regex;

// Our error type.
use engine_core::error::EngineError;

// The parts of this module.
use added::{Part, split_added};
use bpe::Bpe;
pub use chat::{Role, SPEECH_SYSTEM, Turn, chat_prompt, speech_prompt};

// The split pattern of the pre-tokenizer: endings like 's (any case), a word with one leading non-letter, up to 3
// digits, a run of other characters with its line breaks, line breaks with the whitespace before them, whitespace that
// is not followed by a non-space, and any other whitespace. python/export_tokenizer.py checks that tokenizer.json has it.
const PIECES: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// The tokenizer of LFM3.
pub struct Tokenizer {
    // The added tokens and their ids, such as <|im_start|>.
    added: HashMap<String, u32>,
    // The byte pair encoding with its vocabulary.
    bpe: Bpe,
    // The split pattern.
    pieces: Regex,
}

impl Tokenizer {
    // Read the three files of export_tokenizer.py: weights/tokenizer_vocab.json, weights/tokenizer_merges.txt and
    // weights/tokenizer_added.json.
    pub fn new(vocab_json: &str, merges: &str, added_json: &str) -> Result<Self, EngineError> {
        let vocab: HashMap<String, u32> = serde_json::from_str(vocab_json).map_err(|error| EngineError::TokenizerFiles(format!("vocab: {error}")))?;
        let added: HashMap<String, u32> = serde_json::from_str(added_json).map_err(|error| EngineError::TokenizerFiles(format!("added tokens: {error}")))?;
        // The pattern is fixed, so a failure here is a bug in this file.
        let pieces = Regex::new(PIECES).expect("the piece pattern is valid");
        Ok(Self { added, bpe: Bpe::new(vocab, merges)?, pieces })
    }

    // The ids of `text`, as tokenizer.encode(text, add_special_tokens=False) gives them. Added tokens in the text, such as
    // <|im_start|>, become their own ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        let mut ids = Vec::new();
        for part in split_added(text, &self.added) {
            match part {
                Part::Token(id) => ids.push(id),
                Part::Text(text) => {
                    for piece in self.pieces.find_iter(text) {
                        // fancy-regex stops a match that backtracks too far. The pattern has no such case on real text.
                        let piece = piece.map_err(|error| EngineError::TokenizerFiles(format!("the split pattern failed: {error}")))?;
                        ids.extend(self.bpe.encode(piece.as_str())?);
                    }
                }
            }
        }
        Ok(ids)
    }
}
