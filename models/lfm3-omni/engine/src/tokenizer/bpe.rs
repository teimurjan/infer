// Byte-level byte pair encoding of one piece, as the BPE model of tokenizer.json with ignore_merges: each UTF-8 byte
// becomes its symbol of the byte alphabet, a piece that is a vocabulary entry as a whole is that entry, and otherwise
// the neighbor pair with the best merge rank joins, until no pair has a merge.

// The id of each vocabulary entry, and the merge of each pair.
use std::collections::HashMap;

// Our error type, and the byte alphabet that the SD-Turbo tokenizer shares.
use engine_core::byte_level::byte_symbols;
use engine_core::error::EngineError;

// The vocabulary and the merges.
pub(super) struct Bpe {
    // The id of each vocabulary entry, in the byte alphabet.
    vocab: HashMap<String, u32>,
    // The id of each single byte.
    byte_ids: [u32; 256],
    // The merge of each pair of ids: its rank (lower merges first) and the id of the joined entry.
    merges: HashMap<(u32, u32), (u32, u32)>,
    // The symbol of each byte.
    byte_symbols: [char; 256],
}

impl Bpe {
    // Build from the vocabulary and merges.txt: one merge per line, "left right", best first.
    pub(super) fn new(vocab: HashMap<String, u32>, merges_text: &str) -> Result<Self, EngineError> {
        let symbols = byte_symbols();
        let id_of = |entry: &str| vocab.get(entry).copied().ok_or_else(|| EngineError::TokenizerFiles(format!("{entry:?} is not in the vocabulary")));
        // Every byte must be an entry, or a text with that byte could not be encoded.
        let mut byte_ids = [0u32; 256];
        for (byte, symbol) in symbols.iter().enumerate() {
            byte_ids[byte] = id_of(&symbol.to_string())?;
        }
        let mut merges = HashMap::new();
        for (rank, line) in merges_text.lines().enumerate() {
            let Some((left, right)) = line.split_once(' ') else {
                return Err(EngineError::TokenizerFiles(format!("merges line {} is not two symbols: {line:?}", rank + 1)));
            };
            // The joined entry must be in the vocabulary, as tokenizers requires when it loads the merges.
            merges.insert((id_of(left)?, id_of(right)?), (rank as u32, id_of(&format!("{left}{right}"))?));
        }
        Ok(Self { vocab, byte_ids, merges, byte_symbols: symbols })
    }

    // The ids of one piece.
    pub(super) fn encode(&self, piece: &str) -> Result<Vec<u32>, EngineError> {
        // ignore_merges: a piece that is an entry as a whole is that entry.
        let whole: String = piece.bytes().map(|byte| self.byte_symbols[usize::from(byte)]).collect();
        if let Some(&id) = self.vocab.get(&whole) {
            return Ok(vec![id]);
        }
        let mut ids: Vec<u32> = piece.bytes().map(|byte| self.byte_ids[usize::from(byte)]).collect();
        // Join the pair with the lowest rank, the leftmost one on a tie, until no pair has a merge.
        while let Some((index, joined)) = self.best_pair(&ids) {
            ids[index] = joined;
            ids.remove(index + 1);
        }
        Ok(ids)
    }

    // The place of the left id of the pair to join next, and the joined id, or None if no pair has a merge.
    fn best_pair(&self, ids: &[u32]) -> Option<(usize, u32)> {
        ids.windows(2)
            .enumerate()
            .filter_map(|(index, pair)| self.merges.get(&(pair[0], pair[1])).map(|&(rank, joined)| (rank, index, joined)))
            // A tuple compares the rank first, then the place.
            .min()
            .map(|(_, index, joined)| (index, joined))
    }
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::Bpe;
    use std::collections::HashMap;

    // The lowest rank joins first, and a piece that is an entry as a whole skips the merges.
    #[test]
    fn lowest_rank_first_and_whole_entries() {
        // Every byte gets an id, then the entries of the merges.
        let mut vocab: HashMap<String, u32> = engine_core::byte_level::byte_symbols().iter().enumerate().map(|(byte, symbol)| (symbol.to_string(), byte as u32)).collect();
        vocab.extend([("bc".to_string(), 300), ("ab".to_string(), 301), ("abd".to_string(), 302)]);
        // Rank 0 joins "b c", rank 1 joins "a b". "abc" gives "a" and "bc", not "ab" and "c".
        let bpe = Bpe::new(vocab, "b c\na b\n").expect("valid merges");
        assert_eq!(bpe.encode("abc").expect("encodes"), vec![u32::from(b'a'), 300]);
        // "abd" has no merge into it, but it is an entry as a whole.
        assert_eq!(bpe.encode("abd").expect("encodes"), vec![302]);
    }
}
