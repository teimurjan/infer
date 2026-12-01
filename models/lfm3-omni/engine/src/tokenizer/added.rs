// Cuts a text at its added tokens. At each place, the longest added token that starts there wins, as the added-token
// matcher of the tokenizers library does (leftmost, then longest).

// The id of each added token.
use std::collections::HashMap;

// One part of the text: plain text, or one added token.
#[derive(Debug, PartialEq)]
pub(super) enum Part<'a> {
    Text(&'a str),
    Token(u32),
}

// The parts of `text`, in order. Empty plain text is left out.
pub(super) fn split_added<'a>(text: &'a str, added: &HashMap<String, u32>) -> Vec<Part<'a>> {
    let mut parts = Vec::new();
    // The start of the plain text that is not yet a part.
    let mut start = 0;
    // Each character boundary of the text.
    let mut place = 0;
    while place < text.len() {
        // The longest added token at this place.
        let found = added.iter().filter(|(content, _)| text[place..].starts_with(content.as_str())).max_by_key(|(content, _)| content.len());
        match found {
            Some((content, &id)) => {
                if start < place {
                    parts.push(Part::Text(&text[start..place]));
                }
                parts.push(Part::Token(id));
                place += content.len();
                start = place;
            }
            // Step over one whole character, so `place` stays on a character boundary.
            None => place += text[place..].chars().next().map_or(1, char::len_utf8),
        }
    }
    if start < text.len() {
        parts.push(Part::Text(&text[start..]));
    }
    parts
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::{Part, split_added};
    use std::collections::HashMap;

    // The longer token wins where two start at the same place, and text between tokens stays whole.
    #[test]
    fn longest_added_token_wins() {
        let added = HashMap::from([("<a>".to_string(), 1), ("<a><b>".to_string(), 2)]);
        assert_eq!(split_added("x<a><b>é<a>", &added), vec![Part::Text("x"), Part::Token(2), Part::Text("é"), Part::Token(1)]);
    }
}
