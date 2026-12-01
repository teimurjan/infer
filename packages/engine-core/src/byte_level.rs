// The byte alphabet of byte-level byte pair encoding (bytes_to_unicode of GPT-2), which the tokenizers of SD-Turbo (CLIP)
// and LFM3 share: each byte of the text becomes one visible character, so a byte can be part of a vocabulary key.

// The character of each byte value: the printable bytes keep their own character, and every other byte gets a character
// from 256 on, in byte order. So no byte is a space or a control character.
pub fn byte_symbols() -> [char; 256] {
    // The bytes that keep their own character: "!" to "~", "¡" to "¬", "®" to "ÿ".
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    // The next free character for the other bytes.
    let mut next = 256u32;
    let mut table = ['\0'; 256];
    for byte in 0..=255u8 {
        // A printable byte maps to itself. The others count up from 256, which are all valid characters.
        let code = if printable(byte) { u32::from(byte) } else { next };
        next += u32::from(!printable(byte));
        table[usize::from(byte)] = char::from_u32(code).expect("256 to 323 are valid characters");
    }
    table
}

// Tests run with `cargo test`.
#[cfg(test)]
mod tests {
    use super::byte_symbols;

    // The vocabulary keys use this alphabet, so one wrong byte would make every word with it unknown.
    #[test]
    fn byte_alphabet_matches_gpt2() {
        let table = byte_symbols();
        // A printable byte keeps its character.
        assert_eq!(table[usize::from(b'a')], 'a');
        // The first unprintable byte, 0, is the first new character, 256 ("Ā").
        assert_eq!(table[0], '\u{100}');
        // The space, byte 32, is the 33rd unprintable byte: 256 + 32 = 288 ("Ġ").
        assert_eq!(table[usize::from(b' ')], '\u{120}');
        // The newline, byte 10, is the 11th unprintable byte: 266 ("Ċ").
        assert_eq!(table[usize::from(b'\n')], '\u{10A}');
    }
}
