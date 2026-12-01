// The prompt of the chat template of LFM3-Omni-2B (chat_template.jinja) for text turns, with the generation prompt:
// "<|startoftext|>", the system turn if there is one, each turn as "<|im_start|>role\ncontent<|im_end|>\n", then
// "<|im_start|>assistant\n<think></think>". Thinking is off: an earlier assistant turn starts with "<think></think>".
// golden/tokenizer/cases.json holds the prompts of the official template that the tests compare with.

// Who says a turn.
#[derive(Clone, Copy)]
pub enum Role {
    User,
    Assistant,
}

// One turn of the chat.
pub struct Turn<'a> {
    pub role: Role,
    pub content: &'a str,
}

// The prompt text of `turns` after the system text `system` (left out if empty), ready for the answer.
pub fn chat_prompt(system: &str, turns: &[Turn]) -> String {
    let mut prompt = String::from("<|startoftext|>");
    if !system.is_empty() {
        prompt.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
    }
    for turn in turns {
        let text = match turn.role {
            Role::User => format!("<|im_start|>user\n{}<|im_end|>\n", turn.content),
            // An assistant turn before the last user turn: the template adds the empty thinking.
            Role::Assistant => format!("<|im_start|>assistant\n<think></think>{}<|im_end|>\n", turn.content),
        };
        prompt.push_str(&text);
    }
    prompt.push_str("<|im_start|>assistant\n<think></think>");
    prompt
}

// The system text of speech synthesis in the README of LFM3-Omni-2B, which golden/speech_out uses.
pub const SPEECH_SYSTEM: &str = "Perform TTS in American English using a female voice.";

// The prompt that speaks `text`: the chat prompt of speech synthesis, then <|audio_start|>, which generate appends in
// generation_mode="audio" before the first speech frame.
pub fn speech_prompt(text: &str) -> String {
    format!("{}<|audio_start|>", chat_prompt(SPEECH_SYSTEM, &[Turn { role: Role::User, content: text }]))
}

