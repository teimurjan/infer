// The tokenizer and the chat template against the official tokenizer of LFM3-Omni-2B (golden/tokenizer/cases.json):
// the ids of texts that reach every part of the tokenizer, and the text and the ids of chat prompts. The prompt of speech
// synthesis must also be the prompt of golden/speech_out, and speech_prompt must give it with the <|audio_start|> that
// generate appends.
// It needs `uv run python/export_tokenizer.py` and `uv run python/dump_tokenizer_golden.py`.

// The shared helpers of the tests.
mod common;

use common::model_folder;
use compare::safetensors::read_tensors;
use lfm3_engine::tokenizer::{Role, Tokenizer, Turn, chat_prompt, speech_prompt};
use serde_json::Value;

// The tokenizer from the files of export_tokenizer.py.
fn tokenizer() -> Tokenizer {
    let read = |name: &str| std::fs::read_to_string(model_folder().join("weights").join(name)).unwrap_or_else(|error| panic!("weights/{name}: {error}. Run python/export_tokenizer.py first."));
    Tokenizer::new(&read("tokenizer_vocab.json"), &read("tokenizer_merges.txt"), &read("tokenizer_added.json")).unwrap_or_else(|error| panic!("{error}"))
}

// golden/tokenizer/cases.json.
fn cases() -> Value {
    let path = model_folder().join("golden/tokenizer/cases.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}. Run python/dump_tokenizer_golden.py first.", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{error}"))
}

// The ids of a JSON list.
fn ids(value: &Value) -> Vec<u32> {
    value.as_array().expect("a list of ids").iter().map(|id| id.as_u64().expect("an id") as u32).collect()
}

#[test]
fn texts_match_the_official_tokenizer() {
    let started = std::time::Instant::now();
    let tokenizer = tokenizer();
    println!("loaded in {:.0} ms", started.elapsed().as_secs_f64() * 1000.0);
    let cases = cases();
    let mut wrong = Vec::new();
    for case in cases["texts"].as_array().expect("texts") {
        let text = case["text"].as_str().expect("a text");
        let actual = tokenizer.encode(text).unwrap_or_else(|error| panic!("{error}"));
        let expected = ids(&case["ids"]);
        println!("{:<5} {:?}: {} ids", if actual == expected { "same" } else { "OTHER" }, text.chars().take(40).collect::<String>(), actual.len());
        if actual != expected {
            wrong.push(format!("{text:?}: {actual:?}, expected {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "texts with other ids: {wrong:#?}");
}

#[test]
fn chat_prompts_match_the_official_template() {
    let tokenizer = tokenizer();
    let cases = cases();
    let mut wrong = Vec::new();
    for case in cases["chats"].as_array().expect("chats") {
        let messages = case["messages"].as_array().expect("messages");
        // The first message is the system text if its role is "system".
        let system = messages.first().filter(|message| message["role"] == "system").and_then(|message| message["content"].as_str()).unwrap_or("");
        let turns: Vec<Turn> = messages
            .iter()
            .filter(|message| message["role"] != "system")
            .map(|message| Turn { role: if message["role"] == "user" { Role::User } else { Role::Assistant }, content: message["content"].as_str().expect("text content") })
            .collect();
        let prompt = chat_prompt(system, &turns);
        let actual = tokenizer.encode(&prompt).unwrap_or_else(|error| panic!("{error}"));
        let same_text = prompt == case["prompt"].as_str().expect("a prompt");
        let same_ids = actual == ids(&case["ids"]);
        println!("{}: same text {same_text}, same ids {same_ids}, {} ids", case["name"], actual.len());
        if !(same_text && same_ids) {
            wrong.push(format!("{}: {prompt:?}", case["name"]));
        }
    }
    // The prompt of speech synthesis is the prompt of golden/speech_out.
    let synthesis = cases["chats"].as_array().expect("chats").iter().find(|case| case["name"] == "speech synthesis").expect("the speech synthesis case");
    let path = model_folder().join("golden/speech_out/prompt_ids.safetensors");
    let golden: Vec<u32> = read_tensors(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display())).remove(0).values.iter().map(|&id| id as u32).collect();
    println!("speech synthesis prompt: same ids as golden/speech_out: {}", ids(&synthesis["ids"]) == golden);
    assert!(wrong.is_empty(), "chats with another prompt: {wrong:#?}");
    assert_eq!(ids(&synthesis["ids"]), golden, "the speech synthesis prompt must be the prompt of golden/speech_out");
}

#[test]
fn speech_prompt_matches_the_golden_answer() {
    let tokenizer = tokenizer();
    let ids_of = |name: &str| -> Vec<u32> {
        let path = model_folder().join(format!("golden/speech_out/{name}.safetensors"));
        read_tensors(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display())).remove(0).values.iter().map(|&id| id as u32).collect()
    };
    // The prompt, then the first answer id, <|audio_start|>.
    let mut expected = ids_of("prompt_ids");
    expected.push(ids_of("answer_ids")[0]);
    let actual = tokenizer.encode(&speech_prompt("The capital of France is Paris.")).unwrap_or_else(|error| panic!("{error}"));
    println!("speech prompt: {} ids, the last {}; same as golden/speech_out: {}", actual.len(), actual.last().copied().unwrap_or(0), actual == expected);
    assert_eq!(actual, expected);
}

