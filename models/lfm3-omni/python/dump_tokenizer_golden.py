# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "torchvision", "transformers==5.24.0", "huggingface_hub", "jinja2"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.

# The golden set of the tokenizer of LFM3-Omni-2B: the ids of the official tokenizer for texts that reach every part of
# it (the special tokens, the pieces of the split pattern, numbers, whitespace runs, other scripts, emoji), and the text
# and the ids of the chat template for the prompts that the engine makes: a text question, a spoken question, and speech
# synthesis. It writes golden/tokenizer/cases.json.
# Run it in the model folder: `uv run python/dump_tokenizer_golden.py`.

# json writes the cases. Path builds file paths.
import json
from pathlib import Path

# The official processor, with the tokenizer and the chat template of the checkpoint.
from transformers import AutoProcessor

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# The file of this golden set.
OUTPUT = Path("golden/tokenizer/cases.json")

# Texts for the tokenizer alone. Each one reaches a part of the split pattern or of the byte pair encoding.
TEXTS = [
    "What is the capital of France? Answer in one word.",
    "The capital of France is Paris.",
    "I'm sure they'll say it's fine, and we've done what you'd do.",
    "DON'T SHOUT, it'S rude",
    "Numbers: 1, 12, 123, 1234, 12345 and 3.14159.",
    "  two spaces, three   spaces,\ttab, end spaces   ",
    "line one\nline two\n\n\nline five\r\nwindows line",
    "Punctuation!!! ... ?! (brackets) [square] {curly} <angle> \"quotes\" 'single'",
    "Ünïcödé: café, naïve, Straße, Добрый день, こんにちは世界, 你好, مرحبا",
    "Emoji: 😀👍🏽🇫🇷 and symbols ©®™ → ∑ √",
    "code: fn main() { let x = vec![1, 2]; println!(\"{x:?}\"); }",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
    "<|startoftext|><|audio|><|audio_start|>text after specials<|im_end|>",
    "a<|im_end|>b <|im_end|> c",
    "",
    " ",
    "\n",
    "x",
    # Pieces that are vocabulary entries, but that the merges alone would split: ignore_merges keeps them whole.
    "AUTO_INCREMENT, a struc and an impleme in one tegory",
]

# Chats for the chat template: (name, messages). The prompts end with the generation prompt, as the engine uses them.
CHATS = [
    ("text question", [{"role": "system", "content": "Respond in text."}, {"role": "user", "content": "What is the capital of France? Answer in one word."}]),
    ("speech synthesis", [{"role": "system", "content": "Perform TTS in American English using a female voice."}, {"role": "user", "content": "The capital of France is Paris."}]),
    ("user only", [{"role": "user", "content": "Hello there!"}]),
    ("two turns", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "How are you?"}]),
]

processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
tokenizer = processor.tokenizer
texts = [{"text": text, "ids": tokenizer.encode(text, add_special_tokens=False)} for text in TEXTS]
chats = []
for name, messages in CHATS:
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    chats.append({"name": name, "messages": messages, "prompt": prompt, "ids": tokenizer.encode(prompt, add_special_tokens=False)})
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps({"texts": texts, "chats": chats}, ensure_ascii=False, indent=1) + "\n")
for case in texts:
    print(f"{json.dumps(case['text'], ensure_ascii=False)[:60]}: {len(case['ids'])} ids")
for case in chats:
    print(f"{case['name']}: {json.dumps(case['prompt'], ensure_ascii=False)} -> {len(case['ids'])} ids")
print(f"{OUTPUT}: {len(texts)} texts, {len(chats)} chats")
