# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["huggingface_hub"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.

# Writes the tokenizer of LFM3-Omni-2B for the engine, from tokenizer.json of the checkpoint: weights/tokenizer_vocab.json
# (each byte pair encoding entry and its id), weights/tokenizer_merges.txt (one merge per line, "left right", best
# first) and weights/tokenizer_added.json (the added tokens, such as <|im_start|>, with their ids). It stops if the file
# has a setting that the engine does not follow.
# Run it in the model folder: `uv run python/export_tokenizer.py`.

# json reads and writes the files. Path builds file paths.
import json
from pathlib import Path

# hf_hub_download finds the file in the local cache.
from huggingface_hub import hf_hub_download

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# The split pattern of the pre-tokenizer, as engine/src/tokenizer/mod.rs has it.
PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

tokenizer = json.loads(Path(hf_hub_download(MODEL_ID, "tokenizer.json", revision=REVISION)).read_text())
model, pre = tokenizer["model"], tokenizer["pre_tokenizer"]
# The settings that the engine follows: byte-level BPE without normalizer, with ignore_merges, split by PATTERN.
checks = {
    "model type": model["type"] == "BPE",
    "ignore_merges": model.get("ignore_merges") is True,
    "no byte fallback": not model.get("byte_fallback"),
    "no normalizer": tokenizer["normalizer"] is None,
    "split pattern": pre["pretokenizers"][0]["pattern"]["Regex"] == PATTERN and pre["pretokenizers"][0]["behavior"] == "Isolated",
    "byte level without prefix space": pre["pretokenizers"][1] == {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    "added tokens without strip": all(not token["lstrip"] and not token["rstrip"] and not token["normalized"] for token in tokenizer["added_tokens"]),
    "merges without spaces": all(" " not in left and " " not in right for left, right in model["merges"]),
}
if not all(checks.values()):
    raise SystemExit(f"the tokenizer has a setting that the engine does not follow: {[name for name, ok in checks.items() if not ok]}")
Path("weights").mkdir(exist_ok=True)
Path("weights/tokenizer_vocab.json").write_text(json.dumps(model["vocab"], ensure_ascii=False, separators=(",", ":")))
Path("weights/tokenizer_merges.txt").write_text("".join(f"{left} {right}\n" for left, right in model["merges"]))
# One JSON object, as the vocabulary: each added token and its id.
added = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
Path("weights/tokenizer_added.json").write_text(json.dumps(added, ensure_ascii=False))
sizes = {name: Path(f"weights/{name}").stat().st_size for name in ("tokenizer_vocab.json", "tokenizer_merges.txt", "tokenizer_added.json")}
print(f"vocab {len(model['vocab'])} entries, {len(model['merges'])} merges, {len(added)} added tokens; bytes: {sizes}")
