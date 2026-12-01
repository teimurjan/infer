# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "torchvision", "transformers==5.24.0", "accelerate", "safetensors", "huggingface_hub", "numpy"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.

# The golden set of one spoken question, from the official PyTorch model on the CPU in float32.
# The question is the one of golden/text, spoken by the macOS voice (`say`) at 16 kHz. The set holds every step of the
# speech input: the waveform, the 128-bin features, the downsampler output, the input of each of the 17 encoder layers,
# the encoder output, the projected audio rows that enter the language model, the prompt ids, the scores of the first answer
# token, and the greedy text answer.
# With --speech-bits and --text-bits, the model runs with rounded weights first, as the engine files hold them: the 2-D
# weights of the encoder layers and the projector (export_speech_in.py), and every 2-D weight of the language model
# (export_weights.py). That set goes to golden/speech_q<speech bits>_q<text bits>.
# Run it in the model folder on a Mac: `uv run python/dump_speech_golden.py`, or with `--speech-bits 8 --text-bits 4`.

# argparse reads the weight format. json writes the manifest. subprocess runs `say`. wave reads the 16-bit recording.
import argparse
import json
import subprocess
import wave
# Path builds file paths and creates folders.
from pathlib import Path

# numpy turns the 16-bit samples into floats.
import numpy as np
# torch runs the model.
import torch
# save_file writes .safetensors files.
from safetensors.torch import save_file
# The official model and processor with their own code.
from transformers import AutoModelForMultimodalLM, AutoProcessor

# The rounding of the weight format.
from group_quant import fake_quantize

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# The folder of the golden set of the float32 weights.
FLOAT_SET_DIR = Path("golden/speech")
# The spoken question, the same words as golden/text.
QUESTION = "What is the capital of France? Answer in one word."
# The rate of the encoder input.
SAMPLE_RATE = 16_000
# The longest answer, in tokens.
MAX_NEW_TOKENS = 16


# Record QUESTION with the macOS voice as 16-bit mono at 16 kHz, and give the samples from -1 to 1.
def record_question(path: Path) -> np.ndarray:
    subprocess.run(["say", "-o", str(path), "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}", QUESTION], check=True)
    with wave.open(str(path)) as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, SAMPLE_RATE):
            raise SystemExit(f"{path}: expected 16-bit mono at {SAMPLE_RATE} Hz")
        samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
    return samples.astype(np.float32) / 32768.0


# Read the weight format: float32, or the bits of the speech weights and of the language model.
def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The golden set of one spoken question to LFM3-Omni-2B.")
    parser.add_argument("--speech-bits", type=int, choices=(4, 8), help="round the 2-D weights of the encoder layers and the projector")
    parser.add_argument("--text-bits", type=int, choices=(4, 8), help="round every 2-D weight of the language model")
    parser.add_argument("--group", type=int, default=32, help="values of a row that share one scale")
    return parser.parse_args()


# Round the 2-D parameters of `module` whose name starts with one of `prefixes` (all of them for an empty tuple).
def round_weights(module: torch.nn.Module, prefixes: tuple[str, ...], bits: int, group: int) -> int:
    rounded = [parameter for name, parameter in module.named_parameters() if parameter.dim() == 2 and (not prefixes or name.startswith(prefixes))]
    for parameter in rounded:
        parameter.copy_(fake_quantize(parameter, bits, group))
    return len(rounded)


# Save each tensor in its own file, with a manifest, as the other golden sets do.
def save(set_dir: Path, records: dict[str, torch.Tensor]) -> None:
    for name, tensor in records.items():
        save_file({name: tensor.contiguous()}, set_dir / f"{name}.safetensors")
    manifest = [{"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")} for name, tensor in records.items()]
    (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{set_dir}: {len(records)} tensors")


arguments = read_arguments()
rounded = arguments.speech_bits is not None or arguments.text_bits is not None
if rounded and (arguments.speech_bits is None or arguments.text_bits is None):
    raise SystemExit("give both --speech-bits and --text-bits")
set_dir = Path(f"golden/speech_q{arguments.speech_bits}_q{arguments.text_bits}") if rounded else FLOAT_SET_DIR
# Turn off gradient tracking, because we only run forward.
torch.set_grad_enabled(False)
set_dir.mkdir(parents=True, exist_ok=True)
waveform = record_question(set_dir / "question.wav")
print(f"question: {json.dumps(QUESTION)}, {waveform.shape[0]} samples, {waveform.shape[0] / SAMPLE_RATE:.2f} s")

processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32, device_map="cpu", trust_remote_code=True).eval()
encoder = model.model.audio_encoder
if rounded:
    speech_count = round_weights(encoder.lfm, (), arguments.speech_bits, arguments.group) + round_weights(model.model.audio_projector, (), arguments.speech_bits, arguments.group)
    text_count = round_weights(model.model.language_model, (), arguments.text_bits, arguments.group)
    print(f"rounded {speech_count} speech weights to {arguments.speech_bits} bits and {text_count} language model weights to {arguments.text_bits} bits, one scale per {arguments.group} values")
# The parameters of each audio input part, for the memory plan.
for name, part in (("downsampler", encoder.downsample), ("encoder layers", encoder.lfm), ("projector", model.model.audio_projector)):
    print(f"{name}: {sum(parameter.numel() for parameter in part.parameters())} parameters")

# The chat: a system turn for a text answer, and the spoken question alone. The template puts one <|audio|> placeholder,
# and the processor expands it to one token per 8 feature frames.
chat = [
    {"role": "system", "content": "Respond in text."},
    {"role": "user", "content": [{"type": "audio", "audio": "question.wav"}]},
]
text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
inputs = processor(text=text, audio=[waveform], sampling_rate=SAMPLE_RATE, return_tensors="pt")
features, mask = inputs["input_features"], inputs["feature_attention_mask"]
print(f"prompt text: {json.dumps(text)}")
print(f"features: {list(features.shape)}, valid frames {int(mask.sum())}; prompt ids: {inputs['input_ids'].shape[1]}, audio tokens {int((inputs['input_ids'] == model.config.audio_token_id).sum())}")

# Each encoder layer's input, kept by a hook. The hook gives the output of layer i, which is the input of layer i + 1.
layer_outputs = []
hooks = [layer.register_forward_hook(lambda module, args, output: layer_outputs.append(output[0] if isinstance(output, tuple) else output)) for layer in encoder.lfm.layers]
downsampled = encoder.downsample(features, mask.sum(-1)).transpose(1, 2)
audio_rows = model.model.get_audio_features(features, mask)
for hook in hooks:
    hook.remove()
encoded, _ = encoder(features, mask.sum(-1))
print(f"downsampled: {list(downsampled.shape)}, encoder layers: {len(layer_outputs)}, encoded: {list(encoded.shape)}, audio rows: {list(audio_rows.shape)}")

# The scores of the first answer token: the audio rows take the places of the <|audio|> rows, as masked_scatter does in
# Lfm3OmniModel.forward, then the language model and the output layer read the last row.
language_model = model.model.language_model
rows = language_model.embed_tokens(inputs["input_ids"])
rows[inputs["input_ids"] == model.config.audio_token_id] = audio_rows
next_scores = model.lm_head(language_model(inputs_embeds=rows).last_hidden_state[0, -1])
print(f"next scores: best token {int(next_scores.argmax())}")

# The greedy text answer, as the README asks for a spoken question.
generated = model.generate(**inputs, generation_mode="text", do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
sequences = generated.sequences if hasattr(generated, "sequences") else generated
answer = sequences[0, inputs["input_ids"].shape[1]:]
print(f"answer ids ({answer.shape[0]}): {answer.tolist()}")
print(f"answer: {json.dumps(processor.decode(answer))}")
if int(next_scores.argmax()) != int(answer[0]):
    raise SystemExit("the best token of the scores is not the first answer token")

records = {
    "waveform": torch.from_numpy(waveform),
    "input_features": features[0],
    "downsampled": downsampled[0],
    **{f"encoder_hidden_{index:02d}": hidden[0] for index, hidden in enumerate([downsampled, *layer_outputs])},
    "encoded": encoded[0],
    "audio_rows": audio_rows,
    "prompt_ids": inputs["input_ids"][0].to(torch.int64),
    "answer_ids": answer.to(torch.int64),
    "next_scores": next_scores,
}
save(set_dir, records)
