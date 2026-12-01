# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "torchvision", "transformers==5.24.0", "accelerate", "safetensors", "huggingface_hub", "numpy"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.

# The golden set of one spoken answer, from the official PyTorch model on the CPU in float32: speech synthesis of one
# sentence, as the README shows it (generation_mode="audio"). The answer is a row of speech frames. For each frame, the
# depth decoder picks the 12 codes from the last hidden state of the language model, in 3 passes of 4 codebooks, and the
# sum of the 12 code embeddings is the next input of the language model. A frame with the code 2016 ends the speech.
# The choice is greedy (audio_temperature 0) with the repetition penalty of the README (1.2), so the only random part
# is the order of the codebooks of each frame (torch.randperm). The script records that order.
# It saves the prompt ids, the hidden state, order and codes of every frame, the inputs and the scores of the depth
# decoder for the 3 passes of the first frame, and the 24 kHz waveform of the codec, also as golden/speech_out/answer.wav.
# The codec loads in bfloat16 (its config.json), so the script turns it to float32 first, as the engine runs it, and keeps
# two steps of its decoder: the rows after from_quantizer, and the output of its LFM3 model.
# Run it in the model folder: `uv run python/dump_speech_out_golden.py`.

# json writes the manifest. wave writes the 16-bit recording.
import json
import wave
# Path builds file paths and creates folders.
from pathlib import Path

# numpy writes the samples of the recording.
import numpy as np
# torch runs the model.
import torch
# save_file writes .safetensors files.
from safetensors.torch import save_file
# The official model and processor with their own code.
from transformers import AutoModelForMultimodalLM, AutoProcessor

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# The folder of this golden set.
SET_DIR = Path("golden/speech_out")
# The chat of the README for speech synthesis, with a short sentence.
CHAT = [
    {"role": "system", "content": "Perform TTS in American English using a female voice."},
    {"role": "user", "content": "The capital of France is Paris."},
]
# The most frames: 64 frames are 5.12 s at 12.5 frames per second.
MAX_NEW_TOKENS = 64
# The repetition penalty of the README for speech, over the last 64 frames of each codebook (generation_config.json).
AUDIO_REPETITION_PENALTY = 1.2
# The rate of the codec output.
OUTPUT_RATE = 24_000


# Save each tensor in its own file, with a manifest, as the other golden sets do.
def save(records: dict[str, torch.Tensor]) -> None:
    for name, tensor in records.items():
        save_file({name: tensor.contiguous()}, SET_DIR / f"{name}.safetensors")
    manifest = [{"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")} for name, tensor in records.items()]
    (SET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{SET_DIR}: {len(records)} tensors")


# Write `samples` (from -1 to 1) as a 16-bit mono WAV file.
def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(OUTPUT_RATE)
        writer.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())


# Turn off gradient tracking, because we only run forward.
torch.set_grad_enabled(False)
SET_DIR.mkdir(parents=True, exist_ok=True)
processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32, device_map="cpu", trust_remote_code=True).eval()
codec = processor.audio_tokenizer.float().eval()
depth = model.model.depth_decoder
print(f"depth decoder: {sum(parameter.numel() for parameter in depth.parameters())} parameters; codebook embedding: {model.model.codebook_embedding.weight.numel()}; codec: {sum(parameter.numel() for parameter in codec.parameters())}")

inputs = processor.apply_chat_template(CHAT, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
print(f"prompt ids: {inputs['input_ids'].shape[1]}")

# The order of the codebooks of each frame: every call of torch.randperm, kept as it returns.
orders = []
original_randperm = torch.randperm


def recorded_randperm(*args, **kwargs):
    order = original_randperm(*args, **kwargs)
    orders.append(order.clone())
    return order


# Each call of the depth decoder: its hidden state, codes and mask, and its scores.
depth_calls = []


def record_depth(module, args, output):
    depth_calls.append((args[0].clone(), args[1].clone(), args[2].clone(), output.clone()))


torch.manual_seed(0)
torch.randperm = recorded_randperm
hook = depth.register_forward_hook(record_depth)
try:
    outputs = model.generate(**inputs, generation_mode="audio", max_new_tokens=MAX_NEW_TOKENS, audio_temperature=0, audio_repetition_penalty=AUDIO_REPETITION_PENALTY)
finally:
    torch.randperm = original_randperm
    hook.remove()

frames = int(outputs.audio_lengths[0])
codes = outputs.audio_codes[0, :, :frames].T
sequence = outputs.sequences[0, inputs["input_ids"].shape[1]:]
print(f"answer tokens: {sequence.shape[0]}, the first: {sequence[:3].tolist()}; frames: {frames}, {frames / 12.5:.2f} s; depth calls: {len(depth_calls)}; orders: {len(orders)}")
print(f"codes of the first frame: {codes[0].tolist()}; order of the first frame: {orders[0].tolist()}")
# One order and three depth calls for each frame that the model sampled, the end frame included.
sampled = len(orders)
if len(depth_calls) != 3 * sampled:
    raise SystemExit(f"expected 3 depth calls per sampled frame, got {len(depth_calls)} for {sampled}")

# The two steps of the codec decoder, kept by forward hooks.
codec_steps = {}
step_hooks = [
    codec.from_quantizer.register_forward_hook(lambda module, args, output: codec_steps.__setitem__("codec_rows", output[0].clone())),
    codec.decoder.lfm.register_forward_hook(lambda module, args, output: codec_steps.__setitem__("codec_hidden", output.last_hidden_state[0].clone())),
]
waveform = codec.decode(outputs.audio_codes[:1, :, :frames]).audio_values[0].reshape(-1)
for step_hook in step_hooks:
    step_hook.remove()
print(f"codec rows: {list(codec_steps['codec_rows'].shape)}, codec hidden: {list(codec_steps['codec_hidden'].shape)}")
write_wav(SET_DIR / "answer.wav", waveform.numpy())
print(f"waveform: {waveform.shape[0]} samples, {waveform.shape[0] / OUTPUT_RATE:.2f} s at {OUTPUT_RATE} Hz, largest value {float(waveform.abs().max()):.4f}")

save({
    "prompt_ids": inputs["input_ids"][0].to(torch.int64),
    "answer_ids": sequence.to(torch.int64),
    "frame_hidden": torch.stack([call[0][0] for call in depth_calls[::3]]),
    "frame_orders": torch.stack(orders).to(torch.int64),
    "frame_codes": codes.to(torch.int64),
    "first_depth_codes": torch.stack([call[1][0] for call in depth_calls[:3]]).to(torch.int64),
    "first_depth_masked": torch.stack([call[2][0] for call in depth_calls[:3]]).to(torch.int64),
    "first_depth_scores": torch.stack([call[3][0] for call in depth_calls[:3]]),
    "waveform": waveform,
    **codec_steps,
})
