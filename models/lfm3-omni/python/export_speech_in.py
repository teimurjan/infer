# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "transformers==5.24.0", "safetensors", "huggingface_hub", "numpy"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.

# Writes the weights of the speech input that the engine has so far to weights/speech_in.bin and weights/speech_in.json,
# in float32: the 128 mel filters of the features, the downsampler of the audio encoder, its 17 LFM2 layers with
# their final norm, and the audio projector (as "projector.*").
# Run it in the model folder: `uv run python/export_speech_in.py`.

# Path builds file paths.
from pathlib import Path

# numpy holds the mel filters. hf_hub_download finds the checkpoint in the local cache, and safe_open reads one tensor at a time.
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open
# The mel filter function that feature_extraction_lfm3_omni.py calls.
from transformers.audio_utils import mel_filter_bank

# The writer of the flat weight format.
from weight_file import write_weight_file

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# Every weight of the audio encoder starts with this. The file stores the names without it.
AUDIO_ENCODER = "model.audio_encoder."
# The weights of this file, after that prefix: the downsampler and the LFM2 layers.
PREFIXES = ("downsample.", "lfm.")
# The weights of the audio projector, and their name in the file.
AUDIO_PROJECTOR = "model.audio_projector."
PROJECTOR = "projector."
# The settings of the feature extractor in processor_config.json: a window of 400 samples, 128 bins, 16 kHz.
N_FFT, MEL_BINS, SAMPLE_RATE = 400, 128, 16_000


# The mel filters [201 frequency bins][128 mel bins], with the arguments of Lfm3OmniFeatureExtractor.__init__.
def mel_filters() -> np.ndarray:
    return mel_filter_bank(
        num_frequency_bins=N_FFT // 2 + 1,
        num_mel_filters=MEL_BINS,
        min_frequency=0.0,
        max_frequency=SAMPLE_RATE / 2,
        sampling_rate=SAMPLE_RATE,
        norm="slaney",
        mel_scale="slaney",
    )


# The mel filters, then each tensor of the audio encoder, as float32.
def tensors(reader):
    filters = mel_filters().astype("<f4")
    yield "mel_filters", filters, list(filters.shape), "float32"
    for name in sorted(name for name in reader.keys() if name.removeprefix(AUDIO_ENCODER).startswith(PREFIXES) and name.startswith(AUDIO_ENCODER)):
        # The checkpoint is bfloat16. Every bfloat16 value is exact in float32.
        values = reader.get_tensor(name).float().numpy().astype("<f4")
        yield name.removeprefix(AUDIO_ENCODER), values, list(values.shape), "float32"
    for name in sorted(name for name in reader.keys() if name.startswith(AUDIO_PROJECTOR)):
        values = reader.get_tensor(name).float().numpy().astype("<f4")
        yield PROJECTOR + name.removeprefix(AUDIO_PROJECTOR), values, list(values.shape), "float32"


source = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)
Path("weights").mkdir(exist_ok=True)
with safe_open(source, framework="pt") as reader:
    size = write_weight_file(Path("weights/speech_in"), tensors(reader))
print(f"speech_in: {size} bytes, float32")
