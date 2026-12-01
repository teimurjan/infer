# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "safetensors", "huggingface_hub", "numpy"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.

# Writes the weights of the speech output that the engine has so far to weights/speech_out.bin and .json, in float32:
# the depth decoder, and the codebook embedding of the language model (codebook_embedding.weight, [12 x 2017][2048]),
# whose rows are the next input after each speech frame, and the decoder half of the codec (audio_tokenizer/model.safetensors)
# behind "codec.": quantizer.project_out, from_quantizer, decoder.lfm and decoder.lin. decoder.lin has 1282 outputs; the
# linear kernel of the engine computes 4 outputs at once, so its weight and bias get 2 rows of zeros, to 1284. The 12 code tables of the depth decoder (depth_embeddings.<i>.embedding, [2017][1024] each) become one tensor
# depth.code_tables [12][2017][1024], and their 12 norms one tensor depth.code_norms [12][1024], so that one kernel
# reaches every codebook through one binding. The other names keep their place after "depth.".
# Run it in the model folder: `uv run python/export_speech_out.py`.

# Path builds file paths.
from pathlib import Path

# torch joins the tables. hf_hub_download finds the checkpoint in the local cache, and safe_open reads one tensor at a time.
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

# The writer of the flat weight format.
from weight_file import write_weight_file

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# Every weight of the depth decoder starts with this. The file names start with "depth." in its place.
DEPTH = "model.depth_decoder."
# The codebooks of a frame.
CODEBOOKS = 12
# The codec file, and the start of the names of its decoder half.
CODEC_FILE = "audio_tokenizer/model.safetensors"
CODEC_DECODER = ("quantizer.project_out.", "from_quantizer.", "decoder.")


# One tensor as float32, for the writer.
def entry(name: str, values: torch.Tensor):
    array = values.float().numpy().astype("<f4")
    return name, array, list(array.shape), "float32"


# Every tensor of the depth decoder, with the joined tables and norms.
def tensors(reader):
    names = sorted(name for name in reader.keys() if name.startswith(DEPTH) and ".depth_embeddings." not in name)
    for name in names:
        # The checkpoint is bfloat16. Every bfloat16 value is exact in float32.
        yield entry("depth." + name.removeprefix(DEPTH), reader.get_tensor(name))
    yield entry("depth.code_tables", torch.stack([reader.get_tensor(f"{DEPTH}depth_embeddings.{index}.embedding.weight") for index in range(CODEBOOKS)]))
    yield entry("depth.code_norms", torch.stack([reader.get_tensor(f"{DEPTH}depth_embeddings.{index}.embedding_norm.weight") for index in range(CODEBOOKS)]))
    yield entry("codebook_embedding.weight", reader.get_tensor("model.codebook_embedding.weight"))


# The outputs of decoder.lin after its rows of zeros: a multiple of 4.
LIN_ROWS = 1284


# The decoder half of the codec, with decoder.lin padded to LIN_ROWS rows.
def codec_tensors(reader):
    for name in sorted(name for name in reader.keys() if name.startswith(CODEC_DECODER)):
        values = reader.get_tensor(name)
        if name.startswith("decoder.lin."):
            values = torch.cat([values, values.new_zeros((LIN_ROWS - values.shape[0], *values.shape[1:]))])
        yield entry("codec." + name, values)


source = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)
codec_source = hf_hub_download(MODEL_ID, CODEC_FILE, revision=REVISION)
Path("weights").mkdir(exist_ok=True)
with safe_open(source, framework="pt") as reader, safe_open(codec_source, framework="pt") as codec_reader:
    size = write_weight_file(Path("weights/speech_out"), (item for part in (tensors(reader), codec_tensors(codec_reader)) for item in part))
print(f"speech_out: {size} bytes, float32")
