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
# depth.code_tables [12 x 2017][1024], and their 12 norms one tensor depth.code_norms [12][1024], so that one kernel
# reaches every codebook through one binding. The other names keep their place after "depth.".
# With --bits, the matrices of the linear layers, the code tables and the codebook embedding (speech_out_format.py) are
# packed as group_quant.py rounds them, into weights/speech_out_q<bits>. The norms, the convolution taps and the biases
# stay float32.
# Run it in the model folder: `uv run python/export_speech_out.py`, or `uv run python/export_speech_out.py --bits 8`.

# argparse reads the weight format. Path builds file paths.
import argparse
from pathlib import Path

# torch joins the tables. hf_hub_download finds the checkpoint in the local cache, and safe_open reads one tensor at a time.
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

# The rounding and packing of the weight format, the rule of the packed names, and the writer of the flat weight format.
from group_quant import pack_rows, quantize_groups
from speech_out_format import CODEC_DECODER, is_packed
from weight_file import write_weight_file

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# Every weight of the depth decoder starts with this. The file names start with "depth." in its place.
DEPTH = "model.depth_decoder."
# The codebooks of a frame.
CODEBOOKS = 12
# The codec file.
CODEC_FILE = "audio_tokenizer/model.safetensors"
# A weight format: None for float32, or the bits and the group of the packed matrices.
Format = tuple[int, int] | None


# Read the weight format: float32, or the bits and the group of the packed matrices.
def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the speech output weights of LFM3-Omni-2B.")
    parser.add_argument("--bits", type=int, choices=(4, 8), help="pack the matrices of the linear layers")
    parser.add_argument("--group", type=int, default=32, help="values of a row that share one float16 scale, with --bits")
    return parser.parse_args()


# One tensor for the writer: float32, or packed words and float16 scales when `form` is set and is_packed says so.
def entries(name: str, values: torch.Tensor, form: Format):
    values = values.float()
    if form is None or not is_packed(name, list(values.shape), form[1]):
        yield name, values.numpy().astype("<f4"), list(values.shape), "float32"
        return
    bits, group = form
    levels, scale = quantize_groups(values, bits, group)
    yield name, pack_rows(levels, bits).astype("<u4"), list(values.shape), f"int{bits}"
    yield f"{name}_scale", scale.numpy().astype("<f2"), list(scale.shape), "float16"


# Every tensor of the depth decoder, with the joined tables and norms.
def tensors(reader, form: Format):
    names = sorted(name for name in reader.keys() if name.startswith(DEPTH) and ".depth_embeddings." not in name)
    for name in names:
        # The checkpoint is bfloat16. Every bfloat16 value is exact in float32.
        yield from entries("depth." + name.removeprefix(DEPTH), reader.get_tensor(name), form)
    # The 12 tables [2017][1024] one after the other, as one table [12 x 2017][1024]: the rows of codebook i start at row i x 2017.
    yield from entries("depth.code_tables", torch.cat([reader.get_tensor(f"{DEPTH}depth_embeddings.{index}.embedding.weight") for index in range(CODEBOOKS)]), form)
    yield from entries("depth.code_norms", torch.stack([reader.get_tensor(f"{DEPTH}depth_embeddings.{index}.embedding_norm.weight") for index in range(CODEBOOKS)]), form)
    yield from entries("codebook_embedding.weight", reader.get_tensor("model.codebook_embedding.weight"), form)


# The outputs of decoder.lin after its rows of zeros: a multiple of 4.
LIN_ROWS = 1284


# The decoder half of the codec, with decoder.lin padded to LIN_ROWS rows.
def codec_tensors(reader, form: Format):
    for name in sorted(name for name in reader.keys() if name.startswith(CODEC_DECODER)):
        values = reader.get_tensor(name)
        if name.startswith("decoder.lin."):
            values = torch.cat([values, values.new_zeros((LIN_ROWS - values.shape[0], *values.shape[1:]))])
        yield from entries("codec." + name, values, form)


arguments = read_arguments()
form = None if arguments.bits is None else (arguments.bits, arguments.group)
stem = "speech_out" if form is None else f"speech_out_q{arguments.bits}"
source = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)
codec_source = hf_hub_download(MODEL_ID, CODEC_FILE, revision=REVISION)
Path("weights").mkdir(exist_ok=True)
with safe_open(source, framework="pt") as reader, safe_open(codec_source, framework="pt") as codec_reader:
    size = write_weight_file(Path("weights") / stem, (item for part in (tensors(reader, form), codec_tensors(codec_reader, form)) for item in part))
description = "float32" if form is None else f"the matrices and the tables at {arguments.bits} bits, one scale per {arguments.group} values"
print(f"{stem}: {size} bytes, {description}")
