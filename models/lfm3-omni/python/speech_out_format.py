# Which weights of the speech output file are packed at low bits. export_speech_out.py packs them, and
# dump_speech_out_golden.py rounds the same weights in the PyTorch model, so both use this one rule.
# The names are the names in weights/speech_out*.json: "depth.*" for the depth decoder, "codec.*" for the codec decoder.

# The start of the names of the decoder half of the codec, in its own checkpoint.
CODEC_DECODER = ("quantizer.project_out.", "from_quantizer.", "decoder.")
# Tables that stay float32: the norms of the code tables, and the 12 code tables of the depth decoder, which are
# "depth_embeddings.<i>.embedding.weight" in the checkpoint and "depth.code_tables" (3-D) in the file.
# codebook_embedding.weight is packed: frame_row.wgsl adds its packed rows on the GPU.
TABLES = ("depth.code_norms",)


# True if the weight `name` of shape `shape` is packed: a 2-D matrix whose rows split into whole groups, not in TABLES.
# quantizer.project_out has 48 inputs, which is not a multiple of 32, so it stays float32 (it holds only 12288 values).
def is_packed(name: str, shape: list[int], group: int) -> bool:
    is_table = name in TABLES or ".depth_embeddings." in name
    return len(shape) == 2 and not is_table and shape[1] % group == 0
