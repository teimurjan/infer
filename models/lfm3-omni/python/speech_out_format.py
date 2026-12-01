# Which weights of the speech output file are packed at low bits. export_speech_out.py packs them, and
# dump_speech_out_golden.py rounds the same weights in the PyTorch model, so both use this one rule.
# The names are the names in weights/speech_out*.json: "depth.*" for the depth decoder, "codec.*" for the codec decoder.

# The start of the names of the decoder half of the codec, in its own checkpoint.
CODEC_DECODER = ("quantizer.project_out.", "from_quantizer.", "decoder.")
# The table that stays float32: the norms of the code tables, [12][1024]. The other tables are packed: the GPU unpacks
# the code tables of the depth decoder ("depth_embeddings.<i>.embedding.weight" in the checkpoint, "depth.code_tables" in
# the file) in slot_inputs.wgsl and slot_scores.wgsl, and codebook_embedding.weight in frame_row.wgsl.
TABLES = ("depth.code_norms",)


# True if the weight `name` of shape `shape` is packed: a 2-D matrix whose rows split into whole groups, not in TABLES.
# quantizer.project_out has 48 inputs, which is not a multiple of 32, so it stays float32 (it holds only 12288 values).
def is_packed(name: str, shape: list[int], group: int) -> bool:
    return len(shape) == 2 and name not in TABLES and shape[1] % group == 0
