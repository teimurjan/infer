# Progress log

This file records every step of the LFM3-Omni work, with the exact outputs and the calculations made from them. The rules for new entries are in `AGENTS.md` at the repository root.

## Devices and runtimes

| Name in this log | Device | Runtime |
|---|---|---|
| Mac native | MacBook with Apple M1 Max, 24-core GPU, 34.4 GB of memory | Rust, wgpu on Metal |
| Mac Python | the same Mac | Python through `uv run`, PyTorch on the CPU |
| iPhone | iPhone 16 Pro Max | Safari, WebGPU, the WASM build |

Units: MB is 10^6 bytes. A multiply-add counts as 2 operations.

## 2026-11-24: The choice of LFM3-Omni-2B, and a golden set of one text exchange

The user chose LFM3 as the next model after SD-Turbo, and agreed to start with a reference run and golden tensors.

Why this model. LFM3-Omni-2B (Liquid AI, October 2026) is one model that takes text, images, video and 16 kHz audio, and answers in text and 24 kHz speech. Liquid publishes an official ONNX export. Its smallest set of files for a voice exchange is the 4-bit language model (`decoder_q4f16.onnx_data`, 1413.4 MB), the audio encoder (`audio_encoder_fp16.onnx_data`, 255.2 MB), the speech token decoder (`depth_decoder.onnx_data`, 335.6 MB) and the codec (`codec_decoder_fp16.onnx_data`, 89.5 MB). That is 1413.4 + 255.2 + 335.6 + 89.5 = 2093.7 MB, above the 1920 MB tab budget of the iPhone (`CLAUDE.md`). The sizes come from `HfApi().model_info("LiquidAI/LFM3-Omni-2B-ONNX", files_metadata=True)`. So the ready-made web runtimes are not likely to run a voice exchange on the iPhone. That gap is the reason to build this engine.

Facts from the model card and `config.json` (commit `c01718a568e53ae936e6b5e1ff5ab2de7d7f388b`):

- The language model has 24 layers: 12 short convolution layers, 6 full attention layers and 6 attention layers with a window of 256 tokens. Width 2048, feed-forward width 7680, 16 attention heads with 4 key-value heads of 128 values. The vocabulary has 128,000 tokens, and the output layer shares its weights with the token table.
- Speech out: the LiquidCodec makes 24 kHz audio from frames of 1920 samples, so 24000 / 1920 = 12.5 frames per second. Each frame has 12 codes of 2017 values. The depth decoder makes the 12 codes of a frame. In the official `generate`, one speech frame is one generation slot, so speech in real time needs 12.5 passes of the language model per second.
- License: LFM Open License v1.0. Commercial use is licensed only for an entity below 10 million US dollars of annual revenue.

Files added:

- `python/dump_text_golden.py`: runs the official model in float32 on the CPU with its own code, and saves the golden set `golden/text/`. Git ignores `golden/`.
- `PROGRESS.md`: this log. `plan.md`: the plan of this model.

Design choices:

- The model and its code are pinned to commit `c01718a568e53ae936e6b5e1ff5ab2de7d7f388b`, so a later upload cannot change the golden set.
- The model needs its own code (`trust_remote_code=True`). Before the first run, the agent searched the 14 Python files of the checkpoint for network, process, file and `eval` calls with `grep`. The only such use is `os.path` in `processing_lfm3_omni.py`, to build the folder of the codec.
- The first golden set is text only, so the first engine step needs only the language model. "Respond in text." in the system turn asks for a text answer, as the model card says.
- The set holds the input of layer 0 and the output of each layer for the 32 prompt tokens, the scores of the next token, and the greedy answer.

Command: `uv run python/dump_text_golden.py`, in the model folder. Device: Mac Python. The second run, with the pinned commit (only these lines kept):

```
parameters model.audio_encoder: 109505344
parameters model.audio_projector: 5772800
parameters model.codebook_embedding: 49569792
parameters model.depth_decoder: 83898560
parameters model.language_model: 1728801536
parameters model.multi_modal_projector: 25174016
parameters model.vision_tower: 164206336
parameters audio_tokenizer (codec file): 73559090
prompt ids (32): [124894, 124899, 23630, 207, 89056, 296, 2803, 22, 124900, 207, 124899, 5922, 207, 2992, 355, 278, 5205, 302, 3980, 39, 41774, 296, 734, 1858, 22, 124900, 207, 124899, 63514, 207, 124901, 124902]
next token: 41176 "Paris"
answer ids (2): [41176, 124900]
answer: "Paris<|im_end|>"
first answer token equals the best score of the prompt pass: True
golden/text: 29 tensors
```

The first run, before the pin, printed the same lines. `md5 -q golden/text/*.safetensors | md5 -q` printed `73769b809f92b6a0ff4fb16709556ceb` after both runs, so the set is the same bytes.

A check in Mac Python: `hidden_24` and `last_hidden_state` have a largest difference of `0.0`. They are the same tensor. The set has no separate output of layer 23 before the final norm.

Calculations:

- Parameters of the model: 109505344 + 5772800 + 49569792 + 83898560 + 1728801536 + 25174016 + 164206336 = 2166928384, the 2.17B of the model card. The codec file adds 73559090.
- The token table: 128000 x 2048 = 262144000 parameters, 15.2% of the language model.
- Weights of a voice exchange, without vision. The language model at 4 bits: 1728801536 x 0.5 = 864.4 MB, plus scales. The audio encoder, audio projector, codebook table, depth decoder and codec at 8 bits: 109505344 + 5772800 + 49569792 + 83898560 + 73559090 = 322305586 bytes = 322.3 MB. The codec file also holds its encoder, which speech out does not need. Total about 1186.7 MB, below the 1920 MB budget. These are estimates from parameter counts, not measured.
- The memory of earlier tokens: 6 full attention layers x 2 (keys and values) x 4 heads x 128 values x 2 bytes (float16) = 12288 bytes per token. For 4,096 tokens: 50.3 MB.

Not measured on the iPhone. Next step: the language model in the engine, layer by layer against `golden/text`, starting with one short convolution layer.

## 2026-11-25: Layer 0 of the language model in the engine

The user asked to start the engine. Layer 0 is a short convolution layer, and the golden set has its input (`hidden_00`) and its output (`hidden_01`).

The layer, from `modeling_lfm3.py` of the pinned commit (`Lfm3DecoderLayer` and `Lfm3ShortConv`), with sandwich norms (`use_sandwich_norm = True`):

1. `n = operator_norm(hidden)`, an RMSNorm with eps 1e-5.
2. `in_proj(n)` gives three parts of 2048 values per token: B, C and x. No biases (`conv_bias = False`).
3. `h = B * x`, then a causal depthwise convolution of width 7 over the tokens: token t sees tokens t - 6 to t, and tokens before 0 count as 0.
4. `y = C * conv(h)`, then `out_proj(y)`.
5. `hidden += post_operator_norm(out_proj(y))`.
6. `hidden += post_ffn_norm(w2(silu(w1(m)) * w3(m)))`, with `m = ffn_norm(hidden)`. The feed-forward width is 7680.

Files added:

- `python/export_weights.py`: writes chosen tensors of the language model as float32 in the flat format of engine-core: `weights/<stem>.bin` and `weights/<stem>.json`, each tensor on a multiple of 256 bytes. The names lose `model.language_model.`. Git ignores `weights/`.
- `engine/Cargo.toml`: the crate `lfm3-engine`, on top of `packages/engine-core`.
- `engine/src/kernels/rms_norm.wgsl` and `rms_norm.rs`: RMSNorm of each row, one workgroup of 256 per row. With `NormMode::Add`, the result is added to the output: the residual add after a sandwich norm, in the same kernel.
- `engine/src/kernels/short_conv.wgsl` and `short_conv.rs`: steps 3 and 4 before `out_proj`, in one kernel: one invocation per token and channel.
- `engine/src/kernels/swiglu.wgsl` and `swiglu.rs`: `gate = silu(gate) * up`, in place.
- `engine/src/kernels/mod.rs`, `engine/src/linear.rs` (nn.Linear without bias on the linear kernel of engine-core, with a zero bias), `engine/src/conv_layer.rs` (`ConvLayer`: the 11 kernels of one layer), `engine/src/lib.rs`.
- `engine/tests/conv_layer.rs`: layer 0 against `hidden_01`.

Design choices:

- The sizes come from the weight shapes: the width from `operator_norm`, the feed-forward width from `w1`, the convolution width from `conv.conv`. No size is written twice.
- The layer changes `hidden` in place, as the residual stream of PyTorch does. The two norms after a branch add into it, so no separate add kernel is needed.
- The weights stay float32 for this step. The 4-bit weights come with step 3 of `plan.md`.

Commands and outputs. Device: Mac Python, then Mac native.

`uv run python/export_weights.py layer0 layers.0.`, in the model folder:

```
layer0: 10 tensors, 255942656 bytes, float32
```

`cargo test --release -- --nocapture`, in `engine/`:

```
layer 0: largest difference from PyTorch 2.2649765e-6, largest value 0.9128683
test layer_0_matches_pytorch ... ok
```

The first version of the test had a tolerance of 1e-3, with a comment that the values reach about 30. The run showed a largest value of 0.913, so the tolerance is now 1e-4.

Deliberate-bug check: `taps[channel * shape.kernel + tap]` became `taps[channel * shape.kernel + (shape.kernel - 1u - tap)]` in `short_conv.wgsl`, so the convolution taps run in reverse. Same command:

```
layer 0: largest difference from PyTorch 8.243309e-1, largest value 0.9128683
largest difference 8.243309e-1 is above 1e-4
```

The bug was then removed, and the test passed again with `2.2649765e-6`.

Calculation: the parameters of layer 0 are 2048 x 7 + 6144 x 2048 + 2048 x 2048 + 3 x 7680 x 2048 + 4 x 2048 = 63,985,664. In float32 that is 4 x 63,985,664 = 255,942,656 bytes, exactly the size of the file. Every tensor of this layer is a multiple of 256 bytes long, so the file has no padding.

Not measured on the iPhone. Next step: an attention layer (layer 2 is the first full attention layer), with its rotary positions and the keys and values for the memory of earlier tokens.

## 2026-11-25: The attention layers, full and sliding

The user asked for the next step: the first attention layers. Layer 2 is a full attention layer and layer 4 a sliding one. The golden set has their inputs and outputs.

The attention, from `modeling_lfm3.py` of the pinned commit (`Lfm3Attention`, `Lfm3RotaryEmbedding`, `apply_rotary_pos_emb`):

- `n = operator_norm(hidden)`. Then `q_proj(n)` gives 16 heads of 128 values, and `k_proj(n)` and `v_proj(n)` give 4 heads of 128. Query head h uses key head h / 4 (`repeat_kv`).
- `q_norm` and `k_norm`: an RMSNorm of each head of 128 values.
- Rotary positions in float32, on the pairs (j, j + 64). Full layers: theta 1,000,000, and `partial_rotary_factor` 0.5 gives 32 rotated pairs. The other 32 have a frequency of 0, so they do not turn. Sliding layers: theta 10,000, and all 64 pairs turn.
- Causal attention, scores times 1 / sqrt(128). Sliding layers see only keys with `position - key < 256`.
- The output of each head times `sigmoid(gate_proj(n))`, one gate per head, then `o_proj`, `post_operator_norm` and the residual add. Then the same feed-forward half as layer 0.

Files added:

- `engine/src/kernels/rope.wgsl` and `rope.rs`: the rotation, in place, one invocation per pair. It reads cos and sin from tables.
- `engine/src/rope_table.rs`: the cos and sin tables on the CPU, in float32 in the same order as PyTorch: `1 / theta^(2j / 128)`, then `position * inv_freq`, then cos and sin. A unit test checks that position 0 does not turn.
- `engine/src/kernels/attention.wgsl` and `attention.rs`: one workgroup of 128 lanes per query row and head. The keys go by in chunks of 128, with a running maximum and total (the online softmax of SD-Turbo step 4). The kernel takes the number of keys and the position of the first query row, so the memory of earlier tokens can use it later. A key that is not visible has weight 0, so a chunk with no visible key changes nothing.
- `engine/src/attention_layer.rs`: `AttentionLayer` and `AttentionKind` (Full or Sliding, with the settings of `config.json`).
- `engine/src/feed_forward.rs`: the feed-forward half, moved out of `conv_layer.rs`, because both kinds of layer use it.
- `engine/tests/common/mod.rs`: the helpers of the layer tests. `engine/tests/attention_layer.rs`: layers 2 and 4.

Files changed: `engine/src/conv_layer.rs` (uses `bind_feed_forward`), `engine/src/kernels/mod.rs`, `engine/src/lib.rs`, `engine/tests/conv_layer.rs` (uses the shared helpers).

Design choices:

- The rotary tables come from the CPU, because GPU `sin` and `cos` of angles up to 32 radians are less exact than the CPU ones.
- The head counts come from the shapes of `q_proj` and `k_proj`. The head size of 128 is fixed in the kernel, and the layer divides by it.
- q and k are normed into new buffers, because one dispatch cannot read and write the same buffer through two bindings.

Commands and outputs. Device: Mac Python, then Mac native.

`uv run python/export_weights.py layer2 layers.2.` and the same for layer 4:

```
layer2: 14 tensors, 230851584 bytes, float32
layer4: 14 tensors, 230851584 bytes, float32
```

`cargo test --release -- --nocapture`, in `engine/` (only these lines kept):

```
test rope_table::tests::position_zero_is_not_rotated ... ok
layer 2: largest difference from PyTorch 2.861023e-6, largest value 8.547484
layer 4: largest difference from PyTorch 4.529953e-6, largest value 12.328884
test attention_layers_match_pytorch ... ok
layer 0: largest difference from PyTorch 2.2649765e-6, largest value 0.9128683
test layer_0_matches_pytorch ... ok
```

Layer 0 gives the same number as before the move of the feed-forward half.

Deliberate-bug checks, one at a time, with `cargo test --release --test attention_layer -- --nocapture`:

1. `values[first] = a * c - b * s` became `a * c + b * s` in `rope.wgsl`:

```
layer 2: largest difference from PyTorch 5.8372736e-2, largest value 8.547484
layer 4: largest difference from PyTorch 1.1593775e-1, largest value 12.328884
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.30s
```

2. `let kv_head = head / (shape.heads / shape.kv_heads);` became `head % shape.kv_heads` in `attention.wgsl`:

```
layer 2: largest difference from PyTorch 1.3567052e0, largest value 8.547484
layer 4: largest difference from PyTorch 4.7960162e-1, largest value 12.328884
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.32s
```

Both bugs were then removed, and `cargo test --release` passed 3 tests, 0 failed.

Not tested yet: the window of the sliding layers. The prompt has 32 tokens, fewer than 256, so no key is outside the window. A test with more than 256 positions is needed when the memory of earlier tokens comes.

Not measured on the iPhone. Next step: all 24 layers in a row, the token table and the output scores, against `next_logits` and the answer "Paris".

## 2026-11-25: The whole language model over the prompt

The user asked for the next step: all 24 layers in a row, the token table and the scores of the next token, against `next_logits` and the answer "Paris".

The forward pass, from `Lfm3Model.forward` of the pinned commit: `hidden = embed_tokens(ids)` with no scale, then the 24 layers, then `embedding_norm` (an RMSNorm, the final norm), then the output layer, which shares its weights with `embed_tokens` (`tie_word_embeddings`). `hidden_24` and `last_hidden_state` of the golden set are both after the final norm.

Files added:

- `engine/src/config.rs`: `LAYER_KINDS`, the kind of each of the 24 layers from `layer_types` in `config.json`. The weights tell a convolution layer from an attention layer, but not full from sliding, so the list is written out.
- `engine/src/language_model.rs`: `LanguageModel` binds the 24 layers, the final norm and the output layer for a prompt. `token_rows` reads the rows of the prompt ids from the token table on the CPU.
- `engine/tests/language_model.rs`: the whole model against `hidden_00`, `last_hidden_state`, `next_logits`, and the token of "Paris".

Files changed:

- `engine/src/linear.rs`: `bind_linear_matrix` takes a matrix that the caller holds, for the chunks of the output layer. `bind_linear` calls it.
- `engine/src/lib.rs`: the new modules.
- `engine/tests/common/mod.rs`: `#![allow(dead_code)]`, because each test file uses only some of the helpers.
- `packages/compare/src/safetensors.rs`: reads `I64` tensors, for `prompt_ids` and `answer_ids`. The root log has a short entry.

Design choices:

- The float32 token table is 128000 x 2048 x 4 = 1,048,576,000 bytes. With the default WebGPU limits, one buffer holds at most 256 MiB and one storage binding at most 128 MiB. So in this float32 step the token rows come from the CPU, and the output layer runs in 8 chunks of 16000 tokens: 16000 x 2048 x 4 = 131,072,000 bytes each, under 134,217,728. The 4-bit weights of the next steps make the table small enough for the GPU.
- The weights come in two files: `weights/layers.bin` with the 24 layers, streamed into GPU buffers, and `weights/embed.bin` with the token table and the final norm, read on the CPU.
- The whole prompt runs in one submit of 350 dispatches. The Mac has no 250 ms limit in this test. The iPhone will need smaller submits.

Commands and outputs. Device: Mac Python, then Mac native.

`uv run python/export_weights.py layers layers.` and `uv run python/export_weights.py embed embed`:

```
layers: 284 tensors, 5866621952 bytes, float32
embed: 2 tensors, 1048584192 bytes, float32
```

The export of `layers` took 15.6 s (`time`).

`cargo test --release -- --nocapture`, in `engine/`:

```
layer 2: largest difference from PyTorch 2.861023e-6, largest value 8.547484
layer 4: largest difference from PyTorch 4.529953e-6, largest value 12.328884
layer 0: largest difference from PyTorch 2.2649765e-6, largest value 0.9128683
token rows: largest difference from PyTorch 0e0
last hidden state: largest difference from PyTorch 1.487732e-4
next scores: largest difference from PyTorch 5.1498413e-5, best token 41176
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 4.38s
```

The first run of `language_model` printed the same three lines. Its score tolerance was 1e-2. That is about 200 times the result, so it is now 1e-3. The hidden tolerance stays 1e-3, about 7 times the result.

Deliberate-bug check: layer 2 in `LAYER_KINDS` became `Sliding` in place of `Full`. Command: `cargo test --release --test language_model -- --nocapture`.

```
last hidden state: largest difference from PyTorch 6.024132e0
next scores: largest difference from PyTorch 1.267034e0, best token 41176
last hidden state 6.024132e0 is above 1e-3
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.55s
```

With the bug, the best token is still "Paris". So the answer alone is a weak check, and the test also compares the numbers. The bug was then removed, and all 4 tests passed.

Calculations:

- Parameters in `layers.bin`: 5866621952 / 4 = 1,466,655,488. With the token table, 128000 x 2048 = 262,144,000, and the final norm, 2048: 1,466,655,488 + 262,144,000 + 2,048 = 1,728,801,536, the parameter count of `model.language_model`.
- The prompt run: 4.38 s for the whole test, with the load of 5.87 GB. The time of the GPU work alone is not measured yet.

Not measured on the iPhone. Next step: the word-by-word loop with the memory of earlier tokens (the keys and values of the attention layers, and the last 6 inputs of each convolution layer), on the Mac, against `answer_ids`.

## 2026-11-26: The word-by-word loop with the memory of earlier tokens

The user asked for the next step: the word-by-word loop, against a golden answer.

The golden answer of `golden/text` is 2 tokens ("Paris", then the end), so it would test one step only. A new golden set has a longer prompt and a longer answer.

Files added:

- `python/dump_loop_golden.py`: the golden set `golden/loop`. The prompt is a passage about bread, written for this test, and a question, 353 tokens, more than the 256-token window of the sliding layers. A greedy loop over `model.model.language_model` with a `DynamicCache` writes the answer and the scores of every step. The official `generate` in text mode must give the same tokens, or the script stops. `generation_config.json` asks for greedy choice: `do_sample` false, `repetition_penalty` 1.0, stop on 124900 or 125014.
- `engine/src/memory.rs`: `Memory`, the memory of earlier tokens for up to `capacity` positions. An attention layer keeps the keys and values of every position. A convolution layer keeps `h = B * x` of every position. A small uniform buffer, the step, holds `[start, keys]`: the position of the first new token and the positions that exist after the run. It also holds the rotary tables of both attention kinds.
- `engine/src/kernels/conv_gate.wgsl`: `h = B * x` of the new tokens into the history of the layer, at their positions.
- `engine/src/kernels/copy_rows.wgsl` and `copy_rows.rs`: copies rows, to a fixed row or from the start of the run. The attention layers store their new keys and values with it, and the model takes its last row with it.
- `engine/src/output_layer.rs`: the final norm and the output layer, uploaded once. The prompt run and the word run both bind to it.
- `engine/src/generate.rs`: `Generator`. The prompt goes in one run. Then one run per token, with the model bound once for 1 row. The CPU writes the step and the token row before each run.
- `engine/tests/generate.rs`: the loop against `golden/loop`, step by step.

Files changed:

- `engine/src/kernels/short_conv.wgsl`: the convolution reads the history in place of computing h itself. `rope.wgsl` and `attention.wgsl` take the first position and the key count from the step. `attention.wgsl` reads the memory of keys and values.
- `engine/src/config.rs`: `WIDTH`, `KV_HEADS` and `rope_settings`. `AttentionKind` is gone: the kind comes from `LAYER_KINDS`.
- `engine/src/conv_layer.rs`, `attention_layer.rs`, `language_model.rs`: they bind to the memory, and take the layer index in place of a name prefix. The language model computes the scores of the last row only.
- `engine/src/lib.rs`, `engine/tests/common/mod.rs` (`prompt_memory`), and the three earlier tests: the new arguments.
- `packages/engine-core/src/gpu.rs`: `writable_uniform_buffer` and `write_u32`, because the step changes before every run. The root log has an entry.

Design choices:

- One bound model serves every word. Only the step and the token row change between runs, so a word costs no new bind group.
- The history of a convolution layer has a row per position, like the keys. It costs 512 x 2048 x 4 = 4,194,304 bytes per layer for 512 positions. A ring of the last 6 rows would be smaller. That can come with the memory plan of the iPhone.
- The keys go into the memory after their norm and rotation, at the index of their position. The window check of the sliding layers uses positions, so it works the same for the prompt and for each word.

Failed first: the first run stopped with `Shader 'copy_rows' parsing error: name `target` is a reserved keyword`. The buffer is now named `destination`.

Commands and outputs.

`uv run python/dump_loop_golden.py`, in the model folder. Device: Mac Python. It took 1 min 43.9 s (`time`).

```
prompt tokens: 353
answer ids (24): [41, 5373, 20, 6373, 7359, 6101, 278, 32106, 708, 19317, 1428, 278, 25405, 309, 7315, 296, 278, 14725, 551, 4538, 310, 835, 22, 124900]
answer: "A slow, cool rise gives the dough more flavor because the yeast and bacteria in the flour have longer to work.<|im_end|>"
official generate gives the same tokens: True
golden/loop: 3 tensors
```

`cargo test --release -- --nocapture`, in `engine/`. Device: Mac native.

```
layer 2: largest difference from PyTorch 2.861023e-6, largest value 8.547484
layer 4: largest difference from PyTorch 4.529953e-6, largest value 12.328884
layer 0: largest difference from PyTorch 2.2649765e-6, largest value 0.9128683
prompt tokens: 353, answer tokens: 24
largest score difference per step: ["6.7e-5", "3.3e-5", "3.1e-5", "2.7e-5", "3.1e-5", "3.1e-5", "3.2e-5", "2.6e-5", "3.2e-5", "2.5e-5", "3.3e-5", "2.7e-5", "2.8e-5", "3.0e-5", "2.9e-5", "3.6e-5", "2.9e-5", "3.1e-5", "3.8e-5", "3.2e-5", "4.1e-5", "4.1e-5", "2.8e-5", "4.1e-5"]
largest score difference of all steps: 6.723404e-5
same answer as PyTorch: true
test answer_matches_pytorch_word_by_word ... ok
token rows: largest difference from PyTorch 0e0
dispatches: 386
last hidden state: largest difference from PyTorch 1.487732e-4
next scores: largest difference from PyTorch 5.1498413e-5, best token 41176
```

The earlier numbers did not change. The language model has 386 dispatches now, 36 more than before: 2 for the convolution of each of the 12 convolution layers in place of 1 (12 more), 2 copies into the memory in each of the 12 attention layers (24 more), and 1 copy of the last row with 1 chunk run per chunk (the same 8 + 1 as before, plus 1 copy, minus 1).

Deliberate-bug checks, one at a time, with `cargo test --release --test generate -- --nocapture`:

1. The window of the sliding layers became 0 (no window) in `rope_settings`:

```
largest score difference of all steps: 2.5141022e1
same answer as PyTorch: false
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 8.98s
```

2. Each word one position too late: `set_step(gpu, rows + step as u32 + 1, 1)` in `generate.rs`:

```
largest score difference of all steps: 2.4555809e1
same answer as PyTorch: false
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 8.83s
```

Both bugs were then removed, and all 5 tests passed.

The first check is the test of the sliding window that "The attention layers, full and sliding" left open: the prompt has 353 tokens, so the first 97 keys are outside the window of the last query.

Not measured: the time per word. Not measured on the iPhone. Next step: 4-bit weights of the language model, with a golden set of the same exchange from the 4-bit weights, and the first time per word.

## 2026-11-26: How much 4-bit and 8-bit weights change the language model

The user asked for the next step. The plan says "4-bit weights" next. The packed kernels of engine-core have one float16 scale per row. Before the engine gets packed weights, this step measures in Python which format keeps the answers.

Files added:

- `python/quant_eval.py`: rounds every 2-D weight of the language model (the linear weights of the 24 layers and the token table, 154 tensors, 1,728,413,696 values) to each format and puts the result back into the PyTorch model as float32. The norms and the convolution taps stay float32. The token table is also the output layer (the script checks that they share one tensor), so its rounding changes both ends of the model. For each format, the script prints the size of the rounded weights, the KL divergence (how much information about the next token the rounding loses) from float32 at every position of the bread exchange of `golden/loop` with its golden answer (377 positions), the share of positions where the best token stays the same, and whether the greedy answers of `golden/text` and `golden/loop` stay the same.

Design choices:

- A format with groups has one float16 scale for each run of 32, 64 or 128 neighbor values of a row. The input widths 2048 and 7680 divide by all three.
- The size counts the integers and the scales of the rounded weights only, not the float32 norms and taps.

Failed first: the first run printed `mean KL nan` and an answer of newlines for every rounded format, also for 8 bits. It took 15 min 40 s. The cause: some rows of `conv.in_proj` in layers 0, 1 and 23 hold only values near 4.4e-36. Their scale rounds to 0 in float16, and the division by 0 gave NaN. The token table has no zero rows (checked: `zero rows 0`). Now a group with a scale of 0 gets the integer 0, as the engine computes it from a scale of 0.

`uv run python/quant_eval.py`, in the model folder. Device: Mac Python, CPU. It took 7 min 42 s (`time`).

```
output layer shares the token table: True
rounded weights: 154 tensors, 1728413696 values
float32: 6913.7 MB, mean KL 0.0000, largest KL 0.0000, same best token 100.0% of 377 positions, same answers (Paris, bread): [True, True]
  bread answer: 'A slow, cool rise gives the dough more flavor because the yeast and bacteria in the flour have longer to work.<|im_end|>'
8-bit, one scale per row: 1729.8 MB, mean KL 0.0071, largest KL 1.7892, same best token 97.6% of 377 positions, same answers (Paris, bread): [True, False]
  bread answer: 'A slow, cool rise gives the dough more flavor because the yeast and bacteria in the flour have longer to work, developing more complex flavors.<|im_end|>'
4-bit, one scale per row: 865.6 MB, mean KL 0.8778, largest KL 7.0802, same best token 59.4% of 377 positions, same answers (Paris, bread): [True, False]
  bread answer: 'A slow, cool rise allows the yeast and bacteria in the flour to work more slowly, which develops more complex flavors in the dough.<|im_end|>'
4-bit, one scale per 128: 891.2 MB, mean KL 0.3223, largest KL 4.2635, same best token 75.9% of 377 positions, same answers (Paris, bread): [True, False]
  bread answer: 'A slow, cool rise gives bread more flavor because the yeast and bacteria in the flour have longer to work during the longer fermentation time.<|im_end|>'
4-bit, one scale per 64: 918.2 MB, mean KL 0.2949, largest KL 4.4623, same best token 76.9% of 377 positions, same answers (Paris, bread): [True, False]
  bread answer: 'A slow, cool rise gives bread more flavor because the yeast and bacteria in the flour have longer to work, allowing more complex flavors to develop.<|im_end|>'
4-bit, one scale per 32: 972.2 MB, mean KL 0.2154, largest KL 3.3354, same best token 79.3% of 377 positions, same answers (Paris, bread): [True, False]
  bread answer: 'A slow, cool rise gives bread more flavor because the yeast and bacteria in the flour have longer to work, allowing more complex flavors to develop.<|im_end|>'
```

What the numbers say:

- Every format answers "Paris", and every bread answer is a correct sentence about the passage. Only float32 gives the golden bread answer word for word.
- 8 bits lose little (mean KL 0.0071), but 1729.8 MB does not fit next to the rest of the tab in 1920 MB.
- 4 bits with one scale per row lose the most: mean KL 0.8778, 4.1 times the 0.2154 of one scale per 32. The packed kernels of engine-core read this format only.
- Groups of 32 cost 106.6 MB more than one scale per row (972.2 against 865.6 MB) and lose the least of the 4-bit formats.
- Most positions of the 377 are inside the passage, where the next word is hard to guess. So "same best token" is low there also for good formats.

Not measured: which layers lose the most, and a format with the token table at 8 bits. Not measured on the iPhone. Next step: a packed matrix kernel in engine-core with one scale per 32 values, checked against `fake_quantize` of this script.

## 2026-11-26: A packed linear kernel with one scale per 32 values

The user asked for the next step: the packed matrix kernel of engine-core with one float16 scale per 32 values, the format that the last entry chose.

Files added:

- `python/group_quant.py`: the weight format. `quantize_groups` rounds a weight [out, in] to integers with one float16 scale per group of neighbor values, `dequantize_groups` gives back integer x scale, `fake_quantize` does both, and `pack_rows` packs the integers into u32 words as engine-core reads them. The scales of a matrix are [out][groups].
- `python/weight_file.py`: `write_weight_file`, the writer of the flat weight format, moved out of `export_weights.py` so that packed files use it too.
- `engine/testdata/make_grouped_linear.py`: rounds two real weights of layer 0 to 4 bits with one scale per 32 values, writes them as a small packed weight file (`engine/testdata/grouped_linear/weights.bin` and `.json`), and computes the expected outputs of random inputs of 1 and 9 rows in float64. `conv.in_proj` has 192 scales of 0, the rows near 4e-36 of the last entry. `feed_forward.w2` has rows of 7680 values, so 240 scales per row.
- `engine/tests/grouped_linear.rs`: loads the file with the engine-core loader and runs each case through `bind_linear`, the path of every LFM3 linear layer.

Files changed:

- `packages/engine-core/src/layers/packed/linear.wgsl`: the sum of each group is scaled on its own and added to a total. The Shape struct has a new field, `group_vectors`. One scale per row is the case of one group.
- `packages/engine-core/src/weights/buffers.rs`: `Matrix::Packed` has `groups`, the scales per row. The loader takes it from the shape of the `_scale` tensor: [out] gives 1, [out, groups] gives groups.
- `packages/engine-core/src/layers/packed/mod.rs` and `layers/mod.rs`: the plan checks the groups. The linear kernel needs whole vec4s in each group. The convolutions and the one-row kernel take one scale per row only, and refuse more.
- `packages/engine-core/src/error.rs`: `ScaleGroups`, for a count of scales per row that a kernel cannot read.
- `models/sd-turbo/engine/src/text/mod.rs`: the packed token table of SD-Turbo must have one scale per row.
- `python/export_weights.py`: uses `write_weight_file`. `python/quant_eval.py`: imports `fake_quantize` from `group_quant.py`.
- `engine/src/lib.rs`: exports `bind_linear` for the test. `.gitignore`: the index of the test weights.

Design choice: one kernel for both formats, not a second kernel for groups. Most of the code is the same, so a copy would differ in only a few lines.

Failed first:

- The first run of the SD-Turbo packed layer test, before any change, failed with `linear_q8: timed submit 8 submit with 64 runs took 367.2 ms, the limit is 250.0 ms`. The next two runs passed (`linear_q4` 15.41 and 11.44 GB/s median). So one slow submit on the Mac, not a fault. A Mac timing cannot show a small change in speed.
- After the kernel change, the SD-Turbo numbers moved by rounding only. Old code (run again from a stash) against new code, `cargo test --release --test unet_packed --test text`: `unet_output: largest error 9.775161743164063e-6` became `1.0520219802856445e-5`, `up_block_2` `4.8732757568359375e-4` became `5.664825439453125e-4`, `text_encoder` stayed `2.574920654296875e-5`, and `linear_q8` of the packed layer test went from `1.4305115e-6` to `1.1920929e-6`. My guess was the order of the last two operations: the old kernel wrote `sum * s + b`, which the GPU can do in one rounding. I tried `sum * s + (total + b)` for the last group. The numbers stayed `1.0520219802856445e-5`, so the guess was wrong. The kernel went back to the simpler version. The GPU compiler arranges the new loop differently, and WGSL cannot control that.
- The first try of bug 2 below gave a group count of 0, not 1, and showed `packed scale groups is 0, it must be a positive multiple of 4`. That text was wrong for groups, so `ScaleGroups` replaced `BadDimension` there.

Commands and outputs.

`uv run engine/testdata/make_grouped_linear.py`, in the model folder. Device: Mac Python.

```
conv.in_proj_1: input (1, 2048) -> output (1, 6144), largest value 4.1561
conv.in_proj_9: input (9, 2048) -> output (9, 6144), largest value 4.3006
layers.0.conv.in_proj.weight: 64 scales per row, 192 scales of 0
feed_forward.w2_1: input (1, 7680) -> output (1, 2048), largest value 6.8767
feed_forward.w2_9: input (9, 7680) -> output (9, 2048), largest value 15.9061
layers.0.feed_forward.w2.weight: 240 scales per row, 0 scales of 0
engine/testdata/grouped_linear/weights.bin: 4 tensors, 15925248 bytes
```

`cargo test --release --test grouped_linear -- --nocapture`, in `engine/`. Device: Mac native.

```
conv.in_proj, 1 rows: largest difference from PyTorch 9.536743e-7, largest value 4.1560564
conv.in_proj, 9 rows: largest difference from PyTorch 1.66893e-6, largest value 4.3006268
feed_forward.w2, 1 rows: largest difference from PyTorch 2.7418137e-6, largest value 6.876726
feed_forward.w2, 9 rows: largest difference from PyTorch 5.722046e-6, largest value 15.906133
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s
```

Deliberate-bug checks, one at a time:

1. Every group reads the scale of group 0 (`let index = column * groups;` in `linear.wgsl`): `conv.in_proj, 1 rows: largest difference from PyTorch 2.5666244e0`, test failed.
2. The loader takes one scale per row (`Ok(1)` in `scale_groups`): `scale has 196608 values, the shape needs 3072`, test failed.

Both bugs were then removed.

`cargo test --release -- --test-threads=1` in `packages/engine-core`, `models/lfm3-omni/engine` and `models/sd-turbo/engine`: every test file passed (27 unit tests in engine-core, 7 test files in LFM3, 19 in SD-Turbo, 0 failed). `bun run build` in the repository folder: `built 4 pages, 13 files, 5 fonts`, exit code 0.

`uv run python/quant_eval.py` again, with the moved rounding code: the same six lines as the last entry, to the last digit (`4-bit, one scale per 32: 972.2 MB, mean KL 0.2154, largest KL 3.3354, same best token 79.3% of 377 positions`). It took 6 min 38 s. `uv run python/export_weights.py layer0 layers.0.` with the moved writer gave the same bytes as before (`cmp` of the .bin and .json files).

Not measured: the speed of the new kernel, and the speed of SD-Turbo on the iPhone after the change. The packed linear layers of the SD-Turbo UNet run this kernel too, so `bun run phone sd-turbo:make-20` must be run again. Next step: export the whole language model in this format with `export_weights.py`, a golden answer from PyTorch with the same rounded weights, and the engine test of the word-by-word loop with it.

## 2026-12-01: The kernel with scale groups gets its own file

The user asked for the next step. "Make 20" of SD-Turbo took 250.42 s with the packed linear kernel of commit 3230a0b and 227.02 s with the kernel before it, on the same iPhone (`models/sd-turbo/PROGRESS.md`, 2026-11-30). So the groups now have their own kernel, and SD-Turbo runs its old one again.

Files changed:

- `packages/engine-core/src/layers/packed/linear_grouped.wgsl` (new): the kernel with scale groups of commit 3230a0b, with a new head comment.
- `packages/engine-core/src/layers/packed/linear.wgsl`: back to commit 63ce127. `git diff 63ce127 --stat` of the file prints nothing.
- `packages/engine-core/src/layers/packed/mod.rs`: a linear layer with one scale per row takes `linear.wgsl` and adds no Shape field. More scales per row take `linear_grouped.wgsl` and add `group_vectors`. Both use the same workgroup grid.

Design choice: two WGSL files that share most of their lines. One file with the group loop made the SD-Turbo UNet slower on the iPhone, and WGSL has no way to include shared code.

`cargo test --release --test unet_packed --test text --test packed_layers -- --nocapture --test-threads=1` in `models/sd-turbo/engine`. Device: Mac native. The numbers are those of the code before 3230a0b again:

```
unet_output: largest error 9.775161743164063e-6, mean error 8.534745274957345e-7, worst at [0, 1, 15, 7] (engine 3.0165648, golden 3.016555)
up_block_2: largest error 4.8732757568359375e-4, mean error 2.196986306424939e-5, worst at [0, 504, 50, 25] (engine 2.0383363, golden 2.0388236)
text_encoder: largest error 2.574920654296875e-5, mean error 2.4916817335410397e-6, worst at [0, 30, 267] (engine 10.42227, golden 10.422244)
linear_q8: ... largest error 1.4305115e-6
```

`cargo test --release --test grouped_linear -- --nocapture` in `engine/`: the same four lines as the entry of 2026-11-26, largest `feed_forward.w2, 9 rows: largest difference from PyTorch 5.722046e-6`, `test result: ok`.

Deliberate-bug check: every group reads the scale of group 0 (`let index = column * groups;` in `linear_grouped.wgsl`): `conv.in_proj, 1 rows: largest difference 2.5666244e0 is above 1e-4`, test failed. The bug was then removed.

`cargo test --release -- --test-threads=1`: engine-core 27 passed in 2 test files, LFM3 6 passed in 7 files, SD-Turbo 36 passed in 15 files, 0 failed. `bun run build`: exit code 0 for every workspace. `strings models/sd-turbo/engine/pkg/engine_bg.wasm` shows `fn column_scale` and `fn group_scale`, so the WASM engine holds both kernels.

Not measured on the iPhone: the SD-Turbo kernel source is the same as in the run of 227.02 s, so its speed is expected to be the same. A rest and `bun run phone sd-turbo:make-20 --timeout 25` can show it. Next step: export the whole language model at 4 bits with one scale per 32 values.

## 2026-12-01: The word-by-word loop with 4-bit layers

The user asked for the next step: the whole language model at 4 bits with one scale per 32 values. This step packs the 24 layers. The token table, which is also the output layer, stays float32, because the engine reads its rows on the CPU and scores it in float32 chunks. Packing it is the next step.

The engine needed no change. Every 2-D weight of the layers goes through `bind_linear`, and the engine-core loader gives a packed matrix with its scale groups to `linear_grouped.wgsl`.

Files changed:

- `python/export_weights.py`: `--bits` and `--group`. With them, every 2-D weight is rounded and packed by `group_quant.py` into "<name>" (int4 words) and "<name>_scale" (float16, [out, groups]). The rest stays float32.
- `python/dump_loop_golden.py`: `--bits` and `--group`. With them, every 2-D weight of the layers is rounded with `fake_quantize` before the run, and the set goes to `golden/loop_q<bits>`. The token table stays float32, as in the weight file.
- `engine/tests/generate.rs`: two tests, the float32 layers against `golden/loop`, and the 4-bit layers against `golden/loop_q4`. Each prints the mean time between the scores of two steps after the prompt: one word, with its 128000 scores read back to the CPU.

Commands and outputs.

`uv run python/export_weights.py layer0 layers.0.` with the changed script: the same bytes as before (`cmp` of the .bin and .json files).

`uv run python/export_weights.py layers_q4 layers. --bits 4 --group 32`, in the model folder. Device: Mac Python. It took 11.3 s (`time`).

```
layers_q4: 284 weights, 826319872 bytes, 2-D weights at 4 bits, one scale per 32 values
```

The float32 file `layers.bin` has 5,866,621,952 bytes, so the 4-bit file is 14.1% of it.

`uv run python/dump_loop_golden.py --bits 4 --group 32`, in the model folder. Device: Mac Python. It took 3 min 9.7 s (`time`).

```
rounded 153 weights of the layers to 4 bits, one scale per 32 values
prompt tokens: 353
answer ids (30): [41, 5373, 20, 6373, 7359, 6101, 12820, 708, 19317, 1428, 278, 25405, 309, 7315, 296, 278, 14725, 551, 4538, 310, 835, 20, 9423, 708, 3620, 44439, 310, 1204, 22, 124900]
answer: "A slow, cool rise gives bread more flavor because the yeast and bacteria in the flour have longer to work, allowing more complex flavors to develop.<|im_end|>"
official generate gives the same tokens: True
golden/loop_q4: 3 tensors
```

`cargo test --release --test generate -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
test float_answer_matches_pytorch_word_by_word ... loop: layers 284 tensors in 284 GPU buffers, 5866621952 bytes, largest buffer 62914560 bytes
prompt tokens: 353, answer tokens: 24
mean time per word after the prompt, on this machine: 92.6 ms
largest score difference of all steps: 6.723404e-5
same answer as PyTorch: true
test four_bit_answer_matches_pytorch_word_by_word ... loop_q4: layers 437 tensors in 437 GPU buffers, 826319872 bytes, largest buffer 7864320 bytes
prompt tokens: 353, answer tokens: 30
mean time per word after the prompt, on this machine: 152.8 ms
largest score difference per step: ["3.2e-5", "2.4e-5", "2.9e-5", "3.2e-5", "2.9e-5", "3.1e-5", "2.8e-5", "2.5e-5", "2.5e-5", "3.3e-5", "3.3e-5", "3.1e-5", "3.3e-5", "2.6e-5", "2.5e-5", "2.7e-5", "2.9e-5", "4.3e-5", "3.0e-5", "3.0e-5", "2.9e-5", "3.6e-5", "3.8e-5", "3.0e-5", "3.2e-5", "3.0e-5", "3.1e-5", "2.6e-5", "3.2e-5", "5.5e-5"]
largest score difference of all steps: 5.51939e-5
same answer as PyTorch: true
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 14.55s
```

Deliberate-bug check: `layers_q4` exported with `--group 64` (780,498,944 bytes) against the golden of 32. `largest score difference of all steps: 3.8400621e0`, `same answer as PyTorch: true`, test failed on the score tolerance. So the words alone would not have caught it. The file was then exported again with `--group 32` (826,319,872 bytes).

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: 7 passed, 0 failed. The time per word was 89.3 ms (float32) and 153.2 ms (4 bits) in this run.

What the time says: on the Mac, a word with 4-bit layers takes about 1.65 times as long as with float32 layers. The packed kernel computes 8 rows at a time, so with 1 row it unpacks every weight for 1 row only. My guess is that the unpacking costs more than the bytes it saves. Not measured: a profile of one word. Both times also hold the float32 output layer (1,048,576,000 bytes per word) and the read-back of 128000 scores. This is step 4 of the plan, the fast matrix-vector kernels.

Not measured: the time per word on the iPhone. Next step: the token table at 4 bits, as one packed buffer, with the token rows unpacked on the GPU and the output layer as a packed matrix.

## 2026-12-01: The token table at 4 bits

The user asked for the next step: the token table at 4 bits. The table is also the output layer. Now every 2-D weight of the language model is 4-bit, with one scale per 32 values.

A float32 table (1,048,576,000 bytes) does not fit one GPU buffer, so its rows were read on the CPU and the output layer ran in 8 chunks. The 4-bit table fits one buffer (131,072,000 bytes of words, under the 134,217,728 bytes of one binding). So its rows are unpacked on the GPU, and the browser will not need a second copy of the table in its memory.

Files added:

- `engine/src/kernels/token_rows.wgsl` and `token_rows.rs`: the rows of the packed table for the token ids of a run. Each value is integer x float16 scale in float32, the same value as `dequantize_groups` in Python.
- `engine/src/token_table.rs`: `TokenTable`, the table as a float32 file on the CPU (`Float`) or packed on the GPU (`Packed`). `bind_rows` gives `TokenRows`: for `Float` the CPU writes each row, for `Packed` the CPU writes the ids and the kernel runs first in the submit of the model. An id past the table is an error. `token_rows` (CPU rows of a float32 file) moved here from `language_model.rs`.

Files changed:

- `engine/src/output_layer.rs`: `OutputLayer::new` takes a `TokenTable`. A float32 table is copied to the GPU in chunks, as before. A packed table is one part, used in place from the loaded weights, and runs on `linear_grouped.wgsl`.
- `engine/src/generate.rs`: `Generator::new` takes a `TokenTable`. The token rows go through `TokenRows`. The model for one word is now bound at the start of `generate`, because its token rows borrow the buffer of the word row.
- `engine/src/language_model.rs`, `engine/src/lib.rs`, `engine/tests/language_model.rs`, `engine/tests/generate.rs`: the new types. The 4-bit test loads `embed_q4.bin` to the GPU.
- `python/dump_loop_golden.py`: with `--bits`, all 2-D weights are rounded, the table too. It prints whether the output layer shares the rounded table.

Commands and outputs.

`uv run python/export_weights.py embed_q4 embed --bits 4 --group 32`, in the model folder. Device: Mac Python. It took 3.1 s.

```
embed_q4: 2 weights, 147464192 bytes, 2-D weights at 4 bits, one scale per 32 values
{'name': 'embed_tokens.weight', 'offset': 0, 'shape': [128000, 2048], 'dtype': 'int4'}
{'name': 'embed_tokens.weight_scale', 'offset': 131072000, 'shape': [128000, 64], 'dtype': 'float16'}
{'name': 'embedding_norm.weight', 'offset': 147456000, 'shape': [2048], 'dtype': 'float32'}
```

`uv run python/dump_loop_golden.py --bits 4 --group 32`, in the model folder. Device: Mac Python. It took 2 min 6.6 s. It replaced `golden/loop_q4` of the last entry, whose table was float32.

```
rounded 154 weights to 4 bits, one scale per 32 values
output layer shares the rounded token table: True
prompt tokens: 353
answer ids (30): [41, 5373, 20, 6373, 7359, 6101, 12820, 708, 19317, 1428, 278, 25405, 309, 7315, 296, 278, 14725, 551, 4538, 310, 835, 20, 9423, 708, 3620, 44439, 310, 1204, 22, 124900]
answer: "A slow, cool rise gives bread more flavor because the yeast and bacteria in the flour have longer to work, allowing more complex flavors to develop.<|im_end|>"
official generate gives the same tokens: True
golden/loop_q4: 3 tensors
```

The answer is the same as with the float32 table.

`cargo test --release --test generate -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
test float_answer_matches_pytorch_word_by_word ... loop: layers 284 tensors in 284 GPU buffers, 5866621952 bytes, largest buffer 62914560 bytes
prompt tokens: 353, answer tokens: 24
mean time per word after the prompt, on this machine: 92.1 ms
largest score difference of all steps: 6.723404e-5
same answer as PyTorch: true
test four_bit_answer_matches_pytorch_word_by_word ... loop_q4: token table 3 tensors in 3 GPU buffers, 147464192 bytes, largest buffer 131072000 bytes
loop_q4: layers 437 tensors in 437 GPU buffers, 826319872 bytes, largest buffer 7864320 bytes
prompt tokens: 353, answer tokens: 30
mean time per word after the prompt, on this machine: 165.7 ms
largest score difference of all steps: 3.33786e-5
same answer as PyTorch: true
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 15.98s
```

The weights of the language model on the GPU: 147,464,192 + 826,319,872 = 973,784,064 bytes. The largest buffer is the packed table, 131,072,000 bytes, under the iPhone limit of about 1073 MB for one buffer.

Deliberate-bug checks in `token_rows.wgsl`, one at a time, with `cargo test --release --test generate four_bit -- --nocapture`:

1. Every value takes the scale of group 0 (`let place = token * shape.groups;`): `largest score difference of all steps: 2.8923893e0`, `same answer as PyTorch: true`, test failed.
2. The levels lose their sign, so 0b1111 is 15, not -1 (`extractBits` on the unsigned word): `largest score difference of all steps: 2.7868603e1`, `same answer as PyTorch: false`, test failed.

Both bugs were then removed (`cmp` with the saved copy).

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: 7 passed, 0 failed. The other tests print the numbers of the earlier entries, for example `next scores: largest difference from PyTorch 5.1498413e-5, best token 41176`. The time per word in this run: 92.4 ms (float32) and 160.4 ms (4 bits).

Not measured: the time per word on the iPhone. The model does not run in a page yet. Next step: the LFM3 engine in WASM and a test page that answers the bread question in Safari, first on the Mac, then on the iPhone, with the memory and the time per word.

## 2026-12-01: The first answer on the iPhone

The user asked for the next step: the engine in WASM and a test page that answers the bread question in Safari. The user turned on Remote Automation on the iPhone, so the test ran there first. Safari on the Mac has "Allow remote automation" off, so `bun run phone lfm3-omni:answer --mac` stopped with `You must enable 'Allow remote automation' in the Developer section of Safari Settings`.

Files changed in the engine:

- `engine/src/language_model.rs`: the dispatches of a run are in submits of `LAYERS_PER_SUBMIT` = 2 layers. The final norm and the output layer join the last one. `submits()` gives them; `dispatches()` gives all of them for one submit on the Mac.
- `engine/src/generate.rs`: every submit goes through `submit_within_limit` of engine-core, which times it and fails at 250 ms. The prompt runs in parts of `PROMPT_CHUNK_ROWS` = 32 tokens, each at its own positions of the memory. A `Run` holds the model and the token rows bound for one row count. `generate` gives the answer and `Timings`: the seconds of the prompt and of each word after it, with the read-back of the scores.
- `engine/src/token_table.rs`: `TokenRows` does not borrow its buffer, so a `Run` can own it.
- `engine/src/web.rs` (new, WASM only): `Engine` with the weight calls of SD-Turbo (`beginWeights`, `writeWeights`, `finishWeights`, `abortWeights`, `freeWeights`, `settle`), the memory calls, and `answer(layersName, tableName, promptIds, maxNew, expectedScores)`, which gives an `Answer` with the ids, the score difference of each step, and the timings. The memory holds 1024 positions.
- `engine/Cargo.toml`: `web-time`, and `wasm-bindgen` and `wasm-bindgen-futures` for the browser.

Files added for the page:

- `package.json`, `tsconfig.json`: the workspace `@infer/lfm3-omni`. `bun run build` runs `wasm-pack` for the engine.
- `client/urls.ts`, `client/engine.ts`, `client/weights.ts` (the files `layers_q4` and `embed_q4`, and the OPFS folder `lfm3-omni`), `client/golden.ts` (`golden/<set>` of `dump_loop_golden.py`).
- `client/tests/answer.ts`, `session.ts`, `index.ts`: the test `answer`. It streams both weight files, answers the 353-token prompt with as many tokens as the golden answer, compares every step's scores with `golden/loop_q4`, and passes with the same answer and a largest difference up to 1e-3, the same as `engine/tests/generate.rs`.
- `apps/site/pages/lfm3-omni/dev/index.html`, `apps/site/src/lfm3-omni/dev/main.ts`: the developer page `/lfm3-omni/dev/`, with a button that deletes the cached weights. `apps/site/package.json` depends on `@infer/lfm3-omni`. The model has no dictionary entry and no landing link yet, because it has no demo.

The shared browser code moved to `packages/browser` (root log).

Failed first, on the Mac: with 6 layers per submit and parts of 64 tokens, the float32 test stopped with `language model part 0: one submit took 425.2 ms, the limit is 250.0 ms` (553.0 and 603.4 ms in two more runs). With 2 layers and 64 tokens: `language model part 10: one submit took 273.6 ms`, then a pass with 216.4 ms. With 2 layers and 32 tokens, three runs in a row passed. The float32 path stays close to the limit (194.9 to 222.2 ms) but runs on the Mac only. The 4-bit path took 31.5 to 65.0 ms per submit in all of these runs.

`cargo test --release --test generate -- --nocapture --test-threads=1`, in `engine/`, three runs. Device: Mac native.

```
prompt: 4023.8 ms; mean time per word after the prompt, on this machine: 126.1 ms; longest submit 222.2 ms
prompt: 2532.0 ms; mean time per word after the prompt, on this machine: 200.1 ms; longest submit 37.5 ms
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 19.49s
prompt: 3817.3 ms; mean time per word after the prompt, on this machine: 99.9 ms; longest submit 208.3 ms
prompt: 2743.5 ms; mean time per word after the prompt, on this machine: 198.4 ms; longest submit 36.0 ms
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 18.96s
prompt: 3289.2 ms; mean time per word after the prompt, on this machine: 94.9 ms; longest submit 194.9 ms
prompt: 2592.9 ms; mean time per word after the prompt, on this machine: 198.4 ms; longest submit 42.5 ms
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 18.26s
```

The first line of each pair is float32, the second 4 bits. The answers and score differences are those of the last entry (6.723404e-5 and 3.33786e-5), so the prompt in parts and at later positions gives the same results. The 4-bit word was 160 to 165 ms in the last entry and 198 to 215 ms here. Not measured: why. The word runs are the same, with 12 submits in place of 1.

`wasm-pack build --release --target web --out-dir pkg`, in `engine/`: `Your wasm pkg is ready to publish`. `bun run typecheck`: exit code 0 for every workspace.

`bun run phone lfm3-omni:answer --timeout 20`. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201082141-lfm3-omni-dev-test-answer-w72g.jsonl`.

```
certificate: the certificate names 172.20.10.3, 127.0.0.1, but the Mac has 192.168.31.188, 192.168.64.1, 100.124.252.28. Making a new one.
certificate: made for 192.168.31.188
device: Teimur’s iPhone, iOS 27.2.1, 00008140-0010650421BB001C
   0.6 s  answer: cache: OPFS folder lfm3-omni/
  31.2 s  answer: layers_q4: 437 tensors in 437 GPU buffers, 826319872 bytes, largest buffer 7864320 bytes
  31.2 s  answer: layers_q4: from network, 826319872 bytes in 30.64 s, 27.0 MB/s
  37.0 s  answer: embed_q4: 3 tensors in 3 GPU buffers, 147464192 bytes, largest buffer 131072000 bytes
  37.0 s  answer: embed_q4: from network, 147464192 bytes in 5.78 s, 25.5 MB/s
  47.8 s  answer: prompt: 353 tokens in 3.67 s
  47.8 s  answer: answer: 30 tokens; mean time per word 206.5 ms (4.8 words per second); longest submit 74.0 ms
  47.8 s  metric answer: prompt = 3.669 s
  47.8 s  metric answer: peak GPU = 1230.422152 MB
  47.8 s  answer: PASSED: same answer, largest score difference 3.91e-5, 206.5 ms per word
```

The event file also has `answer: largest score difference of all steps: 3.910e-5`. Three events did not reach the Mac: numbers 11 to 13 of the page (the line "same answer as PyTorch", the line with the GPU and WASM memory, and the metric "time per word"). The harness stops at the "done" event (number 17), and number 10 arrived after it. So the WASM memory of this run is not known.

What the numbers say:

- The answer on the iPhone is the PyTorch answer, token for token, with the score differences of the Mac (3.91e-5 against 3.34e-5).
- A word takes 206.5 ms: 4.8 words per second. Speech in real time needs about 12.5 passes per second (80 ms per pass).
- The prompt took 3.67 s for 353 tokens: 96 tokens per second.
- The longest submit was 74.0 ms, 30% of the 250 ms limit.
- The peak of the GPU buffers was 1,230.4 MB: 973.8 MB of weights and 256.6 MB of memory, activations and scores. The memory of earlier tokens for 1024 positions alone is 12 x 1024 x 2048 x 4 (convolution history) + 12 x 2 x 1024 x 512 x 4 (keys and values) = 150,994,944 bytes. The tab limit is about 1920 MB for GPU, JS and WASM together.

Next step: fix the lost events of the harness, then make a word faster (step 4 of the plan, the matrix-vector kernels), with a profile of one word on the iPhone first.

## 2026-12-01: A second answer on the iPhone, with every event

The user ran the test again. Command: `bun run phone lfm3-omni:answer --timeout 20`, run by the user. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201085930-lfm3-omni-dev-test-answer-jtje.jsonl`.

```
  18.4 s  answer: layers_q4: from network, 826319872 bytes in 17.69 s, 46.7 MB/s
  21.4 s  answer: embed_q4: from network, 147464192 bytes in 2.96 s, 49.7 MB/s
  31.4 s  answer: largest score difference of all steps: 3.910e-5
  31.4 s  answer: prompt: 353 tokens in 3.16 s
  31.4 s  answer: answer: 30 tokens; mean time per word 205.2 ms (4.9 words per second); longest submit 53.0 ms
  31.4 s  answer: same answer as PyTorch: true
  31.4 s  answer: GPU: peak 1230422152 bytes, live 973784064 bytes; WASM memory 19988480 bytes
  31.4 s  metric answer: time per word = 205.24137931034483 ms
PASSED: same answer, largest score difference 3.91e-5, 205.2 ms per word
```

Against the first run: the same answer and score difference, 205.2 ms per word against 206.5 ms, the prompt in 3.16 s against 3.67 s, the longest submit 53.0 ms against 74.0 ms. All events arrived this time, so the lost events of the first run do not happen in every run.

The memory of the tab, as far as the page can see it: 1,230.4 MB of GPU buffers at the peak and 20.0 MB of WASM memory. The JS heap is not measured.

The weights came from the network again, at the same address as the first run (192.168.31.188). The cache folder `lfm3-omni/` was open, and the first run wrote no line about a failed cache copy. See the correction in the root log.

## 2026-12-01: A kernel profile of one word

The user asked for the next step: a profile of one word on the iPhone, to see which kernels take the 205 ms.

Files changed:

- `engine/src/generate.rs`: `generate` is now `read_prompt` (the prompt into the memory, giving the scores of the first answer token) and `answer_words` (one run per word), so a caller can start the profiler between them.
- `engine/src/web.rs`: `answer` takes `profileWords`. With it, the engine starts the profiler of engine-core after the prompt (`start_profile` with `best_mode`: GPU timestamps if the device has them), and `Answer.profile` gives the copy line and the kernel table of the words.
- `client/tests/load.ts` (new): the weight load that both tests use. `client/tests/answer.ts` uses it and passes no profile.
- `client/tests/profile.ts` (new): the test `profile`. It answers the bread prompt with 10 words, prints the table, and passes if the table is there and the 10 words are the first 10 of `golden/loop_q4`.
- `engine/tests/profile.rs` (new): the same profile, natively on the Mac.

The profiler groups the times by kernel name, so every packed matrix layer is in one row, `linear_grouped_packed`. A word has 154 of them: 13 convolution layers with 2, 11 attention layers with 5, 24 feed-forward layers with 3, and the output layer. 1386 calls / 9 word runs = 154.

`cargo test --release --test profile -- --nocapture`, in `engine/`. Device: Mac native.

```
copy: 361.31 GB/s median, 373.11 GB/s best (30 submits, 256 runs per submit, 95.1 ms median submit, 100.9 ms longest)
timing: GPU timestamps, one compute pass per dispatch; door: 361.31 GB/s
kernel            calls   total ms    time     GB/s    door
linear_grouped_packed   1386    1385.87   96.2%     6.36    1.8%
attention            99      31.18    2.2%     6.71    1.9%
rms_norm           1071      17.86    1.2%     1.32    0.4%
swiglu              216       1.39    0.1%    14.33    4.0%
rope                198       1.27    0.1%     1.74    0.5%
short_conv          117       1.23    0.1%    12.43    3.4%
copy_rows           207       1.23    0.1%     0.78    0.2%
conv_gate           117       0.74    0.1%     3.88    1.1%
token_rows            9       0.08    0.0%     0.95    0.3%
all kernels        3420    1440.85  100.0%
words: 10, runs: 9, seconds of the runs with the profiler: 1.641
test profile_ten_words ... ok
```

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: 8 passed, 0 failed, with the score differences of the earlier entries (6.723404e-5 and 3.33786e-5). `bun run typecheck`: exit code 0.

`bun run phone lfm3-omni:profile --timeout 20`. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201093509-lfm3-omni-dev-test-profile-szrd.jsonl`. The first try stopped with `Could not create a session: Some devices were found, but could not be used:`, because the phone was locked. The lines below are in the order of the table; the harness printed them in the order they arrived.

```
copy: 47.20 GB/s median, 47.72 GB/s best (30 submits, 32 runs per submit, 91.0 ms median submit, 94.0 ms longest)
timing: GPU timestamps, one compute pass per dispatch; door: 47.20 GB/s
kernel            calls   total ms    time     GB/s    door
linear_grouped_packed   1386    2211.67   98.4%     3.99    8.4%
attention            99      19.93    0.9%    20.91   44.3%
rms_norm           1071      12.88    0.6%     1.83    3.9%
short_conv          117       0.68    0.0%    22.71   48.1%
rope                198       0.59    0.0%     3.74    7.9%
swiglu              216       0.52    0.0%    38.63   81.9%
copy_rows           207       0.47    0.0%     2.06    4.4%
conv_gate           117       0.29    0.0%     9.99   21.2%
token_rows            9       0.06    0.0%     1.25    2.7%
all kernels        3420    2247.08  100.0%
9 word runs with the profiler: mean 228.9 ms
the 10 words are the first 10 of PyTorch: true
PASSED: profile table printed
```

What the numbers say:

- The packed matrix layers take 98.4% of a word on the iPhone: 2211.67 ms / 9 = 245.7 ms per word. They read 3.99 GB/s, 8.4% of the copy speed of 47.20 GB/s.
- Everything else together takes 35.41 ms / 9 = 3.9 ms per word.
- The sum of the kernel times per word (2247.08 ms / 9 = 249.7 ms) is larger than the mean time of a word run with the profiler (228.9 ms). Not known why. The profiler runs each dispatch in its own compute pass with timestamps, which is not the same as a normal run.
- A word reads the 973.8 MB of weights once. At the copy speed, that is 973.8 MB / 47.2 GB/s = 20.6 ms. Speech in real time needs 80 ms per word, so the matrix layers must reach about 12.2 GB/s, 3.1 times the 3.99 GB/s of today.
- The kernel computes 8 rows at a time, but a word has 1 row.

Next step: a packed matrix-vector kernel for one row, in engine-core, checked against the test of `grouped_linear.rs`, then the profile again.

## 2026-12-01: A packed matrix-vector kernel for one row

The user asked for the next step: a kernel for one input row, because the profile of the last entry showed 98.4% of a word in the packed matrix layers at 3.99 GB/s.

Files added in engine-core:

- `packages/engine-core/src/layers/packed/matvec_grouped.wgsl`: one input row, 4-bit weights, one float16 scale per 32 values. 16 bytes (one `vec4<u32>`) hold exactly one group of 32 values. 64 invocations share one output column: lane l reads groups l, l + 64, and so on, so neighbor lanes read neighbor bytes. The 64 partial sums are added in workgroup memory. A workgroup of 256 invocations computes 4 columns, so the output layer (128000 columns) needs 32000 workgroups, under the limit of 65535.
- `packages/engine-core/src/layers/packed/matvec.rs`: `fits_matvec` (1 row, 4 bits, in_features = groups x 32) and the grid.

Files changed: `packages/engine-core/src/layers/packed/mod.rs`. A linear layer that fits takes `matvec_grouped_packed`. All other layers keep their kernels: the prompt runs of 32 rows, and SD-Turbo (one scale per row).

Commands and outputs. Device: Mac native.

`cargo test --release --test grouped_linear -- --nocapture`, in `engine/`: the cases of 1 row run on the new kernel.

```
conv.in_proj, 1 rows: largest difference from PyTorch 4.7683716e-7, largest value 4.1560564
conv.in_proj, 9 rows: largest difference from PyTorch 1.66893e-6, largest value 4.3006268
feed_forward.w2, 1 rows: largest difference from PyTorch 5.9604645e-7, largest value 6.876726
feed_forward.w2, 9 rows: largest difference from PyTorch 5.722046e-6, largest value 15.906133
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s
```

Before: 9.536743e-7 and 2.7418137e-6 for the cases of 1 row.

`cargo test --release --test profile -- --nocapture`, in `engine/`. The first run stopped in the copy benchmark before the profile: `copy: timed submit 14 submit with 256 runs took 921.7 ms, the limit is 250.0 ms`. The next two runs passed:

```
copy: 371.17 GB/s median, 374.37 GB/s best (30 submits, 256 runs per submit, 92.6 ms median submit, 94.7 ms longest)
matvec_grouped_packed   1386     114.14   68.4%    77.25   20.8%
attention            99      30.52   18.3%     6.86    1.8%
rms_norm           1071      16.44    9.8%     1.43    0.4%
copy_rows           207       1.22    0.7%     0.79    0.2%
all kernels        3420     166.93  100.0%
words: 10, runs: 9, seconds of the runs with the profiler: 0.325
copy: 371.28 GB/s median, 374.84 GB/s best (30 submits, 256 runs per submit, 92.5 ms median submit, 94.9 ms longest)
matvec_grouped_packed   1386     123.31   68.6%    71.50   19.3%
all kernels        3420     179.75  100.0%
words: 10, runs: 9, seconds of the runs with the profiler: 0.352
```

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: 8 passed, 0 failed. The 4-bit loop: `prompt: 2136.7 ms; mean time per word after the prompt, on this machine: 25.3 ms; longest submit 28.9 ms`, `largest score difference of all steps: 3.7670135e-5`, `same answer as PyTorch: true`. The float32 loop gives its earlier numbers (6.723404e-5).

SD-Turbo, in `models/sd-turbo/engine`: `cargo test --release --test packed_layers --test unet_packed --test text -- --nocapture --test-threads=1` failed in its first file, `packed_layers`. Its message was not kept. Each file alone then passed: `packed_layers` ok, `unet_output: largest error 9.775161743164063e-6`, `text_encoder: largest error 2.574920654296875e-5`, the numbers of the earlier entries.

`wasm-pack build --release --target web --out-dir pkg`, in `engine/`: the .wasm holds `fn word_dot` (`strings`).

On the iPhone. The first try stopped with `Could not create a session: Some devices were found, but could not be used:`, because the phone was locked. Device: iPhone 16 Pro Max, iOS 27.2.1.

`bun run phone lfm3-omni:profile --timeout 20`. Events: `runs/20261201094129-lfm3-omni-dev-test-profile-rwrg.jsonl`. In the order of the table:

```
copy: 47.20 GB/s median, 47.72 GB/s best (30 submits, 32 runs per submit, 91.0 ms median submit, 95.0 ms longest)
timing: GPU timestamps, one compute pass per dispatch; door: 47.20 GB/s
kernel            calls   total ms    time     GB/s    door
matvec_grouped_packed   1386     321.05   90.8%    27.46   58.2%
attention            99      20.03    5.7%    20.81   44.1%
rms_norm           1071       9.64    2.7%     2.45    5.2%
short_conv          117       0.72    0.2%    21.20   44.9%
swiglu              216       0.67    0.2%    29.93   63.4%
rope                198       0.58    0.2%     3.81    8.1%
copy_rows           207       0.46    0.1%     2.07    4.4%
conv_gate           117       0.34    0.1%     8.57   18.2%
token_rows            9       0.04    0.0%     1.94    4.1%
all kernels        3420     353.53  100.0%
9 word runs with the profiler: mean 42.8 ms
the 10 words are the first 10 of PyTorch: true
PASSED: profile table printed
```

`bun run phone lfm3-omni:answer --timeout 20`. Events: `runs/20261201094204-lfm3-omni-dev-test-answer-5tkl.jsonl`.

```
answer: prompt: 353 tokens in 2.80 s
answer: answer: 30 tokens; mean time per word 50.3 ms (19.9 words per second); longest submit 44.0 ms
answer: largest score difference of all steps: 4.268e-5
answer: same answer as PyTorch: true
answer: GPU: peak 1224409332 bytes, live 973784064 bytes; WASM memory 19922944 bytes
PASSED: same answer, largest score difference 4.27e-5, 50.3 ms per word
```

What the numbers say:

- The matrix layers of 9 words took 321.05 ms on the iPhone, against 2211.67 ms with the kernel for 8 rows: 6.9 times faster, 27.46 GB/s against 3.99 GB/s, 58.2% of the copy speed.
- A word takes 50.3 ms, against 205.2 ms: 4.1 times faster, 19.9 words per second. Speech in real time needs 12.5 passes per second (80 ms), so a word is 29.7 ms under that.
- The answer is still the PyTorch answer, with a largest score difference of 4.27e-5 (3.91e-5 before).
- The other kernels now take 9.2% of the profile: attention 20.03 ms and RMSNorm 9.64 ms in 9 words.
- The prompt took 2.80 s, against 3.16 s. The prompt runs of 32 rows still use `linear_grouped.wgsl`.

Not measured: the audio parts. A pass of speech also runs the depth decoder and the codec, so the 29.7 ms that are left are not all free. Next step: plan step 5, speech in.

## 2026-12-01: The golden set of a spoken question

The user asked for the next step: plan step 5, speech in. This step is its reference run and golden set, as step 1 was for text.

The parts of the speech input, from `config.json` and `modeling_lfm3_omni.py` of the pinned commit:

- Features (`feature_extraction_lfm3_omni.py`): 128 mel bins, one frame per 160 samples (10 ms at 16 kHz), a window of 400.
- `Lfm3OmniDownsampler`: three 3 x 3 convolutions with stride 2 over the (mel, time) plane, with SiLU: `conv_in` (1 to 256 channels), then a depthwise `conv_mid` and a 1 x 1 `lin_mid`, then a depthwise `conv_end` and a 1 x 1 `lin_end`. 8 frames and 128 mel bins become 16 x 256 values, and `lin_out` (a 1 x 1 convolution) makes 768 of them. One audio token per 80 ms.
- The encoder: an LFM2 model (`model_type` "lfm2") of 17 layers, width 768, 8 query heads and 4 key-value heads, feed-forward size 2560 in the config. The layer types are conv, conv, full_attention, repeated, then two more full_attention layers: 10 convolution layers and 7 attention layers. The attention sees the last 32 positions (`sliding_window` 32). The convolution keeps 3 positions (`conv_L_cache` 3). A final norm follows the last layer.
- `Lfm3OmniProjector`: LayerNorm (768), Linear 768 to 2048, GELU, Linear 2048 to 2048. Its rows take the places of the `<|audio|>` tokens of the prompt.

Files added: `python/dump_speech_golden.py`. It records the question of `golden/text` ("What is the capital of France? Answer in one word.") with the macOS voice (`say`, 16-bit mono at 16 kHz), builds the chat of the README for a spoken question with the system turn "Respond in text.", and saves to `golden/speech`: the recording (`question.wav` and `waveform`), `input_features`, `downsampled`, `encoder_hidden_00` (the input of layer 0, the same as `downsampled`) to `encoder_hidden_17` (the output of layer 16), `encoded` (after the final norm), `audio_rows` (after the projector), `prompt_ids` and `answer_ids`. A forward hook on each encoder layer keeps its output.

Failed first: `ImportError: This modeling file requires the following packages that were not found in your environment: torchvision`. The processor also loads the image processor of the model. `torchvision` is now in the script header. The first full run printed `It is strongly recommended to pass the sampling_rate argument to Lfm3OmniFeatureExtractor()`. The call now passes `sampling_rate=16000`, and the features, the answer and all printed shapes stayed the same.

`uv run python/dump_speech_golden.py`, in the model folder. Device: Mac Python. It took 20.4 s (`time`), with the model in the cache.

```
question: "What is the capital of France? Answer in one word.", 54101 samples, 3.38 s
downsampler: 3285760 parameters
encoder layers: 106219584 parameters
projector: 5772800 parameters
prompt text: "<|startoftext|><|im_start|>system\nRespond in text.<|im_end|>\n<|im_start|>user\n<|vision_start|><|audio|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<think></think>"
features: [1, 128, 337], valid frames 337; prompt ids: 65, audio tokens 43
downsampled: [1, 43, 768], encoder layers: 17, encoded: [1, 43, 768], audio rows: [43, 2048]
answer ids (2): [41176, 124900]
answer: "Paris<|im_end|>"
golden/speech: 25 tensors
```

A check of the final norm, with `safetensors` in `uv run --with`: `layer 17 output vs encoded: largest difference 46.64421081542969 largest value 25.657377243041992`. So `encoded` is not the output of the last layer: the final norm of the LFM2 model comes after it.

What the numbers say:

- The spoken question gives the answer of the typed one: "Paris", the same 2 tokens (41176, 124900).
- 3.38 s of speech is 337 frames and 43 audio tokens (337 / 8, rounded up).
- The speech input has 115,278,144 parameters: 115.3 MB at 8 bits. The memory plan of 2026-11-24 has room for it.
- The recording depends on the voice of macOS, so it can differ on another Mac. The golden set keeps the recording, and the engine tests read it from there.

Next step: the feature extraction and the downsampler in the engine, checked against `input_features` and `downsampled`.

## 2026-12-01: The features and the downsampler of the speech input

The user asked for the next step: the first parts of the speech input in the engine, checked against `golden/speech`.

The official code, `feature_extraction_lfm3_omni.py`: the recording is padded with zeros to whole windows (`pad_length`), then `torch.stft` with `n_fft` 400, `hop_length` 160, `torch.hann_window(400)` (periodic) and `center=False`, the power `|X|^2`, the 128 mel filters of `mel_filter_bank` (slaney norm and scale), `log10`, a floor of -12, then `(x + 4) / 4`. The downsampler is in `modeling_lfm3_omni.py` (entry "The golden set of a spoken question").

Files added:

- `python/export_speech_in.py`: `weights/speech_in.bin` and `.json`, float32: `mel_filters` [201, 128], from the same `mel_filter_bank` call with the arguments of the feature extractor, and the 12 tensors `downsample.*` of the audio encoder.
- `engine/src/speech/features.rs`: `frame_count` and `log_mel`, on the CPU in float64. The 201 frequency bins of each window are sums with a table of cos and sin, not a fast Fourier transform: 337 windows x 201 bins x 400 samples is 27 million multiply-adds. A unit test checks `frame_count` (54101 samples are 337 frames, as the golden set).
- `engine/src/speech/downsampler.rs`: `Downsampler`, bound for a number of frames: `conv_in`, SiLU, `conv_mid`, `lin_mid`, SiLU, `conv_end`, `lin_end`, SiLU, a transpose, and `lin_out`. The engine runs one recording, so every frame is valid, and the padding mask of the official code changes nothing.
- `engine/src/kernels/stride_conv.wgsl` and `.rs`: a 3 x 3 convolution with stride 2 and padding 1, one input channel for all (`conv_in`) or depthwise (`conv_mid`, `conv_end`). The 3 x 3 convolution of engine-core needs an output width that is a multiple of 4, and the time axis here has 169, 85 and 43 positions.
- `engine/src/kernels/silu.wgsl` and `.rs`: SiLU in place. `engine/src/kernels/transpose.wgsl` and `.rs`: [rows][columns] into [columns][rows].
- `engine/tests/speech_in.rs`: the features from `golden/speech/waveform` against `input_features`, and the downsampler from the golden `input_features` against `downsampled`, so each part is checked alone.

Design choices:

- The 1 x 1 convolutions `lin_mid` and `lin_end` use the conv1x1 kernel of engine-core: their 256 channels and their pixel counts (32 x 85 and 16 x 43) are multiples of 4.
- `lin_out` is a 1 x 1 convolution over 43 positions, which is not a multiple of 4. The transpose turns the [4096][43] plane into one row of 4096 values per token, and the linear kernel of engine-core makes the 768 values. The output is then [43][768], one row per token, as the encoder reads it.

`uv run python/export_speech_in.py`, in the model folder. Device: Mac Python.

```
speech_in: 13245952 bytes, float32
mel_filters [201, 128]
downsample.conv_end.bias [256]
downsample.conv_end.weight [256, 1, 3, 3]
downsample.conv_in.bias [256]
downsample.conv_in.weight [256, 1, 3, 3]
downsample.conv_mid.bias [256]
downsample.conv_mid.weight [256, 1, 3, 3]
downsample.lin_end.bias [256]
downsample.lin_end.weight [256, 256, 1, 1]
downsample.lin_mid.bias [256]
downsample.lin_mid.weight [256, 256, 1, 1]
downsample.lin_out.bias [768]
downsample.lin_out.weight [768, 4096, 1]
```

`cargo test --release --test speech_in -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
downsampler: largest difference from PyTorch 2.2053719e-6, largest value 0.46082345
test features_match_pytorch ... samples: 54101, frames: 337 (golden [128, 337])
features: largest difference from PyTorch 5.185604e-5, largest value 1.7577288
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.26s
```

The first version of the test had comments with guessed largest values (2.4 for the features, 10 for the downsampler) and a tolerance of 1e-3 for the downsampler. The comments now give the measured values, and the downsampler tolerance is 1e-4, 45 times the measured difference. The features keep 1e-4, about 2 times the measured difference.

Deliberate-bug checks, one at a time:

1. A symmetric Hann window (`/ (N_FFT - 1)`) in place of the periodic one: `features: largest difference from PyTorch 2.4138814e-1`, test failed.
2. `conv_mid` reads input channel 0 for every channel (`depthwise: false`): `downsampler: largest difference from PyTorch 2.846543e-1`, test failed.

Both bugs were then removed (`cmp` with the saved copies). `cargo test --release -- --nocapture --test-threads=1`, in `engine/`: 11 passed, 0 failed.

Not measured: the time of the features on the CPU, natively and in WASM. Not run on the iPhone. Next step: the 17 layers of the encoder and its final norm, checked against `encoder_hidden_*` and `encoded`.

## 2026-12-01: The audio encoder layers

The user asked for the next step: the 17 layers of the audio encoder and its final norm, checked against `golden/speech`.

The encoder is `Lfm2Model` of transformers 5.24.0 (`models/lfm2/modeling_lfm2.py`). Its layer differs from the LFM3 layer:

- Norms: only before the branch (`operator_norm`, `ffn_norm`), and the branch is added as it is: `hidden += branch`. LFM3 norms the branch again before the add (`post_operator_norm`, `post_ffn_norm`).
- Convolution: 3 taps (`conv_L_cache` 3), with the same B, C, x gating as LFM3.
- Attention: 8 query heads and 4 key heads of 96 values, an RMSNorm per head (`q_layernorm`, `k_layernorm`), RoPE with theta 1e6 on all 48 pairs (`rotate_half`, the pairs (j, j + 48)), no gate, `out_proj`. The encoder gives the attention layers a causal mask with a window of 32 positions.
- Feed-forward: SwiGLU of width 1792.
- `embedding_norm` after the last layer.

Files added:

- `engine/src/speech/encoder.rs`: `Encoder`, bound for a number of rows and a range of layers, with or without the final norm. The whole recording runs at once, so the step is start 0 with `rows` keys, and the memory of each layer holds exactly these rows: the keys and values go straight to their places, and the convolution history is one [rows][768] buffer. The layer types are the list of `config.json`.
- `engine/src/kernels/add.wgsl` and `.rs`: `target += source`, the residual add of LFM2.

Files changed:

- `engine/src/kernels/attention.wgsl` and `.rs`: the head size (at most 128) and the gate are part of the shape. Lanes past the head size score keys but write no value. `AttentionBuffers.gate` is an `Option`. `attention_layer.rs` passes 128 and the gate.
- `engine/src/feed_forward.rs`: `Residual` (`PostNorm` for LFM3, `Plain` for LFM2) and `bind_residual`. `bind_feed_forward` takes the residual. `conv_layer.rs` and `attention_layer.rs` pass `PostNorm("post_ffn_norm")`.
- `python/export_speech_in.py`: also writes the 158 tensors `lfm.*` of the encoder, in float32 for this check: `speech_in: 438126080 bytes`, 171 tensors.
- `engine/tests/speech_in.rs`: each layer alone from `encoder_hidden_<i>` against `encoder_hidden_<i + 1>`, and the whole encoder from `downsampled` against `encoded`.

The LFM3 numbers after the change of the attention kernel, `cargo test --release --test attention_layer --test generate -- --nocapture --test-threads=1`: `layer 4: largest difference from PyTorch 4.7683716e-6` (4.529953e-6 before), the float32 loop `5.555153e-5` (6.723404e-5 before), the 4-bit loop `4.4345856e-5` (3.7670135e-5 before), and the same answers. The GPU compiler arranges the kernel in another way, so the rounding moved.

`cargo test --release --test speech_in encoder -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
encoder layer 0: largest difference from PyTorch 7.748604e-7, largest value 0.6956759
encoder layer 1: largest difference from PyTorch 5.9604645e-7, largest value 1.432931
encoder layer 2: largest difference from PyTorch 5.364418e-7, largest value 1.293319
encoder layer 3: largest difference from PyTorch 2.3841858e-7, largest value 1.3469718
encoder layer 4: largest difference from PyTorch 4.5776367e-5, largest value 22.49123
encoder layer 5: largest difference from PyTorch 2.3841858e-7, largest value 22.421164
encoder layer 6: largest difference from PyTorch 2.9802322e-7, largest value 22.401407
encoder layer 7: largest difference from PyTorch 6.2584877e-7, largest value 22.611296
encoder layer 8: largest difference from PyTorch 1.2516975e-6, largest value 22.612629
encoder layer 9: largest difference from PyTorch 1.3113022e-6, largest value 22.638287
encoder layer 10: largest difference from PyTorch 1.66893e-6, largest value 24.073034
encoder layer 11: largest difference from PyTorch 1.1920929e-6, largest value 24.452745
encoder layer 12: largest difference from PyTorch 2.3841858e-6, largest value 24.409609
encoder layer 13: largest difference from PyTorch 7.6293945e-6, largest value 49.777626
encoder layer 14: largest difference from PyTorch 3.33786e-6, largest value 51.14278
encoder layer 15: largest difference from PyTorch 5.722046e-6, largest value 51.818478
encoder layer 16: largest difference from PyTorch 4.196167e-5, largest value 50.92372
test encoder_matches_pytorch ... encoder: 240 dispatches
encoder: largest difference from PyTorch 1.9073486e-5, largest value 25.657377
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.64s
```

The recording has 43 rows, more than the window of 32, so the window takes part in the check.

Deliberate-bug checks, one at a time, with `cargo test --release --test speech_in encoder_matches -- --nocapture`:

1. No window (`WINDOW = 0`): `encoder: largest difference from PyTorch 4.4589233e-1`, test failed.
2. RoPE theta 1e4 in place of 1e6: `encoder: largest difference from PyTorch 1.873394e0`, test failed.

Both bugs were then removed (`cmp` with the saved copy).

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: the profile test failed in the copy benchmark before the profile, `copy: timed submit 17 submit with 256 runs took 250.8 ms, the limit is 250.0 ms`, as once in the entry "A packed matrix-vector kernel for one row" (921.7 ms). Its usual submits take about 92 ms. Run alone, the profile test passed (`seconds of the runs with the profiler: 0.343`), and so did `speech_in` (4 passed). Every other test file of the run passed. The spikes of the copy benchmark on the Mac are not explained. `bun run typecheck`: exit code 0 for every workspace. `cargo build --release` of SD-Turbo: no error.

Not measured: the time of the encoder, on the Mac and the iPhone. The encoder weights are float32 (425 MB) in this check. Next step: the projector, then the spoken question through the whole model: the audio rows in the places of the `<|audio|>` tokens, and the answer "Paris".

## 2026-12-01: The spoken question through the whole model

The user asked for the next step: the projector, then the spoken question through the whole model.

`Lfm3OmniProjector` is LayerNorm (768, eps 1e-5 of `nn.LayerNorm`), `linear_1` (768 to 2048, with bias), GELU (`nn.GELU()`, with erf), `linear_2` (2048 to 2048, with bias). `Lfm3OmniModel.forward` puts the projected rows in the places of the `<|audio|>` tokens with `masked_scatter`, without any scaling.

Files added:

- `engine/src/kernels/layer_norm.wgsl` and `.rs`: LayerNorm with weight and bias, one workgroup per row: the mean, then the biased variance, as torch.
- `engine/src/kernels/gelu.wgsl` and `.rs`: GELU in place. WGSL has no erf, so erf is formula 7.1.26 of Abramowitz and Stegun, with an error of at most 1.5e-7.
- `engine/src/speech/projector.rs`: `Projector`, the four steps above. The linear layers use `bind_matrix_into` of engine-core with their biases.
- `engine/src/speech/mod.rs`: `AUDIO_TOKEN` = 125031 (`audio_token_id` of `config.json`).

Files changed:

- `engine/src/generate.rs`: `PromptInput`, the input of a prompt run: token ids, or rows that are on the GPU already. `read_prompt_with_audio` writes the token rows of the whole prompt, copies the audio rows over the rows of the `<|audio|>` tokens (`copy_buffer_to_buffer`), then runs the prompt from these rows, chunk by chunk, as `read_prompt` runs ids. The audio tokens must be one span of as many tokens as audio rows, or it is an error.
- `engine/src/language_model.rs`: the layers of one submit read at most 80 MB of weights (`SUBMIT_WEIGHT_BYTES`), in place of 2 layers. A 4-bit layer reads 32.5 to 36.1 MB, so the 4-bit model keeps 12 submits of 2 layers, the same as on the iPhone. A float32 layer reads 230.9 to 255.9 MB, so each gets a submit of its own (24 submits).
- `packages/engine-core/src/weights/gpu_weights.rs`: `bytes_of_prefix`, the bytes of the buffers of the tensors whose name starts with a prefix.
- `python/export_speech_in.py`: also writes the 6 tensors of the projector as `projector.*`: `speech_in: 461217280 bytes`, 177 tensors.
- `python/dump_speech_golden.py`: also saves `next_scores`, the scores of the first answer token, from the token rows with the audio rows in place of the `<|audio|>` rows, the language model and the output layer. The script stops if their best token is not the first answer token.
- `engine/tests/speech_in.rs`: the projector from the golden `encoded` against `audio_rows`, and the whole question: the features of the golden recording, the downsampler, the encoder and the projector in one submit, then the float32 language model with `read_prompt_with_audio`, against `next_scores` and `answer_ids`.
- `engine/tests/profile.rs`: `#[ignore]`, see below.

`uv run python/dump_speech_golden.py`, in the model folder. Device: Mac Python. It took 28.7 s.

```
question: "What is the capital of France? Answer in one word.", 54101 samples, 3.38 s
features: [1, 128, 337], valid frames 337; prompt ids: 65, audio tokens 43
downsampled: [1, 43, 768], encoder layers: 17, encoded: [1, 43, 768], audio rows: [43, 2048]
next scores: best token 41176
answer ids (2): [41176, 124900]
answer: "Paris<|im_end|>"
golden/speech: 26 tensors
```

The recording, the features and every other golden tensor are the same as before: the earlier speech tests give the same numbers to the last digit.

`cargo test --release --test speech_in -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native. The lines of the new tests:

```
projector: largest difference from PyTorch 1.0728836e-6, largest value 0.9013422
frames: 337, audio rows: 43, prompt tokens: 65
next scores: largest difference from PyTorch 9.250641e-5, largest value 28.891844
answer ids: [41176, 124900], PyTorch: [41176, 124900]
```

The spoken question gives "Paris" and the end token, as PyTorch, and the scores of the first answer token match within 9.25e-5.

Deliberate-bug checks:

1. The audio rows one position early (`first - 1`): `next scores: largest difference from PyTorch 2.9555721e0`, `answer ids: [41176, 124900]`, test failed on the score tolerance. The answer alone would not have caught it. The first try of this check stopped earlier, on the submit limit (`language model part 7: one submit took 278.1 ms`), and so did a second (`part 10: 257.3 ms`).
2. No GELU in the projector: `projector: largest difference from PyTorch 1.1062779e1`, test failed.

Both bugs were then removed (`cmp` with the saved copies).

Failed first, the submit limit with 2 float32 layers per submit, in 4 of 7 runs of the whole question on the Mac: `language model part 7: one submit took 313.3 ms`, `278.1 ms`, `part 10: 257.3 ms`, `part 11: 252.3 ms`, `the limit is 250.0 ms`. That is the reason for `SUBMIT_WEIGHT_BYTES`. After it, the float32 loop test printed a longest submit of 131.1 ms and 166.5 ms in two runs.

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`, after the change of the submits. The first two runs stopped in the profile test, in its copy benchmark: `copy: timed submit 16 submit with 256 runs took 412.0 ms` and `timed submit 9 submit with 256 runs took 1076.6 ms`, so the files after it did not run. The profile test measures and checks no numbers, so it is now `#[ignore]`: `cargo test` skips it, and `cargo test --release --test profile -- --ignored --nocapture` runs it. Then two more runs: `passed 14 failed 0 ignored 1`, and in the next run `language model part 21: one submit took 265.2 ms, the limit is 250.0 ms`: one float32 layer alone, whose submits took up to 166.5 ms before. The profile test alone right after: `copy: timed submit 23 submit with 256 runs took 554.3 ms`.

So the GPU of the Mac was slower at times during these runs. `pmset -g therm`: no thermal warning. `ps`: WindowServer (43.8% CPU), Chrome renderer processes (33.4% and less) and a Safari page process (19.7%) were busy. They share the GPU with the tests. Not proved that they caused the spikes. The submit limit is a rule of the iPhone, and on the Mac a test can fail on it while other programs use the GPU.

The LFM3 numbers of this run, after the change of the attention kernel in the last entry: `next scores: largest difference from PyTorch 4.673004e-5, best token 41176` in the language model test (5.1498413e-5 before).

Not measured: the speech input on the iPhone, and its time. The speech weights are still float32 (461 MB). The WASM engine is not rebuilt since the last two entries. Next step: the speech input in the page, with its weights at 8 bits, and the spoken question answered on the iPhone.

## 2026-12-01: The spoken question on the iPhone

The user asked for the next step: the speech input in the page, with its weights at 8 bits, and the spoken question answered on the iPhone.

Files changed and added:

- `python/export_speech_in.py`: `--bits` and `--group`. With them, the 2-D weights of the encoder layers and of the projector are packed by `group_quant.py` into `weights/speech_in_q<bits>`. The mel filters, the downsampler, the norms and the convolution taps stay float32.
- `python/dump_speech_golden.py`: `--speech-bits`, `--text-bits` and `--group`. With them, PyTorch runs with the 2-D weights of the encoder layers and the projector rounded to the speech bits, and every 2-D weight of the language model rounded to the text bits, as the files of the page hold them. The set goes to `golden/speech_q<speech>_q<text>`.
- `engine/src/speech/input.rs` (new): `SpeechInput`, the downsampler, the encoder and the projector bound for the features of one recording, run in timed submits of at most 40 dispatches (`submit_within_limit`), with `rows()` and `tokens()`.
- `engine/src/web.rs`: `answerSpeech(layersName, tableName, speechName, waveform, promptIds, maxNew, expectedScores)`: the features on the CPU with the mel filters of the speech file (read back from the GPU), `SpeechInput`, `read_prompt_with_audio`, and the words. `Answer` has `featuresSeconds` and `speechSeconds`.
- `engine/tests/speech_in.rs`: the whole question uses `SpeechInput`. A second test runs it with `speech_in_q8.bin`, `layers_q4.bin` and `embed_q4.bin` against `golden/speech_q8_q4`.
- `client/weights.ts` (`SPEECH_FILE`), `client/golden.ts` (`readSpeechGolden`), `client/tests/load.ts` (more files to load), `client/tests/speech.ts` and `index.ts`: the test `speech` of the page.

`uv run python/export_speech_in.py --bits 8 --group 32`, in the model folder. Device: Mac Python.

```
speech_in_q8: 132406784 bytes, 2-D weights of the encoder layers and the projector at 8 bits, one scale per 32 values
```

The file has 278 tensors, 101 of them int8: 10 convolution layers with 5 matrices, 7 attention layers with 7, and the 2 of the projector. The float32 file has 461,217,280 bytes.

`uv run python/dump_speech_golden.py --speech-bits 8 --text-bits 4`, in the model folder. Device: Mac Python. It took 48.2 s.

```
question: "What is the capital of France? Answer in one word.", 54101 samples, 3.38 s
rounded 101 speech weights to 8 bits and 154 language model weights to 4 bits, one scale per 32 values
features: [1, 128, 337], valid frames 337; prompt ids: 65, audio tokens 43
next scores: best token 41176
answer ids (2): [41176, 124900]
answer: "Paris<|im_end|>"
golden/speech_q8_q4: 26 tensors
```

`cargo test --release --test speech_in -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native. `test result: ok. 7 passed`, with these lines of the two whole questions:

```
speech_q8_q4: next scores: largest difference from PyTorch 5.2452087e-5, largest value 26.868256
speech_q8_q4: answer ids: [41176, 124900], PyTorch: [41176, 124900]
speech: next scores: largest difference from PyTorch 9.250641e-5, largest value 28.891844
speech: answer ids: [41176, 124900], PyTorch: [41176, 124900]
```

`wasm-pack build --release --target web --out-dir pkg`, in `engine/`: `ready to publish`. `bun run typecheck`: exit code 0.

`bun run phone lfm3-omni:speech --timeout 20`. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201110458-lfm3-omni-dev-test-speech-403u.jsonl`.

```
  13.9 s  speech: layers_q4: from network, 826319872 bytes in 13.57 s, 60.9 MB/s
  15.9 s  speech: embed_q4: from network, 147464192 bytes in 2.05 s, 72.0 MB/s
  17.9 s  speech: speech_in_q8: from network, 132406784 bytes in 1.94 s, 68.4 MB/s
  17.9 s  speech: speech_in_q8: 278 tensors in 278 GPU buffers, 132404992 bytes, largest buffer 12582912 bytes
  18.0 s  speech: recording: 54101 samples, 3.38 s; prompt: 65 tokens
  19.7 s  speech: first scores: largest difference from PyTorch 5.627e-5
  19.7 s  speech: features: 26.0 ms on the CPU; speech input: 671.0 ms on the GPU
  19.7 s  speech: prompt: 849.0 ms; answer: 2 tokens [41176, 124900]; longest submit 39.0 ms
  19.7 s  speech: same answer as PyTorch: true
  19.7 s  speech: GPU: peak 1389751560 bytes, live 1106189056 bytes; WASM memory 5767168 bytes
PASSED: same answer, first scores within 5.63e-5, speech input 671 ms
```

What the numbers say:

- The iPhone answers the spoken question with the PyTorch answer of the same rounded weights, "Paris" and the end token, and its first scores are within 5.63e-5.
- For 3.38 s of speech: the features take 26.0 ms on the CPU (WASM), the speech input 671.0 ms on the GPU, and the 65-token prompt 849.0 ms. So the answer starts about 1.55 s after the end of the question.
- The longest submit was 39.0 ms, 16% of the 250 ms limit.
- The GPU peak was 1,389.8 MB: 1,106.2 MB of weights (973.8 MB of the language model and 132.4 MB of speech) and the rest for the memory, the activations and the scores. WASM memory: 5.8 MB.
- The page reads the prompt ids from the golden set. A real conversation needs the tokenizer and the chat template in the page, and the recording from the microphone.

Not measured: why the speech input takes 671 ms for 43 rows. It runs 7 timed submits, each waiting for the GPU, and the encoder matrices of 43 rows use `linear_grouped.wgsl`. A profile can tell. Next step: plan step 6, speech out: a golden set of one spoken answer, then the depth decoder.

## 2026-12-01: The spoken question on the iPhone, second run

The user ran the test again, on the iPhone hotspot (172.20.10.3). Command: `bun run phone lfm3-omni:speech --timeout 20`. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201110749-lfm3-omni-dev-test-speech-ogyn.jsonl`.

```
  22.9 s  speech: recording: 54101 samples, 3.38 s; prompt: 65 tokens
  24.2 s  speech: features: 34.0 ms on the CPU; speech input: 155.0 ms on the GPU
  24.2 s  speech: prompt: 872.0 ms; answer: 2 tokens [41176, 124900]; longest submit 39.0 ms
  24.2 s  speech: first scores: largest difference from PyTorch 5.627e-5
  24.2 s  speech: same answer as PyTorch: true
  24.2 s  speech: GPU: peak 1389751560 bytes, live 1106189056 bytes; WASM memory 5767168 bytes
PASSED: same answer, first scores within 5.63e-5, speech input 155 ms
```

Against the first run: the speech input took 155.0 ms against 671.0 ms. The features took 34.0 ms against 26.0 ms, the prompt 872.0 ms against 849.0 ms, and the answer, the scores and the memory are the same.

The time of the speech input holds the bind of its kernels (`SpeechInput::bind`) and its 7 submits. The likely cause of the difference: in the first run, Safari compiled the shaders of the new kernels (`stride_conv`, `silu`, `transpose`, `add`, `layer_norm`, `gelu`, and the attention with a head size of 96) during the bind, and in the second run it took them from its shader cache. Not proved: the page does not time the bind and the submits apart.

So for 3.38 s of speech, the answer starts about 34 + 155 + 872 = 1.06 s after the end of the question, once the shaders are compiled. The prompt of 65 tokens is now the largest part.

## 2026-12-01: The golden set of a spoken answer

The user asked for the next step: plan step 6, speech out. This step is its reference run and golden set, as for text and speech in.

How the model speaks, from `modeling_lfm3_omni.py` of the pinned commit (`generate`, `sample_audio_frame`, `Lfm3OmniDepthDecoder`, `get_audio_out_embeds`):

- In `generation_mode="audio"`, the answer opens with `<|audio_start|>` (125012). Then each step is one speech frame of 1920 samples at 24 kHz, 12.5 frames per second.
- The depth decoder takes the last hidden state of the language model: `depth_linear` (2048 to 12 x 1024) gives one slot per codebook. Each slot adds the embedding of its known code, or `mask_embedding` while its code is hidden. A bidirectional LFM3 model of 3 attention layers (width 1024, 32 query heads and 8 key heads of 32 values, feed-forward 2816, no sandwich norm, RoPE theta 1e6 on all pairs) and its final norm run over the 12 slots. Each codebook then scores its 2017 codes with its own norm and its own embedding table (tied).
- The 12 codebooks are revealed in a random order (`torch.randperm`), 4 per pass (`maskgit_schedule` [4, 4, 4]), so the depth decoder runs 3 times per frame. With `audio_temperature` 0 the choice is greedy, after the repetition penalty of the last 64 frames of each codebook.
- The next input of the language model is the sum of the 12 rows of `codebook_embedding` (12 x 2017 rows of 2048), one per code. A frame with the code 2016 (`audio_eos_code`) ends the speech.
- The codec (`audio_tokenizer`, LiquidCodec) turns the codes into the 24 kHz waveform.

Files added: `python/dump_speech_out_golden.py`. It runs the speech synthesis chat of the README ("Perform TTS in American English using a female voice.", then "The capital of France is Paris.") with `generation_mode="audio"`, `audio_temperature=0` and `audio_repetition_penalty=1.2`, after `torch.manual_seed(0)`. A wrapper of `torch.randperm` keeps the order of each frame, and a forward hook keeps each call of the depth decoder. It saves to `golden/speech_out`: `prompt_ids`, `answer_ids`, `frame_hidden` (the hidden state that each frame starts from), `frame_orders`, `frame_codes`, the codes, masks and scores of the 3 depth decoder calls of the first frame (`first_depth_codes`, `first_depth_masked`, `first_depth_scores`), and the codec `waveform`, also as `answer.wav`.

`uv run python/dump_speech_out_golden.py`, in the model folder. Device: Mac Python. It took 59.2 s.

```
depth decoder: 83898560 parameters; codebook embedding: 49569792; codec: 73557810
prompt ids: 34
answer tokens: 32, the first: [125012, 125032, 125032]; frames: 30, 2.40 s; depth calls: 93; orders: 31
codes of the first frame: [591, 603, 1632, 689, 1208, 399, 147, 1566, 1032, 1044, 1460, 1753]; order of the first frame: [8, 0, 5, 9, 7, 4, 2, 10, 3, 1, 11, 6]
waveform: 57600 samples, 2.40 s at 24000 Hz, largest value 0.6714
golden/speech_out: 9 tensors
```

What the numbers say:

- The answer has 30 speech frames, 2.40 s. The 31st sampled frame was the end frame, so there are 31 orders and 3 x 31 = 93 depth decoder calls.
- Speech out has 83.9M (depth decoder) + 49.6M (codebook embedding) + 73.6M (codec) = 207.0M parameters, 207.0 MB at 8 bits. With the 1,106.2 MB of the iPhone run of speech in, the weights would be 1,313.2 MB.
- Each frame needs one pass of the language model and 3 passes of the depth decoder, 12.5 times per second.

Listened to by the user on 2026-12-01 (`afplay models/lfm3-omni/golden/speech_out/answer.wav`): it works, the recording says the sentence. The first try, `afplay golden/speech_out/answer.wav` in the repository folder, stopped with `Error: AudioFileOpen failed ('wht?')`, because that relative path is under `models/lfm3-omni/`. Next step: the depth decoder in the engine, checked against the 3 calls of the first frame.

## 2026-12-01: The depth decoder

The user asked for the next step: the depth decoder in the engine, checked against the 3 calls of the first frame of `golden/speech_out`.

The trunk of the depth decoder is `Lfm3Model` of `modeling_lfm3.py` with `depth_config`: 3 `full_attention` layers, width 1024, 32 query heads and 8 key heads of 32 values, the gate per head and the norms per head of LFM3, feed-forward 2816, RoPE theta 1e6 on all 16 pairs (`partial_rotary_factor` 1.0), and `use_sandwich_norm` false, so each branch is added to the hidden state as it is. The 12 slots are at positions 0 to 11. `trunk` passes `is_causal=False` and no mask, so every slot sees all 12.

Files added:

- `engine/src/stack.rs`: `Stack`, a stack of layers without the sandwich norm over a whole short sequence, with `StackSettings` (weight prefix, layer types, heads, head size, window, causal or not, RoPE theta, the names of the attention weights, the gate or none, the final norm). The body of the encoder moved here.
- `engine/src/speech/depth.rs`: `DepthDecoder`, bound once to a hidden state [2048]: `depth_linear` with its bias into 12 slots of 1024, the slot inputs, the stack, an RMSNorm with a weight of 1, and the scores. `write_frame` writes the codes and the mask of a pass. A known code at or past 2017 is an error.
- `engine/src/kernels/slot_inputs.wgsl` and `.rs`: adds to each slot the row of its code in its own table, or the mask embedding while its code is hidden.
- `engine/src/kernels/slot_scores.wgsl` and `.rs`: the 2017 scores of each slot, with the norm weight of its codebook and its own table: `sum of norm[i][d] * normed[i][d] * table[i][c][d]`.
- `python/export_speech_out.py`: `weights/speech_out.bin`, float32, the depth decoder with the names after `model.depth_decoder.` behind `depth.`. The 12 tables become one tensor `depth.code_tables` [12, 2017, 1024] (99.1 MB, under the 128 MiB of one binding), and their 12 norms `depth.code_norms` [12, 1024].
- `engine/tests/speech_out.rs`: the 3 passes of the first frame, with `frame_hidden` row 0, `first_depth_codes` and `first_depth_masked`, against `first_depth_scores`.

Files changed:

- `engine/src/kernels/attention.wgsl` and `.rs`: `causal` in the shape. Without it, a query sees every key. The LFM3 layers and the encoder pass `causal: true`.
- `engine/src/speech/encoder.rs`: the encoder is a `Stack` with its settings.

`uv run python/export_speech_out.py`, in the model folder. Device: Mac Python.

```
speech_out: 335595008 bytes, float32
42 tensors
depth.depth_linear.bias [12288]
depth.depth_linear.weight [12288, 2048]
depth.mask_embedding [1024]
depth.model.embedding_norm.weight [1024]
depth.code_tables [12, 2017, 1024]
depth.code_norms [12, 1024]
```

`cargo test --release --test speech_out -- --nocapture`, in `engine/`. Device: Mac native.

```
pass 0: hidden codebooks 12
depth pass 0: largest difference from PyTorch 2.193451e-5, largest value 15.165909
pass 1: hidden codebooks 8
depth pass 1: largest difference from PyTorch 4.386902e-5, largest value 25.39316
pass 2: hidden codebooks 4
depth pass 2: largest difference from PyTorch 4.196167e-5, largest value 31.362076
dispatches per pass: 59
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.28s
```

Deliberate-bug checks, one at a time:

1. Causal attention over the slots: `depth pass 0: largest difference from PyTorch 2.4882944e1`, test failed.
2. No norm weight per codebook (the weight of 1 in place of `depth.code_norms`): `depth pass 2: largest difference from PyTorch 4.8974457e0`, test failed.

Both bugs were then removed (`cmp` with the saved copy).

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: `passed 16 failed 0 ignored 1` (the profile test), with the numbers of the earlier entries: `layer 4: largest difference from PyTorch 4.7683716e-6`, the loops `5.555153e-5` and `4.4345856e-5`, the encoder and both spoken questions as before.

Not measured: the time of a pass. The scores read the 99.1 MB of the tables once per pass, and a frame has 3 passes. Not run on the iPhone. Next step: the frame loop: 3 passes in the order of `frame_orders`, greedy choice with the repetition penalty, the code embedding of the frame into the language model, against `frame_codes`.

## 2026-12-01: The frames of a spoken answer

The user asked for the next step: the frame loop of a spoken answer, against `golden/speech_out`.

The loop of `generate` in `generation_mode="audio"`, from `modeling_lfm3_omni.py`: `generate` appends `<|audio_start|>` (125012) to the prompt. The hidden state of each frame is `last_hidden_state[:, -1]` of the last run, after the final norm, the same row that the output layer reads. `sample_audio_frame` reveals the codebooks of `torch.randperm(12)` in 3 passes of 4. Every codebook of a pass reads the scores of the same depth decoder call. `_sample` applies `RepetitionPenaltyLogitsProcessor(1.2)` with the codes of the last 64 frames of that codebook (a positive score divided by 1.2, a negative one multiplied), then takes `argmax`, because `audio_temperature` 0 builds no warpers. A frame with the code 2016 ends the speech and is not part of `audio_codes`. The next input is `get_audio_out_embeds`: the sum of the rows `code + 2017 x codebook` of `codebook_embedding`.

Files added:

- `engine/src/generate/speak.rs`: `Generator::speak`, the loop above, with `Speech` (the frames, and whether an end frame came) and `AUDIO_EOS`. The order of each frame comes from the caller, so a test can give the order of PyTorch. `on_frame` sees the hidden state that each frame starts from. A unit test checks the repetition penalty.
- `engine/tests/speech_out.rs`: `speech_frames_match_pytorch`, the loop with the float32 language model, the prompt of the set with `<|audio_start|>`, and the orders of `frame_orders`, against `frame_hidden` and `frame_codes`.

Files changed:

- `engine/src/generate.rs` became `engine/src/generate/mod.rs`. The generator keeps the last row of every run in its own buffer (`last_hidden`), which the depth decoder binds to. A run of rows reads from a given row (`PromptInput::Rows.first`), so one frame row can feed a word step.
- `engine/src/language_model.rs`: `last_row()`.
- `python/export_speech_out.py`: also writes `codebook_embedding.weight` [24204, 2048]: `speech_out: 533874176 bytes`. In float32 it has 198.3 MB, more than one GPU binding may hold, so in this check the CPU adds the 12 rows of each frame, read from the file.

`cargo test --release --test speech_out -- --nocapture`, in `engine/`. Device: Mac native.

```
prompt tokens: 35, frames: 30 (PyTorch 30), ended: true
hidden state of each frame: largest difference from PyTorch 1.0967255e-5 over 31 frames
frames with the same 12 codes as PyTorch: 30 of 30
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 8.34s
```

The engine speaks the frames of PyTorch: all 30 frames have the same 12 codes, the 31st is the end frame, and the hidden state that each frame starts from matches within 1.10e-5.

Deliberate-bug checks, with `cargo test --release --test speech_out speech_frames -- --nocapture`:

1. No repetition penalty (1.0): `frames: 32 (PyTorch 30)`, `largest difference from PyTorch 3.708283e0`, `frames with the same 12 codes as PyTorch: 2 of 30`, test failed.
2. The codebooks in the order 0 to 11 for every frame: `frames: 32 (PyTorch 30)`, `3.5455825e0`, `0 of 30`, test failed.

The first try of check 1 failed with `range end index 65536 out of range for slice of length 63488` in the test itself: the frames went on past the golden ones, and the callback read past `frame_hidden`. The callback now skips frames that the golden set does not have, and the checks of the frames report them. Both bugs were then removed (`cmp` with the saved copies).

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: `passed 18 failed 0 ignored 1`, with the numbers of the earlier entries.

Not measured: the time of a frame. The loop reads back the scores of each pass and the hidden state of each frame to the CPU, and the language model also computes the scores of the text tokens, which a frame does not need. Not run on the iPhone. Next step: the codec, from the 30 frames of codes to the 24 kHz waveform of `golden/speech_out`.

## 2026-12-01: The codec decoder

The user asked for the next step: the codec, from the codes of the frames to the 24 kHz waveform of `golden/speech_out`.

`LiquidCodecModel.decode` (`modeling_liquid_codec.py`), without a stream:

- `LiquidCodecQuantizer.decode`: each code becomes 4 numbers by the FSQ levels [8, 7, 6, 6]: `((code // basis) % level - level // 2) / (level // 2)`, with basis [1, 8, 56, 336]. 12 codes make 48 numbers per frame. Then `project_out` (48 to 256) and `from_quantizer` (256 to 512).
- `LiquidCodecDecoder`: each frame repeated 6 times (`F.interpolate`, `nearest-exact`), an LFM3 model of `lfm_config(sliding_window=30)` (8 layers of width 512: convolutions of 7 taps, and sliding attention in layers 2, 4 and 6 with 8 query heads and 2 key heads of 64 values, the gate, RoPE theta 1e6 on all pairs, feed-forward 2304, and the sandwich norm), then `lin` (512 to 1282): the log magnitude and the angle of 641 bins per row.
- `LiquidCodecISTFT`: `torch.fft.irfft` of 1280 samples times the Hann window, `F.fold` with a hop of 320, and the same fold of the squared window as the envelope. `decode` drops `(1280 - 320) / 2 = 480` samples at each end and divides by the envelope. 30 frames make 180 rows and 57600 samples.

Failed first:

- The codec of the golden script ran in bfloat16: `codec dtype torch.bfloat16 lin torch.bfloat16 istft window torch.float32` (its `config.json` has `"dtype": "bfloat16"`). The golden script now turns it to float32 (`processor.audio_tokenizer.float()`), and the waveform peak went from 0.6714 to 0.6725. The frames and codes did not change.
- `out_features is 1282, it must be a positive multiple of 4`: the linear kernel of engine-core computes 4 outputs at once. `export_speech_out.py` pads `decoder.lin` with 2 rows of zeros to 1284, and the spectrum kernel reads rows of 1284 values.
- `Shader 'spectrum' parsing error: name target is a reserved keyword`, as in the entry "The word-by-word loop". Renamed.

Files added:

- `engine/src/speech/codec.rs`: `frame_latents` (the FSQ numbers, on the CPU, with a unit test of the lowest and highest code) and `CodecDecoder`, bound for a number of frames: `project_out`, `from_quantizer`, the row repeat, the stack, `lin`, the spectrum, the inverse FFT and the overlap-add. The cos and sin tables of 2 pi j / 1280 are made in float64. The Hann window is the one of the checkpoint (`decoder.istft.window`).
- `engine/src/kernels/repeat_rows.wgsl`, `spectrum.wgsl` (log magnitude and angle to real and imaginary parts), `inverse_rfft.wgsl` (`(Re X0 + (-1)^n Re X640 + 2 sum (Re Xk cos - Im Xk sin)) / 1280` times the window, as a direct sum over the 641 bins), `overlap_add.wgsl`, and their bindings in `codec_kernels.rs`.
- `engine/tests/speech_out.rs`: `codec_matches_pytorch`, from `frame_codes` against `waveform`, `codec_rows` and `codec_hidden`. It writes the waveform of the engine to `golden/speech_out/engine_answer.wav`.

Files changed:

- `engine/src/stack.rs`: `sandwich` in the settings: each branch is normed again before the add (`post_operator_norm`, `post_ffn_norm`). The encoder and the depth decoder pass `false`.
- `python/export_speech_out.py`: also writes the decoder half of the codec behind `codec.`: `speech_out: 679362816 bytes`.
- `python/dump_speech_out_golden.py`: the float32 codec, and `codec_rows` and `codec_hidden` from forward hooks.

`uv run python/dump_speech_out_golden.py`, in the model folder. Device: Mac Python. It took 1 min 4.1 s.

```
answer tokens: 32, the first: [125012, 125032, 125032]; frames: 30, 2.40 s; depth calls: 93; orders: 31
codes of the first frame: [591, 603, 1632, 689, 1208, 399, 147, 1566, 1032, 1044, 1460, 1753]; order of the first frame: [8, 0, 5, 9, 7, 4, 2, 10, 3, 1, 11, 6]
codec rows: [30, 512], codec hidden: [180, 512]
waveform: 57600 samples, 2.40 s at 24000 Hz, largest value 0.6725
golden/speech_out: 11 tensors
```

`cargo test --release --test speech_out codec -- --nocapture`, in `engine/`. Device: Mac native.

```
codec waveform: largest difference from PyTorch 2.3245811e-6, largest value 0.67245024
codec_rows: largest difference from PyTorch 3.33786e-6
codec_hidden: largest difference from PyTorch 4.2915344e-6
frames: 30, samples: 57600 (PyTorch 57600), dispatches: 122; written: /Users/teimurgasanov/Projects/infer/models/lfm3-omni/golden/speech_out/engine_answer.wav
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.35s
```

`afinfo golden/speech_out/engine_answer.wav`: `1 ch, 24000 Hz, Int16`, `estimated duration: 2.400000 sec`.

Deliberate-bug checks:

1. No division by the envelope: `codec waveform: largest difference from PyTorch 3.362257e-1`, `codec_hidden` still `4.2915344e-6`, test failed.
2. No sandwich norm in the codec: `codec_hidden: largest difference from PyTorch 8.7224045e0`, `codec waveform: 2.909999e0`, test failed.

Both bugs were then removed (`cmp` with the saved copies). The steps of the check show where a bug is.

`cargo test --release -- --nocapture --test-threads=1`, in `engine/`: `passed 20 failed 0 ignored 1`.

Listened to by the user on 2026-12-01 (`afplay models/lfm3-omni/golden/speech_out/engine_answer.wav`): it sounds the same as `answer.wav` of PyTorch.

The engine now makes the whole spoken answer on the Mac: the frames (entry "The frames of a spoken answer") and their waveform. Not done: the two parts run in separate tests from golden inputs, not as one call. Not measured: the time of the codec. Not run on the iPhone. The speech output weights are float32 (679.4 MB). Next step: one call from the prompt to the waveform, then 8-bit weights and the iPhone.

## 2026-12-01: From the prompt to the waveform in one path

Step: the codec runs in timed submits, and one call, `decode_frames`, turns the frames into the waveform. The test `spoken_answer_matches_pytorch` (renamed from `speech_frames_match_pytorch`) runs the whole path: the prompt, the 30 frames of the float32 language model and the depth decoder, then the codec on the frames that the engine chose. It compares the waveform with the PyTorch waveform.

Files changed:

- `engine/src/speech/codec.rs`: `CodecDecoder::run` sends the 122 dispatches in submits of 40, each timed by `submit_within_limit`. `decode_frames(gpu, weights, frames)` binds the codec, writes the codes, runs it and reads the samples.
- `engine/src/speech/mod.rs`: exports `decode_frames`.
- `engine/tests/speech_out.rs`: the frame test goes on to the waveform and prints the times.

`cargo test --release --test speech_out spoken -- --nocapture`, in `engine/`. Device: Mac native.

```
prompt tokens: 35, frames: 30 (PyTorch 30), ended: true
hidden state of each frame: largest difference from PyTorch 1.0967255e-5 over 31 frames
frames with the same 12 codes as PyTorch: 30 of 30
waveform: 57600 samples (PyTorch 57600), largest difference from PyTorch 2.3245811e-6
on this machine: prompt and frames 7247 ms (241.6 ms per frame), codec 237 ms, for 2.40 s of speech
test spoken_answer_matches_pytorch ... ok
```

Deliberate-bug check: `decode_frames` without `codec.run`. The result was `largest difference from PyTorch 6.7245024e-1`, `codec 28 ms`, and the test failed. The bug was then removed (`cmp` with the saved copy).

`cargo test --release -- --test-threads=1`, in `engine/`: `passed 20 failed 0 ignored 1`. Clippy prints the same 10 warning lines as before the step.

Times on the Mac, float32: a frame takes 241.6 ms, and real-time speech needs 80 ms (12.5 frames per second). Each frame runs the language model once and the depth decoder 3 times, and reads the scores back to the CPU after each pass. The language model also computes the 128000 text scores, which a frame does not use. The codec takes 237 ms for 2.40 s of speech. These are Mac times with float32 weights, not iPhone times.

Not done: 8-bit speech output weights (they are float32, 679.4 MB), the `codebook_embedding` sum on the GPU, a random codebook order for real use (the test takes the PyTorch orders), and the iPhone. Next step: 8-bit speech output weights, checked against a rounded golden set.

## 2026-12-01: The speech output at 8 bits

Step: the matrices of the linear layers of the depth decoder and the codec decoder are packed at 8 bits, with one float16 scale per 32 values, as the speech input is. A rounded golden set checks them with the 4-bit language model: these are the weight files of the phone.

Files changed:

- `python/speech_out_format.py` (new): the one rule of the packed names, which the export and the golden set share. A weight is packed if it is 2-D, is not a table, and its rows split into whole groups of 32. The tables (`codebook_embedding.weight`, `depth.code_norms`, the code tables) and `codec.quantizer.project_out.weight` (48 inputs, 12288 values) stay float32.
- `python/export_speech_out.py`: `--bits` and `--group` write `weights/speech_out_q<bits>`.
- `python/dump_speech_out_golden.py`: `--speech-bits` and `--text-bits` round the same weights in PyTorch first, into `golden/speech_out_q<speech bits>_q<text bits>`.
- `engine/tests/speech_out.rs`: the spoken answer test takes the weight files and the set. The new test `spoken_answer_at_low_bits_matches_pytorch` uses `speech_out_q8.bin`, `layers_q4.bin` and `embed_q4.bin`.

`uv run python/export_speech_out.py`, in the model folder: `speech_out: 679362816 bytes, float32`. The index file is the same as before the step (`cmp`).

`uv run python/export_speech_out.py --bits 8`: `speech_out_q8: 399119616 bytes, the matrices of the linear layers at 8 bits, one scale per 32 values`, with 76 packed matrices.

`uv run python/dump_speech_out_golden.py --speech-bits 8 --text-bits 4`, in the model folder. Device: Mac Python. It took 1 min 0.3 s.

```
rounded 76 speech output weights to 8 bits and 154 language model weights to 4 bits, one scale per 32 values
prompt ids: 34
answer tokens: 34, the first: [125012, 125032, 125032]; frames: 32, 2.56 s; depth calls: 99; orders: 33
codes of the first frame: [591, 603, 1632, 689, 1200, 399, 147, 1566, 1032, 1044, 1460, 1753]; order of the first frame: [8, 0, 5, 9, 7, 4, 2, 10, 3, 1, 11, 6]
codec rows: [32, 512], codec hidden: [192, 512]
waveform: 61440 samples, 2.56 s at 24000 Hz, largest value 0.6167
golden/speech_out_q8_q4: 11 tensors
```

The rounded model speaks 32 frames, and the float32 model 30. The first frame differs in one code (1200 against 1208).

`cargo test --release --test speech_out spoken -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
test spoken_answer_at_low_bits_matches_pytorch ... prompt tokens: 35, frames: 32 (PyTorch 32), ended: true
hidden state of each frame: largest difference from PyTorch 1.1563301e-5 over 33 frames
frames with the same 12 codes as PyTorch: 32 of 32
waveform: 61440 samples (PyTorch 61440), largest difference from PyTorch 1.8924475e-6
on this machine: prompt and frames 2487 ms (77.7 ms per frame), codec 66 ms, for 2.56 s of speech
ok
test spoken_answer_matches_pytorch ... prompt tokens: 35, frames: 30 (PyTorch 30), ended: true
hidden state of each frame: largest difference from PyTorch 1.0967255e-5 over 31 frames
frames with the same 12 codes as PyTorch: 30 of 30
waveform: 57600 samples (PyTorch 57600), largest difference from PyTorch 2.3245811e-6
on this machine: prompt and frames 6008 ms (200.3 ms per frame), codec 52 ms, for 2.40 s of speech
ok
```

Deliberate-bug check: the low-bit test with the float32 `speech_out.bin`. The result was `largest difference from PyTorch 8.170011e-1` in the hidden state, `1 of 32` frames, and the test failed. So the test sees the 8-bit rounding. The bug was then removed (`cmp` with the saved copy).

`cargo test --release -- --test-threads=1`, in `engine/`: `passed 21 failed 0 ignored 1`. Clippy prints the same 10 warning lines as before the step.

On the Mac, a frame takes 77.7 ms with the low-bit files, and real-time speech needs 80 ms. The float32 times of this run (200.3 ms per frame, codec 52 ms) differ from the last entry (241.6 ms, 237 ms), so one run of the Mac times is not a stable number. These are Mac times, not iPhone times.

Memory of the phone files, by file size: `layers_q4` 826.3 MB, `embed_q4` 147.5 MB, `speech_in_q8` 132.4 MB and `speech_out_q8` 399.1 MB, 1505.3 MB in all, against the tab limit of about 1920 MB. In `speech_out_q8`, 297.4 MB are float32 tables: `codebook_embedding.weight` (198.3 MB, read row by row on the CPU) and the code tables (99.1 MB). Not measured on the iPhone.

Next step: the two tables at 8 bits, with the sum of the 12 rows of `codebook_embedding` on the GPU, so that the CPU does not hold 198.3 MB.

## 2026-12-01: The next input of a frame on the GPU

Step: the codebook embedding (`codebook_embedding.weight`, [24204][2048]) is packed at 8 bits, and a GPU kernel adds the 12 rows of a frame. Before, the CPU read the float32 table (198.3 MB) from the file. On the phone, that table would sit in the same memory budget as the GPU.

Files changed:

- `engine/src/kernels/frame_row.wgsl` and `frame_row.rs` (new): each invocation adds one column of the 12 packed rows, in codebook order, with the scales of `python/group_quant.py`.
- `engine/src/generate/frame_table.rs` (new): `FrameTable::Float` (the CPU adds the rows from the file) and `FrameTable::Packed` (the GPU adds them), as `TokenTable` does. The float32 table cannot use the kernel: one binding may hold 134217728 bytes, and the table is 198279168 bytes (`wgpu error: Buffer binding 2 range 198279168 exceeds max_*_buffer_binding_size limit 134217728` in the first try).
- `engine/src/generate/speak.rs`: `speak` takes a `FrameTable`, and the frame sum is its own submit after the depth decoder.
- `python/speech_out_format.py`, `export_speech_out.py`, `dump_speech_out_golden.py`: the codebook embedding is packed and rounded too.
- `engine/tests/speech_out.rs`: the low-bit test uses the packed table.

`uv run python/export_speech_out.py --bits 8`, in the model folder: `speech_out_q8: 253508352 bytes, the matrices and the codebook embedding at 8 bits, one scale per 32 values`, 77 packed tensors.

`uv run python/dump_speech_out_golden.py --speech-bits 8 --text-bits 4`: `rounded 77 speech output weights to 8 bits and 154 language model weights to 4 bits`, then the same frames, codes and waveform lines as the last entry (32 frames, 2.56 s).

`cargo test --release --test speech_out spoken -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
test spoken_answer_at_low_bits_matches_pytorch ... prompt tokens: 35, frames: 32 (PyTorch 32), ended: true
hidden state of each frame: largest difference from PyTorch 1.1563301e-5 over 33 frames
frames with the same 12 codes as PyTorch: 32 of 32
waveform: 61440 samples (PyTorch 61440), largest difference from PyTorch 1.8924475e-6
on this machine: prompt and frames 2761 ms (86.3 ms per frame), codec 68 ms, for 2.56 s of speech
ok
test spoken_answer_matches_pytorch ... prompt tokens: 35, frames: 30 (PyTorch 30), ended: true
hidden state of each frame: largest difference from PyTorch 1.0967255e-5 over 31 frames
frames with the same 12 codes as PyTorch: 30 of 30
waveform: 57600 samples (PyTorch 57600), largest difference from PyTorch 2.3245811e-6
on this machine: prompt and frames 6434 ms (214.5 ms per frame), codec 53 ms, for 2.40 s of speech
ok
```

Deliberate-bug checks:

1. The kernel always takes the low scale of a scale word: `largest difference from PyTorch 3.3404324e0`, `1 of 32` frames, test failed.
2. The low-bit test with the float32 table on the CPU: `largest difference from PyTorch 1.3473877e-1`, `31 of 32` frames, test failed. So the golden set holds the rounded table. The largest difference of the right run is the same as in the last entry, because it is at the first frame, before any frame row.

Both bugs were then removed (`cmp` with the saved copies).

`cargo test --release -- --test-threads=1`, in `engine/`: `passed 21 failed 0 ignored 1`. Clippy prints the same 10 warning lines as before the step.

On the Mac, a low-bit frame took 86.3 ms in this run, and 77.7 ms in the last entry. The frame sum adds one submit per frame. One run of the Mac times is not a stable number.

Memory of the phone files, by file size: `layers_q4` 826.3 MB, `embed_q4` 147.5 MB, `speech_in_q8` 132.4 MB and `speech_out_q8` 253.5 MB, 1359.7 MB in all. The code tables of the depth decoder (99.1 MB) are still float32. Not measured on the iPhone.

Next step: the code tables at 8 bits. Two kernels read them: `slot_inputs` (one row per codebook) and `slot_scores` (all 2017 rows of each codebook, like a linear layer).

## 2026-12-01: The code tables at 8 bits

Step: the 12 code tables of the depth decoder are packed at 8 bits. Two kernels read them: `slot_inputs` (the row of the code of each slot) and `slot_scores` (all 2017 rows of each codebook). Both kernels now read float32 tables (bits 0) or packed tables, so the float32 golden set still runs. Only the norms of the code tables, the biases and the convolution taps stay float32 in `speech_out_q8`.

Files changed:

- `engine/src/kernels/code_tables.rs` (new): the buffers and the format of the tables, from a float32 or a packed matrix. A float32 table binds its words again in the place of the scales. It checks that a scale group holds whole words.
- `engine/src/kernels/slot_inputs.wgsl` and `.rs`: `table_value` reads one value of a float32 or a packed row.
- `engine/src/kernels/slot_scores.wgsl` and `.rs`: the packed loop reads one word at a time, with one scale for the 4 values of the word.
- `engine/src/speech/depth.rs`: the tables come from `weights.matrix`, with a check of the shape [24204, 1024].
- `python/export_speech_out.py`: `depth.code_tables` is one 2-D table [12 x 2017][1024] (before: [12][2017][1024]), so it packs as a matrix. The float32 file keeps its size, 679362816 bytes.
- `python/speech_out_format.py`: only `depth.code_norms` stays float32 among the tables. `dump_speech_out_golden.py` rounds the 12 tables too.

`uv run python/export_speech_out.py --bits 8`, in the model folder: `speech_out_q8: 180702720 bytes, the matrices and the tables at 8 bits, one scale per 32 values`, 78 packed tensors.

`uv run python/dump_speech_out_golden.py --speech-bits 8 --text-bits 4`. Device: Mac Python.

```
rounded 89 speech output weights to 8 bits and 154 language model weights to 4 bits, one scale per 32 values
answer tokens: 36, the first: [125012, 125032, 125032]; frames: 34, 2.72 s; depth calls: 105; orders: 35
codec rows: [34, 512], codec hidden: [204, 512]
waveform: 65280 samples, 2.72 s at 24000 Hz, largest value 0.5404
golden/speech_out_q8_q4: 11 tensors
```

The PyTorch count is 89 because it rounds the 12 tables one by one; the export joins them into one tensor (78 = 77 + 1).

`cargo test --release --test speech_out -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
depth pass 0: largest difference from PyTorch 2.193451e-5, largest value 15.165909
depth pass 1: largest difference from PyTorch 4.386902e-5, largest value 25.39316
depth pass 2: largest difference from PyTorch 4.196167e-5, largest value 31.362076
test spoken_answer_at_low_bits_matches_pytorch ... prompt tokens: 35, frames: 34 (PyTorch 34), ended: true
hidden state of each frame: largest difference from PyTorch 1.1563301e-5 over 35 frames
frames with the same 12 codes as PyTorch: 34 of 34
waveform: 65280 samples (PyTorch 65280), largest difference from PyTorch 1.4981255e-5
test spoken_answer_matches_pytorch ... prompt tokens: 35, frames: 30 (PyTorch 30), ended: true
frames with the same 12 codes as PyTorch: 30 of 30
waveform: 57600 samples (PyTorch 57600), largest difference from PyTorch 2.3245811e-6
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 25.30s
```

The depth decoder test and the codec test use the float32 file, and give the same numbers as before the step.

Times of the spoken answer tests on the Mac: the first run gave 239.6 ms per low-bit frame and 362.0 ms per float32 frame, with a load average of 10 to 13 on the Mac. Two more runs gave 78.4 and 79.8 ms per low-bit frame, and 155.6 and 166.3 ms per float32 frame.

Deliberate-bug checks:

1. `slot_scores` takes the first scale of a row for every word: `largest difference from PyTorch 3.3748727e0`, `0 of 34` frames, test failed.
2. `slot_inputs` always takes the low scale of a scale word: `largest difference from PyTorch 3.4805598e0`, `0 of 34` frames, test failed. The first try of this check stopped earlier on `language model part 3: one submit took 1124.5 ms, the limit is 250.0 ms`, from the load of the Mac, so it ran again.

Both bugs were then removed (`cmp` with the saved copies).

`cargo test --release -- --test-threads=1`, in `engine/`: `passed 21 failed 0 ignored 1`. Clippy prints the same 10 warning lines as before the step.

Memory of the phone files, by file size: `layers_q4` 826.3 MB, `embed_q4` 147.5 MB, `speech_in_q8` 132.4 MB and `speech_out_q8` 180.7 MB, 1286.9 MB in all, against the tab limit of about 1920 MB. Not measured on the iPhone.

Next step: a WASM call that speaks an answer (`answerAudio`), and a page test on the Mac, then the iPhone.

## 2026-12-01: The spoken answer in the browser and on the iPhone

Step: a WASM call speaks an answer from a prompt to the waveform, with the files of the phone (`layers_q4`, `embed_q4`, `speech_out_q8`). A page test checks it against `golden/speech_out_q8_q4`.

Files changed:

- `engine/src/web/speak.rs` (new): `engine.answerAudio(layersName, tableName, speechName, promptIds, orders, maxFrames)` gives a `SpokenAnswer`: the codes of every frame, `ended`, the 24 kHz waveform, and the seconds of the prompt, the frames and the codec. It refuses orders that are not 12 numbers from 0 to 11 once per frame. A frame past the orders takes the order 0 to 11.
- `engine/src/web.rs`: `mod speak`.
- `client/golden.ts`: `readSpokenGolden`, with the prompt ids and the <|audio_start|> that generate appends.
- `client/weights.ts`: `SPEECH_OUT_FILE = 'speech_out_q8'`.
- `client/tests/spoken-answer.ts` (new) and `client/tests/index.ts`: the test `spoken-answer`. It passes if the codes are the PyTorch codes, the speech ended, and the waveform is within 1e-3.

`bun run build:wasm` (in the model folder), `bun run typecheck` and the site build: no errors. Clippy on the WASM build (`cargo clippy --release --target wasm32-unknown-unknown`) shows one new warning, `this RefCell reference is held across an await point` in `web/speak.rs`, which the two calls of `web.rs` also have. The page must not load or free weights while a call runs.

`bun run phone lfm3-omni:spoken-answer --mac` did not run: `You must enable 'Allow remote automation' in the Developer section of Safari Settings`. The Safari of this Mac shows no such setting. So the Mac run was in Chrome, on `bun run serve`, with the run button of the page.

Device: Mac Chrome 158. Events: `runs/manual-1796141695966-bm957u.jsonl`.

```
spoken-answer: prompt: 35 tokens; PyTorch: 34 frames
spoken-answer: frames: 34, ended: true; same codes as PyTorch: true
spoken-answer: waveform: 65280 samples (PyTorch 65280), 2.72 s; largest difference from PyTorch 1.207e-5
spoken-answer: prompt: 921.2 ms; frames: 1905.8 ms, 54.5 ms per frame (real time: 80 ms); codec: 197.3 ms; longest submit 38.7 ms
spoken-answer: GPU: peak 1412070700 bytes, live 1154485648 bytes; WASM memory 3604480 bytes
spoken-answer: PASSED: same codes, waveform within 1.21e-5, 54 ms per frame
```

`bun run phone lfm3-omni:spoken-answer`, run by the user. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201161325-lfm3-omni-dev-test-spoken-answer-ausl.jsonl`.

```
spoken-answer: layers_q4: from network, 826319872 bytes in 22.91 s, 36.1 MB/s
spoken-answer: embed_q4: from network, 147464192 bytes in 3.47 s, 42.5 MB/s
spoken-answer: speech_out_q8: 221 tensors in 221 GPU buffers, 180701584 bytes, largest buffer 49569792 bytes
spoken-answer: prompt: 35 tokens; PyTorch: 34 frames
spoken-answer: prompt: 1086.0 ms; frames: 2534.0 ms, 72.4 ms per frame (real time: 80 ms); codec: 254.0 ms; longest submit 73.0 ms
spoken-answer: frames: 34, ended: true; same codes as PyTorch: true
spoken-answer: waveform: 65280 samples (PyTorch 65280), 2.72 s; largest difference from PyTorch 1.263e-5
spoken-answer: GPU: peak 1412070700 bytes, live 1154485648 bytes; WASM memory 3604480 bytes
PASSED: same codes, waveform within 1.26e-5, 72 ms per frame
```

On the iPhone, a frame took 72.4 ms: 13.8 frames per second, and real-time speech needs 12.5. The frame time counts the 35 frames that the depth decoder sampled, the end frame included. The codec took 254 ms for 2.72 s of speech. The longest submit was 73.0 ms, under the 250 ms limit. The GPU peak was 1412.1 MB, under the tab limit of about 1920 MB. This is one run.

Not done: the page takes the codebook orders of PyTorch, so a real answer needs random orders. The page does not play the waveform yet. Next step: random codebook orders and playback of the spoken answer on the page.

## 2026-12-01: Random codebook orders and a player

Step: the page makes random codebook orders, as the model does in real use, and the developer page plays the spoken answer.

Files changed:

- `client/orders.ts` (new): `randomOrders(frames)`, a Fisher-Yates shuffle of 0 to 11 per frame with `crypto.getRandomValues`.
- `client/wav.ts` (new): `wavBlob(samples, rate)`, a 16-bit mono WAV file, scaled as `python/dump_speech_out_golden.py` writes it.
- `client/tests/listen.ts` (new): the sizes of the speech output (24000 samples per second, 1920 per frame, 12.5 frames per second) and `audioPlayer(waveform)`.
- `client/tests/random-speech.ts` (new): the test `random-speech` speaks the golden sentence with random orders. It passes if the speech ends with an end frame, and the waveform has 1920 finite samples per frame. The codes are not compared, because PyTorch used other random orders. The page shows a player.
- `client/tests/spoken-answer.ts`: shows a player too.
- `packages/browser/src/test-suite.ts`, `apps/site/src/dev/runner.ts`, `apps/site/src/shell/site.css`: `TestContext.show` (root `PROGRESS.md`).

A check script (scratchpad, not kept) with `bun`:

```
orders that are permutations: 20000 of 20000
first codebook counts (expect about 1666.6666666666667 each): 1698 1598 1729 1671 1696 1652 1739 1651 1577 1689 1640 1660
wav bytes: 130604 python: 130604 same bytes: true
```

The WAV file of the `golden/speech_out_q8_q4` waveform is the same, byte for byte, as `answer.wav` of Python. The first version differed in 3 of 65280 samples, by one step each: numpy multiplies in float32, and JavaScript in float64. `Math.fround` now rounds the product to float32 first.

`bun run typecheck` and the site build: no errors.

Device: Mac Chrome 158, on `bun run serve`, with the run button of the page. Events: `runs/manual-1796142226588-s7d8ew.jsonl`.

```
random-speech: layers_q4: from cache, 826319872 bytes in 2.18 s, 378.5 MB/s
random-speech: prompt: 35 tokens; first order: [4, 6, 7, 9, 8, 11, 5, 2, 3, 1, 0, 10]
random-speech: frames: 32 (PyTorch with its orders: 34), ended: true
random-speech: waveform: 61440 samples, 2.56 s; finite: true; largest value 0.5399
random-speech: prompt: 989.4 ms; frames: 2575.8 ms, 78.1 ms per frame (real time: 80 ms); codec: 163.6 ms; longest submit 68.2 ms
random-speech: GPU: peak 1412070700 bytes, live 1154485648 bytes; WASM memory 3801088 bytes
random-speech: PASSED: 32 frames, ended, 78 ms per frame; tap play to listen
```

A screenshot showed the player under the test, with 0:02 of sound.

`bun run phone lfm3-omni:random-speech`, run by the user. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201162538-lfm3-omni-dev-test-random-speech-yxyw.jsonl`.

```
random-speech: prompt: 35 tokens; first order: [8, 4, 9, 3, 5, 2, 10, 7, 11, 6, 1, 0]
random-speech: waveform: 61440 samples, 2.56 s; finite: true; largest value 0.3887
random-speech: frames: 32 (PyTorch with its orders: 34), ended: true
random-speech: prompt: 1115.0 ms; frames: 2382.0 ms, 72.2 ms per frame (real time: 80 ms); codec: 131.0 ms; longest submit 95.0 ms
random-speech: GPU: peak 1412070700 bytes, live 1154485648 bytes; WASM memory 4128768 bytes
PASSED: 32 frames, ended, 72 ms per frame; tap play to listen
```

The harness ends its Safari session when the test is done, so the player of a harness run cannot be played on the phone. To listen, the page must be opened by hand on `bun run serve:lan`.

The page opened by hand in Safari on the iPhone failed three times at once: `random-speech: FAILED: The operation failed for an unknown transient reason (e.g. out of memory).`, with no cache line. That text is the message of Safari's `UnknownError`, which `navigator.storage.getDirectory()` gives when the tab cannot open OPFS. The harness session could open OPFS. Fix: `openCache` of `packages/browser/src/weight-cache.ts` now catches a failed open and gives null, with the error to an `onError` callback; `client/tests/load.ts` prints the reason. The cache is optional, so the weights then come from the network. `random-speech` also prints `GPU: open` after the session opens, to tell a GPU failure from a cache failure.

The run after the fix, opened by hand. Device: iPhone 16 Pro Max, iOS 27.2.1, Safari, on `bun run serve:lan`.

```
random-speech: GPU: open
random-speech: cache: off, OPFS did not open (UnknownError: The operation failed for an unknown transient reason (e.g. out of memory).); the weights come from the network
random-speech: layers_q4: from network, 826319872 bytes in 95.56 s, 8.6 MB/s
random-speech: frames: 34 (PyTorch with its orders: 34), ended: true
random-speech: waveform: 65280 samples, 2.72 s; finite: true; largest value 0.4824
random-speech: prompt: 1092.0 ms; frames: 2758.0 ms, 78.8 ms per frame (real time: 80 ms); codec: 150.0 ms; longest submit 71.0 ms
random-speech: PASSED: 34 frames, ended, 79 ms per frame; tap play to listen
```

Listened to by the user on the iPhone on 2026-12-01: "the final audio is correct". Why OPFS did not open in that tab is not known (a private tab is one known cause; not checked).

## 2026-12-01: The tokenizer and the chat template

Step: the first part of the voice page (plan step 7). The engine turns text into the token ids of the official tokenizer, and writes the prompt of the chat template for text turns. Before, every prompt came from a golden set.

Files added:

- `python/export_tokenizer.py`: writes `weights/tokenizer_vocab.json` (124893 entries, 2252214 bytes), `weights/tokenizer_merges.txt` (293320 merges, 3478679 bytes) and `weights/tokenizer_added.json` (140 added tokens, 4105 bytes) from `tokenizer.json`. It stops if `tokenizer.json` has a setting that the engine does not follow: BPE with `ignore_merges`, no normalizer, the split pattern, byte level without a prefix space, added tokens without strip.
- `python/dump_tokenizer_golden.py`: `golden/tokenizer/cases.json`, the ids of 19 texts (specials, contractions in both cases, numbers, whitespace runs, line breaks, other scripts, emoji, code, and words that only `ignore_merges` keeps whole) and the text and ids of 4 chat prompts.
- `engine/src/tokenizer/mod.rs`: `Tokenizer::new(vocab, merges, added)` and `encode(text)`. The added tokens are cut out first, the rest is split by the pattern of the pre-tokenizer with `fancy-regex` (the pattern has the lookahead `\s+(?!\S)`, which the regex crate does not have), then each piece goes through byte pair encoding.
- `engine/src/tokenizer/added.rs`: the longest added token at each place wins.
- `engine/src/tokenizer/bpe.rs`: byte-level byte pair encoding on ids, with `ignore_merges`: a piece that is a vocabulary entry as a whole is that entry.
- `engine/src/tokenizer/chat.rs`: `chat_prompt(system, turns)`, the prompt of `chat_template.jinja` for text turns with the generation prompt, thinking off.
- `engine/tests/tokenizer.rs`: both against `golden/tokenizer/cases.json`.

Files changed: `engine/Cargo.toml` (`serde_json`, `fancy-regex`), `engine/src/lib.rs`, and the byte alphabet moved to engine-core (root `PROGRESS.md`).

`uv run python/dump_tokenizer_golden.py`, in the model folder. Device: Mac Python. The chat prompts of the official template:

```
text question: "<|startoftext|><|im_start|>system\nRespond in text.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>" -> 32 ids
speech synthesis: "<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n<|im_start|>user\nThe capital of France is Paris.<|im_end|>\n<|im_start|>assistant\n<think></think>" -> 34 ids
user only: "<|startoftext|><|im_start|>user\nHello there!<|im_end|>\n<|im_start|>assistant\n<think></think>" -> 14 ids
two turns: "...<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n<think></think>" -> 38 ids
golden/tokenizer/cases.json: 19 texts, 4 chats
```

`cargo test --release --test tokenizer -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
"text question": same text true, same ids true, 32 ids
"speech synthesis": same text true, same ids true, 34 ids
"user only": same text true, same ids true, 14 ids
"two turns": same text true, same ids true, 38 ids
speech synthesis prompt: same ids as golden/speech_out: true
loaded in 95 ms
same  "  two spaces, three   spaces,\ttab, end s": 14 ids
same  "Ünïcödé: café, naïve, Straße, Добрый ден": 32 ids
same  "Emoji: 😀👍🏽🇫🇷 and symbols ©®™ → ∑ √": 22 ids
same  "AUTO_INCREMENT, a struc and an impleme i": 13 ids
test result: ok. 2 passed; 0 failed
```

All 19 texts gave the same ids (only some lines are above). The tokenizer files load in 95 ms on the Mac.

Deliberate-bug checks:

1. The pattern without `\s+(?!\S)`: `OTHER "  two spaces, three   spaces,\ttab, end s": 15 ids`, test failed.
2. No whole-entry shortcut (`ignore_merges`): the first 18 texts still passed. A search of the vocabulary with the `tokenizers` library (a scratchpad script) found 1885 ASCII entries that the merges alone split, such as " struc" and "_INCREMENT". With the text "AUTO_INCREMENT, a struc and an impleme in one tegory" added to the golden set: `OTHER ...: 19 ids` (13 expected), test failed.

Both bugs were then removed (`cmp` with the saved copies).

`cargo test --release --no-fail-fast -- --test-threads=1`, in `engine/`: `passed 22 failed 3 ignored 1`. The 3 failures were the float32 language model tests (`float_answer_matches_pytorch_word_by_word`, `spoken_question_matches_pytorch`, `spoken_answer_matches_pytorch`), each with one submit over the limit (`one submit took 1759.0 ms`, `2399.0 ms`, `256.4 ms`), at a load average of 17 to 25 on the Mac. This step does not change them. The float32 word test then passed once on the code before the step (`git stash`), and failed once (539.1 ms) and passed once (longest submit 129.9 ms) on the new code. So the failures follow the load of the Mac. The new tokenizer tests and every packed test passed. Clippy prints the same 10 warning lines as before the step.

`bun run build:wasm`: the WASM file went from 601834 to 605241 bytes. The page does not call the tokenizer yet. Next step: the tokenizer in the browser, with its three files, and a page test that types a sentence and speaks it.

## 2026-12-01: The tokenizer in the browser

Step: the page loads the tokenizer and writes the prompt of a typed sentence, so it can speak any text.

Files changed:

- `engine/src/tokenizer/chat.rs`: `SPEECH_SYSTEM`, the system text of speech synthesis of the README, and `speech_prompt(text)`, the chat prompt of speech synthesis with the `<|audio_start|>` that generate appends.
- `engine/src/web/tokenizer.rs` (new) and `engine/src/web.rs`: `new TextTokenizer(vocab, merges, added)`, `tokenizer.encode(text)` and `tokenizer.speechPrompt(text)`.
- `engine/Cargo.toml`: `fancy-regex` without its default features `perf` and `variable-lookbehinds`, which the pattern does not need.
- `engine/tests/tokenizer.rs`: `speech_prompt_matches_the_golden_answer`.
- `client/engine.ts`: `loadTokenizer()` fetches the three tokenizer files.
- `client/tests/speak.ts` (new): `speakAtRandom`, the speaking, player and lines that `random-speech` and the new test share.
- `client/tests/typed-speech.ts` (new) and `client/tests/index.ts`: the test `typed-speech`. It checks the prompt of the golden sentence against `golden/speech_out_q8_q4`, then speaks "Hello! This voice runs on the phone, in Safari." in random orders. It passes if the prompt is the same and the answer has the form of `random-speech`.
- `client/tests/random-speech.ts`: uses `speakAtRandom`.

`cargo test --release --test tokenizer -- --nocapture --test-threads=1`, in `engine/`. Device: Mac native.

```
speech prompt: 35 ids, the last 125012; same as golden/speech_out: true
test result: ok. 3 passed; 0 failed
```

The size of the WASM file: 605241 bytes before the step; 1823642 bytes with the tokenizer and the default features of `fancy-regex`; 1586874 bytes without `perf` and `variable-lookbehinds`. The tokenizer tests still pass, and the files load in 114 ms on the Mac. Most of the growth is the Unicode tables of the regex crates, which the pattern needs for `\p{L}`, `\p{N}`, `\s` and `(?i)`.

`bun run typecheck` and the site build: no errors. Clippy on the WASM build shows no warning in the new files.

Device: Mac Chrome 158, on `bun run serve`, with the run buttons of the page. Events: `runs/manual-1796143793243-fpwss1.jsonl`.

```
typed-speech: tokenizer: loaded in 240 ms; WASM memory 35651584 bytes
typed-speech: golden sentence: 35 ids; same as PyTorch: true
typed-speech: new sentence "Hello! This voice runs on the phone, in Safari.": 41 ids
typed-speech: frames: 53, ended: true; waveform: 101760 samples, 4.24 s, finite: true
typed-speech: prompt: 1055.7 ms; frames: 4426.4 ms, 82.0 ms per frame (real time: 80 ms); codec: 214.1 ms; longest submit 100.2 ms
typed-speech: GPU: peak 1427963332 bytes, live 1154485648 bytes
typed-speech: PASSED: same prompt as PyTorch, 53 frames, ended; tap play to listen
random-speech: frames: 32, ended: true; waveform: 61440 samples, 2.56 s, finite: true
random-speech: prompt: 1669.1 ms; frames: 8077.9 ms, 244.8 ms per frame (real time: 80 ms); codec: 115.5 ms; longest submit 97.8 ms
random-speech: PASSED: 32 frames, ended, 245 ms per frame; tap play to listen
```

The WASM memory after the tokenizer is 35.7 MB, and it does not shrink after `tokenizer.free()`. The GPU peak, 1428.0 MB, is 15.9 MB above the run of the shorter golden sentence. The `random-speech` frames took 244.8 ms here, against 78.1 ms in Mac Chrome earlier the same day, with the same code path, at a high load of the Mac (load average 17 to 25 during this session).

On the iPhone, opened by hand. Device: iPhone 16 Pro Max, iOS 27.2.1, Safari, on `bun run serve:lan`.

```
typed-speech: tokenizer: loaded in 340 ms; WASM memory 35651584 bytes
typed-speech: golden sentence: 35 ids; same as PyTorch: true
typed-speech: new sentence "Hello! This voice runs on the phone, in Safari.": 41 ids
typed-speech: cache: off, OPFS did not open (UnknownError: The operation failed for an unknown transient reason (e.g. out of memory).); the weights come from the network
typed-speech: layers_q4: from network, 826319872 bytes in 24.86 s, 33.2 MB/s
typed-speech: frames: 54, ended: true; waveform: 103680 samples, 4.32 s, finite: true
typed-speech: prompt: 1169.0 ms; frames: 4086.0 ms, 74.3 ms per frame (real time: 80 ms); codec: 188.0 ms; longest submit 48.0 ms
typed-speech: GPU: peak 1427963332 bytes, live 1154485648 bytes
typed-speech: PASSED: same prompt as PyTorch, 54 frames, ended; tap play to listen
```

Listened to by the user on 2026-12-01: "sounds good". On the iPhone the tokenizer loads in 340 ms, and a frame takes 74.3 ms, under the 80 ms of real time. The 4.32 s of speech took 1169 + 4086 + 188 = 5443 ms from the prompt to the waveform, because the page plays the waveform only after the last frame. Real-time playback needs the frames to be played while the next ones are made.

## 2026-12-01: The codec in chunks

Step: the first part of streaming playback. The codec decodes the frames in chunks, as they come, and gives the same samples as the decode of the whole answer, as `LiquidCodecModel.decode` does with a `LiquidCodecStreamingCache`. Before, the page waited for the last frame.

How the official stream works (`modeling_liquid_codec.py`): the LFM3 model of the codec keeps a cache of its keys, values and convolution history between chunks, and the overlap-add holds back the last 960 samples (2 x 480) of each chunk, which the next frames still add to. The first 480 samples of the stream and the last 480 are dropped, as in the whole decode.

Files changed:

- `engine/src/stack.rs`: `StackMemory`, the memory of a stack for up to `capacity` rows: the keys and values of each attention layer, the history of each convolution layer, the step buffer and the rotary tables. `Stack::bind_in` binds runs from the start position of a memory that the caller keeps, and copies the new keys and values to their positions (`copy_rows`). `Stack::bind` works as before, with a memory of just its rows.
- `engine/src/speech/codec.rs`: `CodecFront`, the codes of a chunk to its windowed frames [rows][1280], which the whole decoder and the stream share. `CodecDecoder` adds the overlap-add on the GPU, as before.
- `engine/src/speech/codec_stream.rs` (new): `CodecStream::new(gpu, weights, max_frames)`, `push(gpu, weights, frames)` gives the ready samples of a chunk, and `finish()` gives the last 480. The overlap-add runs on the CPU, step for step as `decode` does it. A chunk size is bound once, and later chunks of that size reuse the binding.
- `engine/tests/speech_out.rs`: `codec_stream_matches_pytorch`, chunks of 1, 4 and 7 frames, again and again, against the whole PyTorch waveform, float32 and 8-bit.

The encoder, the depth decoder and the codec use `Stack::bind`. Their tests gave the same numbers after the change: codec waveform 2.3245811e-6, depth passes 2.193451e-5, 4.386902e-5 and 4.196167e-5, encoder 1.9073486e-5.

`cargo test --release --test speech_out codec_stream -- --nocapture`, in `engine/`. Device: Mac native.

```
speech_out.bin: 30 frames in 9 chunks, samples per chunk [1440, 7680, 13440, 1920, 7680, 13440, 1920, 7680, 1920, 480]; 57600 samples (PyTorch 57600), largest difference from PyTorch 2.3245811e-6; 454 ms on this machine
speech_out_q8.bin: 34 frames in 9 chunks, samples per chunk [1440, 7680, 13440, 1920, 7680, 13440, 1920, 7680, 9600, 480]; 65280 samples (PyTorch 65280), largest difference from PyTorch 1.4981255e-5; 618 ms on this machine
test codec_stream_matches_pytorch ... ok
```

The stream gives the same largest differences as the whole decode (2.3245811e-6 in float32, 1.4981255e-5 at 8 bits). The first chunk gives 1920 x frames - 480 samples, the next ones 1920 x frames, and `finish` the last 480.

Deliberate-bug checks:

1. `Stack::bind_in` does not store the new keys and values in the memory: `largest difference from PyTorch 5.0861406e-1` (float32) and `7.8045994e-1` (8 bits), test failed.
2. The overlap-add drops the held-back samples: `largest difference from PyTorch 1.5905314e5` and `1.17270484e5`, test failed.

Both bugs were then removed (`cmp` with the saved copies). A unit test checks the CPU overlap-add: 4 rows in one chunk and in two chunks give the same 1280 samples (within 1e-5: the held-back samples are added in another order).

`cargo test --release --no-fail-fast -- --test-threads=1`, in `engine/`, at a load average of 7.5: `passed 28 failed 0 ignored 1`. Clippy shows one new warning line, in the new test: `!(largest <= WAVEFORM_TOLERANCE)`, the NaN-safe check that the other tests also use. `bun run build:wasm`: no errors.

Not done: the page does not call the stream yet. Next step: `answerAudio` gives the chunks to the page while the frames are made, and the page plays them one after the other.

## 2026-12-01: Playback while the frames are made

Step: the page plays the spoken answer while the engine makes it. `answerAudio` runs the codec stream every few frames and hands each chunk of samples to the page at once, and the page plays the chunks one after the other with Web Audio.

Files changed:

- `engine/src/generate/speak.rs`: `Speaker`, a spoken answer one frame at a time: `Speaker::start` reads the prompt, `next(gpu, order)` gives the 12 codes of the next frame or None at the end frame. `Generator::speak` is now a loop over it, so the native tests check it. The page path does not read the hidden state back per frame; `speak` still does, for the tests.
- `engine/src/web/speak.rs`: `answerAudio(..., maxFrames, firstChunk, chunk, onChunk)`. The codec decodes the first `firstChunk` frames, then every `chunk` frames, and `onChunk(samples)` gets each chunk. `SpokenAnswer.chunkSeconds` holds when each chunk was ready.
- `client/playback.ts` (new): `streamPlayer()` plays chunks back to back with Web Audio (24 kHz buffers, the first one 50 ms after it arrives), and counts the silences by the clock of the page: a chunk that arrives after the sound before it ended. The count works without sound too, for harness runs.
- `client/tests/streamed-speech.ts` (new): speaks a sentence of 7 s and reports the first sound and the silences. It passes if the answer has the form of `random-speech` and came in more than one chunk.
- `client/tests/speak.ts`: chunks of 4 frames, and at most 200 frames (16 s). `spoken-answer.ts`, `random-speech.ts` and `typed-speech.ts` use the stream too.

`cargo test --release --test speech_out spoken -- --nocapture --test-threads=1`, in `engine/`, after the split into `Speaker`: the same lines as before (`frames with the same 12 codes as PyTorch: 34 of 34` and `30 of 30`, waveform within 1.4981255e-5 and 2.3245811e-6).

Device: Mac Chrome 158, on `bun run serve`, with the run buttons. Events: `runs/manual-1796146279590-opo18q.jsonl` and `runs/manual-1796146533428-on711d.jsonl`.

`spoken-answer`, the golden orders, the waveform from 5 chunks (4, 8, 8, 8 and 6 frames):

```
spoken-answer: frames: 34, ended: true; same codes as PyTorch: true
spoken-answer: prompt: 507.1 ms; frames: 1946.4 ms, 55.6 ms per frame (real time: 80 ms); codec: 140.1 ms in 5 chunks; longest submit 26.1 ms
spoken-answer: PASSED: same codes, waveform within 1.21e-5, 56 ms per frame
```

The first `streamed-speech` run had chunks of 4 frames, then 8, and at most 64 frames. It failed: `frames: 64, ended: false`, the sentence is longer than 5.12 s. It also had `silences: 1, 181 ms in all`: the first chunk (320 ms of sound) ended before the next 8 frames were ready (chunks at 699 and 1178 ms). With chunks of 4 frames and at most 200 frames:

```
streamed-speech: sentence: 53 ids
streamed-speech: frames: 90, ended: true; waveform: 172800 samples, 7.20 s, finite: true
streamed-speech: prompt: 413.6 ms; frames: 4923.3 ms, 54.1 ms per frame (real time: 80 ms); codec: 361.4 ms in 23 chunks; longest submit 25.4 ms
streamed-speech: chunks ready at (ms from the call): 711, 950, 1180, 1405, 1630, 1857, 2084, 2310, 2536, 2765, 2993, 3221, 3451, 3677, 3906, 4136, 4362, 4590, 4821, 5052, 5281, 5509, 5698
streamed-speech: GPU: peak 1459773172 bytes, live 1154485648 bytes
streamed-speech: first sound ready 719 ms after the call; 23 chunks; silences: 0, 0 ms in all; audio: running
streamed-speech: PASSED: first sound after 719 ms, 7.20 s of speech, 0 silences (0 ms)
```

In Mac Chrome, a chunk of 4 frames (320 ms of sound) was ready about every 228 ms, and the codec took 15.7 ms per chunk. The audio context ran, so the sound played. The GPU peak, 1459.8 MB, is 47.7 MB above the run of the 2.7 s sentence: the longer answer and the stream memory of 200 frames.

`cargo test --release --no-fail-fast -- --test-threads=1`, in `engine/`: `passed 28 failed 0 ignored 1`. Clippy: no new warning. `bun run typecheck`, the site and WASM builds: no errors.

On the iPhone a frame took 74.3 ms, against 80 ms of real time, so 4 frames leave 23 ms for the codec chunk. Not run on the iPhone yet. Next: `bun run phone lfm3-omni:streamed-speech` for the numbers, then the page by hand to listen.

## 2026-12-02: The entry page

The site has an entry for LFM3-Omni and an entry page that speaks typed text with streamed playback. The full entry is "2026-12-02: The LFM3-Omni entry on the site" in the root `PROGRESS.md`. In Mac Chrome the page spoke "The capital of France is Paris." (2.72 s of sound, first sound after 1.51 s, 72 ms per frame) and a second sentence without a second load. Not run on the iPhone.

## 2026-12-02: The player waits for a lead

The user heard a pause after every chunk on the live page on the iPhone: each chunk arrived after the chunk before it had played. On the iPhone a frame took about 74 ms (real time: 80 ms), and the codec and the read-back of every chunk take most of the rest, so the speech is made at about the speed it plays.

Fix: `client/playback.ts`. When the sound runs out, the player holds the next chunks until it has a lead of 1 s of sound, plays them back to back, and doubles the lead for the next time. One pause then covers many chunks, instead of a short silence after every one. `player.finish()` plays what it still holds when the answer is done; the entry page and `streamed-speech` call it. The test reports `pauses` instead of `silences`.

A check script (scratchpad, not kept) with `bun`, a fake clock and a fake AudioContext, 25 chunks of 0.32 s, the first one after 1000 ms:

```
chunk every 240 ms: first sound 1000 ms; pauses 0, 0 ms; audio schedule: 0 silences, 0 ms; ends at 9050 ms
chunk every 340 ms: first sound 1000 ms; pauses 1, 1040 ms; audio schedule: 1 silences, 1040 ms; ends at 10090 ms
chunk every 400 ms: first sound 1000 ms; pauses 2, 3680 ms; audio schedule: 2 silences, 3680 ms; ends at 12730 ms
```

At 340 ms per chunk (6% slower than the sound), the old player left a short silence after almost every chunk; the new one pauses once, for 1.04 s. Mac Chrome, entry page, "The weather is lovely today, so let us take a walk by the sea.": 4.32 s of sound, 56 ms per frame, first sound after 798 ms, no wait. `bun run typecheck` and the site build: no errors. Not run on the iPhone yet. The real cure is a frame under 80 ms with room to spare on the iPhone: for example, the language model still computes the 128000 text scores at every frame, which speech does not use.

