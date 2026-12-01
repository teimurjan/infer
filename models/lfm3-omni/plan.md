# Plan: LFM3-Omni-2B in Safari on the iPhone

Goal: a voice exchange with LFM3-Omni-2B in a web page on the iPhone. You speak, and the model answers in speech, in real time. Every number below is from `PROGRESS.md`.

## Where the work is now (2026-11-26)

| Measure | Value |
| --- | --- |
| Reference run | Done in Mac Python: "Paris" in 2 tokens. The golden set is `golden/text`. |
| Engine on the Mac | The word-by-word loop matches PyTorch: a 24-token answer to a 353-token prompt, scores within 6.72e-5 at every step. |
| Parameters | 2166928384 in the model, 73559090 in the codec |
| Language model at 4 bits, one scale per 32 | 972.2 MB, mean KL 0.2154 from float32 |
| Weights of a voice exchange, estimate | about 1186.7 MB: the language model at 4 bits, the speech parts at 8 bits |
| Speed for speech in real time | 12.5 passes of the language model per second |
| Speed on the iPhone, 4 bits | 19.9 words per second (50.3 ms per word), prompt 126 tokens per second |
| Speech out on the iPhone | 72.4 ms per frame (13.8 frames per second, real time is 12.5), GPU peak 1412.1 MB |

## Steps, in order

1. Reference run and golden set of one text exchange (done).
2. The language model in the engine, on the Mac: the short convolution layer (done for layer 0, 2026-11-25: largest difference 2.26e-6), the two kinds of attention (done for layers 2 and 4, 2026-11-25: 2.86e-6 and 4.53e-6), and the output scores (done, 2026-11-25: all 24 layers, scores within 5.15e-5, best token "Paris"). Check each layer against `golden/text`.
3. The word-by-word loop with greedy choice and the memory of earlier tokens (done on the Mac, 2026-11-26: the 24-token answer of a 353-token prompt matches PyTorch, scores within 6.72e-5), then 4-bit weights with one float16 scale per 32 values (measured in Python, 2026-11-26: 972.2 MB, mean KL 0.2154 against 0.8778 with one scale per row, both answers still correct). The packed linear kernel of engine-core reads this format (2026-11-26: within 5.72e-6 of PyTorch on two weights of layer 0). The 24 layers at 4 bits (826.3 MB) give the PyTorch answer of the same rounded weights word by word (2026-12-01, scores within 5.52e-5). The token table at 4 bits too (2026-12-01): the whole language model is 973.8 MB on the GPU, the 30-token answer matches PyTorch with scores within 3.34e-5. On the Mac a word takes about 160 ms at 4 bits and 92 ms in float32. On the iPhone (2026-12-01): the same 30-token answer as PyTorch (scores within 3.91e-5), 206.5 ms per word (4.8 words per second), the 353-token prompt in 3.67 s, GPU peak 1230.4 MB. Measure passes per second on the iPhone.
4. Fast matrix-vector kernels (done, 2026-12-01). The profile of one word on the iPhone showed 98.4% of a word in the packed matrix layers at 3.99 GB/s. A kernel for one row reads 27.46 GB/s (58.2% of the copy speed): a word takes 50.3 ms, 19.9 words per second, past the 12.5 passes per second of real-time speech.
5. Speech in: the audio encoder and its projector, with a golden set of one spoken question (golden set done, 2026-12-01: `golden/speech`, the spoken question gives "Paris" as the typed one; 43 audio tokens for 3.38 s; 115.3M parameters in the downsampler, 17 encoder layers and the projector). In the engine on the Mac (2026-12-01): the features (5.19e-5), the downsampler (2.21e-6) and the 17 encoder layers with the final norm (1.91e-5). The projector (1.07e-6), and the spoken question through the float32 language model: "Paris", first scores within 9.25e-5. On the iPhone (2026-12-01): the speech input at 8 bits (132.4 MB) and the 4-bit language model answer the spoken question with "Paris", first scores within 5.63e-5; the speech input takes 671 ms for 3.38 s of speech, GPU peak 1389.8 MB.
6. Speech out: the depth decoder and the codec decoder, with a golden set of one spoken answer (golden set done, 2026-12-01: `golden/speech_out`, 30 frames, 2.40 s; 207.0M parameters in the depth decoder, the codebook embedding and the codec). The depth decoder in the engine on the Mac (2026-12-01): the 3 passes of the first frame within 4.39e-5. The frame loop with the float32 language model (2026-12-01): the 30 frames of PyTorch, code for code. The codec on the Mac (2026-12-01): the 57600 samples of the waveform within 2.32e-6. One call from the prompt to the waveform on the Mac (2026-12-01): the engine's own 30 frames give the PyTorch waveform within 2.32e-6; 241.6 ms per frame in float32 against the 80 ms of real time. 8-bit speech output weights on the Mac (2026-12-01): 399.1 MB, with the 4-bit language model the 32 frames of the rounded PyTorch model, waveform within 1.89e-6, 77.7 ms per frame on the Mac. The codebook embedding at 8 bits, added on the GPU (2026-12-01): `speech_out_q8` is 253.5 MB, the same 32 frames. The code tables at 8 bits (2026-12-01): `speech_out_q8` is 180.7 MB, and the weight files of a voice exchange are 1286.9 MB. On the iPhone (2026-12-01): `engine.answerAudio` speaks the 34 frames of PyTorch, waveform within 1.26e-5, 72.4 ms per frame (real time needs 80 ms), prompt 1086 ms, codec 254 ms for 2.72 s, GPU peak 1412.1 MB. Random codebook orders and a player on the developer page (2026-12-01): the sentence ends after 32 frames in Mac Chrome, 78.1 ms per frame; on the iPhone 78.8 ms per frame, and the user heard the right sentence. Left: step 7.
7. The voice page on the site, and "Talk 20" on the iPhone, like "Make 20" of SD-Turbo. The tokenizer and the chat template in the engine (2026-12-01, on the Mac): the ids of the official tokenizer for 19 texts and 4 chat prompts. The tokenizer in the browser (2026-12-01): on the iPhone a typed sentence of no golden set is spoken, 74.3 ms per frame, and it sounds right. The codec in chunks (2026-12-01, Mac native): the same waveform as the whole decode. Playback while the frames are made (2026-12-01, Mac Chrome): first sound 719 ms after the call, no silences in 7.2 s. Left: the same on the iPhone, the microphone, the spoken exchange.
8. Images and video in, last.

## Open questions


- Whether the official ONNX export runs a text exchange in Safari on the iPhone. Not measured.
- The size of the codec decoder alone. The codec file also holds its encoder.
