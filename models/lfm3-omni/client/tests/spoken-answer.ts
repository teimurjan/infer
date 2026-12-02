// The spoken answer test: the prompt of the golden set goes through the 4-bit language model, the depth decoder and the
// codec with the 8-bit speech output, in the codebook orders of PyTorch. The codes of every frame and the waveform must
// match PyTorch with the same rounded weights. The page shows a player of the answer.

import type { TestCase } from '@infer/browser/test-suite';
import type { SpokenAnswer } from '../../engine/pkg/lfm3_engine.js';
import { readSpokenGolden } from '../golden.ts';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from '../weights.ts';
import { CODEBOOKS } from '../orders.ts';
import { FRAMES_PER_SECOND, OUTPUT_RATE, audioPlayer } from './listen.ts';
import { MB, loadModel } from './load.ts';
import { CHUNK, FIRST_CHUNK } from '../speak.ts';
import { session } from './session.ts';

// The largest waveform difference that passes, the same as engine/tests/speech_out.rs.
const WAVEFORM_TOLERANCE = 1e-3;
// The golden set of the weights of the page: the speech output at 8 bits, the language model at 4 bits.
const GOLDEN_SET = 'speech_out_q8_q4';
// The most frames, as in python/dump_speech_out_golden.py.
const MAX_FRAMES = 64;

// The largest difference of two arrays, or Infinity if their lengths differ.
const largestDifference = (actual: Float32Array, expected: Float32Array): number =>
    actual.length === expected.length ? actual.reduce((largest, value, index) => Math.max(largest, Math.abs(value - (expected[index] ?? Number.NaN))), 0) : Number.POSITIVE_INFINITY;

export const spokenAnswerTest: TestCase = {
    id: 'spoken-answer',
    title: 'Spoken answer',
    description: `Streams ${LAYERS_FILE}, ${TABLE_FILE} and ${SPEECH_OUT_FILE}, speaks the answer of golden/${GOLDEN_SET}, and compares the codes and the waveform with PyTorch.`,
    async run({ say, metric, show }) {
        const { engine, wasmMemory } = await session();
        try {
            await loadModel(engine, say, [SPEECH_OUT_FILE]);
            const golden = await readSpokenGolden(GOLDEN_SET);
            say(`prompt: ${golden.prompt.length} tokens; PyTorch: ${golden.codes.length / CODEBOOKS} frames`);
            // Start the longest submit from zero, so the line below is the one of this answer.
            engine.takeLongestSubmit();
            // The codec runs in chunks, so the waveform also checks the stream against the whole decode of PyTorch.
            const spoken = (await engine.answerAudio(LAYERS_FILE, TABLE_FILE, SPEECH_OUT_FILE, golden.prompt, golden.orders, MAX_FRAMES, FIRST_CHUNK, CHUNK, () => {})) as SpokenAnswer;
            const codes = spoken.codes;
            const frames = codes.length / CODEBOOKS;
            const sameCodes = codes.length === golden.codes.length && codes.every((code, index) => code === golden.codes[index]);
            const largest = largestDifference(spoken.waveform, golden.waveform);
            // Real time needs one frame per 80 ms. The end frame is the last of the frames that the timer saw.
            const frameMs = (spoken.framesSeconds * 1000) / (frames + 1);
            show(audioPlayer(spoken.waveform));
            say(`frames: ${frames}, ended: ${spoken.ended}; same codes as PyTorch: ${sameCodes}`);
            say(`waveform: ${spoken.waveform.length} samples (PyTorch ${golden.waveform.length}), ${(spoken.waveform.length / OUTPUT_RATE).toFixed(2)} s; largest difference from PyTorch ${largest.toExponential(3)}`);
            say(`prompt: ${(spoken.promptSeconds * 1000).toFixed(1)} ms; frames: ${(spoken.framesSeconds * 1000).toFixed(1)} ms, ${frameMs.toFixed(1)} ms per frame (real time: ${(1000 / FRAMES_PER_SECOND).toFixed(0)} ms); codec: ${(spoken.codecSeconds * 1000).toFixed(1)} ms in ${spoken.chunkSeconds.length} chunks; longest submit ${(engine.takeLongestSubmit() * 1000).toFixed(1)} ms`);
            say(`GPU: peak ${engine.peakBytes()} bytes, live ${engine.liveBytes()} bytes; WASM memory ${wasmMemory.buffer.byteLength} bytes`);
            metric('frame', frameMs, 'ms');
            metric('codec', spoken.codecSeconds * 1000, 'ms');
            metric('peak GPU', engine.peakBytes() / MB, 'MB');
            // NaN fails too, because NaN <= x is false.
            const passed = sameCodes && spoken.ended && largest <= WAVEFORM_TOLERANCE;
            return { passed, summary: `${sameCodes ? 'same codes' : 'other codes'}, waveform within ${largest.toExponential(2)}, ${frameMs.toFixed(0)} ms per frame` };
        } finally {
            engine.freeWeights();
        }
    },
};
