// The speech test: the spoken question of the golden set goes through the speech input and the 4-bit language model,
// and the answer and the scores of the first answer token must match PyTorch with the same rounded weights.

import type { TestCase } from '@infer/browser/test-suite';
import type { Answer } from '../../engine/pkg/lfm3_engine.js';
import { readSpeechGolden } from '../golden.ts';
import { LAYERS_FILE, SPEECH_FILE, TABLE_FILE } from '../weights.ts';
import { MB, loadModel } from './load.ts';
import { session } from './session.ts';

// The largest score difference that passes, the same as engine/tests/speech_in.rs.
const SCORE_TOLERANCE = 1e-3;
// The golden set of the weights of the page: the speech input at 8 bits, the language model at 4 bits.
const GOLDEN_SET = 'speech_q8_q4';
// The longest answer, as in python/dump_speech_golden.py.
const MAX_NEW_TOKENS = 16;

export const speechTest: TestCase = {
    id: 'speech',
    title: 'Spoken question',
    description: `Streams ${LAYERS_FILE}, ${TABLE_FILE} and ${SPEECH_FILE}, answers the spoken question of golden/${GOLDEN_SET}, and compares the answer and the first scores with PyTorch.`,
    async run({ say, metric }) {
        const { engine, wasmMemory } = await session();
        try {
            await loadModel(engine, say, [SPEECH_FILE]);
            const golden = await readSpeechGolden(GOLDEN_SET);
            say(`recording: ${golden.waveform.length} samples, ${(golden.waveform.length / 16000).toFixed(2)} s; prompt: ${golden.prompt.length} tokens`);
            // Start the longest submit from zero, so the line below is the one of this answer.
            engine.takeLongestSubmit();
            const answer = (await engine.answerSpeech(LAYERS_FILE, TABLE_FILE, SPEECH_FILE, golden.waveform, golden.prompt, MAX_NEW_TOKENS, golden.firstScores)) as Answer;
            const ids = answer.ids;
            const same = ids.length === golden.answer.length && ids.every((id, index) => id === golden.answer[index]);
            const largest = answer.differences[0] ?? Number.NaN;
            say(`features: ${(answer.featuresSeconds * 1000).toFixed(1)} ms on the CPU; speech input: ${(answer.speechSeconds * 1000).toFixed(1)} ms on the GPU`);
            say(`prompt: ${(answer.promptSeconds * 1000).toFixed(1)} ms; answer: ${ids.length} tokens [${Array.from(ids).join(', ')}]; longest submit ${(engine.takeLongestSubmit() * 1000).toFixed(1)} ms`);
            say(`first scores: largest difference from PyTorch ${largest.toExponential(3)}`);
            say(`same answer as PyTorch: ${same}`);
            say(`GPU: peak ${engine.peakBytes()} bytes, live ${engine.liveBytes()} bytes; WASM memory ${wasmMemory.buffer.byteLength} bytes`);
            metric('speech input', answer.speechSeconds * 1000, 'ms');
            metric('features', answer.featuresSeconds * 1000, 'ms');
            metric('peak GPU', engine.peakBytes() / MB, 'MB');
            // NaN fails too, because NaN <= x is false.
            const passed = same && largest <= SCORE_TOLERANCE;
            return { passed, summary: `${same ? 'same answer' : 'another answer'}, first scores within ${largest.toExponential(2)}, speech input ${(answer.speechSeconds * 1000).toFixed(0)} ms` };
        } finally {
            engine.freeWeights();
        }
    },
};
