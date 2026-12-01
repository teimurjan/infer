// The random speech test: the prompt of the golden set is spoken with random codebook orders, as the model speaks in real
// use. The codes differ from PyTorch, whose orders were other random ones, so the test checks the form of the answer: the
// speech ends with an end frame, and the waveform has 1920 finite samples per frame. A person listens to the player.

import type { TestCase } from '@infer/browser/test-suite';
import type { SpokenAnswer } from '../../engine/pkg/lfm3_engine.js';
import { readSpokenGolden } from '../golden.ts';
import { CODEBOOKS, randomOrders } from '../orders.ts';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from '../weights.ts';
import { FRAMES_PER_SECOND, OUTPUT_RATE, SAMPLES_PER_FRAME, audioPlayer } from './listen.ts';
import { MB, loadModel } from './load.ts';
import { session } from './session.ts';

// The golden set of the prompt: the sentence of python/dump_speech_out_golden.py.
const GOLDEN_SET = 'speech_out_q8_q4';
// The most frames, as in python/dump_speech_out_golden.py: 5.12 s of speech.
const MAX_FRAMES = 64;

export const randomSpeechTest: TestCase = {
    id: 'random-speech',
    title: 'Speech in random orders',
    description: `Streams ${LAYERS_FILE}, ${TABLE_FILE} and ${SPEECH_OUT_FILE}, and speaks the sentence of golden/${GOLDEN_SET} with random codebook orders, to listen to.`,
    async run({ say, metric, show }) {
        const { engine, wasmMemory } = await session();
        say('GPU: open');
        try {
            await loadModel(engine, say, [SPEECH_OUT_FILE]);
            const golden = await readSpokenGolden(GOLDEN_SET);
            // One order per sampled frame: the most frames and the end frame.
            const orders = randomOrders(MAX_FRAMES + 1);
            say(`prompt: ${golden.prompt.length} tokens; first order: [${Array.from(orders.subarray(0, CODEBOOKS)).join(', ')}]`);
            // Start the longest submit from zero, so the line below is the one of this answer.
            engine.takeLongestSubmit();
            const spoken = (await engine.answerAudio(LAYERS_FILE, TABLE_FILE, SPEECH_OUT_FILE, golden.prompt, orders, MAX_FRAMES)) as SpokenAnswer;
            const frames = spoken.codes.length / CODEBOOKS;
            const finite = spoken.waveform.every(Number.isFinite);
            const sizeRight = spoken.waveform.length === frames * SAMPLES_PER_FRAME;
            const frameMs = (spoken.framesSeconds * 1000) / (frames + 1);
            show(audioPlayer(spoken.waveform));
            say(`frames: ${frames} (PyTorch with its orders: ${golden.codes.length / CODEBOOKS}), ended: ${spoken.ended}`);
            say(`waveform: ${spoken.waveform.length} samples, ${(spoken.waveform.length / OUTPUT_RATE).toFixed(2)} s; finite: ${finite}; largest value ${spoken.waveform.reduce((largest, value) => Math.max(largest, Math.abs(value)), 0).toFixed(4)}`);
            say(`prompt: ${(spoken.promptSeconds * 1000).toFixed(1)} ms; frames: ${(spoken.framesSeconds * 1000).toFixed(1)} ms, ${frameMs.toFixed(1)} ms per frame (real time: ${(1000 / FRAMES_PER_SECOND).toFixed(0)} ms); codec: ${(spoken.codecSeconds * 1000).toFixed(1)} ms; longest submit ${(engine.takeLongestSubmit() * 1000).toFixed(1)} ms`);
            say(`GPU: peak ${engine.peakBytes()} bytes, live ${engine.liveBytes()} bytes; WASM memory ${wasmMemory.buffer.byteLength} bytes`);
            metric('frame', frameMs, 'ms');
            metric('peak GPU', engine.peakBytes() / MB, 'MB');
            const passed = spoken.ended && frames > 0 && finite && sizeRight;
            return { passed, summary: `${frames} frames, ${spoken.ended ? 'ended' : 'did not end'}, ${frameMs.toFixed(0)} ms per frame; tap play to listen` };
        } finally {
            engine.freeWeights();
        }
    },
};
