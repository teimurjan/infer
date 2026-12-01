// The typed speech test: the tokenizer of the page writes the prompt of speech synthesis. For the sentence of the golden
// set, its ids must be the PyTorch prompt. Then a new sentence, which no golden set has, is spoken in random orders, to
// listen to.

import type { TestCase } from '@infer/browser/test-suite';
import { loadTokenizer } from '../engine.ts';
import { readSpokenGolden } from '../golden.ts';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from '../weights.ts';
import { loadModel } from './load.ts';
import { session } from './session.ts';
import { speakAtRandom } from './speak.ts';

// The golden set and its sentence (python/dump_speech_out_golden.py).
const GOLDEN_SET = 'speech_out_q8_q4';
const GOLDEN_SENTENCE = 'The capital of France is Paris.';
// A sentence of no golden set, typed by the page.
const NEW_SENTENCE = 'Hello! This voice runs on the phone, in Safari.';

export const typedSpeechTest: TestCase = {
    id: 'typed-speech',
    title: 'Typed sentence',
    description: `Loads the tokenizer, checks its prompt of the golden sentence against golden/${GOLDEN_SET}, then speaks "${NEW_SENTENCE}" with ${LAYERS_FILE}, ${TABLE_FILE} and ${SPEECH_OUT_FILE}, to listen to.`,
    async run(context) {
        const { say } = context;
        const { engine, wasmMemory } = await session();
        try {
            const started = performance.now();
            const tokenizer = await loadTokenizer();
            // WASM memory grows for the tables of the tokenizer and does not shrink again, and it counts in the memory of the tab.
            say(`tokenizer: loaded in ${(performance.now() - started).toFixed(0)} ms; WASM memory ${wasmMemory.buffer.byteLength} bytes`);
            const golden = await readSpokenGolden(GOLDEN_SET);
            const goldenPrompt = tokenizer.speechPrompt(GOLDEN_SENTENCE);
            const samePrompt = goldenPrompt.length === golden.prompt.length && goldenPrompt.every((id, index) => id === golden.prompt[index]);
            say(`golden sentence: ${goldenPrompt.length} ids; same as PyTorch: ${samePrompt}`);
            const prompt = tokenizer.speechPrompt(NEW_SENTENCE);
            say(`new sentence ${JSON.stringify(NEW_SENTENCE)}: ${prompt.length} ids`);
            tokenizer.free();
            await loadModel(engine, say, [SPEECH_OUT_FILE]);
            const spoken = await speakAtRandom(engine, prompt, context);
            const passed = samePrompt && spoken.wellFormed;
            return { passed, summary: `${samePrompt ? 'same prompt as PyTorch' : 'another prompt'}, ${spoken.frames} frames, ${spoken.ended ? 'ended' : 'did not end'}; tap play to listen` };
        } finally {
            engine.freeWeights();
        }
    },
};
