// The random speech test: the prompt of the golden set is spoken with random codebook orders, as the model speaks in real
// use. The codes differ from PyTorch, whose orders were other random ones, so the test checks the form of the answer: the
// speech ends with an end frame, and the waveform has 1920 finite samples per frame. A person listens to the player.

import type { TestCase } from '@infer/browser/test-suite';
import { readSpokenGolden } from '../golden.ts';
import { CODEBOOKS } from '../orders.ts';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from '../weights.ts';
import { loadModel } from './load.ts';
import { session } from './session.ts';
import { speakAtRandom } from './speak.ts';

// The golden set of the prompt: the sentence of python/dump_speech_out_golden.py.
const GOLDEN_SET = 'speech_out_q8_q4';

export const randomSpeechTest: TestCase = {
    id: 'random-speech',
    title: 'Speech in random orders',
    description: `Streams ${LAYERS_FILE}, ${TABLE_FILE} and ${SPEECH_OUT_FILE}, and speaks the sentence of golden/${GOLDEN_SET} with random codebook orders, to listen to.`,
    async run(context) {
        const { engine } = await session();
        context.say('GPU: open');
        try {
            await loadModel(engine, context.say, [SPEECH_OUT_FILE]);
            const golden = await readSpokenGolden(GOLDEN_SET);
            context.say(`prompt: ${golden.prompt.length} tokens; PyTorch with its orders: ${golden.codes.length / CODEBOOKS} frames`);
            const spoken = await speakAtRandom(engine, golden.prompt, context);
            return { passed: spoken.wellFormed, summary: `${spoken.frames} frames, ${spoken.ended ? 'ended' : 'did not end'}, ${spoken.frameMs.toFixed(0)} ms per frame; tap play to listen` };
        } finally {
            engine.freeWeights();
        }
    },
};
