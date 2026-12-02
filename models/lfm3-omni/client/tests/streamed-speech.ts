// The streamed speech test: a typed sentence is spoken in random orders, and the page plays the chunks of sound while the
// engine makes the next ones. It measures when the first sound starts and the pauses of the player, which waits for a
// lead when the sound runs out (client/playback.ts), by the clock of the page. A tap on run makes the sound play; a
// harness run has no tap, so it only measures.

import type { TestCase } from '@infer/browser/test-suite';
import { loadTokenizer } from '../engine.ts';
import { streamPlayer } from '../playback.ts';
import { SPEECH_OUT_FILE } from '../weights.ts';
import { loadModel } from './load.ts';
import { session } from './session.ts';
import { CHUNK, FIRST_CHUNK } from '../speak.ts';
import { speakAtRandom } from './speak.ts';

// A sentence of no golden set, long enough for several chunks.
const SENTENCE = 'Hello! This voice runs on the phone, in Safari, and it starts to speak before the whole answer is ready.';

export const streamedSpeechTest: TestCase = {
    id: 'streamed-speech',
    title: 'Streamed speech',
    description: `Speaks "${SENTENCE}" and plays the chunks of sound while the next are made (the first ${FIRST_CHUNK} frames, then every ${CHUNK}), and counts the pauses of the player.`,
    async run(context) {
        // Before any await: Safari lets the audio play only from inside the tap.
        const player = streamPlayer();
        const { say, metric } = context;
        const { engine } = await session();
        try {
            const tokenizer = await loadTokenizer();
            const prompt = tokenizer.speechPrompt(SENTENCE);
            tokenizer.free();
            say(`sentence: ${prompt.length} ids`);
            await loadModel(engine, say, [SPEECH_OUT_FILE]);
            player.begin();
            const spoken = await speakAtRandom(engine, prompt, context, samples => player.push(samples));
            player.finish();
            const report = player.report();
            const soundSeconds = spoken.frames / 12.5;
            say(`first sound ${report.firstChunkMs.toFixed(0)} ms after the call; ${report.chunks} chunks; pauses: ${report.gaps}, ${report.gapMs.toFixed(0)} ms in all; audio: ${report.audio}`);
            metric('first sound', report.firstChunkMs, 'ms');
            metric('pauses', report.gapMs, 'ms');
            // Streamed: the first chunk came before the last one, so the sound could start before the answer was done.
            const streamed = report.chunks > 1;
            const passed = spoken.wellFormed && streamed;
            return { passed, summary: `first sound after ${report.firstChunkMs.toFixed(0)} ms, ${soundSeconds.toFixed(2)} s of speech, ${report.gaps} pauses (${report.gapMs.toFixed(0)} ms)` };
        } finally {
            engine.freeWeights();
        }
    },
};
