// The profile test: the time of each kernel in 10 words after the bread prompt, with GPU timestamps if the device has them.

import type { TestCase } from '@infer/browser/test-suite';
import type { Answer } from '../../engine/pkg/lfm3_engine.js';
import { readLoopGolden } from '../golden.ts';
import { LAYERS_FILE, TABLE_FILE } from '../weights.ts';
import { loadModel } from './load.ts';
import { session } from './session.ts';

// Words in the profile, the same as engine/tests/profile.rs.
const WORDS = 10;

export const profileTest: TestCase = {
    id: 'profile',
    title: 'Kernel profile of 10 words',
    description: `Answers the bread prompt with the 4-bit weights, and times every kernel of the first ${WORDS} words. The prompt runs without the profiler.`,
    async run({ say, metric }) {
        const { engine } = await session();
        try {
            await loadModel(engine, say);
            const golden = await readLoopGolden('loop_q4');
            const answer = (await engine.answer(LAYERS_FILE, TABLE_FILE, golden.prompt, WORDS, new Float32Array(0), true)) as Answer;
            // One line of the page per line of the table.
            for (const line of answer.profile.split('\n')) say(line);
            const words = answer.wordSeconds;
            const meanWord = words.reduce((sum, seconds) => sum + seconds, 0) / Math.max(words.length, 1);
            say(`${words.length} word runs with the profiler: mean ${(meanWord * 1000).toFixed(1)} ms`);
            metric('time per word with the profiler', meanWord * 1000, 'ms');
            const same = answer.ids.every((id, index) => id === golden.answer[index]);
            say(`the ${WORDS} words are the first ${WORDS} of PyTorch: ${same}`);
            return { passed: same && answer.profile.length > 0, summary: same ? 'profile table printed' : 'the words differ from PyTorch' };
        } finally {
            engine.freeWeights();
        }
    },
};
