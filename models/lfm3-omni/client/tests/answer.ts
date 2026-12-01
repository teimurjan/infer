// The answer test: the 4-bit language model answers the bread prompt word by word, and every step must match PyTorch.

import type { TestCase } from '@infer/browser/test-suite';
import type { Answer } from '../../engine/pkg/lfm3_engine.js';
import { readLoopGolden } from '../golden.ts';
import { LAYERS_FILE, TABLE_FILE, loadWeights, openCache } from '../weights.ts';
import { session } from './session.ts';

// Bytes in one MB, as in PROGRESS.md.
const MB = 1e6;
// The largest score difference that passes, the same as engine/tests/generate.rs.
const SCORE_TOLERANCE = 1e-3;
// The golden set of the 4-bit weights.
const GOLDEN_SET = 'loop_q4';

export const answerTest: TestCase = {
    id: 'answer',
    title: 'Answer at 4 bits',
    description: `Streams ${LAYERS_FILE} and ${TABLE_FILE}, answers the 353-token bread prompt word by word, and compares every step with PyTorch (golden/${GOLDEN_SET}).`,
    async run({ say, metric }) {
        const { engine, wasmMemory } = await session();
        const folder = await openCache();
        say(folder ? 'cache: OPFS folder lfm3-omni/' : 'cache: off, this browser cannot write OPFS files from a page');
        try {
            for (const name of [LAYERS_FILE, TABLE_FILE]) {
                const result = await loadWeights(engine, folder, name, () => {});
                say(result.line);
                say(`${name}: from ${result.from}, ${result.received} bytes in ${result.seconds.toFixed(2)} s, ${(result.received / MB / result.seconds).toFixed(1)} MB/s`);
                if (result.cacheError) say(`${name}: the cache copy stopped: ${result.cacheError}`);
            }
            const golden = await readLoopGolden(GOLDEN_SET);
            // Start the longest submit from zero, so the line below is the one of the answer.
            engine.takeLongestSubmit();
            const answer = (await engine.answer(LAYERS_FILE, TABLE_FILE, golden.prompt, golden.answer.length, golden.scores)) as Answer;
            const ids = answer.ids;
            const same = ids.length === golden.answer.length && ids.every((id, index) => id === golden.answer[index]);
            const largest = answer.differences.reduce((most, value) => Math.max(most, value), 0);
            const words = answer.wordSeconds;
            const meanWord = words.reduce((sum, seconds) => sum + seconds, 0) / Math.max(words.length, 1);
            say(`prompt: ${golden.prompt.length} tokens in ${answer.promptSeconds.toFixed(2)} s`);
            say(`answer: ${ids.length} tokens; mean time per word ${(meanWord * 1000).toFixed(1)} ms (${(1 / meanWord).toFixed(1)} words per second); longest submit ${(engine.takeLongestSubmit() * 1000).toFixed(1)} ms`);
            say(`largest score difference of all steps: ${largest.toExponential(3)}`);
            say(`same answer as PyTorch: ${same}`);
            say(`GPU: peak ${engine.peakBytes()} bytes, live ${engine.liveBytes()} bytes; WASM memory ${wasmMemory.buffer.byteLength} bytes`);
            metric('time per word', meanWord * 1000, 'ms');
            metric('prompt', answer.promptSeconds, 's');
            metric('peak GPU', engine.peakBytes() / MB, 'MB');
            // NaN fails too, because NaN <= x is false.
            const passed = same && largest <= SCORE_TOLERANCE;
            return { passed, summary: `${same ? 'same answer' : 'another answer'}, largest score difference ${largest.toExponential(2)}, ${(meanWord * 1000).toFixed(1)} ms per word` };
        } finally {
            engine.freeWeights();
        }
    },
};
