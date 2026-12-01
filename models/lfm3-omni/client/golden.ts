// The golden sets of a word-by-word answer, from python/dump_loop_golden.py.

import { fetchBytes } from '@infer/browser/fetch';
import { readTensor } from '@infer/browser/safetensors';
import { urls } from './urls.ts';

// The prompt ids, the greedy answer ids, and the scores of every step: [steps][vocabulary].
export type LoopGolden = { prompt: Uint32Array; answer: Uint32Array; scores: Float32Array; vocabulary: number };

// Read the golden set `set`, for example "loop_q4".
export async function readLoopGolden(set: string): Promise<LoopGolden> {
    const [prompt, answer, scores] = await Promise.all(['prompt_ids', 'answer_ids', 'step_scores'].map(async name => {
        const path = `${set}/${name}.safetensors`;
        return readTensor(await fetchBytes(urls.golden(path)), path);
    }));
    return { prompt: Uint32Array.from(prompt.values), answer: Uint32Array.from(answer.values), scores: scores.values, vocabulary: scores.shape[1] };
}
