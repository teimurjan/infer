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

// One spoken question of python/dump_speech_golden.py: the recording at 16 kHz, the prompt ids with one <|audio|> token per
// audio row, the greedy answer ids, and the scores of the first answer token.
export type SpeechGolden = { waveform: Float32Array; prompt: Uint32Array; answer: Uint32Array; firstScores: Float32Array };

// Read the golden set `set`, for example "speech_q8_q4".
export async function readSpeechGolden(set: string): Promise<SpeechGolden> {
    const [waveform, prompt, answer, scores] = await Promise.all(['waveform', 'prompt_ids', 'answer_ids', 'next_scores'].map(async name => {
        const path = `${set}/${name}.safetensors`;
        return readTensor(await fetchBytes(urls.golden(path)), path);
    }));
    return { waveform: waveform.values, prompt: Uint32Array.from(prompt.values), answer: Uint32Array.from(answer.values), firstScores: scores.values };
}

// One spoken answer of python/dump_speech_out_golden.py: the prompt ids with the <|audio_start|> that generate appends,
// the order of the 12 codebooks of each sampled frame (the end frame included), the 12 codes of each frame without the
// end frame, and the waveform at 24 kHz.
export type SpokenGolden = { prompt: Uint32Array; orders: Uint32Array; codes: Uint32Array; waveform: Float32Array };

// Read the golden set `set`, for example "speech_out_q8_q4".
export async function readSpokenGolden(set: string): Promise<SpokenGolden> {
    const [prompt, answer, orders, codes, waveform] = await Promise.all(['prompt_ids', 'answer_ids', 'frame_orders', 'frame_codes', 'waveform'].map(async name => {
        const path = `${set}/${name}.safetensors`;
        return readTensor(await fetchBytes(urls.golden(path)), path);
    }));
    // The first answer id is <|audio_start|>, the last token of the prompt that the frames follow.
    const audioStart = answer.values[0] ?? Number.NaN;
    return { prompt: Uint32Array.from([...prompt.values, audioStart]), orders: Uint32Array.from(orders.values), codes: Uint32Array.from(codes.values), waveform: waveform.values };
}

