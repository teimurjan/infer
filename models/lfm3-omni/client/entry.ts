// The dictionary entry of LFM3-Omni, for the site.
// The times are from the random-speech run on the iPhone (models/lfm3-omni/PROGRESS.md, 2026-12-01).

import type { Entry } from '@infer/browser/entry';
import { urls } from './urls.ts';
import { CACHE_FOLDER, LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from './weights.ts';

export const entry: Entry = {
    id: 'lfm3-omni',
    letter: 'L',
    pos: 'n. text → speech',
    definition: 'a model of 2.2 billion parameters for text and speech. Here it speaks the text you type, in a 24 kHz voice, and the sound starts before the answer is done.',
    etymology: 'from LFM3-Omni-2B by Liquid AI, under the LFM Open License v1.0.',
    parts: [
        { name: 'tokenizer', does: 'turns the text into token ids, with the chat template', file: null, note: '5.7 MB' },
        { name: 'language model, 4-bit', does: 'reads the prompt, then makes one hidden state per frame of sound', file: LAYERS_FILE },
        { name: 'token table, 4-bit', does: 'gives the row of each token id', file: TABLE_FILE },
        { name: 'speech out, 8-bit', does: 'picks the 12 codes of each frame and turns them into sound', file: SPEECH_OUT_FILE },
    ],
    measured: {
        device: 'iPhone 16 Pro Max',
        browser: 'Safari 27.2',
        date: '2026-12-01',
        seconds: [
            { part: 'prompt', seconds: 1.12 },
            { part: 'speech frames for 2.56 s of sound', seconds: 2.38 },
            { part: 'codec', seconds: 0.13 },
        ],
        source: 'random-speech test through the harness, runs/20261201162538-lfm3-omni-dev-test-random-speech-yxyw.jsonl',
    },
    input: { label: 'Text to speak', example: 'The capital of France is Paris.' },
    benchmark: false,
    cache: CACHE_FOLDER,
    weightUrl: urls.weight,
};
