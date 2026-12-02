// One spoken answer with the files of the phone: random codebook orders, as the model speaks in real use, and the codec
// in chunks, so `onChunk` gets the sound while the next frames are made. The tests and the entry page use it.

import type { Engine, SpokenAnswer } from '../engine/pkg/lfm3_engine.js';
import { randomOrders } from './orders.ts';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from './weights.ts';

// The most frames of one answer: 16 s of speech.
export const MAX_FRAMES = 200;
// The codec decodes every 4 frames (0.32 s of sound). In Mac Chrome, 4 frames and their codec took about 240 ms, so each
// chunk is ready before the one before it has played. With 8 frames after the first 4, the first chunk ran out 181 ms early.
export const FIRST_CHUNK = 4;
export const CHUNK = 4;

// Speak `prompt` (ids that end with <|audio_start|>) with the loaded files of LAYERS_FILE, TABLE_FILE and SPEECH_OUT_FILE.
export function speak(engine: Engine, prompt: Uint32Array, onChunk: (samples: Float32Array) => void): Promise<SpokenAnswer> {
    // One order per sampled frame: the most frames and the end frame.
    const orders = randomOrders(MAX_FRAMES + 1);
    return engine.answerAudio(LAYERS_FILE, TABLE_FILE, SPEECH_OUT_FILE, prompt, orders, MAX_FRAMES, FIRST_CHUNK, CHUNK, onChunk) as Promise<SpokenAnswer>;
}
