// Speak a prompt with random codebook orders, show a player, and print the lines of the answer. The speech tests share it.

import type { TestContext } from '@infer/browser/test-suite';
import type { Engine, SpokenAnswer } from '../../engine/pkg/lfm3_engine.js';
import { CODEBOOKS, randomOrders } from '../orders.ts';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE } from '../weights.ts';
import { FRAMES_PER_SECOND, OUTPUT_RATE, SAMPLES_PER_FRAME, audioPlayer } from './listen.ts';
import { MB } from './load.ts';

// The most frames of one answer: 5.12 s of speech, as python/dump_speech_out_golden.py.
export const MAX_FRAMES = 64;

// What a spoken answer gave: its frames, and whether it has the form of a finished answer.
export type Spoken = { frames: number; ended: boolean; wellFormed: boolean; frameMs: number };

// Speak `prompt` (ids that end with <|audio_start|>) with the loaded files, in random orders.
export async function speakAtRandom(engine: Engine, prompt: Uint32Array, { say, metric, show }: TestContext): Promise<Spoken> {
    // One order per sampled frame: the most frames and the end frame.
    const orders = randomOrders(MAX_FRAMES + 1);
    // Start the longest submit from zero, so the line below is the one of this answer.
    engine.takeLongestSubmit();
    const spoken = (await engine.answerAudio(LAYERS_FILE, TABLE_FILE, SPEECH_OUT_FILE, prompt, orders, MAX_FRAMES)) as SpokenAnswer;
    const frames = spoken.codes.length / CODEBOOKS;
    // The frame time counts the end frame too.
    const frameMs = (spoken.framesSeconds * 1000) / (frames + 1);
    const finite = spoken.waveform.every(Number.isFinite);
    show(audioPlayer(spoken.waveform));
    say(`frames: ${frames}, ended: ${spoken.ended}; waveform: ${spoken.waveform.length} samples, ${(spoken.waveform.length / OUTPUT_RATE).toFixed(2)} s, finite: ${finite}`);
    say(`prompt: ${(spoken.promptSeconds * 1000).toFixed(1)} ms; frames: ${(spoken.framesSeconds * 1000).toFixed(1)} ms, ${frameMs.toFixed(1)} ms per frame (real time: ${(1000 / FRAMES_PER_SECOND).toFixed(0)} ms); codec: ${(spoken.codecSeconds * 1000).toFixed(1)} ms; longest submit ${(engine.takeLongestSubmit() * 1000).toFixed(1)} ms`);
    say(`GPU: peak ${engine.peakBytes()} bytes, live ${engine.liveBytes()} bytes`);
    metric('frame', frameMs, 'ms');
    metric('peak GPU', engine.peakBytes() / MB, 'MB');
    const wellFormed = spoken.ended && frames > 0 && finite && spoken.waveform.length === frames * SAMPLES_PER_FRAME;
    return { frames, ended: spoken.ended, wellFormed, frameMs };
}
