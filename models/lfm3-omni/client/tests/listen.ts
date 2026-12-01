// The sizes of the speech output, and an audio player of a spoken answer, for TestContext.show. The person taps play: Safari plays sound only after a tap.

import { wavBlob } from '../wav.ts';

// The rate of the codec output, its samples per speech frame, and the frames of one second of real-time speech.
export const OUTPUT_RATE = 24_000;
export const SAMPLES_PER_FRAME = 1920;
export const FRAMES_PER_SECOND = OUTPUT_RATE / SAMPLES_PER_FRAME;

// A player of `waveform` at OUTPUT_RATE.
export function audioPlayer(waveform: Float32Array): HTMLAudioElement {
    const player = document.createElement('audio');
    player.controls = true;
    player.src = URL.createObjectURL(wavBlob(waveform, OUTPUT_RATE));
    return player;
}
