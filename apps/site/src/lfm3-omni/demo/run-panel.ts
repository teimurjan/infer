// This run: four numbered lines (the tokenizer, the weights, the prompt, the speech), the load band of the current file,
// and the GPU memory against the tab limit.

import type { Engine, SpokenAnswer } from '@infer/lfm3-omni/client/engine';
import { meter } from '@infer/ui/components/meter';
import { progress } from '@infer/ui/components/progress';
import { steps } from '@infer/ui/components/steps';
import { h } from '@infer/ui/dom';
import { formatBytes, formatSeconds } from '@infer/ui/format';

// The tab limit of Safari on the iPhone 16 Pro Max (CLAUDE.md): JS, WASM and GPU memory share it.
const TAB_LIMIT_BYTES = 1920e6;
// The frames of one second of sound.
const FRAMES_PER_SECOND = 12.5;

const LINES = [
    { title: 'tokenizer', detail: 'turns the text into token ids' },
    { title: 'weights', detail: 'load into the GPU once, then stay' },
    { title: 'prompt', detail: 'the language model reads the ids' },
    { title: 'speech', detail: 'frames, codes and sound, 0.32 s at a time' },
];

export type RunPanel = {
    element: HTMLElement;
    begin(): void;
    tokens(count: number): void;
    load(file: string, from: string, received: number, length: number | null): void;
    loaded(seconds: number | null): void;
    // The first chunk of sound arrived `ms` after the engine call.
    firstSound(ms: number): void;
    // The sound so far.
    sound(seconds: number): void;
    finish(spoken: SpokenAnswer, firstSoundMs: number): void;
    fail(message: string): void;
    watch(engine: Engine): () => void;
};

export function runPanel(): RunPanel {
    const view = steps(LINES);
    const band = progress('weights');
    band.element.hidden = true;
    const memory = meter('GPU memory against the tab limit', TAB_LIMIT_BYTES);
    memory.set(0, `0 MB of ${formatBytes(TAB_LIMIT_BYTES)}`);
    const element = h('section', { class: 'ui-section', 'aria-labelledby': 'run-label' },
        h('h2', { class: 'ui-section-label', id: 'run-label' }, 'this run, on this device'),
        view.element, band.element, memory.element);
    // The line that runs now, so a failure marks the right one.
    let current = 0;
    const line = (index: number) => view.steps[index]!;
    return {
        element,
        begin() {
            view.steps.forEach((step, index) => step.set('pending', LINES[index]!.detail, ''));
            current = 0;
            line(0).set('active', 'loading the tokenizer');
        },
        tokens(count) {
            line(0).set('done', `${count} token ids`, '');
            current = 1;
            line(1).set('active', 'checking the GPU');
        },
        load(file, from, received, length) {
            band.element.hidden = false;
            band.setLabel(`${file} from ${from === 'cache' ? 'storage' : 'the network'}`);
            band.set(length ? received / length : null, length ? `${formatBytes(received)} of ${formatBytes(length)}` : formatBytes(received));
            line(1).set('active', `loading ${file}`);
        },
        loaded(seconds) {
            band.element.hidden = true;
            line(1).set('done', seconds === null ? 'already on the GPU' : 'on the GPU', seconds === null ? '' : formatSeconds(seconds));
            current = 2;
            line(2).set('active', 'running on the GPU');
        },
        firstSound(ms) {
            line(2).set('done', 'the language model read the ids', '');
            current = 3;
            line(3).set('active', `first sound after ${formatSeconds(ms / 1000)}`);
        },
        sound(seconds) {
            line(3).set('active', `${seconds.toFixed(2)} s of sound so far`);
        },
        finish(spoken, firstSoundMs) {
            const frames = spoken.codes.length / 12;
            line(2).set('done', 'the language model read the ids', formatSeconds(spoken.promptSeconds));
            const frameMs = (spoken.framesSeconds * 1000) / (frames + 1);
            line(3).set('done', `${(frames / FRAMES_PER_SECOND).toFixed(2)} s of sound, ${frameMs.toFixed(0)} ms per frame of 80, first sound after ${formatSeconds(firstSoundMs / 1000)}`, formatSeconds(spoken.framesSeconds + spoken.codecSeconds));
        },
        fail(message) {
            band.element.hidden = true;
            line(current).set('failed', message);
        },
        watch(engine) {
            let peak = 0;
            const timer = setInterval(() => {
                const live = engine.liveBytes();
                peak = Math.max(peak, live);
                memory.set(live, `${formatBytes(live)} now · ${formatBytes(peak)} peak · of ${formatBytes(TAB_LIMIT_BYTES)}`);
            }, 250);
            return () => clearInterval(timer);
        },
    };
}
