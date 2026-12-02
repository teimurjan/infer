// Figure 1: the waveform of the last answer, drawn as its chunks arrive, a button to hear it again, and a save link.

import { wavBlob } from '@infer/lfm3-omni/client/wav';
import { button } from '@infer/ui/components/button';
import { h } from '@infer/ui/dom';

// The rate of the sound, and the seconds that the plate shows while the answer grows: the longest answer.
const RATE = 24_000;
const LONGEST_SECONDS = 16;
// The canvas size in pixels: one column per pixel.
const WIDTH = 1024;
const HEIGHT = 200;

export type SoundPanel = {
    element: HTMLElement;
    begin(text: string): void;
    // Draw the next chunk after the ones before.
    push(samples: Float32Array): void;
    // Draw the whole answer across the plate, and offer it to hear and save.
    finish(waveform: Float32Array, seconds: number): void;
};

export function soundPanel(): SoundPanel {
    const canvas = h('canvas', { width: WIDTH, height: HEIGHT, role: 'img', 'aria-label': 'No sound yet' });
    const empty = h('div', { class: 'site-plate-empty' }, 'fig. 1 is drawn here, on this device, while the voice speaks.');
    const caption = h('p', { class: 'site-caption' }, h('b', {}, 'fig. 1'), ' not spoken yet.');
    // The sound of the last answer. It has no controls of its own: the round grey bar of the browser does not fit the page.
    const player = new Audio();
    let link = '';
    const again = button('play again', { kind: 'ink', disabled: true, onClick: () => {
        player.currentTime = 0;
        void player.play();
    } });
    const save = button('save sound', { kind: 'ghost', disabled: true, onClick: () => {
        const anchor = h('a', { href: link, download: 'lfm3-omni.wav' });
        anchor.click();
    } });
    const element = h('figure', { class: 'site-figure' }, h('div', { class: 'site-plate site-plate-wide' }, canvas, empty),
        h('figcaption', { class: 'ui-stack', style: 'gap: var(--s-2)' }, caption, h('div', { class: 'ui-row', style: 'gap: var(--s-3)' }, again, save)));
    const context = canvas.getContext('2d');
    // The text of this answer, and the samples drawn so far.
    let spoken = '';
    let drawn = 0;

    // Draw the samples from `first` on, `samplesPerColumn` to a column, as a line from the lowest to the highest value.
    const draw = (samples: Float32Array, first: number, samplesPerColumn: number): void => {
        if (!context) return;
        context.fillStyle = getComputedStyle(element).color;
        for (let start = 0; start < samples.length; start += samplesPerColumn) {
            const part = samples.subarray(start, start + samplesPerColumn);
            const low = Math.min(...part);
            const high = Math.max(...part);
            const x = Math.floor((first + start) / samplesPerColumn);
            // The middle of the plate is silence, and a value of 1 reaches the edge.
            context.fillRect(x, HEIGHT / 2 - high * HEIGHT / 2, 1, Math.max(1, (high - low) * HEIGHT / 2));
        }
    };
    const clear = (): void => context?.clearRect(0, 0, WIDTH, HEIGHT);

    return {
        element,
        begin(text) {
            spoken = text;
            drawn = 0;
            clear();
            empty.hidden = true;
            player.pause();
            again.disabled = true;
            save.disabled = true;
            caption.replaceChildren(h('b', {}, 'fig. 1'), ` “${text}”, speaking.`);
        },
        push(samples) {
            draw(samples, drawn, Math.ceil((RATE * LONGEST_SECONDS) / WIDTH));
            drawn += samples.length;
        },
        finish(waveform, seconds) {
            clear();
            draw(waveform, 0, Math.max(1, Math.ceil(waveform.length / WIDTH)));
            canvas.setAttribute('aria-label', `The waveform of “${spoken}”`);
            if (link) URL.revokeObjectURL(link);
            link = URL.createObjectURL(wavBlob(waveform, RATE));
            player.src = link;
            again.disabled = false;
            save.disabled = false;
            caption.replaceChildren(h('b', {}, 'fig. 1'), ` “${spoken}”, ${(waveform.length / RATE).toFixed(2)} s of sound, made in ${seconds.toFixed(2)} s on this device.`);
        },
    };
}
