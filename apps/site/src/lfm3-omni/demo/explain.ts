// The usage notes of the entry: why the sound comes in chunks, and the limits that shape the run.

import { citeMark, type Source } from '@infer/ui/components/cite';
import { h } from '@infer/ui/dom';

export function explain(limits: Source, limitsNumber: number): HTMLElement {
    return h('section', { class: 'ui-section', 'aria-labelledby': 'how-label' },
        h('h2', { class: 'ui-section-label', id: 'how-label' }, 'usage'),
        h('p', { class: 'ui-small', style: 'max-width: var(--measure)' }, h('b', { class: 'ui-see' }, 'sound in chunks.'), ' The model makes 12.5 frames of sound per second of speech. Every 4 frames, the codec turns them into 0.32 s of sound, and the page plays it while the next frames are made. ', h('a', { class: 'ui-see', href: '#run-label' }, '→ this run')),
        h('p', { class: 'ui-small', style: 'max-width: var(--measure)' }, h('b', { class: 'ui-see' }, 'one tab.'), ' The language model at 4 bits and the speech parts at 8 bits stay on the GPU together, under the memory of one Safari tab.', citeMark(limits, limitsNumber)),
        h('p', { class: 'ui-small', style: 'max-width: var(--measure)' }, h('b', { class: 'ui-see' }, 'short GPU jobs.'), ' iOS resets the GPU when one job runs half a second, so the engine cuts the work into jobs under 0.25 s.', citeMark(limits, limitsNumber)),
    );
}
