// The use of the entry: the text to speak, example sentences, and the speak button.

import { button } from '@infer/ui/components/button';
import { h } from '@infer/ui/dom';

// Sentences to try. The first one is the sentence of the golden set of the tests.
const EXAMPLES = [
    'The capital of France is Paris.',
    'Hello! This voice runs on the phone, in Safari.',
    'Every kernel of this model was written by hand.',
    'The weather is lovely today, so let us take a walk by the sea.',
];

// The longest text: a longer one would not fit in 16 s of speech.
const MAX_LENGTH = 200;

export type SpeakPanel = {
    element: HTMLElement;
    setEnabled(enabled: boolean, label?: string): void;
    // The handler runs inside the tap, so it can start the sound.
    onSpeak(handler: (text: string) => void): void;
    fill(text: string): void;
};

export function speakPanel(): SpeakPanel {
    const text = h('textarea', { class: 'ui-input', id: 'text', rows: 3, maxlength: MAX_LENGTH, spellcheck: 'false' }, EXAMPLES[0]!);
    const examples = h('div', { class: 'site-examples' }, ...EXAMPLES.map(sentence => h('button', { type: 'button', onclick: () => { text.value = sentence; } }, `→ ${sentence}`)));
    const speak = button('speak', { kind: 'primary', large: true, disabled: true });
    const hint = h('p', { class: 'ui-small', 'aria-live': 'polite' }, 'Store the weights first.');
    const element = h('section', { class: 'ui-section', 'aria-labelledby': 'use-label' },
        h('h2', { class: 'ui-section-label', id: 'use-label' }, 'use'),
        h('label', { class: 'ui-field', for: 'text' }, 'text to speak', text),
        examples,
        h('div', { class: 'ui-row', style: 'justify-content: end' }, speak),
        h('p', { class: 'ui-field-hint' }, 'The voice picks its 12 codes per frame in a random order, so each run sounds a little different.'),
        hint);

    const setEnabled = (enabled: boolean, label?: string): void => {
        speak.disabled = !enabled;
        if (label !== undefined) hint.textContent = label;
    };
    let handle: ((text: string) => void) | null = null;
    // An empty text stops here, with the reason next to the button.
    speak.addEventListener('click', () => {
        if (!text.value.trim()) {
            hint.textContent = 'Write a sentence first.';
            return;
        }
        handle?.(text.value.trim());
    });
    const onSpeak = (handler: (text: string) => void): void => {
        handle = handler;
    };
    const fill = (sentence: string): void => {
        text.value = sentence.slice(0, MAX_LENGTH);
    };
    return { element, setEnabled, onSpeak, fill };
}
