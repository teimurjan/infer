// The entry page of LFM3-Omni: what it is, its contents, a text to speak, the run itself, and figure 1, the sound.

import { loadTokenizer, openSession, type Session, type TextTokenizer } from '@infer/lfm3-omni/client/engine';
import { entry } from '@infer/lfm3-omni/client/entry';
import { streamPlayer } from '@infer/lfm3-omni/client/playback';
import { speak } from '@infer/lfm3-omni/client/speak';
import { LAYERS_FILE, SPEECH_OUT_FILE, TABLE_FILE, loadWeights, openCache } from '@infer/lfm3-omni/client/weights';
import { citeList, citeMark, type Source } from '@infer/ui/components/cite';
import { h } from '@infer/ui/dom';
import { modelPanel } from '../../shell/model-panel.ts';
import { limitsSource } from '../../shell/notes.ts';
import { mountPage } from '../../shell/page.ts';
import { checkSupport } from '../../shell/support.ts';
import { explain } from './explain.ts';
import { runPanel } from './run-panel.ts';
import { soundPanel } from './sound-panel.ts';
import { speakPanel } from './speak-panel.ts';

// The weight files of a spoken answer, in load order.
const FILES = [LAYERS_FILE, TABLE_FILE, SPEECH_OUT_FILE];

// The sources of the numbers on this page.
const runSource: Source = { id: 'run', text: `${entry.measured.device}, ${entry.measured.browser}, ${entry.measured.date}, ${entry.measured.source}.` };
const sources = [runSource, limitsSource];

const notice = h('p', { class: 'ui-notice', hidden: true, role: 'status' });
const measured = entry.measured.seconds.map(item => `${item.part} ${item.seconds.toFixed(2)} s`).join(', ');
const { main } = mountPage({ title: entry.id, guide: entry.id, entry: entry.id },
    h('section', { class: 'site-open' },
        h('h1', { class: 'ui-headword ui-headword-entry' }, entry.id),
        h('p', { class: 'ui-pron' }, h('span', { class: 'ui-pos' }, entry.pos)),
        h('ol', { class: 'ui-senses' },
            h('li', { class: 'ui-sense' }, h('span', { class: 'ui-sense-n' }, '1'), h('span', {}, entry.definition)),
            h('li', { class: 'ui-sense' }, h('span', { class: 'ui-sense-n' }, '2'), h('span', {}, `on ${entry.measured.device}: ${measured}.`, citeMark(runSource, 1)))),
        h('p', { class: 'ui-small ui-muted' }, `[${entry.etymology}]`)),
    notice,
);

// The page shows its parts at once. The GPU check only decides whether "speak" can work.
const folder = await openCache();
const model = modelPanel(entry, folder, 'answer');
const use = speakPanel();
const run = runPanel();
const sound = soundPanel();
main.append(
    h('div', { class: 'site-entry-page' }, h('div', { class: 'ui-stack', style: 'gap: var(--s-6)' }, model.element, use.element, run.element), h('div', { class: 'ui-stack', style: 'gap: var(--s-6)' }, sound.element, explain(limitsSource, 2))),
    h('footer', { class: 'site-foot' }, h('div', { class: 'ui-stack' }, h('h2', { class: 'ui-section-label' }, 'sources'), citeList(sources))),
);

const support = await checkSupport();
if (!support.ok) {
    notice.textContent = support.reason;
    notice.hidden = false;
    use.setEnabled(false, support.reason);
} else {
    // The engine opens at the first answer, so a visit that only reads the page never takes the GPU. The weights stay
    // on the GPU after the first answer, so the next one starts at once.
    let session: Promise<Session> | null = null;
    let tokenizer: Promise<TextTokenizer> | null = null;
    let loaded = false;

    // Speak one text, with every step on the run section and the sound on figure 1.
    const speakText = async (text: string): Promise<void> => {
        // Inside the tap, before any await: Safari lets the sound play only from there.
        const player = streamPlayer();
        use.setEnabled(false, 'Speaking.');
        run.begin();
        session ??= openSession();
        tokenizer ??= loadTokenizer();
        const { engine } = await session;
        const stopWatch = run.watch(engine);
        try {
            const prompt = (await tokenizer).speechPrompt(text);
            run.tokens(prompt.length);
            if (!loaded) {
                const started = performance.now();
                for (const file of FILES) {
                    await loadWeights(engine, folder, file, progress => run.load(file, progress.from, progress.received, progress.length));
                }
                loaded = true;
                run.loaded((performance.now() - started) / 1000);
            } else {
                run.loaded(null);
            }
            sound.begin(text);
            const started = performance.now();
            player.begin();
            let soundSamples = 0;
            const spoken = await speak(engine, prompt, samples => {
                if (soundSamples === 0) run.firstSound(performance.now() - started);
                player.push(samples);
                sound.push(samples);
                soundSamples += samples.length;
                run.sound(soundSamples / 24_000);
            });
            // The player may still hold the last chunks, waiting for a lead: the answer is done, so they play now.
            player.finish();
            const firstSoundMs = player.report().firstChunkMs;
            run.finish(spoken, firstSoundMs);
            sound.finish(spoken.waveform, (performance.now() - started) / 1000);
            use.setEnabled(true, 'Done. Change the text for a new answer.');
        } catch (error) {
            const message = error instanceof Error ? error.message : String(error);
            run.fail(message);
            // Free what the failed answer left, so the next try loads again from an empty GPU.
            engine.freeWeights();
            loaded = false;
            use.setEnabled(true, `The run failed: ${message}. Try again.`);
        } finally {
            stopWatch();
        }
    };
    use.onSpeak(text => void speakText(text));

    // A text from the home page arrives after "#prompt=". It waits for a tap, because Safari plays sound only after one.
    const sent = new URLSearchParams(location.hash.slice(1)).get('prompt');
    if (sent) use.fill(sent);
    model.ready.then(() => use.setEnabled(true, sent ? 'Ready. Tap speak to hear it.' : 'Ready.'), () => use.setEnabled(false, 'The weights are not on this device.'));
}
