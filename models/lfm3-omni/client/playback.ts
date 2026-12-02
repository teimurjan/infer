// Plays chunks of 24 kHz samples one after the other with Web Audio, while the engine makes the next ones.
// When the engine is slower than the sound, a chunk arrives after the sound before it ended. Playing it at once would
// leave a short silence after every chunk. So the player waits instead: after the sound runs out, it holds the chunks
// until it has a lead of LEAD_SECONDS of sound, then plays them back to back, and doubles the lead for the next time.
// One pause then covers many chunks. The decisions use the clock of the page, so the counts also work when the browser
// keeps the audio off (Safari plays sound only after a tap).

// The rate of the codec output.
const OUTPUT_RATE = 24_000;
// Seconds between a start and its sound, so the first chunk of a start is not late.
const START_DELAY = 0.05;
// The lead after the first time the sound runs out. The first start needs no lead: it plays the first chunk at once.
const LEAD_SECONDS = 1;

// What the playback measured, in ms from begin(): the first sound, the chunks, and the pauses after the first start.
export type PlaybackReport = { firstChunkMs: number; chunks: number; gaps: number; gapMs: number; audio: AudioContextState };

export type StreamPlayer = {
    // Start the clock, just before the engine call.
    begin(): void;
    // Play `samples` after the samples before them, at once or after a pause.
    push(samples: Float32Array): void;
    // The engine is done: play what the player still holds.
    finish(): void;
    report(): PlaybackReport;
};

// A player. Make it at the start of a tap handler, before any await, so Safari lets it play.
export function streamPlayer(): StreamPlayer {
    const context = new AudioContext();
    // A context made outside a tap starts suspended. resume() inside the tap lets it play.
    void context.resume();
    let begun = 0;
    let firstChunkMs = Number.NaN;
    let chunks = 0;
    // Playing: the page clock (ms) when the scheduled sound ends, and the audio clock (s) where the next chunk starts.
    let playing = false;
    let soundEnd = 0;
    let nextStart = 0;
    // Waiting: the chunks held back, their seconds, the lead to wait for, and when the silence began.
    let held: Float32Array[] = [];
    let heldSeconds = 0;
    let lead = 0;
    let silenceFrom = Number.NaN;
    let gaps = 0;
    let gapMs = 0;

    // Play one chunk at the audio time `start`, and give the time where the next one starts.
    const schedule = (samples: Float32Array, start: number): number => {
        if (samples.length === 0) return start;
        const buffer = context.createBuffer(1, samples.length, OUTPUT_RATE);
        buffer.copyToChannel(new Float32Array(samples), 0);
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        source.start(start);
        return start + buffer.duration;
    };
    // Play every held chunk from now on, back to back.
    const release = (now: number): void => {
        if (held.length === 0) return;
        if (Number.isNaN(firstChunkMs)) {
            firstChunkMs = now - begun;
        } else {
            gaps += 1;
            gapMs += now - silenceFrom;
        }
        nextStart = context.currentTime + START_DELAY;
        for (const samples of held) nextStart = schedule(samples, nextStart);
        soundEnd = now + heldSeconds * 1000;
        held = [];
        heldSeconds = 0;
        playing = true;
    };

    return {
        begin() {
            begun = performance.now();
        },
        push(samples) {
            const now = performance.now();
            const seconds = samples.length / OUTPUT_RATE;
            chunks += 1;
            if (playing && now < soundEnd) {
                // The sound before is still playing: this chunk follows it without a gap.
                nextStart = schedule(samples, Math.max(nextStart, context.currentTime + START_DELAY));
                soundEnd += seconds * 1000;
                return;
            }
            if (playing) {
                // The sound ran out before this chunk: wait for a lead, and make the next lead longer.
                playing = false;
                silenceFrom = soundEnd;
                lead = lead === 0 ? LEAD_SECONDS : lead * 2;
            }
            held.push(samples);
            heldSeconds += seconds;
            if (heldSeconds >= lead) release(now);
        },
        finish() {
            release(performance.now());
        },
        report: () => ({ firstChunkMs, chunks, gaps, gapMs, audio: context.state }),
    };
}
