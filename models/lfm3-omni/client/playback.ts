// Plays chunks of 24 kHz samples one after the other with Web Audio, while the engine makes the next ones, and counts
// the gaps: a chunk that arrives after the sound before it ended leaves a silence. The count uses the clock of the page,
// so it also works when the browser keeps the audio off (Safari plays sound only after a tap).

// The rate of the codec output.
const OUTPUT_RATE = 24_000;
// Seconds between the arrival of the first chunk and its sound, so the first start is not late.
const START_DELAY = 0.05;

// What the playback measured, in ms from begin().
export type PlaybackReport = { firstChunkMs: number; chunks: number; gaps: number; gapMs: number; audio: AudioContextState };

export type StreamPlayer = {
    // Start the clock, just before the engine call.
    begin(): void;
    // Play `samples` after the samples before them.
    push(samples: Float32Array): void;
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
    // The page clock (ms) when the sound so far ends, and the audio clock (s) when the next chunk starts.
    let soundEnd = 0;
    let nextStart = 0;
    let gaps = 0;
    let gapMs = 0;
    return {
        begin() {
            begun = performance.now();
        },
        push(samples) {
            const now = performance.now();
            const durationMs = (samples.length / OUTPUT_RATE) * 1000;
            if (chunks === 0) {
                firstChunkMs = now - begun;
                soundEnd = now;
            } else if (now > soundEnd) {
                // The sound before this chunk ended before it arrived: a silence.
                gaps += 1;
                gapMs += now - soundEnd;
                soundEnd = now;
            }
            soundEnd += durationMs;
            chunks += 1;
            if (samples.length === 0) return;
            const buffer = context.createBuffer(1, samples.length, OUTPUT_RATE);
            buffer.copyToChannel(new Float32Array(samples), 0);
            const source = context.createBufferSource();
            source.buffer = buffer;
            source.connect(context.destination);
            // After the chunk before, or a little after now if that time is past.
            const start = Math.max(nextStart, context.currentTime + START_DELAY);
            source.start(start);
            nextStart = start + buffer.duration;
        },
        report: () => ({ firstChunkMs, chunks, gaps, gapMs, audio: context.state }),
    };
}
