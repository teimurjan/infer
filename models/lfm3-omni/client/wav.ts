// A waveform as a WAV file: 16-bit mono PCM, as python/dump_speech_out_golden.py writes golden/speech_out/answer.wav.

// Bytes of the WAV header before the samples.
const HEADER_BYTES = 44;

// The WAV file of `samples` (from -1 to 1) at `rate` samples per second. Values outside the range are clipped.
export function wavBlob(samples: Float32Array, rate: number): Blob {
    const dataBytes = samples.length * 2;
    const view = new DataView(new ArrayBuffer(HEADER_BYTES + dataBytes));
    const text = (offset: number, value: string): void => [...value].forEach((letter, index) => view.setUint8(offset + index, letter.charCodeAt(0)));
    text(0, 'RIFF');
    view.setUint32(4, 36 + dataBytes, true);
    text(8, 'WAVEfmt ');
    // The format block: its 16 bytes, PCM (1), 1 channel, the rate, bytes per second, bytes per sample (2), bits per sample (16).
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    text(36, 'data');
    view.setUint32(40, dataBytes, true);
    // Each sample as a little-endian 16-bit integer, scaled as the Python writer scales it: numpy multiplies in float32,
    // so Math.fround rounds the product to float32 before the cut toward zero.
    samples.forEach((sample, index) => view.setInt16(HEADER_BYTES + index * 2, Math.trunc(Math.fround(Math.max(-1, Math.min(1, sample)) * 32767)), true));
    return new Blob([view.buffer], { type: 'audio/wav' });
}
