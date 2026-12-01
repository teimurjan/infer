// Reads the golden tensors that the Python scripts save, in the safetensors format.
// File layout: 8 bytes with the header length (lowest byte first), the JSON header, then the raw values.

// dtype is the type in the file, "F32" or "I64". The values are float32 for both.
export type Tensor = { dtype: 'F32' | 'I64'; shape: number[]; values: Float32Array };

// The header entry of one tensor.
type Entry = { dtype: string; shape: number[]; data_offsets: [number, number] };

// Integers above 2^24 lose digits in float32, so an int64 tensor must stay below it. Token ids are below 130,000.
const LARGEST_EXACT_INT = 2 ** 24;

// The one tensor of a golden file, as float32 values. F32 is read as it is. I64 (token ids) becomes float32, as
// packages/compare reads it, and every value must be exact in float32. `label` names the file in an error.
export function readTensor(bytes: ArrayBuffer, label: string): Tensor {
    // The header length. Golden headers are far below 2^53 bytes, so a Number holds it exactly.
    const headerLength = Number(new DataView(bytes).getBigUint64(0, true));
    // The JSON header: tensor name -> {dtype, shape, data_offsets}. Each golden file has one tensor, plus maybe __metadata__.
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, headerLength))) as Record<string, Entry>;
    const entry = Object.entries(header).find(([name]) => name !== '__metadata__')?.[1];
    if (!entry) throw new Error(`${label}: no tensor in the file`);
    // data_offsets count from the end of the header. slice copies, so the typed array is aligned.
    const [start, end] = entry.data_offsets.map(offset => 8 + headerLength + offset);
    const data = bytes.slice(start, end);
    if (entry.dtype === 'F32') return { dtype: 'F32', shape: entry.shape, values: new Float32Array(data) };
    if (entry.dtype === 'I64') {
        const integers = new BigInt64Array(data);
        const values = Float32Array.from(integers, value => Number(value));
        const inexact = values.findIndex(value => Math.abs(value) >= LARGEST_EXACT_INT);
        if (inexact >= 0) throw new Error(`${label}: value ${integers[inexact]} is not exact in float32`);
        return { dtype: 'I64', shape: entry.shape, values };
    }
    throw new Error(`${label}: expected an F32 or I64 tensor, got ${entry.dtype}`);
}
