// Reads the golden tensors of SD-Turbo, with the safetensors reader of packages/browser.

import { fetchBytes } from '@infer/browser/fetch';
import { readTensor, type Tensor } from '@infer/browser/safetensors';
import { urls } from './urls.ts';

// Read the one float32 tensor of a golden file. `path` is relative to golden/.
export async function readGolden(path: string): Promise<Tensor> {
    const tensor = readTensor(await fetchBytes(urls.golden(path)), path);
    if (tensor.dtype !== 'F32') throw new Error(`${path}: expected an F32 tensor, got ${tensor.dtype}`);
    return tensor;
}

// The inputs of one image: 77 token ids, the [1, 4, 64, 64] starting noise, the noise level and the timestep.
export type Inputs = { ids: Uint32Array; noise: Float32Array; sigma: number; timestep: number };

// The inputs of the golden run. The prompt is PROMPT in python/dump_golden.py: "a photo of a cat sitting on a wooden table".
export async function readGoldenInputs(): Promise<Inputs> {
    const [ids, noise, sigma, timestep] = await Promise.all(
        ['float32/text_input_ids.safetensors', 'starting_noise.safetensors', 'float32/sigma.safetensors', 'float32/timestep.safetensors'].map(readGolden),
    );
    // The ids are float32 whole numbers in the golden file.
    return { ids: Uint32Array.from(ids.values), noise: noise.values, sigma: sigma.values[0], timestep: timestep.values[0] };
}

// The golden prompt and seed.
export const GOLDEN_PROMPT = 'a photo of a cat sitting on a wooden table';
export const GOLDEN_SEED = 42;
