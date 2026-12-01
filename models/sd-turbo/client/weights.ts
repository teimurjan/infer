// Streams one SD-Turbo weight file into the engine, with the shared loader of packages/browser.

import { fetchOk } from '@infer/browser/fetch';
import { streamWeights, type LoadProgress, type LoadResult } from '@infer/browser/weight-stream';
import type { Engine } from '../engine/pkg/engine.js';
import { urls } from './urls.ts';

export type { LoadProgress, LoadResult, Source } from '@infer/browser/weight-stream';

// Load `name` into the engine. onProgress gets each chunk. An error frees what the engine took, and throws.
export const loadWeights = (engine: Engine, folder: FileSystemDirectoryHandle | null, name: string, onProgress: (progress: LoadProgress) => void): Promise<LoadResult> =>
    streamWeights(engine, folder, name, urls.weight(name), onProgress);

// The size of a weight file on the server, without its body, for the download plan of the demo.
export async function weightSize(name: string): Promise<number | null> {
    const response = await fetchOk(`${urls.weight(name)}.bin`, { method: 'HEAD' });
    return Number(response.headers.get('Content-Length')) || null;
}
