// The weight files of LFM3-Omni and their OPFS cache folder, with the shared loader and cache of packages/browser.

import { clearCache as clearFolder, openCache as openFolder } from '@infer/browser/weight-cache';
import { streamWeights, type LoadProgress, type LoadResult } from '@infer/browser/weight-stream';
import type { Engine } from '../engine/pkg/lfm3_engine.js';
import { urls } from './urls.ts';

// The 24 layers and the token table, every 2-D weight at 4 bits with one scale per 32 values (python/export_weights.py).
export const LAYERS_FILE = 'layers_q4';
export const TABLE_FILE = 'embed_q4';
// The speech input: the encoder layers and the projector at 8 bits, the downsampler in float32 (python/export_speech_in.py).
export const SPEECH_FILE = 'speech_in_q8';
// The speech output: the depth decoder, the codebook embedding and the codec decoder, the matrices and tables at 8 bits
// (python/export_speech_out.py).
export const SPEECH_OUT_FILE = 'speech_out_q8';

// The cache folder of LFM3-Omni, apart from the folder of SD-Turbo.
export const CACHE_FOLDER = 'lfm3-omni';

// The cache folder, or null if this browser cannot write OPFS files from a page. `onError` gets the error of a failed open.
export const openCache = (onError?: (error: unknown) => void): Promise<FileSystemDirectoryHandle | null> => openFolder(CACHE_FOLDER, onError);

// Delete the LFM3-Omni weights of the cache.
export const clearCache = (): Promise<void> => clearFolder(CACHE_FOLDER);

// Load `name` into the engine. onProgress gets each chunk. An error frees what the engine took, and throws.
export const loadWeights = (engine: Engine, folder: FileSystemDirectoryHandle | null, name: string, onProgress: (progress: LoadProgress) => void): Promise<LoadResult> =>
    streamWeights(engine, folder, name, urls.weight(name), onProgress);
