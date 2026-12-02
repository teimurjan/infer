// Loads the WASM build of the engine and opens the GPU, and loads the text tokenizer.

import { fetchText } from '@infer/browser/fetch';
import init, { Engine, TextTokenizer, type InitOutput } from '../engine/pkg/lfm3_engine.js';
import { urls } from './urls.ts';

// The engine types that the site pages use.
export type { Engine, SpokenAnswer } from '../engine/pkg/lfm3_engine.js';
export type { TextTokenizer };

export type Session = { engine: Engine; wasmMemory: WebAssembly.Memory };

// The WASM module loads once per page. The URL is given, because the bundler moves lfm3_engine.js.
let loaded: Promise<InitOutput> | null = null;
const loadWasm = (): Promise<InitOutput> => (loaded ??= init({ module_or_path: urls.wasm }));

// Load the WASM module, then open the GPU.
export async function openSession(): Promise<Session> {
    const wasm = await loadWasm();
    const engine = await Engine.open();
    return { engine, wasmMemory: wasm.memory };
}

// The tokenizer, from the three files of python/export_tokenizer.py (about 5.7 MB).
export async function loadTokenizer(): Promise<TextTokenizer> {
    const [vocab, merges, added] = await Promise.all([fetchText(urls.weight('tokenizer_vocab.json')), fetchText(urls.weight('tokenizer_merges.txt')), fetchText(urls.weight('tokenizer_added.json')), loadWasm()]);
    return new TextTokenizer(vocab, merges, added);
}

