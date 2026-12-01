// Loads the WASM build of the engine and opens the GPU.

import init, { Engine, type InitOutput } from '../engine/pkg/lfm3_engine.js';
import { urls } from './urls.ts';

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
