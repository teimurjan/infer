// The addresses of the files of LFM3-Omni on the server. Every other module gets its URLs from here.

// The model folder on the server. The server serves the repository, so this is the path of models/lfm3-omni.
export const MODEL_ROOT = '/models/lfm3-omni';

export const urls = {
    // The WASM build of the engine, from `bun run build:wasm`.
    wasm: `${MODEL_ROOT}/engine/pkg/lfm3_engine_bg.wasm`,
    // One weight file without its extension, for example weight('layers_q4') + '.bin'.
    weight: (name: string): string => `${MODEL_ROOT}/weights/${name}`,
    // One golden file, relative to golden/.
    golden: (path: string): string => `${MODEL_ROOT}/golden/${path}`,
};
