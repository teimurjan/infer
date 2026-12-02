// The addresses of the files of LFM3-Omni on the server. Every other module gets its URLs from here.

// The model folder on the server. The server serves the repository, so this is the path of models/lfm3-omni.
export const MODEL_ROOT = '/models/lfm3-omni';

// The folder of the weight and tokenizer files on another server, for the deployed site. apps/site/build.ts puts the value
// of the LFM3_WEIGHTS_URL environment variable here when it is set. Without it, this name does not exist.
declare const LFM3_WEIGHTS_URL: string;
// typeof does not throw for a name that does not exist, so a build without the variable reads the files from this server.
const WEIGHTS_ROOT = typeof LFM3_WEIGHTS_URL === 'string' ? LFM3_WEIGHTS_URL : `${MODEL_ROOT}/weights`;

export const urls = {
    // The WASM build of the engine, from `bun run build:wasm`.
    wasm: `${MODEL_ROOT}/engine/pkg/lfm3_engine_bg.wasm`,
    // One weight or tokenizer file without its extension, for example weight('layers_q4') + '.bin'.
    weight: (name: string): string => `${WEIGHTS_ROOT}/${name}`,
    // One golden file, relative to golden/.
    golden: (path: string): string => `${MODEL_ROOT}/golden/${path}`,
};
