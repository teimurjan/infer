// Deploys the site to Vercel, the production site of infer. The weights of SD-Turbo and LFM3-Omni stay on Hugging Face.
// Run it with `bun run deploy` in the repository folder. It needs `bunx vercel login` once.

import { copyFile, cp, mkdir, rm } from 'node:fs/promises';
import { join } from 'node:path';

// The weight files of each entry page, at the commit of the upload of its python/upload_weights.py.
// The commit, not "main", so a later upload cannot change the weights under a deployed engine.
const WEIGHTS_URLS = {
    SD_TURBO_WEIGHTS_URL: 'https://huggingface.co/teimurjan/infer-sd-turbo/resolve/eb09c74f3b310cc507a645857a8ebf7317bbdf21',
    LFM3_WEIGHTS_URL: 'https://huggingface.co/teimurjan/infer-lfm3-omni/resolve/7c90289f79b5c32f40707f4f4ef3325b59bef3c5',
};
// The Vercel project. The first run creates it.
const PROJECT = 'infer';
// The Vercel team of the project. The account has more than one team, and teimurjan.dev is in this one.
const SCOPE = 'teimurjan';
// The folder that Vercel uploads. It is made again on each run, and git ignores it.
const OUT = join(import.meta.dir, 'deploy');
// The WASM build of each engine: its package, its file, and its build script. The pages fetch it at
// /models/<model>/engine/pkg/<file>, from the client/urls.ts of the model.
const ENGINES = [
    { model: 'sd-turbo', file: 'engine_bg.wasm', workspace: '@infer/sd-turbo' },
    { model: 'lfm3-omni', file: 'lfm3_engine_bg.wasm', workspace: '@infer/lfm3-omni' },
];
// The engine folder of a model, in the repository or in the deploy folder.
const engineFolder = (root: string, model: string): string => join(root, 'models', model, 'engine', 'pkg');
const REPOSITORY = join(import.meta.dir, '..', '..');

// Run one command in this folder, with the output on the screen. Stop the script if the command fails.
async function run(command: string[], env: Record<string, string> = {}): Promise<void> {
    const child = Bun.spawn(command, { cwd: import.meta.dir, env: { ...process.env, ...env }, stdout: 'inherit', stderr: 'inherit' });
    const code = await child.exited;
    if (code !== 0) {
        console.error(`failed with exit code ${code}: ${command.join(' ')}`);
        process.exit(code);
    }
}

// Build each engine again, so the deployed WASM matches the Rust code of this commit.
for (const engine of ENGINES) await run(['bun', 'run', '--filter', engine.workspace, 'build:wasm']);
// Build the pages with the Hugging Face addresses of the weights.
await run(['bun', 'build.ts'], WEIGHTS_URLS);

// Copy the pages, then put each engine at the same path as on the dev server.
await rm(OUT, { recursive: true, force: true });
await cp(join(import.meta.dir, 'dist'), OUT, { recursive: true });
for (const engine of ENGINES) {
    await mkdir(engineFolder(OUT, engine.model), { recursive: true });
    await copyFile(join(engineFolder(REPOSITORY, engine.model), engine.file), join(engineFolder(OUT, engine.model), engine.file));
}

// Build dist/ again without the variable, so the dev server reads the local weights again.
await run(['bun', 'build.ts']);

// Upload the folder as a production deployment. --yes answers the questions of the CLI, and --create-if-missing makes the project on the first run.
await run(['bunx', 'vercel', 'deploy', OUT, '--prod', '--yes', '--project', PROJECT, '--create-if-missing', '--scope', SCOPE]);
