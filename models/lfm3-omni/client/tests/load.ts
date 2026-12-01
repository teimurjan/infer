// The weight load of the tests: the 4-bit files of the language model, and more files if a test needs them, with one line per file.

import type { TestContext } from '@infer/browser/test-suite';
import type { Engine } from '../../engine/pkg/lfm3_engine.js';
import { LAYERS_FILE, TABLE_FILE, loadWeights, openCache } from '../weights.ts';

// Bytes in one MB, as in PROGRESS.md.
export const MB = 1e6;

// Load the layers, the token table and the `extra` files into `engine`, from the cache or the network.
export async function loadModel(engine: Engine, say: TestContext['say'], extra: readonly string[] = []): Promise<void> {
    const folder = await openCache();
    say(folder ? 'cache: OPFS folder lfm3-omni/' : 'cache: off, this browser cannot write OPFS files from a page');
    for (const name of [LAYERS_FILE, TABLE_FILE, ...extra]) {
        const result = await loadWeights(engine, folder, name, () => {});
        say(result.line);
        say(`${name}: from ${result.from}, ${result.received} bytes in ${result.seconds.toFixed(2)} s, ${(result.received / MB / result.seconds).toFixed(1)} MB/s`);
        if (result.cacheError) say(`${name}: the cache copy stopped: ${result.cacheError}`);
    }
}
