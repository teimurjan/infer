// The OPFS cache folder of the SD-Turbo weights. The cache itself is shared code in packages/browser.

import { clearCache as clearFolder, openCache as openFolder } from '@infer/browser/weight-cache';

export { isCached } from '@infer/browser/weight-cache';

// The folder name. The first SD-Turbo pages used "weights", so the files of earlier visits stay valid.
export const CACHE_FOLDER = 'weights';

// The cache folder of SD-Turbo, or null if this browser cannot write OPFS files from a page.
export const openCache = (): Promise<FileSystemDirectoryHandle | null> => openFolder(CACHE_FOLDER);

// Delete the SD-Turbo weights of the cache.
export const clearCache = (): Promise<void> => clearFolder(CACHE_FOLDER);
