// Builds the site into dist/. Each HTML file in pages/ becomes one page, with its scripts and styles bundled.
// The server serves dist/ first, so pages/index.html is "/", and pages/sd-turbo/index.html is "/sd-turbo/".
// Run it with `bun build.ts` in this folder.

import { copyFile, mkdir, rm } from 'node:fs/promises';
import { join } from 'node:path';

// The font sheet of the design system, and the packages that hold its font files.
const UI = join(import.meta.dir, '..', '..', 'packages', 'ui');
const FONT_PACKAGES = join(UI, 'node_modules', '@fontsource-variable');

// Every page of the site.
const pages = [...new Bun.Glob('pages/**/*.html').scanSync('.')];
// The deployed site reads the weights of each model from Hugging Face, for example
// SD_TURBO_WEIGHTS_URL=https://huggingface.co/<user>/<repo>/resolve/<commit> bun run build. LFM3_WEIGHTS_URL is the same for LFM3-Omni.
const WEIGHT_VARIABLES = ['SD_TURBO_WEIGHTS_URL', 'LFM3_WEIGHTS_URL'];
// define writes each value into the bundle in place of its name. Without a variable, the pages read those weights from the dev server.
const define: Record<string, string> = Object.fromEntries(WEIGHT_VARIABLES.filter(name => process.env[name]).map(name => [name, JSON.stringify(process.env[name]!.replace(/\/$/, ''))]));
// An old build can hold files of a deleted page, so it goes first.
await rm('dist', { recursive: true, force: true });
// The font files stay outside the bundle: the copy below puts them in dist/fonts/, so the stylesheet stays small.
const result = await Bun.build({ entrypoints: pages, outdir: 'dist', root: 'pages', minify: true, sourcemap: 'linked', external: ['/fonts/*'], define });
// Bun.build does not throw on a bad import, so stop here with its messages.
if (!result.success) {
    console.error(result.logs.join('\n'));
    process.exit(1);
}

// The font sheet names its files as /fonts/<file>. Copy exactly those files, from whichever package holds each one.
const sheet = await Bun.file(join(UI, 'src', 'fonts.css')).text();
const names = [...sheet.matchAll(/url\("\/fonts\/([^"]+)"\)/g)].map(match => match[1]!);
await mkdir('dist/fonts', { recursive: true });
for (const name of names) {
    // The packages are links into the Bun store, so the scan follows links.
    const [found] = [...new Bun.Glob(`*/files/${name}`).scanSync({ cwd: FONT_PACKAGES, followSymlinks: true })];
    if (!found) {
        console.error(`font file ${name} is named in fonts.css but is in no @fontsource-variable package`);
        process.exit(1);
    }
    await copyFile(join(FONT_PACKAGES, found), join('dist/fonts', name));
}
// Print where the pages will read the weights, so a deploy build shows the URL it holds.
for (const name of WEIGHT_VARIABLES) console.log(`${name}: ${process.env[name] ?? 'not set, the weights come from the dev server'}`);
console.log(`built ${pages.length} pages, ${result.outputs.length} files, ${names.length} fonts`);
