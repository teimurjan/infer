// `bun run cert`: makes the HTTPS certificate of the iPhone mode, for the Wi-Fi address that the Mac has now.
// `bun run phone` makes it by itself when the address changed, so this command is for `bun run serve:lan`.

import { makeCert } from './make-cert.ts';

const made = await makeCert('inherit');
if (made instanceof Error) console.error(made.message);
process.exit(made instanceof Error ? 1 : 0);
