// The first check of a phone run and of `bun run serve:lan`: the HTTPS certificate must name the Wi-Fi address that
// the Mac has now. The address changes with the network, so a stale certificate is common. It is checked before the
// server starts, and made again when it does not fit.

import { makeCert } from './make-cert.ts';
import { loadTls } from './tls.ts';

// Nothing when the certificate fits, after making a new one if needed. An error when it cannot be made.
export async function ensureCert(): Promise<Error | undefined> {
    const tls = await loadTls();
    if (!(tls instanceof Error)) return undefined;
    // The reason, for example "the certificate names 10.120.1.239, 127.0.0.1, but the Mac has 172.20.10.3".
    console.log(`certificate: ${tls.message.split(': make')[0]}. Making a new one.`);
    const made = await makeCert('ignore');
    if (made instanceof Error) return made;
    // Load it again, so a certificate that still does not fit stops the run here.
    const again = await loadTls();
    if (again instanceof Error) return again;
    console.log(`certificate: made for ${again.host}`);
    return undefined;
}
