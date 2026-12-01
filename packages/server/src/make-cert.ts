// Makes the HTTPS certificate of the iPhone mode with mkcert, for the Wi-Fi address that the Mac has now.
// The iPhone trusts the certificate if it trusts the mkcert root (see models/sd-turbo/README.md), so nothing changes on the phone.

import { mkdir } from 'node:fs/promises';
import { networkInterfaces } from 'node:os';
import { join } from 'node:path';
import { FOLDER } from './tls.ts';

// Write lan-cert.pem and lan-key.pem for the address of en0 and for localhost. `output` shows or hides what mkcert prints.
export async function makeCert(output: 'inherit' | 'ignore'): Promise<Error | undefined> {
    // en0 is the Wi-Fi of a MacBook. The phone reaches the Mac on that address.
    const wifi = networkInterfaces().en0?.find(entry => entry.family === 'IPv4')?.address;
    if (!wifi) return new Error('the Mac has no IPv4 address on en0 (Wi-Fi): join the same Wi-Fi as the iPhone first');
    await mkdir(FOLDER, { recursive: true });
    const mkcert = Bun.spawn(['mkcert', '-cert-file', join(FOLDER, 'lan-cert.pem'), '-key-file', join(FOLDER, 'lan-key.pem'), wifi, 'localhost', '127.0.0.1'], { stdout: output, stderr: output });
    // mkcert exits with 0 when both files are written.
    if ((await mkcert.exited) !== 0) return new Error(`mkcert failed for ${wifi}: run bun run cert to see its output`);
    return undefined;
}
