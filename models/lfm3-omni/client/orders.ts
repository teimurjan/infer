// The order of the codebooks of each speech frame. The model reveals the 12 codebooks of a frame in a random order, as
// torch.randperm does in Lfm3OmniForConditionalGeneration.generate.

// Codebooks of a frame.
export const CODEBOOKS = 12;

// `frames` random orders of 0 to CODEBOOKS - 1, frame after frame, for engine.answerAudio.
export function randomOrders(frames: number): Uint32Array {
    const orders = new Uint32Array(frames * CODEBOOKS);
    // One random number per swap. The remainder below has a bias of at most 12 / 2^32, too small to matter here.
    const random = crypto.getRandomValues(new Uint32Array(frames * CODEBOOKS));
    for (let frame = 0; frame < frames; frame += 1) {
        const order = orders.subarray(frame * CODEBOOKS, (frame + 1) * CODEBOOKS);
        order.forEach((_, index) => { order[index] = index; });
        // Fisher-Yates: each place takes one of the codebooks that are left, with the same chance for each.
        for (let last = CODEBOOKS - 1; last > 0; last -= 1) {
            const pick = (random[frame * CODEBOOKS + last] ?? 0) % (last + 1);
            [order[last], order[pick]] = [order[pick]!, order[last]!];
        }
    }
    return orders;
}
