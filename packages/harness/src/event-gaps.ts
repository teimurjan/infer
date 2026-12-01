// The events of one page load have the numbers 0, 1, 2, and so on (seq). Beacons can arrive out of order, so the "done"
// event can come before some earlier events. These helpers find the numbers that did not arrive yet.

// The numbers below `seq` that are not in `received`, in order.
export function missingBefore(received: ReadonlySet<number>, seq: number): number[] {
    return Array.from({ length: seq }, (_, index) => index).filter(index => !received.has(index));
}
