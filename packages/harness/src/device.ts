// Finds the iPhone that is connected to the Mac, with Xcode's devicectl.

import { tmpdir } from 'node:os';
import { join } from 'node:path';

export type Device = { udid: string; name: string; osVersion: string };

// One device of the devicectl JSON, with the fields that this file reads.
type ListedDevice = { hardwareProperties?: { udid?: string; reality?: string; platform?: string }; deviceProperties?: { name?: string; osVersionNumber?: string }; connectionProperties?: { tunnelState?: string; pairingState?: string } };
// The part of the devicectl JSON that this file reads.
type DeviceList = { result: { devices: ListedDevice[] } };

// The devices that devicectl knows, or an error.
async function listDevices(): Promise<ListedDevice[] | Error> {
    // devicectl writes its JSON to a file, not to stdout.
    const file = join(tmpdir(), `devicectl-${process.pid}.json`);
    const listing = Bun.spawn(['xcrun', 'devicectl', 'list', 'devices', '--json-output', file], { stdout: 'ignore', stderr: 'pipe' });
    if ((await listing.exited) !== 0) return new Error(`devicectl failed: ${await new Response(listing.stderr).text()}`);
    const list = (await Bun.file(file).json()) as DeviceList;
    await Bun.file(file).delete();
    return list.result.devices;
}

// A real (not simulated) iOS device.
function isPhysicalIos(device: ListedDevice): boolean {
    return device.hardwareProperties?.reality === 'physical' && device.hardwareProperties.platform === 'iOS';
}

// The first real iOS device whose connection is up.
function connectedPhone(devices: ListedDevice[]): ListedDevice | undefined {
    return devices.find(device => isPhysicalIos(device) && device.connectionProperties?.tunnelState === 'connected');
}

// A paired iPhone keeps its connection to the Mac closed until a devicectl command needs it, and it closes it again when it is idle.
// Asking for the details of the device opens the connection. It fails when the phone is locked or not plugged in.
async function openConnection(udid: string): Promise<void> {
    const details = Bun.spawn(['xcrun', 'devicectl', 'device', 'info', 'details', '--device', udid], { stdout: 'ignore', stderr: 'ignore' });
    await details.exited;
}

// The first real iOS device whose connection is up, or an error that says what to fix.
export async function findIphone(): Promise<Device | Error> {
    const devices = await listDevices();
    if (devices instanceof Error) return devices;
    // A paired phone with a closed connection: open the connection, then list the devices again.
    const paired = devices.find(device => isPhysicalIos(device) && device.connectionProperties?.pairingState === 'paired');
    const listed = connectedPhone(devices) || !paired?.hardwareProperties?.udid ? devices : await openConnection(paired.hardwareProperties.udid).then(listDevices);
    if (listed instanceof Error) return listed;
    const phone = connectedPhone(listed);
    if (!phone?.hardwareProperties?.udid) return new Error('no iPhone is connected: plug it in with a cable, unlock it, and tap Trust');
    return { udid: phone.hardwareProperties.udid, name: phone.deviceProperties?.name ?? 'iPhone', osVersion: phone.deviceProperties?.osVersionNumber ?? '?' };
}
