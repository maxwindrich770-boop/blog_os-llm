//! PS/2 mouse driver.
//!
//! The mouse hangs off the same 8042 controller as the keyboard: commands go
//! through port 0x64, data through port 0x60. Mouse bytes arrive via IRQ 12
//! in 3-byte packets: [buttons/flags, x movement, y movement].

use spin::Mutex;
use x86_64::instructions::port::Port;

const DATA_PORT: u16 = 0x60;
const STATUS_CMD_PORT: u16 = 0x64;

/// Waits until the controller is ready to accept a write (status bit 1 clear).
/// Bounded loop so a missing/broken controller can't hang the kernel forever.
fn wait_for_write() {
    let mut status = Port::<u8>::new(STATUS_CMD_PORT);
    for _ in 0..100_000 {
        if unsafe { status.read() } & 0x02 == 0 {
            return;
        }
    }
}

/// Waits until the controller has a byte for us to read (status bit 0 set).
fn wait_for_read() {
    let mut status = Port::<u8>::new(STATUS_CMD_PORT);
    for _ in 0..100_000 {
        if unsafe { status.read() } & 0x01 != 0 {
            return;
        }
    }
}

fn write_command(cmd: u8) {
    wait_for_write();
    unsafe { Port::new(STATUS_CMD_PORT).write(cmd) };
}

fn write_data(value: u8) {
    wait_for_write();
    unsafe { Port::new(DATA_PORT).write(value) };
}

fn read_data() -> u8 {
    wait_for_read();
    unsafe { Port::new(DATA_PORT).read() }
}

/// Sends a byte to the mouse itself (0xD4 = "next data byte goes to the aux
/// device") and consumes the mouse's ACK (0xFA) reply.
fn mouse_write(value: u8) {
    write_command(0xD4);
    write_data(value);
    let _ack = read_data();
}

/// Enables the mouse: aux port on, IRQ 12 on, data reporting on.
///
/// Runs with interrupts disabled so the ACK bytes are read here by polling
/// instead of being swallowed by the IRQ 12 handler mid-setup.
pub fn init() {
    x86_64::instructions::interrupts::without_interrupts(|| {
        write_command(0xA8); // enable the aux (mouse) port
        write_command(0x20); // read the controller config byte
        let mut config = read_data();
        config |= 0x02; // bit 1: generate IRQ 12 on mouse data
        config &= !0x20; // bit 5: clear = mouse clock enabled
        write_command(0x60); // write the config byte back
        write_data(config);

        mouse_write(0xF6); // restore default settings
        mouse_write(0xF4); // enable data reporting (start sending packets)
    });
}

/// One decoded 3-byte mouse packet.
pub struct MouseEvent {
    pub dx: i16,
    pub dy: i16,
    pub left: bool,
    pub right: bool,
}

struct PacketState {
    bytes: [u8; 3],
    index: usize,
}

static PACKET: Mutex<PacketState> = Mutex::new(PacketState {
    bytes: [0; 3],
    index: 0,
});

/// Feeds one byte from the IRQ 12 handler into the packet state machine.
/// Returns a complete event once all 3 bytes of a packet have arrived.
pub fn add_byte(byte: u8) -> Option<MouseEvent> {
    let mut packet = PACKET.lock();

    // The first byte of every packet has bit 3 set. If it doesn't, we're out
    // of sync (e.g. missed a byte) — drop bytes until a valid start arrives.
    if packet.index == 0 && byte & 0x08 == 0 {
        return None;
    }

    let index = packet.index;
    packet.bytes[index] = byte;
    packet.index += 1;

    if packet.index < 3 {
        return None;
    }
    packet.index = 0;

    let flags = packet.bytes[0];

    // Overflow bits set means the deltas are garbage — discard the packet.
    if flags & 0xC0 != 0 {
        return None;
    }

    // The deltas are 9-bit signed values: 8 data bits plus a sign bit in the
    // flags byte. Sign-extend by subtracting 256 when the sign bit is set.
    let mut dx = packet.bytes[1] as i16;
    if flags & 0x10 != 0 {
        dx -= 256;
    }
    let mut dy = packet.bytes[2] as i16;
    if flags & 0x20 != 0 {
        dy -= 256;
    }

    Some(MouseEvent {
        dx,
        dy,
        left: flags & 0x01 != 0,
        right: flags & 0x02 != 0,
    })
}
