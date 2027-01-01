//! Graphics driver: 1800x1169 pixels, 16 colors, linear framebuffer.
//!
//! Standard VGA tops out at 640x480 (mode 12h), so higher resolutions use
//! the Bochs VBE Display Interface ("BGA") that QEMU's default `std` VGA
//! emulates: a pair of index/data ports (0x01CE/0x01CF) sets the mode, and
//! the framebuffer is a plain linear byte-per-pixel array (8 bpp) found via
//! the card's PCI BAR0 — no BIOS call and no planar bit-fiddling needed.
//! The 8-bit pixel values index the classic VGA DAC palette, which we still
//! program with the 16 EGA colors, so `Color` stays exactly as it was.
//!
//! The framebuffer lives in MMIO space above physical RAM, which the
//! bootloader does not map — `map_framebuffer` must run once (main thread,
//! boot) before `init`.

use crate::font;
use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use x86_64::instructions::port::Port;

pub const WIDTH: usize = 1800;
pub const HEIGHT: usize = 1169;

const FB_SIZE: usize = WIDTH * HEIGHT;
/// Where the framebuffer gets mapped in virtual memory. Must stay above the
/// heap's end (HEAP_START + HEAP_SIZE): at the old 0x4444_6666_0000 the
/// 768 MiB heap grew over it, and at 0x4444_8888_0000 the 2 GiB heap
/// (ending 0x4444_C444_0000) would again — extend_heap panics with
/// PageAlreadyMapped on the framebuffer pages.
const FB_VIRT: u64 = 0x4445_0000_0000;

// Bochs VBE Display Interface: index/data port pair and register indices.
const DISPI_INDEX: u16 = 0x01CE;
const DISPI_DATA: u16 = 0x01CF;
const DISPI_ID: u16 = 0;
const DISPI_XRES: u16 = 1;
const DISPI_YRES: u16 = 2;
const DISPI_BPP: u16 = 3;
const DISPI_ENABLE: u16 = 4;
const DISPI_ENABLED: u16 = 0x01;
const DISPI_LFB: u16 = 0x40;

/// The 16 standard VGA colors — valid pixel values for the backbuffer.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    Black = 0,
    Blue = 1,
    Green = 2,
    Cyan = 3,
    Red = 4,
    Magenta = 5,
    Brown = 6,
    LightGray = 7,
    DarkGray = 8,
    LightBlue = 9,
    LightGreen = 10,
    LightCyan = 11,
    LightRed = 12,
    Pink = 13,
    Yellow = 14,
    White = 15,
}

/// EGA default colors (6 bits per channel) for DAC entries 0-15 — in 8 bpp
/// the pixel byte indexes the DAC directly, so the order matches `Color`.
const DAC_COLORS: [(u8, u8, u8); 16] = [
    (0, 0, 0),    // black
    (0, 0, 42),   // blue
    (0, 42, 0),   // green
    (0, 42, 42),  // cyan
    (42, 0, 0),   // red
    (42, 0, 42),  // magenta
    (42, 21, 0),  // brown
    (42, 42, 42), // light gray
    (21, 21, 21), // dark gray
    (21, 21, 63), // light blue
    (21, 63, 21), // light green
    (21, 63, 63), // light cyan
    (63, 21, 21), // light red
    (63, 21, 63), // pink
    (63, 63, 21), // yellow
    (63, 63, 63), // white
];

/// True once `init` switched away from text mode — the panic handler uses
/// this to decide whether `println!` output would even be visible.
static GRAPHICS_MODE: AtomicBool = AtomicBool::new(false);
/// Physical address of the framebuffer (PCI BAR0), set by `map_framebuffer`.
static FB_PHYS: AtomicU64 = AtomicU64::new(0);

pub fn in_graphics_mode() -> bool {
    GRAPHICS_MODE.load(Ordering::Relaxed)
}

fn fb() -> *mut u8 {
    FB_VIRT as *mut u8
}

fn dispi_write(index: u16, value: u16) {
    unsafe {
        Port::new(DISPI_INDEX).write(index);
        Port::new(DISPI_DATA).write(value);
    }
}

fn dispi_read(index: u16) -> u16 {
    unsafe {
        Port::new(DISPI_INDEX).write(index);
        Port::new(DISPI_DATA).read()
    }
}

/// Reads a dword from PCI configuration space (ports 0xCF8/0xCFC).
fn pci_read(bus: u8, device: u8, offset: u8) -> u32 {
    let addr = 0x8000_0000u32
        | (bus as u32) << 16
        | (device as u32) << 11
        | (offset as u32 & 0xFC);
    unsafe {
        Port::<u32>::new(0xCF8).write(addr);
        Port::<u32>::new(0xCFC).read()
    }
}

/// Finds the QEMU `std` VGA card (vendor 0x1234, device 0x1111) on PCI bus 0
/// and returns its BAR0 = the framebuffer's physical address.
fn find_framebuffer() -> Option<u64> {
    for device in 0..32 {
        if pci_read(0, device, 0x00) == 0x1111_1234 {
            let bar0 = pci_read(0, device, 0x10);
            return Some((bar0 & 0xFFFF_FFF0) as u64);
        }
    }
    None
}

/// Maps the framebuffer MMIO region at `FB_VIRT`. Must run once on the main
/// thread before `init` — the bootloader only maps actual RAM, and the
/// framebuffer sits far above it.
pub fn map_framebuffer(
    mapper: &mut impl x86_64::structures::paging::Mapper<x86_64::structures::paging::Size4KiB>,
    frame_allocator: &mut impl x86_64::structures::paging::FrameAllocator<
        x86_64::structures::paging::Size4KiB,
    >,
) {
    use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    let phys = find_framebuffer().expect("no QEMU std VGA on the PCI bus");
    assert!(dispi_read(DISPI_ID) >= 0xB0C0, "no Bochs VBE interface");
    FB_PHYS.store(phys, Ordering::Relaxed);

    let flags = PageTableFlags::PRESENT
        | PageTableFlags::WRITABLE
        | PageTableFlags::NO_CACHE
        | PageTableFlags::WRITE_THROUGH;
    for offset in (0..FB_SIZE as u64).step_by(4096) {
        let page = Page::containing_address(VirtAddr::new(FB_VIRT + offset));
        let frame = PhysFrame::containing_address(PhysAddr::new(phys + offset));
        unsafe {
            mapper
                .map_to(page, frame, flags, frame_allocator)
                .expect("framebuffer mapping failed")
                .flush();
        }
    }
}

/// Switches the card into 1024x768x8 (linear) and clears the screen.
/// `map_framebuffer` must have run; call with interrupts disabled.
pub fn init() {
    assert!(FB_PHYS.load(Ordering::Relaxed) != 0, "framebuffer not mapped");

    dispi_write(DISPI_ENABLE, 0);
    dispi_write(DISPI_XRES, WIDTH as u16);
    dispi_write(DISPI_YRES, HEIGHT as u16);
    dispi_write(DISPI_BPP, 8);
    dispi_write(DISPI_ENABLE, DISPI_ENABLED | DISPI_LFB);

    // Program DAC entries 0-15 with the EGA colors (the index register
    // auto-increments after each RGB triple).
    let mut dac_index = Port::<u8>::new(0x3C8);
    let mut dac_data = Port::<u8>::new(0x3C9);
    unsafe {
        dac_index.write(0u8);
        for &(r, g, b) in DAC_COLORS.iter() {
            dac_data.write(r);
            dac_data.write(g);
            dac_data.write(b);
        }
    }

    for offset in 0..FB_SIZE {
        unsafe { core::ptr::write_volatile(fb().add(offset), 0) };
    }

    GRAPHICS_MODE.store(true, Ordering::Relaxed);
}

/// Copies a rectangle of the byte-per-pixel backbuffer into the linear
/// framebuffer — one plain row copy per line, no planar conversion.
/// Out-of-bounds parts are clipped. `buffer` must be WIDTH * HEIGHT bytes.
pub fn blit(buffer: &[u8], x: usize, y: usize, w: usize, h: usize) {
    if x >= WIDTH || y >= HEIGHT {
        return;
    }
    let x1 = (x + w).min(WIDTH);
    let y1 = (y + h).min(HEIGHT);
    for row in y..y1 {
        let offset = row * WIDTH + x;
        unsafe {
            core::ptr::copy_nonoverlapping(buffer.as_ptr().add(offset), fb().add(offset), x1 - x);
        }
    }
}

/// Writes text straight to the framebuffer, bypassing backbuffer and locks —
/// for the panic handler only, which cannot safely take any locks.
struct PanicWriter {
    col: usize,
    row: usize,
}

impl fmt::Write for PanicWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for byte in s.bytes() {
            if byte == b'\n' || self.col >= WIDTH / 8 {
                self.col = 0;
                self.row += 1;
                if byte == b'\n' {
                    continue;
                }
            }
            if self.row >= HEIGHT / 8 {
                return Ok(());
            }
            let glyph = font::glyph(byte);
            for (line, &bits) in glyph.iter().enumerate() {
                for bit in 0..8 {
                    let color = if bits & (0x80 >> bit) != 0 { 15 } else { 0 };
                    let offset = (self.row * 8 + line) * WIDTH + self.col * 8 + bit;
                    unsafe { core::ptr::write_volatile(fb().add(offset), color) };
                }
            }
            self.col += 1;
        }
        Ok(())
    }
}

/// Prints a panic message in the top-left corner (white on black) while in
/// graphics mode.
pub fn panic_print(args: fmt::Arguments) {
    use fmt::Write;
    let _ = PanicWriter { col: 0, row: 0 }.write_fmt(args);
}
