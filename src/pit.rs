//! Programmable Interval Timer (PIT): makes IRQ 0 fire at 60 Hz.
//!
//! The PIT counts down from a divisor at a fixed 1.193182 MHz input clock
//! and fires IRQ 0 every time it reaches zero. The power-on divisor is
//! 65536 (~18.2 Hz); this reprograms it so the desktop can redraw at 60 Hz.

use core::sync::atomic::{AtomicU64, Ordering};
use x86_64::instructions::port::Port;

const BASE_FREQUENCY: u32 = 1_193_182;

/// Ticks since boot, incremented by the timer interrupt handler.
/// At 60 Hz a u64 lasts ~9.7 billion years — no overflow handling needed.
static TICKS: AtomicU64 = AtomicU64::new(0);

/// Called from the timer interrupt handler, once per tick.
pub fn on_tick() {
    TICKS.fetch_add(1, Ordering::Relaxed);
}

/// Ticks since boot.
pub fn ticks() -> u64 {
    TICKS.load(Ordering::Relaxed)
}

/// How often IRQ 0 fires — the desktop renders one frame per tick.
pub const FREQUENCY: u32 = 60;

pub fn init() {
    let divisor = (BASE_FREQUENCY / FREQUENCY) as u16;
    unsafe {
        // Command byte: channel 0, access mode lobyte/hibyte, mode 3
        // (square wave), binary counting.
        Port::new(0x43).write(0x36u8);
        let mut data = Port::<u8>::new(0x40);
        data.write((divisor & 0xFF) as u8);
        data.write((divisor >> 8) as u8);
    }
}
