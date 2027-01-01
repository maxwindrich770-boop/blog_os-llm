//! Minimal ATA PIO driver: LBA28, polling (no interrupts).
//!
//! The boot disk sits on the primary bus as master; QEMU attaches
//! models/models.img as the primary **slave** and fs.img as the secondary
//! master (see run-args in Cargo.toml). Transfers are batched: up to 256
//! sectors per command, moved with `rep insw`/`rep outsw` — under TCG the
//! per-`in` emulation cost dominates, so string I/O is the difference
//! between ~165 KB/s and usable model-load times.

use x86_64::instructions::port::{Port, PortReadOnly};

pub const SECTOR_SIZE: usize = 512;

/// LBA28 sector-count register: 0 means 256 — the per-command maximum.
const MAX_SECTORS: usize = 256;

/// The drives this kernel talks to, as (bus I/O base, slave?).
#[derive(Debug, Clone, Copy)]
pub enum Drive {
    /// models/models.img — primary bus slave.
    Models,
    /// fs.img — secondary bus master.
    Fs,
}

impl Drive {
    fn base(self) -> u16 {
        match self {
            Drive::Models => 0x1F0,
            Drive::Fs => 0x170,
        }
    }

    /// DRIVE_HEAD byte: 0xE0 = LBA mode | master, bit 4 = slave.
    fn select(self) -> u8 {
        match self {
            Drive::Models => 0xF0,
            Drive::Fs => 0xE0,
        }
    }
}

// Register offsets from the bus I/O base.
const DATA: u16 = 0;
const SECTOR_COUNT: u16 = 2;
const LBA_LOW: u16 = 3;
const LBA_MID: u16 = 4;
const LBA_HIGH: u16 = 5;
const DRIVE_HEAD: u16 = 6;
const STATUS_CMD: u16 = 7;

const CMD_READ_SECTORS: u8 = 0x20;
const CMD_WRITE_SECTORS: u8 = 0x30;
const CMD_FLUSH_CACHE: u8 = 0xE7;
const STATUS_ERR: u8 = 1 << 0;
const STATUS_DRQ: u8 = 1 << 3;
const STATUS_BSY: u8 = 1 << 7;

#[derive(Debug, Clone, Copy)]
pub enum AtaError {
    /// Bus reads 0xFF — no drive attached (image file missing?).
    NoDrive,
    /// Drive stayed busy past the polling limit.
    Timeout,
    /// Drive set the ERR status bit.
    Error(u8),
}

fn wait_not_busy(base: u16) -> Result<u8, AtaError> {
    let mut status = PortReadOnly::<u8>::new(base + STATUS_CMD);
    // A missing drive reads 0xFF ("floating bus") forever; bail out
    // instead of hanging the kernel.
    for _ in 0..1_000_000 {
        let s = unsafe { status.read() };
        if s == 0xFF {
            return Err(AtaError::NoDrive);
        }
        if s & STATUS_BSY == 0 {
            return Ok(s);
        }
    }
    Err(AtaError::Timeout)
}

/// Waits until the drive is ready to transfer a sector (DRQ set).
fn wait_drq(base: u16) -> Result<(), AtaError> {
    loop {
        let s = wait_not_busy(base)?;
        if s & STATUS_ERR != 0 {
            return Err(AtaError::Error(s));
        }
        if s & STATUS_DRQ != 0 {
            return Ok(());
        }
    }
}

/// Selects the drive and issues a command for `sectors` sectors at `lba`.
/// `sectors` must be 1..=256; 256 is written as 0 per the LBA28 convention.
unsafe fn issue(base: u16, drive: Drive, lba: u32, sectors: usize, cmd: u8) {
    debug_assert!((1..=MAX_SECTORS).contains(&sectors));
    unsafe {
        Port::<u8>::new(base + DRIVE_HEAD).write(drive.select() | ((lba >> 24) as u8 & 0x0F));
        Port::<u8>::new(base + SECTOR_COUNT).write(sectors as u8);
        Port::<u8>::new(base + LBA_LOW).write(lba as u8);
        Port::<u8>::new(base + LBA_MID).write((lba >> 8) as u8);
        Port::<u8>::new(base + LBA_HIGH).write((lba >> 16) as u8);
        Port::<u8>::new(base + STATUS_CMD).write(cmd);
    }
}

/// `rep insw`: reads `words` 16-bit words from `port` into `dst`.
unsafe fn insw(port: u16, dst: *mut u8, words: usize) {
    unsafe {
        core::arch::asm!(
            "rep insw",
            in("dx") port,
            inout("rdi") dst => _,
            inout("rcx") words => _,
            options(nostack, preserves_flags),
        );
    }
}

/// `rep outsw`: writes `words` 16-bit words from `src` to `port`.
unsafe fn outsw(port: u16, src: *const u8, words: usize) {
    unsafe {
        core::arch::asm!(
            "rep outsw",
            in("dx") port,
            inout("rsi") src => _,
            inout("rcx") words => _,
            options(nostack, preserves_flags, readonly),
        );
    }
}

/// Reads `buf.len() / 512` sectors starting at `lba`.
/// `buf` must be a multiple of the sector size.
pub fn read_sectors(drive: Drive, mut lba: u32, buf: &mut [u8]) -> Result<(), AtaError> {
    assert!(buf.len() % SECTOR_SIZE == 0);
    let base = drive.base();
    let mut rest = buf;

    while !rest.is_empty() {
        let sectors = (rest.len() / SECTOR_SIZE).min(MAX_SECTORS);
        let (chunk, tail) = rest.split_at_mut(sectors * SECTOR_SIZE);
        rest = tail;

        wait_not_busy(base)?;
        unsafe { issue(base, drive, lba, sectors, CMD_READ_SECTORS) };
        for sector in chunk.chunks_exact_mut(SECTOR_SIZE) {
            wait_drq(base)?;
            unsafe { insw(base + DATA, sector.as_mut_ptr(), SECTOR_SIZE / 2) };
        }
        lba += sectors as u32;
    }
    Ok(())
}

/// Writes `buf.len() / 512` sectors starting at `lba`, then flushes the
/// drive's write cache so the data is really on disk.
pub fn write_sectors(drive: Drive, mut lba: u32, buf: &[u8]) -> Result<(), AtaError> {
    assert!(buf.len() % SECTOR_SIZE == 0);
    let base = drive.base();
    let mut rest = buf;

    while !rest.is_empty() {
        let sectors = (rest.len() / SECTOR_SIZE).min(MAX_SECTORS);
        let (chunk, tail) = rest.split_at(sectors * SECTOR_SIZE);
        rest = tail;

        wait_not_busy(base)?;
        unsafe { issue(base, drive, lba, sectors, CMD_WRITE_SECTORS) };
        for sector in chunk.chunks_exact(SECTOR_SIZE) {
            wait_drq(base)?;
            unsafe { outsw(base + DATA, sector.as_ptr(), SECTOR_SIZE / 2) };
        }
        lba += sectors as u32;
    }

    wait_not_busy(base)?;
    unsafe {
        Port::<u8>::new(base + DRIVE_HEAD).write(drive.select());
        Port::<u8>::new(base + STATUS_CMD).write(CMD_FLUSH_CACHE);
    }
    wait_not_busy(base)?;
    Ok(())
}
