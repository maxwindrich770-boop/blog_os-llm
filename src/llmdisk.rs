//! Reads the LLMS model disk built by tools/llm_install.py.
//!
//! Layout (little-endian):
//!   header:  magic "LLMS" | u32 version | u32 count
//!   entries: name[24] | u32 model_format | u32 tok_format
//!            | u64 model_offset/size | u64 tok_offset/size  (= 64 bytes each)
//!   blobs start on 512-byte sector boundaries.

use crate::ata::{self, SECTOR_SIZE};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const FORMAT_F32: u32 = 0;
pub const FORMAT_Q8: u32 = 1;

/// TOC entry size on disk: name[24] + 2 x u32 + 4 x u64.
const ENTRY_SIZE: usize = 64;

#[derive(Clone)]
pub struct ModelEntry {
    pub name: String,
    pub model_format: u32,
    pub tok_format: u32,
    pub model_offset: u64,
    pub model_size: u64,
    pub tok_offset: u64,
    pub tok_size: u64,
}

/// A byte buffer backed by `u64` storage, so casting the contents to `f32`
/// slices later is always properly aligned.
pub struct AlignedBuf {
    storage: Vec<u64>,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        // Round up to whole sectors so it can be the target of disk reads.
        let padded = (len + SECTOR_SIZE - 1) / SECTOR_SIZE * SECTOR_SIZE;
        AlignedBuf { storage: vec![0u64; padded / 8], len }
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        let padded = self.storage.len() * 8;
        unsafe { core::slice::from_raw_parts_mut(self.storage.as_mut_ptr() as *mut u8, padded) }
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.storage.as_ptr() as *const u8, self.len) }
    }
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// Reads the table of contents. Errors are user-facing strings for the shell.
pub fn list() -> Result<Vec<ModelEntry>, &'static str> {
    let mut first = [0u8; SECTOR_SIZE];
    ata::read_sectors(ata::Drive::Models, 0, &mut first).map_err(|_| "no model disk (run tools/llm_install.py)")?;
    if &first[0..4] != b"LLMS" {
        return Err("model disk has no LLMS signature");
    }
    if read_u32(&first, 4) != 1 {
        return Err("model disk: unsupported version");
    }
    let count = read_u32(&first, 8) as usize;

    // The whole TOC may span multiple sectors for many models.
    let toc_len = 12 + count * ENTRY_SIZE;
    let mut toc = vec![0u8; (toc_len + SECTOR_SIZE - 1) / SECTOR_SIZE * SECTOR_SIZE];
    ata::read_sectors(ata::Drive::Models, 0, &mut toc).map_err(|e| match e {
            ata::AtaError::NoDrive => "model disk: no drive",
            ata::AtaError::Timeout => "model disk: timeout",
            ata::AtaError::Error(_) => "model disk: drive error",
        })?;

    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let e = 12 + i * ENTRY_SIZE;
        let name_raw = &toc[e..e + 24];
        let name_len = name_raw.iter().position(|&b| b == 0).unwrap_or(24);
        entries.push(ModelEntry {
            name: String::from_utf8_lossy(&name_raw[..name_len]).into_owned(),
            model_format: read_u32(&toc, e + 24),
            tok_format: read_u32(&toc, e + 28),
            model_offset: read_u64(&toc, e + 32),
            model_size: read_u64(&toc, e + 40),
            tok_offset: read_u64(&toc, e + 48),
            tok_size: read_u64(&toc, e + 56),
        });
    }
    Ok(entries)
}

pub fn find(name: &str) -> Result<ModelEntry, &'static str> {
    list()?
        .into_iter()
        .find(|e| e.name == name)
        .ok_or("model not found on disk (llm list)")
}

/// Loads one blob into an aligned heap buffer, reporting progress in percent.
pub fn load_blob(
    offset: u64,
    size: u64,
    mut progress: impl FnMut(usize),
) -> Result<AlignedBuf, &'static str> {
    assert!(offset % SECTOR_SIZE as u64 == 0);
    let mut buf = AlignedBuf::new(size as usize);
    let bytes = buf.as_bytes_mut();
    let total = bytes.len();
    let first_lba = (offset / SECTOR_SIZE as u64) as u32;

    // Read in 64 KiB slices so progress can be reported between them.
    const CHUNK: usize = 64 * 1024;
    let mut done = 0;
    while done < total {
        let n = CHUNK.min(total - done);
        ata::read_sectors(
            ata::Drive::Models,
            first_lba + (done / SECTOR_SIZE) as u32,
            &mut bytes[done..done + n],
        )
        .map_err(|e| match e {
            ata::AtaError::NoDrive => "model disk: no drive",
            ata::AtaError::Timeout => "model disk: timeout",
            ata::AtaError::Error(_) => "model disk: drive error",
        })?;
        done += n;
        progress(done * 100 / total);
    }
    Ok(buf)
}
