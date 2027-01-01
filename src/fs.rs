//! Filesystem: an in-memory tree, persisted to disk so it survives reboots.
//!
//! A simple tree of named nodes: directories hold children, files hold a
//! string body. Paths are slices of path components (`[]` = root, `["docs"]`
//! = /docs). All access goes through the global `FS` mutex; interrupt
//! handlers lock it freely, the main thread only inside `without_interrupts`
//! (in `sync`/`load`) — otherwise an IRQ could spin forever on a lock held
//! by the thread it interrupted.
//!
//! Persistence: every successful mutation sets `DIRTY`; the main thread's
//! idle loop calls `sync()`, which serializes the whole tree and writes it
//! to fs.img (secondary-master IDE drive) — whole-image rewrite, no
//! block-level bookkeeping. Disk I/O never happens in interrupt handlers.
//!
//! On-disk format ("JFS1"): magic (4) + payload length u32 LE (4) + one
//! serialized node (the root). Node: tag u8 (0 = dir, 1 = file) + name
//! length u8 + name bytes, then for dirs child count u32 + children,
//! for files body length u32 + body bytes. All integers little-endian.
//! After the root node the payload may carry an icon-position section:
//! "ICNS" + count u32 + per icon (name length u8 + name + x u32 + y u32).
//! Old images simply end after the tree — icons then get auto-laid out.

use crate::ata::{self, Drive, SECTOR_SIZE};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use lazy_static::lazy_static;
use spin::Mutex;
use x86_64::instructions::interrupts;

pub const MAX_NAME: usize = 16;

struct Node {
    name: String,
    kind: NodeKind,
}

enum NodeKind {
    Dir(Vec<Node>),
    File(String),
}

lazy_static! {
    static ref FS: Mutex<Node> = Mutex::new(Node {
        name: String::new(),
        kind: NodeKind::Dir(Vec::new()),
    });
}

/// Set on every successful mutation; cleared by `sync`.
static DIRTY: AtomicBool = AtomicBool::new(false);
/// Also set on every mutation (and by `load`); cleared by the desktop, which
/// reconciles its icons and the Explorer with the FS on the next frame. This
/// is how shell commands make their changes show up in the UI.
static UI_DIRTY: AtomicBool = AtomicBool::new(false);

fn mark_dirty() {
    DIRTY.store(true, Ordering::Release);
    UI_DIRTY.store(true, Ordering::Release);
}

/// Consumes the UI-refresh flag (desktop tick only).
pub fn take_ui_dirty() -> bool {
    UI_DIRTY.swap(false, Ordering::AcqRel)
}

/// Re-arms the UI-refresh flag (used to postpone a refresh mid-interaction).
pub fn mark_ui_dirty() {
    UI_DIRTY.store(true, Ordering::Release);
}

/// Arms a disk sync without a UI refresh — for changes that live outside the
/// tree but inside the image, like moved desktop icons.
pub fn mark_disk_dirty() {
    DIRTY.store(true, Ordering::Release);
}

/// Desktop icon positions read from the image at boot, waiting for the
/// desktop to pick them up (it consumes them in its first FS/UI sync).
static ICON_POS: Mutex<Vec<(String, usize, usize)>> = Mutex::new(Vec::new());

/// Consumes the loaded icon positions (desktop only, once after boot).
pub fn take_icon_positions() -> Vec<(String, usize, usize)> {
    core::mem::take(&mut *ICON_POS.lock())
}

/// Whether `path` resolves to an existing directory.
pub fn dir_exists(path: &[String]) -> bool {
    let mut root = FS.lock();
    resolve(&mut root, path).is_some()
}

/// Walks `path` from `root` down to the addressed directory.
fn resolve<'a>(root: &'a mut Node, path: &[String]) -> Option<&'a mut Vec<Node>> {
    let mut node = root;
    for part in path {
        let NodeKind::Dir(children) = &mut node.kind else {
            return None;
        };
        node = children.iter_mut().find(|c| &c.name == part)?;
    }
    match &mut node.kind {
        NodeKind::Dir(children) => Some(children),
        NodeKind::File(_) => None,
    }
}

/// Directory listing as (name, is_dir), directories first, each group sorted.
pub fn list(path: &[String]) -> Vec<(String, bool)> {
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, path) else {
        return Vec::new();
    };
    let mut entries: Vec<(String, bool)> = children
        .iter()
        .map(|c| (c.name.clone(), matches!(c.kind, NodeKind::Dir(_))))
        .collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    entries
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME
        && name.bytes().all(|b| b.is_ascii_graphic() && b != b'/')
}

pub fn create(path: &[String], name: &str, is_dir: bool) -> bool {
    if !valid_name(name) {
        return false;
    }
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, path) else {
        return false;
    };
    if children.iter().any(|c| c.name == name) {
        return false;
    }
    children.push(Node {
        name: name.to_string(),
        kind: if is_dir {
            NodeKind::Dir(Vec::new())
        } else {
            NodeKind::File(String::new())
        },
    });
    mark_dirty();
    true
}

pub fn rename(path: &[String], old: &str, new: &str) -> bool {
    if !valid_name(new) {
        return false;
    }
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, path) else {
        return false;
    };
    if old != new && children.iter().any(|c| c.name == new) {
        return false;
    }
    match children.iter_mut().find(|c| c.name == old) {
        Some(node) => {
            node.name = new.to_string();
            mark_dirty();
            true
        }
        None => false,
    }
}

/// Removes a file or a directory (directories go with all their contents).
pub fn remove(path: &[String], name: &str) -> bool {
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, path) else {
        return false;
    };
    let before = children.len();
    children.retain(|c| c.name != name);
    if children.len() != before {
        mark_dirty();
        true
    } else {
        false
    }
}

/// Reads a file's body. `None` if the path, the file, or a directory of that
/// name is what's there instead.
pub fn read(path: &[String], name: &str) -> Option<String> {
    let mut root = FS.lock();
    let children = resolve(&mut root, path)?;
    children
        .iter()
        .find(|c| c.name == name)
        .and_then(|c| match &c.kind {
            NodeKind::File(body) => Some(body.clone()),
            NodeKind::Dir(_) => None,
        })
}

/// Overwrites a file's body. Fails if the file doesn't exist.
pub fn write(path: &[String], name: &str, body: &str) -> bool {
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, path) else {
        return false;
    };
    match children.iter_mut().find(|c| c.name == name) {
        Some(Node { kind: NodeKind::File(old), .. }) => {
            *old = body.to_string();
            mark_dirty();
            true
        }
        _ => false,
    }
}

/// Moves an entry from one directory to another. Fails on a name collision
/// at the destination. Moving a directory into itself fails naturally: with
/// the node taken out of the tree, the destination path no longer resolves,
/// and the node is put back where it was.
pub fn move_entry(from: &[String], name: &str, to: &[String]) -> bool {
    if from == to {
        return false;
    }
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, from) else {
        return false;
    };
    let Some(pos) = children.iter().position(|c| c.name == name) else {
        return false;
    };
    let mut node = Some(children.remove(pos));
    if let Some(dest) = resolve(&mut root, to) {
        if !dest.iter().any(|c| c.name == name) {
            dest.push(node.take().unwrap());
            mark_dirty();
        }
    }
    match node {
        // The destination didn't take it — back to where it came from
        // (`from` still resolves: only one of its children was removed).
        Some(node) => {
            if let Some(children) = resolve(&mut root, from) {
                children.push(node);
            }
            false
        }
        None => true,
    }
}

fn clone_node(node: &Node) -> Node {
    Node {
        name: node.name.clone(),
        kind: match &node.kind {
            NodeKind::Dir(children) => NodeKind::Dir(children.iter().map(clone_node).collect()),
            NodeKind::File(body) => NodeKind::File(body.clone()),
        },
    }
}

/// Copies an entry (files whole, directories with all their contents) into
/// another directory under `new_name`. Fails on a name collision at the
/// destination or a bad name. Copying a folder into its own subtree is safe:
/// the clone is taken before it is inserted anywhere.
pub fn copy_entry(from: &[String], name: &str, to: &[String], new_name: &str) -> bool {
    if !valid_name(new_name) {
        return false;
    }
    let mut root = FS.lock();
    let Some(children) = resolve(&mut root, from) else {
        return false;
    };
    let Some(node) = children.iter().find(|c| c.name == name) else {
        return false;
    };
    let mut copy = clone_node(node);
    copy.name = new_name.to_string();
    let Some(dest) = resolve(&mut root, to) else {
        return false;
    };
    if dest.iter().any(|c| c.name == new_name) {
        return false;
    }
    dest.push(copy);
    mark_dirty();
    true
}

/// First `base`-derived name not yet taken in the directory: `new.txt`,
/// `new2.txt`, ... (extension supplied by the caller as part of `base`).
pub fn unique_name(path: &[String], base: &str, ext: &str) -> String {
    let existing = list(path);
    let mut n = 1;
    loop {
        let candidate = if n == 1 {
            alloc::format!("{}{}", base, ext)
        } else {
            alloc::format!("{}{}{}", base, n, ext)
        };
        if !existing.iter().any(|(name, _)| name == &candidate) {
            return candidate;
        }
        n += 1;
    }
}

// ------ persistence ------

const MAGIC: &[u8; 4] = b"JFS1";
const HEADER: usize = 8; // magic + payload length
/// fs.img is 1 MiB; a tree that serializes bigger than that is not saved.
const MAX_IMAGE: usize = 1024 * 1024;
/// Deserialization recursion cap — a corrupt image must not be able to
/// nest directories deep enough to blow the kernel stack.
const MAX_DEPTH: usize = 32;

fn serialize_node(node: &Node, out: &mut Vec<u8>) {
    match &node.kind {
        NodeKind::Dir(children) => {
            out.push(0);
            out.push(node.name.len() as u8);
            out.extend_from_slice(node.name.as_bytes());
            out.extend_from_slice(&(children.len() as u32).to_le_bytes());
            for child in children {
                serialize_node(child, out);
            }
        }
        NodeKind::File(body) => {
            out.push(1);
            out.push(node.name.len() as u8);
            out.extend_from_slice(node.name.as_bytes());
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body.as_bytes());
        }
    }
}

/// Byte cursor over the on-disk payload; every read is bounds-checked so a
/// corrupt image ends parsing with `None` instead of a panic.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let bytes = self.buf.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(bytes)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn string(&mut self, len: usize) -> Option<String> {
        Some(core::str::from_utf8(self.take(len)?).ok()?.to_string())
    }
}

fn deserialize_node(r: &mut Reader, depth: usize) -> Option<Node> {
    if depth > MAX_DEPTH {
        return None;
    }
    let tag = r.u8()?;
    let name_len = r.u8()? as usize;
    let name = r.string(name_len)?;
    let kind = match tag {
        0 => {
            let count = r.u32()? as usize;
            let mut children = Vec::new();
            for _ in 0..count {
                children.push(deserialize_node(r, depth + 1)?);
            }
            NodeKind::Dir(children)
        }
        1 => {
            let len = r.u32()? as usize;
            NodeKind::File(r.string(len)?)
        }
        _ => return None,
    };
    Some(Node { name, kind })
}

/// Loads the filesystem from fs.img at boot. Returns `false` when there is
/// no drive or no valid image (fresh disk) — the FS just starts empty.
pub fn load() -> bool {
    let mut first = [0u8; SECTOR_SIZE];
    if ata::read_sectors(Drive::Fs, 0, &mut first).is_err() {
        return false;
    }
    if &first[0..4] != MAGIC {
        return false; // fresh/blank image
    }
    let payload = u32::from_le_bytes(first[4..8].try_into().unwrap()) as usize;
    if payload > MAX_IMAGE - HEADER {
        return false;
    }
    let mut image = vec![0u8; (HEADER + payload).next_multiple_of(SECTOR_SIZE)];
    if ata::read_sectors(Drive::Fs, 0, &mut image).is_err() {
        return false;
    }
    let mut reader = Reader { buf: &image[HEADER..HEADER + payload], pos: 0 };
    let Some(root) = deserialize_node(&mut reader, 0) else {
        return false;
    };
    if !matches!(root.kind, NodeKind::Dir(_)) {
        return false;
    }
    // Optional icon-position section after the tree (missing in old images).
    let mut positions = Vec::new();
    if reader.take(4) == Some(&b"ICNS"[..]) {
        if let Some(count) = reader.u32() {
            for _ in 0..count {
                let Some(len) = reader.u8() else { break };
                let Some(name) = reader.string(len as usize) else { break };
                let (Some(x), Some(y)) = (reader.u32(), reader.u32()) else { break };
                positions.push((name, x as usize, y as usize));
            }
        }
    }
    *ICON_POS.lock() = positions;
    interrupts::without_interrupts(|| {
        *FS.lock() = root;
    });
    // Not mark_dirty(): the desktop must pick up the loaded entries, but
    // writing the image straight back would be pointless.
    UI_DIRTY.store(true, Ordering::Release);
    true
}

/// Writes the tree to fs.img if anything changed since the last sync.
/// Main thread only (the idle loop) — PIO polling has no business inside an
/// interrupt handler. The snapshot is taken with interrupts off (see module
/// docs); the slow disk write happens after, with interrupts back on.
pub fn sync() {
    if !DIRTY.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut image = Vec::new();
    image.extend_from_slice(MAGIC);
    image.extend_from_slice(&[0u8; 4]); // payload length, patched below
    interrupts::without_interrupts(|| {
        serialize_node(&FS.lock(), &mut image);
    });
    // Icon-position section (takes the DESKTOP lock — after the FS lock is
    // released, never nested).
    image.extend_from_slice(b"ICNS");
    let positions = crate::desktop::icon_positions();
    image.extend_from_slice(&(positions.len() as u32).to_le_bytes());
    for (name, x, y) in &positions {
        image.push(name.len() as u8);
        image.extend_from_slice(name.as_bytes());
        image.extend_from_slice(&(*x as u32).to_le_bytes());
        image.extend_from_slice(&(*y as u32).to_le_bytes());
    }
    if image.len() > MAX_IMAGE {
        // Tree outgrew the disk image; keep running from RAM. (Not re-marked
        // dirty — retrying every idle iteration would spin forever.)
        return;
    }
    let payload = (image.len() - HEADER) as u32;
    image[4..8].copy_from_slice(&payload.to_le_bytes());
    image.resize(image.len().next_multiple_of(SECTOR_SIZE), 0);
    let _ = ata::write_sectors(Drive::Fs, 0, &image);
}
