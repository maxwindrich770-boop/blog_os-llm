//! Graphical desktop environment (1800x1169, 16 colors).
//!
//! Everything renders into a byte-per-pixel backbuffer; only the changed
//! screen regions are blitted to VRAM (see `vga::blit`). The desktop shows
//! draggable icons (the Terminal and Explorer apps, plus every file/folder
//! in the filesystem root), a right-click context menu for creating,
//! renaming and deleting files/folders, and up to three windows (Terminal,
//! Explorer, Editor) with a z-order. Files and folders move between
//! directories by drag and drop: icons drop onto folder icons or into the
//! Explorer, Explorer rows drag out onto the desktop or onto folders. The
//! mouse cursor is an arrow bitmap drawn on top of everything.
//!
//! Rendering runs at 60 Hz: input handlers only update state and record
//! which screen regions became dirty; the PIT timer interrupt calls `tick`,
//! which renders and blits one frame covering everything that changed since
//! the last one.

use crate::fs;
use crate::mouse::MouseEvent;
use crate::shell;
use crate::vga::{self, Color, HEIGHT, WIDTH};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};
use lazy_static::lazy_static;
use spin::Mutex;

// The 8x8 font is far too small at this resolution — every glyph is drawn
// scaled up by SCALE (each font pixel becomes a SCALE x SCALE block).
const SCALE: usize = 2;
const CELL: usize = 8 * SCALE; // character cell size in pixels

// Terminal content grid, plus black padding around it (cmd.exe look).
const TERM_COLS: usize = 100;
const TERM_ROWS: usize = 40;
const TERM_PAD: usize = 6;

// Window geometry: border, then title bar, then the content area.
const BORDER: usize = 2;
const TITLE_H: usize = 24;
const WIN_W: usize = TERM_COLS * CELL + 2 * BORDER + 2 * TERM_PAD;
const WIN_H: usize = TITLE_H + TERM_ROWS * CELL + 2 * BORDER + 2 * TERM_PAD;
const CLOSE_W: usize = 24; // close button width at the title bar's right end

// Explorer window: one directory entry per row, scrollbar on the right.
const EXP_COLS: usize = 44;
const EXP_ROWS: usize = 24;
const ROW_H: usize = 20;
const SCROLL_W: usize = 20; // scrollbar width
const SB_BTN: usize = 20; // up/down button height
const EXP_W: usize = EXP_COLS * CELL + SCROLL_W + 2 * BORDER;
const EXP_H: usize = TITLE_H + EXP_ROWS * ROW_H + 2 * BORDER;

// Editor window: a text grid like the terminal, but white with black text.
const EDIT_COLS: usize = 80;
const EDIT_ROWS: usize = 30;
const EDIT_W: usize = EDIT_COLS * CELL + 2 * BORDER;
const EDIT_H: usize = TITLE_H + EDIT_ROWS * CELL + 2 * BORDER;
const SAVE_W: usize = 76; // "Save" button in the editor's title bar

// Desktop icons: pictogram plus a label underneath.
const ICON_W: usize = 56;
const ICON_H: usize = 42;
const LABEL_H: usize = 22;
// Grid spacing for auto-placed icons (free_slot).
const SLOT_X: usize = ICON_W + 44;
const SLOT_Y: usize = ICON_H + LABEL_H + 30;
// Movement below this many pixels still counts as a click, not a drag.
const DRAG_THRESHOLD: i32 = 4;

// Context menu geometry.
const MENU_W: usize = 240;
const MENU_ITEM_H: usize = 26;

// Mouse cursor bitmap: 0 = transparent, 1 = black outline, 2 = white fill.
const CURSOR_W: usize = 8;
const CURSOR_H: usize = 12;
const CURSOR: [[u8; CURSOR_W]; CURSOR_H] = [
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 2, 1, 0, 0, 0, 0],
    [1, 2, 2, 2, 1, 0, 0, 0],
    [1, 2, 2, 2, 2, 1, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 0],
    [1, 2, 2, 2, 2, 2, 2, 1],
    [1, 2, 2, 1, 1, 1, 1, 1],
    [1, 2, 1, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0],
];

/// A rectangle in screen pixels, used to track which regions need blitting.
#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// The terminal's text state: its own character grid that the shell writes
/// into, plus the current input line. Pixel rendering happens in `Desktop`.
struct Terminal {
    grid: Vec<u8>,
    cur_row: usize,
    cur_col: usize,
    input: String,
    /// Byte position inside `input` the text cursor sits at (arrow
    /// left/right move it; typing inserts there).
    input_pos: usize,
    /// Past command lines, oldest first; arrow up/down walks them.
    history: Vec<String>,
    /// Index into `history` while browsing, `None` when on the live line.
    hist_pos: Option<usize>,
    /// The live input stashed away while browsing the history.
    saved_input: String,
}

impl Terminal {
    fn new() -> Terminal {
        let mut term = Terminal {
            grid: vec![b' '; TERM_COLS * TERM_ROWS],
            cur_row: 0,
            cur_col: 0,
            input: String::new(),
            input_pos: 0,
            history: Vec::new(),
            hist_pos: None,
            saved_input: String::new(),
        };
        use fmt::Write;
        let _ = writeln!(term, "blog_os [Version 0.1.0]");
        let _ = writeln!(term, "(c) 2026 blog_os. Type 'help' for commands.");
        let _ = writeln!(term);
        term.show_prompt();
        term
    }

    fn show_prompt(&mut self) {
        // Async llm output is on its way: the main thread prints the prompt
        // itself once it's done (llm::job::finish).
        if crate::llm::job::output_pending() {
            return;
        }
        if crate::llm::job::in_session() {
            for b in b"llm" {
                self.put_byte(*b);
            }
        } else {
            // cmd.exe style: `C:\docs>` — display only, commands still take
            // forward-slash paths.
            self.put_byte(b'C');
            self.put_byte(b':');
            for b in shell::cwd_display().bytes() {
                self.put_byte(if b == b'/' { b'\\' } else { b });
            }
        }
        self.put_byte(b'>');
        self.put_byte(b' ');
    }

    fn put_byte(&mut self, byte: u8) {
        if self.cur_col >= TERM_COLS {
            self.newline();
        }
        self.grid[self.cur_row * TERM_COLS + self.cur_col] = byte;
        self.cur_col += 1;
    }

    fn newline(&mut self) {
        self.cur_col = 0;
        if self.cur_row + 1 < TERM_ROWS {
            self.cur_row += 1;
        } else {
            // Scroll the grid up one row, blank the last row.
            self.grid.copy_within(TERM_COLS.., 0);
            let last = (TERM_ROWS - 1) * TERM_COLS;
            self.grid[last..].fill(b' ');
        }
    }

    fn backspace(&mut self) {
        if self.cur_col > 0 {
            self.cur_col -= 1;
            self.grid[self.cur_row * TERM_COLS + self.cur_col] = b' ';
        }
    }

    /// Moves the grid cursor back one cell, wrapping to the previous row
    /// (unlike `backspace` it doesn't blank the cell). Can't cross a scroll,
    /// like the other cursor walking here.
    fn cursor_back(&mut self) {
        if self.cur_col > 0 {
            self.cur_col -= 1;
        } else if self.cur_row > 0 {
            self.cur_row -= 1;
            self.cur_col = TERM_COLS - 1;
        }
    }

    /// Moves the grid cursor forward one cell, wrapping to the next row.
    fn cursor_fwd(&mut self) {
        if self.cur_col + 1 >= TERM_COLS && self.cur_row + 1 < TERM_ROWS {
            self.cur_col = 0;
            self.cur_row += 1;
        } else {
            self.cur_col += 1;
        }
    }

    /// Arrow left/right: move the input cursor one character.
    fn move_cursor(&mut self, right: bool) {
        if right {
            if self.input_pos < self.input.len() {
                self.input_pos += 1;
                self.cursor_fwd();
            }
        } else if self.input_pos > 0 {
            self.input_pos -= 1;
            self.cursor_back();
        }
    }

    /// Repaints `input[from..]` starting at the current grid cursor, plus
    /// `blanks` clearing spaces, then walks the grid cursor back to the cell
    /// matching `input_pos`. Precondition: the grid cursor sits at the cell
    /// of byte `from`. Like `replace_input`, a scroll mid-repaint (an input
    /// wrapping past the last row) leaves the walk-back off by a row.
    fn redraw_tail(&mut self, from: usize, blanks: usize) {
        let tail: alloc::vec::Vec<u8> = self.input.as_bytes()[from..].to_vec();
        for b in tail {
            self.put_byte(b);
        }
        for _ in 0..blanks {
            self.put_byte(b' ');
        }
        for _ in 0..self.input.len() - self.input_pos + blanks {
            self.cursor_back();
        }
    }

    /// Puts the grid cursor (and `input_pos`) at the end of the input.
    fn cursor_to_end(&mut self) {
        while self.input_pos < self.input.len() {
            self.move_cursor(true);
        }
    }

    /// Replaces the displayed input line (history browsing, completion).
    /// Erases with backspaces, so like backspace itself it can't cross a
    /// line wrap — history entries that long redraw incompletely.
    fn replace_input(&mut self, new: String) {
        self.cursor_to_end();
        for _ in 0..self.input.len() {
            self.backspace();
        }
        self.input = new;
        self.input_pos = self.input.len();
        for b in self.input.clone().bytes() {
            self.put_byte(b);
        }
    }

    /// Arrow up/down: walk the command history, oldest to newest; walking
    /// past the newest entry restores the stashed live input.
    fn handle_arrow(&mut self, up: bool) {
        let new_pos = match (self.hist_pos, up) {
            (None, true) if !self.history.is_empty() => Some(self.history.len() - 1),
            (Some(p), true) => Some(p.saturating_sub(1)),
            (Some(p), false) if p + 1 < self.history.len() => Some(p + 1),
            (Some(_), false) => None,
            _ => return,
        };
        if self.hist_pos.is_none() {
            self.saved_input = self.input.clone();
        }
        self.hist_pos = new_pos;
        let line = match new_pos {
            Some(p) => self.history[p].clone(),
            None => self.saved_input.clone(),
        };
        self.replace_input(line);
    }

    /// Tab: complete the input's last token (command or path). Only with the
    /// cursor at the end of the line — completing mid-line makes no sense.
    fn complete(&mut self) {
        if self.input_pos < self.input.len() {
            return;
        }
        match shell::complete(&self.input) {
            shell::Completion::None => {}
            shell::Completion::Append(suffix) => {
                for b in suffix.bytes() {
                    self.put_byte(b);
                }
                self.input.push_str(&suffix);
                self.input_pos = self.input.len();
            }
            shell::Completion::Options(names) => {
                // Ambiguous: list the candidates, then repaint prompt+input.
                self.newline();
                use fmt::Write;
                let _ = writeln!(self, "{}", names.join("  "));
                self.show_prompt();
                for b in self.input.clone().bytes() {
                    self.put_byte(b);
                }
            }
        }
    }

    /// Called for every decoded keyboard character while the terminal is open.
    fn handle_key(&mut self, c: char) {
        match c {
            '\n' => {
                self.cursor_to_end();
                self.newline();
                let line = self.input.clone();
                self.input.clear();
                self.input_pos = 0;
                self.hist_pos = None;
                if !line.trim().is_empty() && self.history.last() != Some(&line) {
                    self.history.push(line.clone());
                }
                shell::execute(line.trim(), self);
                self.show_prompt();
            }
            '\t' => self.complete(),
            '\u{8}' => {
                if self.input_pos > 0 {
                    self.input_pos -= 1;
                    self.input.remove(self.input_pos);
                    self.cursor_back();
                    self.redraw_tail(self.input_pos, 1);
                }
            }
            c if c.is_ascii_graphic() || c == ' ' => {
                self.input.insert(self.input_pos, c);
                self.input_pos += 1;
                self.redraw_tail(self.input_pos - 1, 0);
            }
            _ => {}
        }
    }
}

impl fmt::Write for Terminal {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for byte in s.bytes() {
            match byte {
                b'\n' => self.newline(),
                0x20..=0x7e => self.put_byte(byte),
                _ => self.put_byte(0x7f), // rendered as the fallback box glyph
            }
        }
        Ok(())
    }
}

impl shell::Console for Terminal {
    fn clear(&mut self) {
        self.grid.fill(b' ');
        self.cur_row = 0;
        self.cur_col = 0;
    }
}

/// The Explorer's state: the directory it is showing and a cached listing.
/// The cache is refreshed on navigation and after every filesystem change —
/// rendering must not hit the FS lock 60 times a second.
struct Explorer {
    path: Vec<String>,
    entries: Vec<(String, bool)>, // (name, is_dir)
    scroll: usize,                // first visible row (".." counts as a row)
}

impl Explorer {
    fn new() -> Explorer {
        let mut explorer = Explorer { path: Vec::new(), entries: Vec::new(), scroll: 0 };
        explorer.refresh();
        explorer
    }

    fn refresh(&mut self) {
        self.entries = fs::list(&self.path);
        self.scroll = self.scroll.min(self.max_scroll());
    }

    /// All rows, including the ".." row in subdirectories.
    fn total_rows(&self) -> usize {
        self.entries.len() + !self.path.is_empty() as usize
    }

    fn max_scroll(&self) -> usize {
        self.total_rows().saturating_sub(EXP_ROWS)
    }

    fn scroll_by(&mut self, delta: i32) {
        let new = (self.scroll as i32 + delta).clamp(0, self.max_scroll() as i32);
        self.scroll = new as usize;
    }

    /// Enters a directory (or `None` = one level up), resetting the scroll.
    fn navigate(&mut self, into: Option<String>) {
        match into {
            Some(name) => self.path.push(name),
            None => {
                self.path.pop();
            }
        }
        self.scroll = 0;
        self.refresh();
    }

    fn title(&self) -> String {
        let mut title = String::from("Explorer - /");
        title.push_str(&self.path.join("/"));
        title
    }
}

/// The text editor's state: which file is open, its lines, and the cursor.
struct Editor {
    path: Vec<String>,
    name: String,
    lines: Vec<String>,
    cur_row: usize,
    cur_col: usize,
    scroll: usize,     // first visible line
    scroll_col: usize, // first visible column (long lines scroll sideways)
    modified: bool,
}

impl Editor {
    fn new() -> Editor {
        Editor {
            path: Vec::new(),
            name: String::new(),
            lines: vec![String::new()],
            cur_row: 0,
            cur_col: 0,
            scroll: 0,
            scroll_col: 0,
            modified: false,
        }
    }

    /// Loads a file into the editor, replacing whatever was open before.
    fn open(&mut self, path: &[String], name: &str) {
        let body = fs::read(path, name).unwrap_or_default();
        self.path = path.to_vec();
        self.name = name.to_string();
        self.lines = body.split('\n').map(String::from).collect();
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        self.cur_row = 0;
        self.cur_col = 0;
        self.scroll = 0;
        self.scroll_col = 0;
        self.modified = false;
    }

    fn save(&mut self) {
        let body = self.lines.join("\n");
        if fs::write(&self.path, &self.name, &body) {
            self.modified = false;
        }
    }

    fn title(&self) -> String {
        let mut title = String::from("Edit - ");
        title.push_str(&self.name);
        if self.modified {
            title.push('*');
        }
        title
    }

    /// Keeps the cursor inside the visible window, both axes.
    fn clamp_scroll(&mut self) {
        if self.cur_row < self.scroll {
            self.scroll = self.cur_row;
        }
        if self.cur_row >= self.scroll + EDIT_ROWS {
            self.scroll = self.cur_row - EDIT_ROWS + 1;
        }
        if self.cur_col < self.scroll_col {
            self.scroll_col = self.cur_col;
        }
        if self.cur_col >= self.scroll_col + EDIT_COLS {
            self.scroll_col = self.cur_col - EDIT_COLS + 1;
        }
    }

    fn handle_key(&mut self, c: char) {
        match c {
            '\n' => {
                let rest = self.lines[self.cur_row].split_off(self.cur_col);
                self.cur_row += 1;
                self.lines.insert(self.cur_row, rest);
                self.cur_col = 0;
                self.modified = true;
            }
            '\u{8}' => {
                if self.cur_col > 0 {
                    self.cur_col -= 1;
                    self.lines[self.cur_row].remove(self.cur_col);
                    self.modified = true;
                } else if self.cur_row > 0 {
                    // Backspace at the line start: join with the line above.
                    let line = self.lines.remove(self.cur_row);
                    self.cur_row -= 1;
                    self.cur_col = self.lines[self.cur_row].len();
                    self.lines[self.cur_row].push_str(&line);
                    self.modified = true;
                }
            }
            // Ctrl+S (see interrupts.rs: Ctrl+letter decodes as U+0013).
            '\u{13}' => self.save(),
            c if c.is_ascii_graphic() || c == ' ' => {
                self.lines[self.cur_row].insert(self.cur_col, c);
                self.cur_col += 1;
                self.modified = true;
            }
            _ => {}
        }
        self.clamp_scroll();
    }

    /// Arrow keys: move the cursor, clamped to the text.
    fn arrow(&mut self, arrow: Arrow) {
        match arrow {
            Arrow::Up => self.cur_row = self.cur_row.saturating_sub(1),
            Arrow::Down => {
                if self.cur_row + 1 < self.lines.len() {
                    self.cur_row += 1;
                }
            }
            Arrow::Left => {
                if self.cur_col > 0 {
                    self.cur_col -= 1;
                } else if self.cur_row > 0 {
                    self.cur_row -= 1;
                    self.cur_col = self.lines[self.cur_row].len();
                }
            }
            Arrow::Right => {
                if self.cur_col < self.lines[self.cur_row].len() {
                    self.cur_col += 1;
                } else if self.cur_row + 1 < self.lines.len() {
                    self.cur_row += 1;
                    self.cur_col = 0;
                }
            }
        }
        self.cur_col = self.cur_col.min(self.lines[self.cur_row].len());
        self.clamp_scroll();
    }

    /// Puts the cursor at the clicked character cell.
    fn click(&mut self, col: usize, row: usize) {
        self.cur_row = (self.scroll + row).min(self.lines.len() - 1);
        self.cur_col = (self.scroll_col + col).min(self.lines[self.cur_row].len());
    }
}

#[derive(Clone, Copy, PartialEq)]
enum IconKind {
    Terminal,
    Explorer,
    File,
    Dir,
}

struct Icon {
    kind: IconKind,
    name: String,
    x: usize,
    y: usize,
}

impl Icon {
    /// App icons are fixed fixtures: no rename, no delete.
    fn is_app(&self) -> bool {
        matches!(self.kind, IconKind::Terminal | IconKind::Explorer)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum WinKind {
    Terminal,
    Explorer,
    Editor,
}

/// Arrow keys, routed to the front-most window (see `handle_arrow_key`).
#[derive(Clone, Copy, PartialEq)]
pub enum Arrow {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Clone, Copy, PartialEq)]
enum MenuAction {
    NewFile,
    NewFolder,
    Open,
    Rename,
    Delete,
}

impl MenuAction {
    fn label(self) -> &'static [u8] {
        match self {
            MenuAction::NewFile => b"New Text File",
            MenuAction::NewFolder => b"New Folder",
            MenuAction::Open => b"Open",
            MenuAction::Rename => b"Rename",
            MenuAction::Delete => b"Delete",
        }
    }
}

/// What a context menu was opened on — decides what its actions act on.
#[derive(Clone, PartialEq)]
enum MenuTarget {
    /// A desktop icon (by index).
    Icon(usize),
    /// The desktop background: create in the root, icon at the menu spot.
    Desktop,
    /// An Explorer row: an entry in the Explorer's directory.
    Row(String, bool), // (name, is_dir)
    /// The Explorer's empty space: create in the Explorer's directory.
    Explorer,
}

struct Menu {
    x: usize,
    y: usize,
    items: Vec<MenuAction>,
    target: MenuTarget,
}

/// An icon press that may still turn out to be either a click or a drag.
struct IconDrag {
    idx: usize,
    off_x: i32, // cursor offset from the icon's top-left at press time
    off_y: i32,
    moved: bool,
}

/// An Explorer row press that may become a click (navigate/open) or a drag
/// out of the window (move the entry somewhere else).
struct RowDrag {
    name: String,
    is_dir: bool,
    is_up: bool, // the ".." row: navigates on click, never drags
    press_x: i32,
    press_y: i32,
    moved: bool,
}

// More dirty rects per frame than this collapses into one full repaint.
const MAX_DIRTY: usize = 16;
// Text cursor blink interval in timer ticks (30 of 60 per second = 2 Hz).
const BLINK_TICKS: u32 = 30;

pub struct Desktop {
    buffer: Vec<u8>, // byte-per-pixel scene, WIDTH * HEIGHT
    term: Terminal,
    term_open: bool,
    win_x: usize, // terminal window top-left in pixels
    win_y: usize,
    explorer: Explorer,
    expl_open: bool,
    exp_x: usize,
    exp_y: usize,
    editor: Editor,
    edit_open: bool,
    ed_x: usize,
    ed_y: usize,
    /// The window z-order, back to front. The last open one gets the keys.
    z: Vec<WinKind>,
    icons: Vec<Icon>,
    menu: Option<Menu>,
    /// Icon index whose label is being edited, plus the edit buffer.
    renaming: Option<usize>,
    /// Explorer entry (by original name) being renamed — same buffer.
    exp_renaming: Option<String>,
    rename_buf: String,
    /// Windows-style select-all at rename start: the first typed character
    /// replaces the whole name, backspace clears it.
    rename_selected: bool,
    mouse_x: i32,
    mouse_y: i32,
    left_down: bool,
    right_down: bool,
    // While dragging a window: which one, and the cursor offset (in pixels)
    // from its top-left.
    win_drag: Option<(WinKind, i32, i32)>,
    icon_drag: Option<IconDrag>,
    row_drag: Option<RowDrag>,
    // Screen regions that changed since the last frame.
    dirty: Vec<Rect>,
    // True when the scene itself changed (text, window position, open/close)
    // and must be fully re-rendered. Pure mouse moves leave it false — then
    // only the saved pixels under the cursor are restored, which is far
    // cheaper than re-rendering the whole scene 60 times a second.
    scene_dirty: bool,
    // The scene pixels the cursor currently covers, and where.
    cursor_backup: Option<(usize, usize, [u8; CURSOR_W * CURSOR_H * SCALE * SCALE])>,
    ticks: u32,
    cursor_visible: bool, // blinking text cursor state
}

impl Desktop {
    fn new() -> Desktop {
        Desktop {
            buffer: vec![0; WIDTH * HEIGHT],
            term: Terminal::new(),
            term_open: true,
            win_x: 170,
            win_y: 60,
            explorer: Explorer::new(),
            expl_open: false,
            exp_x: 180,
            exp_y: 140,
            editor: Editor::new(),
            edit_open: false,
            ed_x: 140,
            ed_y: 100,
            z: vec![WinKind::Explorer, WinKind::Editor, WinKind::Terminal],
            // FS root entries (loaded from disk or created via the shell) get
            // their icons from sync_fs_ui on the first tick — fs::load and
            // every mutation arm the UI_DIRTY flag.
            icons: vec![
                Icon { kind: IconKind::Terminal, name: "Terminal".to_string(), x: 24, y: 24 },
                Icon { kind: IconKind::Explorer, name: "Explorer".to_string(), x: 24, y: 24 + SLOT_Y },
            ],
            menu: None,
            renaming: None,
            exp_renaming: None,
            rename_buf: String::new(),
            rename_selected: false,
            mouse_x: WIDTH as i32 / 2,
            mouse_y: HEIGHT as i32 / 2,
            left_down: false,
            right_down: false,
            win_drag: None,
            icon_drag: None,
            row_drag: None,
            dirty: Vec::new(),
            scene_dirty: true,
            cursor_backup: None,
            ticks: 0,
            cursor_visible: true,
        }
    }

    // ------ drawing primitives (into the backbuffer only) ------

    fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: Color) {
        for row in y..(y + h).min(HEIGHT) {
            let start = row * WIDTH + x;
            let end = row * WIDTH + (x + w).min(WIDTH);
            self.buffer[start..end].fill(color as u8);
        }
    }

    /// Draws text with a transparent background (only the glyph pixels).
    /// Each font pixel is rendered as a SCALE x SCALE block.
    fn draw_text(&mut self, x: usize, y: usize, text: &[u8], color: Color) {
        for (i, &byte) in text.iter().enumerate() {
            let glyph = crate::font::glyph(byte);
            for (line, &bits) in glyph.iter().enumerate() {
                for bit in 0..8 {
                    if bits & (0x80 >> bit) != 0 {
                        self.fill_rect(
                            x + i * CELL + bit * SCALE,
                            y + line * SCALE,
                            SCALE,
                            SCALE,
                            color,
                        );
                    }
                }
            }
        }
    }

    /// Draws one terminal cell: background plus glyph.
    fn draw_char_cell(&mut self, x: usize, y: usize, byte: u8, fg: Color, bg: Color) {
        self.fill_rect(x, y, CELL, CELL, bg);
        self.draw_text(x, y, &[byte], fg);
    }

    // ------ scene rendering ------

    /// Renders the whole scene (without the mouse cursor) into the
    /// backbuffer. Memory-only and cheap — VRAM cost is decided by which
    /// rectangles get blitted afterwards.
    fn render(&mut self) {
        self.fill_rect(0, 0, WIDTH, HEIGHT, Color::Cyan);
        for i in 0..self.icons.len() {
            self.draw_icon(i);
        }
        // Windows back to front.
        for i in 0..self.z.len() {
            match self.z[i] {
                WinKind::Terminal if self.term_open => self.draw_terminal_window(),
                WinKind::Explorer if self.expl_open => self.draw_explorer_window(),
                WinKind::Editor if self.edit_open => self.draw_editor_window(),
                _ => {}
            }
        }
        // A dragged Explorer entry travels as a small label next to the cursor.
        let ghost = self
            .row_drag
            .as_ref()
            .filter(|d| d.moved)
            .map(|d| (d.name.clone(), d.is_dir));
        if let Some((name, is_dir)) = ghost {
            let rect = self.ghost_rect();
            let color = if is_dir { Color::Blue } else { Color::Black };
            self.fill_rect(rect.x, rect.y, rect.w, rect.h, Color::White);
            self.draw_text(rect.x + 1, rect.y + 1, name.as_bytes(), color);
        }
        if self.menu.is_some() {
            self.draw_menu();
        }
    }

    /// Brings a window to the front of the z-order (and gives it the keys).
    fn focus(&mut self, kind: WinKind) {
        if self.z.last() != Some(&kind) {
            self.z.retain(|k| *k != kind);
            self.z.push(kind);
            self.mark_all_dirty();
        }
    }

    fn draw_icon(&mut self, i: usize) {
        let (kind, x, y) = {
            let icon = &self.icons[i];
            (icon.kind, icon.x, icon.y)
        };
        match kind {
            IconKind::Terminal => {
                // Monitor: light gray casing, black screen, green prompt.
                self.fill_rect(x, y, ICON_W, ICON_H - 12, Color::LightGray);
                self.fill_rect(x + 4, y + 4, ICON_W - 8, ICON_H - 20, Color::Black);
                self.draw_text(x + 8, y + 9, b">_", Color::LightGreen);
                self.fill_rect(x + ICON_W / 2 - 4, y + ICON_H - 12, 8, 6, Color::DarkGray);
                self.fill_rect(x + ICON_W / 2 - 11, y + ICON_H - 6, 22, 4, Color::DarkGray);
            }
            IconKind::Explorer => {
                // File cabinet: gray body with two drawers.
                self.fill_rect(x + 8, y, ICON_W - 16, ICON_H - 2, Color::LightGray);
                self.fill_rect(x + 12, y + 5, ICON_W - 24, 12, Color::DarkGray);
                self.fill_rect(x + 12, y + 23, ICON_W - 24, 12, Color::DarkGray);
                self.fill_rect(x + ICON_W / 2 - 4, y + 9, 8, 3, Color::White);
                self.fill_rect(x + ICON_W / 2 - 4, y + 27, 8, 3, Color::White);
            }
            IconKind::Dir => {
                // Folder: yellow tab plus body.
                self.fill_rect(x + 5, y + 6, 20, 7, Color::Yellow);
                self.fill_rect(x + 5, y + 12, ICON_W - 10, ICON_H - 16, Color::Yellow);
                self.fill_rect(x + 5, y + 12, ICON_W - 10, 3, Color::Brown);
            }
            IconKind::File => {
                // Page: white sheet, folded corner, text lines.
                self.fill_rect(x + 11, y, ICON_W - 22, ICON_H - 2, Color::White);
                self.fill_rect(x + ICON_W - 19, y, 8, 8, Color::Cyan);
                self.fill_rect(x + ICON_W - 19, y + 8, 8, 1, Color::DarkGray);
                self.fill_rect(x + ICON_W - 20, y, 1, 9, Color::DarkGray);
                for line in 0..4 {
                    self.fill_rect(x + 15, y + 14 + line * 6, ICON_W - 30, 2, Color::DarkGray);
                }
            }
        }

        // Label centered under the pictogram; while renaming, the edit buffer
        // is shown on a white background with a text cursor.
        if self.renaming == Some(i) {
            let label: Vec<u8> = self.rename_buf.bytes().chain([b'_']).collect();
            let label_x = (x + ICON_W / 2).saturating_sub(label.len() * CELL / 2);
            // Selected (rename just started): blue background, white text.
            let (bg, fg) = if self.rename_selected {
                (Color::Blue, Color::White)
            } else {
                (Color::White, Color::Black)
            };
            self.fill_rect(label_x - 1, y + ICON_H + 3, label.len() * CELL + 2, CELL + 2, bg);
            self.draw_text(label_x, y + ICON_H + 4, &label, fg);
        } else {
            let label = self.icons[i].name.clone();
            let label_x = (x + ICON_W / 2).saturating_sub(label.len() * CELL / 2);
            self.draw_text(label_x, y + ICON_H + 4, label.as_bytes(), Color::White);
        }
    }

    /// Window chrome shared by all windows: frame, title bar, close button.
    /// The title bar color is per-window (blue = classic, black = cmd.exe).
    fn draw_frame(&mut self, x: usize, y: usize, w: usize, h: usize, title: &[u8], bar: Color) {
        self.fill_rect(x, y, w, h, Color::LightGray);
        self.fill_rect(x + BORDER, y + BORDER, w - 2 * BORDER, TITLE_H, bar);
        let max_chars = (w - 2 * BORDER - CLOSE_W - 8) / CELL;
        let title = &title[..title.len().min(max_chars)];
        self.draw_text(x + BORDER + 6, y + BORDER + 4, title, Color::White);
        let close_x = x + w - BORDER - CLOSE_W;
        self.fill_rect(close_x, y + BORDER, CLOSE_W, TITLE_H, Color::Red);
        self.draw_text(close_x + 4, y + BORDER + 4, b"x", Color::White);
    }

    fn draw_terminal_window(&mut self) {
        let (x, y) = (self.win_x, self.win_y);
        // cmd.exe look: black title bar with the ">_" mini icon, black
        // content with light gray text, padding around the grid.
        self.draw_frame(x, y, WIN_W, WIN_H, b"", Color::Black);
        self.draw_text(x + BORDER + 6, y + BORDER + 4, b">_", Color::LightGreen);
        self.draw_text(x + BORDER + 6 + 2 * CELL + 8, y + BORDER + 4, b"Command Prompt", Color::White);

        // Content area: padding plus grid, all on black.
        self.fill_rect(
            x + BORDER,
            y + BORDER + TITLE_H,
            WIN_W - 2 * BORDER,
            WIN_H - 2 * BORDER - TITLE_H,
            Color::Black,
        );
        let content_x = x + BORDER + TERM_PAD;
        let content_y = y + BORDER + TITLE_H + TERM_PAD;
        for row in 0..TERM_ROWS {
            for col in 0..TERM_COLS {
                self.draw_char_cell(
                    content_x + col * CELL,
                    content_y + row * CELL,
                    self.term.grid[row * TERM_COLS + col],
                    Color::LightGray,
                    Color::Black,
                );
            }
        }

        // Text cursor at the input position (blinks at 2 Hz).
        if self.cursor_visible && self.term.cur_col < TERM_COLS {
            self.draw_text(
                content_x + self.term.cur_col * CELL,
                content_y + self.term.cur_row * CELL,
                b"_",
                Color::LightGray,
            );
        }
    }

    fn draw_explorer_window(&mut self) {
        let (x, y) = (self.exp_x, self.exp_y);
        let title = self.explorer.title();
        self.draw_frame(x, y, EXP_W, EXP_H, title.as_bytes(), Color::Blue);

        let content_x = x + BORDER;
        let content_y = y + BORDER + TITLE_H;
        self.fill_rect(content_x, content_y, EXP_COLS * CELL, EXP_ROWS * ROW_H, Color::White);

        // Collect the rows first — drawing needs `&mut self`, the entries
        // live in `self.explorer`. A renamed row shows the edit buffer.
        let mut rows: Vec<(Vec<u8>, Color, bool)> = Vec::new();
        if !self.explorer.path.is_empty() {
            rows.push((b"..".to_vec(), Color::DarkGray, false));
        }
        for (name, is_dir) in &self.explorer.entries {
            if self.exp_renaming.as_ref() == Some(name) {
                let text: Vec<u8> = self.rename_buf.bytes().chain([b'_']).collect();
                rows.push((text, Color::Black, true));
                continue;
            }
            let mut text = name.as_bytes().to_vec();
            if *is_dir {
                text.push(b'/');
            }
            rows.push((text, if *is_dir { Color::Blue } else { Color::Black }, false));
        }
        if rows.is_empty() {
            rows.push((b"(empty)".to_vec(), Color::DarkGray, false));
        }

        let selected = self.rename_selected;
        let visible: Vec<(Vec<u8>, Color, bool)> =
            rows.into_iter().skip(self.explorer.scroll).take(EXP_ROWS).collect();
        for (row, (text, color, editing)) in visible.into_iter().enumerate() {
            let ty = content_y + row * ROW_H + 2;
            if editing {
                let (bg, fg) = if selected {
                    (Color::Blue, Color::White)
                } else {
                    (Color::LightGray, Color::Black)
                };
                self.fill_rect(content_x + 3, ty - 1, text.len() * CELL + 2, CELL + 2, bg);
                self.draw_text(content_x + 4, ty, &text, fg);
            } else {
                self.draw_text(content_x + 4, ty, &text, color);
            }
        }

        // Scrollbar: up/down buttons plus a proportional thumb.
        let sb_x = x + EXP_W - BORDER - SCROLL_W;
        let sb_y = content_y;
        let sb_h = EXP_ROWS * ROW_H;
        self.fill_rect(sb_x, sb_y, SCROLL_W, sb_h, Color::LightGray);
        self.fill_rect(sb_x, sb_y, SCROLL_W, SB_BTN, Color::DarkGray);
        self.draw_text(sb_x + (SCROLL_W - CELL) / 2, sb_y + 2, b"^", Color::White);
        self.fill_rect(sb_x, sb_y + sb_h - SB_BTN, SCROLL_W, SB_BTN, Color::DarkGray);
        self.draw_text(sb_x + (SCROLL_W - CELL) / 2, sb_y + sb_h - SB_BTN + 2, b"v", Color::White);
        let track_h = sb_h - 2 * SB_BTN;
        let total = self.explorer.total_rows().max(EXP_ROWS);
        let thumb_h = (track_h * EXP_ROWS / total).max(12);
        let max_scroll = self.explorer.max_scroll();
        let thumb_y = if max_scroll == 0 {
            0
        } else {
            (track_h - thumb_h) * self.explorer.scroll / max_scroll
        };
        self.fill_rect(sb_x + 2, sb_y + SB_BTN + thumb_y, SCROLL_W - 4, thumb_h, Color::White);
    }

    fn draw_editor_window(&mut self) {
        let (x, y) = (self.ed_x, self.ed_y);
        let title = self.editor.title();
        self.draw_frame(x, y, EDIT_W, EDIT_H, title.as_bytes(), Color::Blue);

        // "Save" button left of the close button.
        let save_x = x + EDIT_W - BORDER - CLOSE_W - SAVE_W - 2;
        self.fill_rect(save_x, y + BORDER, SAVE_W, TITLE_H, Color::DarkGray);
        self.draw_text(save_x + 6, y + BORDER + 4, b"Save", Color::White);

        let content_x = x + BORDER;
        let content_y = y + BORDER + TITLE_H;
        self.fill_rect(content_x, content_y, EDIT_COLS * CELL, EDIT_ROWS * CELL, Color::White);

        // Collect the visible lines first — drawing needs `&mut self`.
        // Long lines scroll sideways with the cursor (scroll_col).
        let first = self.editor.scroll;
        let first_col = self.editor.scroll_col;
        let rows: Vec<Vec<u8>> = self
            .editor
            .lines
            .iter()
            .skip(first)
            .take(EDIT_ROWS)
            .map(|line| line.bytes().skip(first_col).take(EDIT_COLS).collect())
            .collect();
        for (row, text) in rows.into_iter().enumerate() {
            self.draw_text(content_x, content_y + row * CELL, &text, Color::Black);
        }

        // Blinking text cursor.
        if self.cursor_visible
            && self.editor.cur_row >= first
            && self.editor.cur_row < first + EDIT_ROWS
            && self.editor.cur_col >= first_col
            && self.editor.cur_col < first_col + EDIT_COLS
        {
            self.draw_text(
                content_x + (self.editor.cur_col - first_col) * CELL,
                content_y + (self.editor.cur_row - first) * CELL,
                b"_",
                Color::Black,
            );
        }
    }

    fn draw_menu(&mut self) {
        let Some(menu) = &self.menu else { return };
        let (x, y, items) = (menu.x, menu.y, menu.items.clone());
        let h = items.len() * MENU_ITEM_H;
        self.fill_rect(x, y, MENU_W, h + 2, Color::LightGray);
        self.fill_rect(x, y, MENU_W, 1, Color::White);
        self.fill_rect(x, y, 1, h + 2, Color::White);
        self.fill_rect(x, y + h + 1, MENU_W, 1, Color::DarkGray);
        self.fill_rect(x + MENU_W - 1, y, 1, h + 2, Color::DarkGray);
        for (i, action) in items.iter().enumerate() {
            self.draw_text(x + 6, y + 5 + i * MENU_ITEM_H, action.label(), Color::Black);
        }
    }

    /// Draws the mouse cursor into the backbuffer on top of the scene, saving
    /// the scene pixels underneath so a later frame can cheaply undo it.
    fn draw_cursor(&mut self) {
        let x0 = self.mouse_x as usize;
        let y0 = self.mouse_y as usize;
        let mut backup = [0u8; CURSOR_W * CURSOR_H * SCALE * SCALE];
        for line in 0..CURSOR_H * SCALE {
            for bit in 0..CURSOR_W * SCALE {
                let px = x0 + bit;
                let py = y0 + line;
                if px < WIDTH && py < HEIGHT {
                    backup[line * CURSOR_W * SCALE + bit] = self.buffer[py * WIDTH + px];
                    // The bitmap is indexed at 1/SCALE — each cursor pixel
                    // covers a SCALE x SCALE block.
                    let value = CURSOR[line / SCALE][bit / SCALE];
                    if value != 0 {
                        self.buffer[py * WIDTH + px] =
                            if value == 1 { Color::Black } else { Color::White } as u8;
                    }
                }
            }
        }
        self.cursor_backup = Some((x0, y0, backup));
    }

    /// Puts the scene pixels the cursor covered back into the backbuffer.
    fn restore_under_cursor(&mut self) {
        if let Some((x0, y0, backup)) = self.cursor_backup.take() {
            for line in 0..CURSOR_H * SCALE {
                for bit in 0..CURSOR_W * SCALE {
                    let px = x0 + bit;
                    let py = y0 + line;
                    if px < WIDTH && py < HEIGHT {
                        self.buffer[py * WIDTH + px] = backup[line * CURSOR_W * SCALE + bit];
                    }
                }
            }
        }
    }

    // ------ geometry helpers ------

    fn cursor_rect(&self) -> Rect {
        Rect {
            x: self.mouse_x as usize,
            y: self.mouse_y as usize,
            w: CURSOR_W * SCALE,
            h: CURSOR_H * SCALE,
        }
    }

    fn win_rect(&self, kind: WinKind) -> Rect {
        match kind {
            WinKind::Terminal => Rect { x: self.win_x, y: self.win_y, w: WIN_W, h: WIN_H },
            WinKind::Explorer => Rect { x: self.exp_x, y: self.exp_y, w: EXP_W, h: EXP_H },
            WinKind::Editor => Rect { x: self.ed_x, y: self.ed_y, w: EDIT_W, h: EDIT_H },
        }
    }

    fn win_open(&self, kind: WinKind) -> bool {
        match kind {
            WinKind::Terminal => self.term_open,
            WinKind::Explorer => self.expl_open,
            WinKind::Editor => self.edit_open,
        }
    }

    /// Where a dragged Explorer entry's label floats, next to the cursor.
    fn ghost_rect(&self) -> Rect {
        let Some(drag) = &self.row_drag else {
            return Rect { x: 0, y: 0, w: 0, h: 0 };
        };
        let w = drag.name.len() * CELL + 2;
        let h = CELL + 2;
        Rect {
            x: (self.mouse_x as usize + 12).min(WIDTH - w),
            y: (self.mouse_y as usize + 4).min(HEIGHT - h),
            w,
            h,
        }
    }

    /// The icon's pictogram plus its label — the label can stick out on both
    /// sides, so the rect is at least as wide as the text.
    fn icon_rect(&self, i: usize) -> Rect {
        let icon = &self.icons[i];
        let label_len = if self.renaming == Some(i) {
            self.rename_buf.len() + 1
        } else {
            icon.name.len()
        };
        let w = ICON_W.max(label_len * CELL + 2);
        let x = (icon.x + ICON_W / 2).saturating_sub(w / 2);
        Rect { x, y: icon.y, w, h: ICON_H + LABEL_H }
    }

    fn rect_hit(rect: Rect, x: usize, y: usize) -> bool {
        (rect.x..rect.x + rect.w).contains(&x) && (rect.y..rect.y + rect.h).contains(&y)
    }

    /// Records a region that must be blitted with the next frame.
    fn mark_dirty(&mut self, rect: Rect) {
        if self.dirty.len() >= MAX_DIRTY {
            self.dirty.clear();
            self.dirty.push(Rect { x: 0, y: 0, w: WIDTH, h: HEIGHT });
        } else {
            self.dirty.push(rect);
        }
    }

    /// Full re-render plus full-screen blit with the next frame. Used for the
    /// one-shot structural changes (clicks, menu, create/delete) — cheap
    /// enough for single events, only the 60 Hz paths need finer rects.
    fn mark_all_dirty(&mut self) {
        self.scene_dirty = true;
        self.mark_dirty(Rect { x: 0, y: 0, w: WIDTH, h: HEIGHT });
    }

    /// First grid slot not occupied by an existing icon (column-major, same
    /// layout as the app icons). Used to place icons the desktop didn't
    /// create itself (loaded from disk, or made by a shell command).
    fn free_slot(&self) -> (usize, usize) {
        let mut x = 24;
        loop {
            let mut y = 24;
            while y + ICON_H + LABEL_H + 24 < HEIGHT {
                let taken = self
                    .icons
                    .iter()
                    .any(|i| i.x.abs_diff(x) < ICON_W && i.y.abs_diff(y) < SLOT_Y - 12);
                if !taken {
                    return (x, y);
                }
                y += SLOT_Y;
            }
            x += SLOT_X;
        }
    }

    /// Reconciles the UI with the filesystem after a change made behind the
    /// desktop's back (shell command, boot-time load): root entries get/lose
    /// their desktop icons, the Explorer refreshes (falling back to the root
    /// if its directory is gone). Kept icons keep their positions.
    fn sync_fs_ui(&mut self) {
        // Icon positions saved in fs.img arrive here exactly once, on the
        // first sync after boot: apply them to the app icons directly, file
        // and folder icons pick theirs up when they are (re)created below.
        let saved = fs::take_icon_positions();
        for (name, x, y) in &saved {
            if let Some(icon) = self.icons.iter_mut().find(|i| &i.name == name) {
                icon.x = (*x).min(WIDTH - ICON_W - 4);
                icon.y = (*y).min(HEIGHT - ICON_H - LABEL_H - 4);
            }
        }
        let root = fs::list(&[]);
        self.icons
            .retain(|i| i.is_app() || root.iter().any(|(name, _)| name == &i.name));
        for (name, is_dir) in root {
            let kind = if is_dir { IconKind::Dir } else { IconKind::File };
            match self.icons.iter_mut().find(|i| !i.is_app() && i.name == name) {
                // A delete+create can reuse a name as the other kind.
                Some(icon) => icon.kind = kind,
                None => {
                    let (x, y) = saved
                        .iter()
                        .find(|(n, _, _)| n == &name)
                        .map(|&(_, x, y)| {
                            (x.min(WIDTH - ICON_W - 4), y.min(HEIGHT - ICON_H - LABEL_H - 4))
                        })
                        .unwrap_or_else(|| self.free_slot());
                    self.icons.push(Icon { kind, name, x, y });
                }
            }
        }
        if !fs::dir_exists(&self.explorer.path) {
            self.explorer.path.clear();
        }
        self.explorer.refresh();
        self.mark_all_dirty();
    }

    fn content_rect(&self) -> Rect {
        Rect {
            x: self.win_x + BORDER + TERM_PAD,
            y: self.win_y + BORDER + TITLE_H + TERM_PAD,
            w: TERM_COLS * CELL,
            h: TERM_ROWS * CELL,
        }
    }

    /// The single character cell the blinking text cursor occupies.
    fn text_cursor_rect(&self) -> Rect {
        let content = self.content_rect();
        Rect {
            x: content.x + self.term.cur_col.min(TERM_COLS - 1) * CELL,
            y: content.y + self.term.cur_row * CELL,
            w: CELL,
            h: CELL,
        }
    }

    /// Same for the editor's text cursor.
    fn edit_cursor_rect(&self) -> Rect {
        let row = self.editor.cur_row.saturating_sub(self.editor.scroll);
        let col = self.editor.cur_col.saturating_sub(self.editor.scroll_col);
        Rect {
            x: self.ed_x + BORDER + col.min(EDIT_COLS - 1) * CELL,
            y: self.ed_y + BORDER + TITLE_H + row.min(EDIT_ROWS - 1) * CELL,
            w: CELL,
            h: CELL,
        }
    }

    /// One 60 Hz frame: advance the cursor blink, and if anything is dirty,
    /// update the backbuffer and blit exactly the dirty regions. The scene is
    /// only fully re-rendered when it actually changed; for pure mouse moves
    /// the saved pixels under the cursor are restored instead.
    fn tick(&mut self) {
        self.ticks += 1;
        if fs::take_ui_dirty() {
            // Mid-interaction the icon list must not change under an active
            // index/drag (gotcha #53) — postpone until the interaction ends.
            if self.renaming.is_some()
                || self.exp_renaming.is_some()
                || self.icon_drag.is_some()
                || self.row_drag.is_some()
            {
                fs::mark_ui_dirty();
            } else {
                self.sync_fs_ui();
            }
        }
        if (self.term_open || self.edit_open) && self.ticks % BLINK_TICKS == 0 {
            self.cursor_visible = !self.cursor_visible;
            self.scene_dirty = true;
            if self.term_open {
                let rect = self.text_cursor_rect();
                self.mark_dirty(rect);
            }
            if self.edit_open {
                let rect = self.edit_cursor_rect();
                self.mark_dirty(rect);
            }
        }

        if self.dirty.is_empty() {
            return;
        }
        if self.scene_dirty {
            self.render();
            self.scene_dirty = false;
            // The whole backbuffer was rebuilt — the saved patch is stale.
            self.cursor_backup = None;
        } else {
            self.restore_under_cursor();
        }
        self.draw_cursor();
        for i in 0..self.dirty.len() {
            let rect = self.dirty[i];
            vga::blit(&self.buffer, rect.x, rect.y, rect.w, rect.h);
        }
        self.dirty.clear();
    }

    // ------ input handling ------

    fn handle_key(&mut self, c: char) {
        // An active rename grabs the keyboard.
        if self.renaming.is_some() {
            self.handle_rename_key(c);
            return;
        }
        if self.exp_renaming.is_some() {
            self.handle_exp_rename_key(c);
            return;
        }
        // Keys go to the front-most open window.
        for i in (0..self.z.len()).rev() {
            let kind = self.z[i];
            if !self.win_open(kind) {
                continue;
            }
            match kind {
                WinKind::Terminal => {
                    self.term.handle_key(c);
                    // Typing shows the cursor immediately, like a real OS.
                    self.cursor_visible = true;
                    self.scene_dirty = true;
                    // Title bar and frame don't change on typing.
                    let content = self.content_rect();
                    self.mark_dirty(content);
                }
                WinKind::Editor => {
                    self.editor.handle_key(c);
                    self.cursor_visible = true;
                    self.scene_dirty = true;
                    // The title shows the modified marker — repaint it all.
                    let rect = self.win_rect(WinKind::Editor);
                    self.mark_dirty(rect);
                }
                WinKind::Explorer => {} // the Explorer takes no keyboard input
            }
            return;
        }
    }

    /// Arrow keys go to the front-most open window: terminal (up/down =
    /// history, left/right = input cursor), editor (cursor movement),
    /// Explorer (up/down = scroll).
    fn handle_arrow_key(&mut self, arrow: Arrow) {
        if self.renaming.is_some() || self.exp_renaming.is_some() {
            return;
        }
        for i in (0..self.z.len()).rev() {
            let kind = self.z[i];
            if !self.win_open(kind) {
                continue;
            }
            match kind {
                WinKind::Terminal => {
                    match arrow {
                        Arrow::Up | Arrow::Down => self.term.handle_arrow(arrow == Arrow::Up),
                        Arrow::Left => self.term.move_cursor(false),
                        Arrow::Right => self.term.move_cursor(true),
                    }
                    self.cursor_visible = true;
                    self.scene_dirty = true;
                    let content = self.content_rect();
                    self.mark_dirty(content);
                }
                WinKind::Editor => {
                    self.editor.arrow(arrow);
                    self.cursor_visible = true;
                    self.scene_dirty = true;
                    let rect = self.win_rect(WinKind::Editor);
                    self.mark_dirty(rect);
                }
                WinKind::Explorer => {
                    let delta = match arrow {
                        Arrow::Up => -1,
                        Arrow::Down => 1,
                        _ => return,
                    };
                    self.explorer.scroll_by(delta);
                    self.scene_dirty = true;
                    let rect = self.win_rect(WinKind::Explorer);
                    self.mark_dirty(rect);
                }
            }
            return;
        }
    }

    /// Shared rename editing: select-all-replace like Windows — the first
    /// typed character replaces the whole name, backspace clears it.
    /// Returns true when the buffer changed.
    fn edit_rename_buf(&mut self, c: char) -> bool {
        match c {
            '\u{8}' => {
                if self.rename_selected {
                    self.rename_selected = false;
                    self.rename_buf.clear();
                } else {
                    self.rename_buf.pop();
                }
                true
            }
            c if (c.is_ascii_graphic() && c != '/') => {
                if self.rename_selected {
                    self.rename_selected = false;
                    self.rename_buf.clear();
                }
                if self.rename_buf.len() < fs::MAX_NAME {
                    self.rename_buf.push(c);
                }
                true
            }
            _ => false,
        }
    }

    fn handle_rename_key(&mut self, c: char) {
        let Some(idx) = self.renaming else { return };
        let old_rect = self.icon_rect(idx);
        match c {
            '\n' => self.commit_rename(),
            '\u{1b}' => {
                // Escape: keep the old name.
                self.renaming = None;
                self.rename_buf.clear();
            }
            c => {
                self.edit_rename_buf(c);
            }
        }
        self.scene_dirty = true;
        self.mark_dirty(old_rect);
        if idx < self.icons.len() {
            let new_rect = self.icon_rect(idx);
            self.mark_dirty(new_rect);
        }
    }

    fn handle_exp_rename_key(&mut self, c: char) {
        match c {
            '\n' => self.commit_exp_rename(),
            '\u{1b}' => {
                self.exp_renaming = None;
                self.rename_buf.clear();
            }
            c => {
                self.edit_rename_buf(c);
            }
        }
        self.scene_dirty = true;
        let rect = self.win_rect(WinKind::Explorer);
        self.mark_dirty(rect);
    }

    /// Ends an active Explorer-row rename, keeping the new name if the
    /// filesystem accepts it. A root entry's desktop icon keeps its position
    /// (the name is updated in place, ahead of the next FS/UI sync).
    fn commit_exp_rename(&mut self) {
        let Some(old_name) = self.exp_renaming.take() else { return };
        let new_name = self.rename_buf.clone();
        self.rename_buf.clear();
        if new_name != old_name && fs::rename(&self.explorer.path, &old_name, &new_name) {
            if self.explorer.path.is_empty() {
                if let Some(icon) =
                    self.icons.iter_mut().find(|i| !i.is_app() && i.name == old_name)
                {
                    icon.name = new_name;
                }
            }
        }
        self.explorer.refresh();
        self.mark_all_dirty();
    }

    /// Ends an active rename, keeping the new name if the filesystem accepts
    /// it (valid, not taken) and reverting to the old one otherwise.
    fn commit_rename(&mut self) {
        let Some(idx) = self.renaming.take() else { return };
        let new_name = self.rename_buf.clone();
        self.rename_buf.clear();
        let old_name = self.icons[idx].name.clone();
        if new_name != old_name && fs::rename(&[], &old_name, &new_name) {
            self.icons[idx].name = new_name;
            self.explorer.refresh();
        }
        self.mark_all_dirty();
    }

    fn handle_mouse(&mut self, event: MouseEvent) {
        let old_cursor = self.cursor_rect();
        let old_left = self.left_down;
        let old_right = self.right_down;

        // dy is positive when the mouse moves up, so subtract it.
        self.mouse_x = (self.mouse_x + event.dx as i32).clamp(0, WIDTH as i32 - 1);
        self.mouse_y = (self.mouse_y - event.dy as i32).clamp(0, HEIGHT as i32 - 1);
        self.left_down = event.left;
        self.right_down = event.right;

        let x = self.mouse_x as usize;
        let y = self.mouse_y as usize;

        if event.left && !old_left {
            self.handle_left_press(x, y);
        }
        if !event.left && old_left {
            self.handle_left_release();
        }
        if event.right && !old_right {
            self.handle_right_press(x, y);
        }

        // Drag a window along with the cursor.
        if !self.left_down {
            self.win_drag = None;
        }
        if let Some((kind, off_x, off_y)) = self.win_drag {
            let rect = self.win_rect(kind);
            let new_x = (self.mouse_x - off_x).clamp(0, (WIDTH - rect.w) as i32) as usize;
            let new_y = (self.mouse_y - off_y).clamp(0, (HEIGHT - rect.h) as i32) as usize;
            if new_x != rect.x || new_y != rect.y {
                self.scene_dirty = true;
                self.mark_dirty(rect);
                match kind {
                    WinKind::Terminal => {
                        self.win_x = new_x;
                        self.win_y = new_y;
                    }
                    WinKind::Explorer => {
                        self.exp_x = new_x;
                        self.exp_y = new_y;
                    }
                    WinKind::Editor => {
                        self.ed_x = new_x;
                        self.ed_y = new_y;
                    }
                }
                let moved = self.win_rect(kind);
                self.mark_dirty(moved);
            }
        }

        // Drag an icon: past the click threshold the icon follows the cursor.
        if let Some(drag) = &mut self.icon_drag {
            if !self.left_down {
                // Release is handled in handle_left_release; this is just the
                // safety net if the release event carried movement too.
            } else {
                let idx = drag.idx;
                let new_x = (self.mouse_x - drag.off_x)
                    .clamp(0, (WIDTH - ICON_W) as i32) as usize;
                let new_y = (self.mouse_y - drag.off_y)
                    .clamp(0, (HEIGHT - ICON_H - LABEL_H) as i32) as usize;
                let icon = &self.icons[idx];
                let dx = (new_x as i32 - icon.x as i32).abs();
                let dy = (new_y as i32 - icon.y as i32).abs();
                if drag.moved || dx > DRAG_THRESHOLD || dy > DRAG_THRESHOLD {
                    drag.moved = true;
                    let old_rect = self.icon_rect(idx);
                    self.icons[idx].x = new_x;
                    self.icons[idx].y = new_y;
                    let new_rect = self.icon_rect(idx);
                    self.scene_dirty = true;
                    self.mark_dirty(old_rect);
                    self.mark_dirty(new_rect);
                }
            }
        }

        // Drag an Explorer row: past the click threshold a label ghost
        // follows the cursor.
        if self.left_down && self.row_drag.is_some() {
            let (px, py, moved, is_up) = {
                let drag = self.row_drag.as_ref().unwrap();
                (drag.press_x, drag.press_y, drag.moved, drag.is_up)
            };
            let far = (self.mouse_x - px).abs() > DRAG_THRESHOLD
                || (self.mouse_y - py).abs() > DRAG_THRESHOLD;
            if !is_up && (moved || far) {
                self.row_drag.as_mut().unwrap().moved = true;
                self.scene_dirty = true;
                let ghost = self.ghost_rect();
                // Covers the ghost's previous position too: it hangs at a
                // fixed offset from the cursor, whose old spot we know.
                self.mark_dirty(Rect {
                    x: old_cursor.x,
                    y: old_cursor.y,
                    w: ghost.w + 14,
                    h: ghost.h + 8,
                });
                self.mark_dirty(ghost);
            }
        }

        // The cursor itself: restore-old-patch + draw-at-new-position.
        self.mark_dirty(old_cursor);
        let cursor = self.cursor_rect();
        self.mark_dirty(cursor);
    }

    fn handle_left_press(&mut self, x: usize, y: usize) {
        // An open menu eats the click: inside runs the item, outside closes.
        if self.menu.is_some() {
            self.handle_menu_click(x, y);
            self.mark_all_dirty();
            return;
        }

        // A click anywhere else finishes an active rename first.
        if let Some(idx) = self.renaming {
            if !Self::rect_hit(self.icon_rect(idx), x, y) {
                self.commit_rename();
            }
        }
        self.commit_exp_rename();

        // Windows, front first.
        for i in (0..self.z.len()).rev() {
            let kind = self.z[i];
            if !self.win_open(kind) {
                continue;
            }
            let rect = self.win_rect(kind);
            if !Self::rect_hit(rect, x, y) {
                continue;
            }
            self.focus(kind);
            // Title bar: close button on the right, anywhere else drags —
            // except the editor's Save button next to the close button.
            if y < rect.y + BORDER + TITLE_H {
                if x >= rect.x + rect.w - BORDER - CLOSE_W {
                    match kind {
                        WinKind::Terminal => self.term_open = false,
                        WinKind::Explorer => self.expl_open = false,
                        WinKind::Editor => self.edit_open = false,
                    }
                    self.mark_all_dirty();
                } else if kind == WinKind::Editor
                    && x >= rect.x + rect.w - BORDER - CLOSE_W - SAVE_W - 2
                {
                    self.editor.save();
                    self.mark_all_dirty();
                } else {
                    self.win_drag =
                        Some((kind, x as i32 - rect.x as i32, y as i32 - rect.y as i32));
                }
            } else if kind == WinKind::Explorer {
                let rel_y = y - (rect.y + BORDER + TITLE_H);
                if x >= rect.x + EXP_W - BORDER - SCROLL_W {
                    self.handle_scrollbar_click(rel_y);
                } else {
                    self.arm_row_drag(rel_y);
                }
            } else if kind == WinKind::Editor {
                let col = x.saturating_sub(rect.x + BORDER) / CELL;
                let row = (y - (rect.y + BORDER + TITLE_H)) / CELL;
                self.editor.click(col, row);
                self.cursor_visible = true;
                self.scene_dirty = true;
                self.mark_dirty(rect);
            }
            return;
        }

        // Icons: the press only arms a click-or-drag; what it was is decided
        // on release (moved = drag, still = open).
        for i in 0..self.icons.len() {
            if Self::rect_hit(self.icon_rect(i), x, y) {
                let icon = &self.icons[i];
                self.icon_drag = Some(IconDrag {
                    idx: i,
                    off_x: x as i32 - icon.x as i32,
                    off_y: y as i32 - icon.y as i32,
                    moved: false,
                });
                return;
            }
        }
    }

    fn handle_left_release(&mut self) {
        let x = self.mouse_x as usize;
        let y = self.mouse_y as usize;
        if let Some(drag) = self.icon_drag.take() {
            if drag.moved {
                self.drop_icon(drag.idx, x, y);
                // Whether the icon moved into a folder or just to a new spot,
                // the on-disk icon-position table is stale either way.
                fs::mark_disk_dirty();
            } else {
                self.open_icon(drag.idx);
            }
        }
        if let Some(drag) = self.row_drag.take() {
            if drag.moved {
                self.drop_row(&drag, x, y);
            } else {
                self.row_click(&drag);
            }
            self.mark_all_dirty();
        }
    }

    /// Where a drop at (x, y) lands: an Explorer row, a folder icon, or the
    /// desktop background (= the root). `None` means no valid target (other
    /// windows, title bars). `exclude` keeps a dragged icon from being its
    /// own target.
    fn drop_target(&self, x: usize, y: usize, exclude: Option<usize>) -> Option<Vec<String>> {
        // Windows, front first — the drop belongs to the one on top.
        for i in (0..self.z.len()).rev() {
            let kind = self.z[i];
            if !self.win_open(kind) || !Self::rect_hit(self.win_rect(kind), x, y) {
                continue;
            }
            if kind != WinKind::Explorer {
                return None;
            }
            let rect = self.win_rect(kind);
            if y < rect.y + BORDER + TITLE_H {
                return None; // title bar
            }
            let row = (y - (rect.y + BORDER + TITLE_H)) / ROW_H + self.explorer.scroll;
            let has_up = !self.explorer.path.is_empty();
            if has_up && row == 0 {
                // The ".." row: one directory up.
                let mut parent = self.explorer.path.clone();
                parent.pop();
                return Some(parent);
            }
            let entry_idx = if has_up { row - 1 } else { row };
            if let Some((name, true)) = self.explorer.entries.get(entry_idx) {
                // A folder row: into that folder.
                let mut path = self.explorer.path.clone();
                path.push(name.clone());
                return Some(path);
            }
            // A file row or empty space: the directory being shown.
            return Some(self.explorer.path.clone());
        }
        // Folder icons on the desktop.
        for i in 0..self.icons.len() {
            if Some(i) != exclude
                && self.icons[i].kind == IconKind::Dir
                && Self::rect_hit(self.icon_rect(i), x, y)
            {
                return Some(vec![self.icons[i].name.clone()]);
            }
        }
        // The desktop background is the root.
        Some(Vec::new())
    }

    /// Drops a dragged desktop icon: onto a folder icon or into the Explorer
    /// window moves the entry there; anywhere else it just stays put.
    fn drop_icon(&mut self, idx: usize, x: usize, y: usize) {
        if self.icons[idx].is_app() {
            return;
        }
        let Some(to) = self.drop_target(x, y, Some(idx)) else { return };
        if to.is_empty() {
            return; // already lives in the root
        }
        let name = self.icons[idx].name.clone();
        // Moving a folder into itself fails inside fs::move_entry.
        if fs::move_entry(&[], &name, &to) {
            self.icons.remove(idx);
            self.explorer.refresh();
            self.mark_all_dirty();
        }
    }

    /// Drops a dragged Explorer entry: onto the desktop moves it to the root
    /// (with a new icon at the drop point), onto a folder icon or folder row
    /// into that folder.
    fn drop_row(&mut self, drag: &RowDrag, x: usize, y: usize) {
        let from = self.explorer.path.clone();
        let Some(to) = self.drop_target(x, y, None) else { return };
        if to == from || !fs::move_entry(&from, &drag.name, &to) {
            return;
        }
        if from.is_empty() {
            // The entry left the root — its desktop icon goes with it.
            if let Some(i) = self
                .icons
                .iter()
                .position(|icon| !icon.is_app() && icon.name == drag.name)
            {
                self.icons.remove(i);
            }
        }
        if to.is_empty() {
            self.icons.push(Icon {
                kind: if drag.is_dir { IconKind::Dir } else { IconKind::File },
                name: drag.name.clone(),
                x: x.min(WIDTH - ICON_W - 4),
                y: y.min(HEIGHT - ICON_H - LABEL_H - 4),
            });
        }
        self.explorer.refresh();
    }

    fn handle_right_press(&mut self, x: usize, y: usize) {
        self.commit_rename();
        self.commit_exp_rename();

        // Windows, front first: the Explorer gets its own context menu, the
        // others just close an open one.
        for i in (0..self.z.len()).rev() {
            let kind = self.z[i];
            if !self.win_open(kind) || !Self::rect_hit(self.win_rect(kind), x, y) {
                continue;
            }
            if kind == WinKind::Explorer {
                self.focus(WinKind::Explorer);
                self.explorer_menu(x, y);
            } else {
                self.menu = None;
                self.mark_all_dirty();
            }
            return;
        }

        let target = (0..self.icons.len()).find(|&i| Self::rect_hit(self.icon_rect(i), x, y));
        let (items, target) = match target {
            Some(i) if self.icons[i].is_app() => (vec![MenuAction::Open], MenuTarget::Icon(i)),
            Some(i) => (
                vec![MenuAction::Open, MenuAction::Rename, MenuAction::Delete],
                MenuTarget::Icon(i),
            ),
            None => (vec![MenuAction::NewFile, MenuAction::NewFolder], MenuTarget::Desktop),
        };
        self.open_menu(x, y, items, target);
    }

    fn open_menu(&mut self, x: usize, y: usize, items: Vec<MenuAction>, target: MenuTarget) {
        let h = items.len() * MENU_ITEM_H + 2;
        self.menu = Some(Menu {
            x: x.min(WIDTH - MENU_W),
            y: y.min(HEIGHT - h),
            items,
            target,
        });
        self.mark_all_dirty();
    }

    /// Right-click inside the Explorer window: entry rows get
    /// Open/Rename/Delete, empty space (and the title bar, scrollbar and
    /// ".." row) gets New Text File / New Folder for the shown directory.
    fn explorer_menu(&mut self, x: usize, y: usize) {
        let rect = self.win_rect(WinKind::Explorer);
        let in_rows = y >= rect.y + BORDER + TITLE_H && x < rect.x + EXP_W - BORDER - SCROLL_W;
        if in_rows {
            let row = (y - (rect.y + BORDER + TITLE_H)) / ROW_H + self.explorer.scroll;
            let has_up = !self.explorer.path.is_empty();
            if !(has_up && row == 0) {
                let entry_idx = if has_up { row - 1 } else { row };
                if let Some((name, is_dir)) = self.explorer.entries.get(entry_idx) {
                    let target = MenuTarget::Row(name.clone(), *is_dir);
                    self.open_menu(
                        x,
                        y,
                        vec![MenuAction::Open, MenuAction::Rename, MenuAction::Delete],
                        target,
                    );
                    return;
                }
            }
        }
        self.open_menu(
            x,
            y,
            vec![MenuAction::NewFile, MenuAction::NewFolder],
            MenuTarget::Explorer,
        );
    }

    fn handle_menu_click(&mut self, x: usize, y: usize) {
        let Some(menu) = self.menu.take() else { return };
        let h = menu.items.len() * MENU_ITEM_H;
        let inside = (menu.x..menu.x + MENU_W).contains(&x)
            && (menu.y + 1..menu.y + 1 + h).contains(&y);
        if !inside {
            return;
        }
        let action = menu.items[(y - menu.y - 1) / MENU_ITEM_H];
        match (action, menu.target) {
            (MenuAction::NewFile, MenuTarget::Desktop) => self.create_entry(menu.x, menu.y, false),
            (MenuAction::NewFolder, MenuTarget::Desktop) => self.create_entry(menu.x, menu.y, true),
            (MenuAction::NewFile, MenuTarget::Explorer) => self.create_in_explorer(false),
            (MenuAction::NewFolder, MenuTarget::Explorer) => self.create_in_explorer(true),
            (MenuAction::Open, MenuTarget::Icon(idx)) => self.open_icon(idx),
            (MenuAction::Rename, MenuTarget::Icon(idx)) => {
                self.renaming = Some(idx);
                self.rename_buf = self.icons[idx].name.clone();
                self.rename_selected = true;
            }
            (MenuAction::Delete, MenuTarget::Icon(idx)) => {
                let name = self.icons[idx].name.clone();
                if fs::remove(&[], &name) {
                    self.icons.remove(idx);
                    self.explorer.refresh();
                }
            }
            (MenuAction::Open, MenuTarget::Row(name, is_dir)) => {
                if is_dir {
                    self.explorer.navigate(Some(name));
                } else {
                    let path = self.explorer.path.clone();
                    self.editor.open(&path, &name);
                    self.edit_open = true;
                    self.focus(WinKind::Editor);
                }
            }
            (MenuAction::Rename, MenuTarget::Row(name, _)) => {
                self.rename_buf = name.clone();
                self.exp_renaming = Some(name);
                self.rename_selected = true;
            }
            (MenuAction::Delete, MenuTarget::Row(name, _)) => {
                // A root entry's desktop icon disappears with the next FS/UI
                // sync (fs::remove arms UI_DIRTY).
                if fs::remove(&self.explorer.path.clone(), &name) {
                    self.explorer.refresh();
                }
            }
            _ => {}
        }
    }

    /// Creates a file/folder in the Explorer's directory and goes straight
    /// into an (all-selected) row rename, like the desktop does with icons.
    fn create_in_explorer(&mut self, is_dir: bool) {
        let path = self.explorer.path.clone();
        let name = if is_dir {
            fs::unique_name(&path, "folder", "")
        } else {
            fs::unique_name(&path, "new", ".txt")
        };
        if !fs::create(&path, &name, is_dir) {
            return;
        }
        self.explorer.refresh();
        // Scroll the new row into view (the listing is sorted, so find it).
        let has_up = !path.is_empty() as usize;
        if let Some(pos) = self.explorer.entries.iter().position(|(n, _)| n == &name) {
            let row = pos + has_up;
            if row < self.explorer.scroll || row >= self.explorer.scroll + EXP_ROWS {
                self.explorer.scroll = row.saturating_sub(EXP_ROWS - 1);
            }
        }
        self.rename_buf = name.clone();
        self.exp_renaming = Some(name);
        self.rename_selected = true;
    }

    /// Creates a file/folder in the root, puts its icon where the menu was,
    /// and goes straight into rename mode — like Windows does.
    fn create_entry(&mut self, x: usize, y: usize, is_dir: bool) {
        let name = if is_dir {
            fs::unique_name(&[], "folder", "")
        } else {
            fs::unique_name(&[], "new", ".txt")
        };
        if !fs::create(&[], &name, is_dir) {
            return;
        }
        self.icons.push(Icon {
            kind: if is_dir { IconKind::Dir } else { IconKind::File },
            name: name.clone(),
            x: x.min(WIDTH - ICON_W - 4),
            y: y.min(HEIGHT - ICON_H - LABEL_H - 4),
        });
        self.renaming = Some(self.icons.len() - 1);
        self.rename_buf = name;
        self.rename_selected = true;
        self.explorer.refresh();
    }

    /// A plain click on an icon: apps open their window, folders open in the
    /// Explorer, files open in the editor.
    fn open_icon(&mut self, idx: usize) {
        match self.icons[idx].kind {
            IconKind::Terminal => {
                self.term_open = true;
                self.focus(WinKind::Terminal);
            }
            IconKind::Explorer => {
                self.expl_open = true;
                self.focus(WinKind::Explorer);
            }
            IconKind::Dir => {
                self.explorer.path = vec![self.icons[idx].name.clone()];
                self.explorer.scroll = 0;
                self.explorer.refresh();
                self.expl_open = true;
                self.focus(WinKind::Explorer);
            }
            IconKind::File => {
                let name = self.icons[idx].name.clone();
                self.editor.open(&[], &name);
                self.edit_open = true;
                self.focus(WinKind::Editor);
            }
        }
        self.mark_all_dirty();
    }

    /// A click on the Explorer's scrollbar, `y` relative to the content top:
    /// the buttons scroll one row, the track jumps a page toward the click.
    fn handle_scrollbar_click(&mut self, y: usize) {
        let sb_h = EXP_ROWS * ROW_H;
        let delta = if y < SB_BTN {
            -1
        } else if y >= sb_h - SB_BTN {
            1
        } else {
            // Track: page up/down depending on which half was hit.
            let mid = SB_BTN + (sb_h - 2 * SB_BTN) / 2;
            if y < mid { -(EXP_ROWS as i32) } else { EXP_ROWS as i32 }
        };
        self.explorer.scroll_by(delta);
        self.scene_dirty = true;
        let rect = self.win_rect(WinKind::Explorer);
        self.mark_dirty(rect);
    }

    /// A press on an Explorer row, `y` relative to the content top: arms a
    /// click-or-drag, decided on release (like desktop icons).
    fn arm_row_drag(&mut self, y: usize) {
        let row = y / ROW_H + self.explorer.scroll;
        let has_up = !self.explorer.path.is_empty();
        if has_up && row == 0 {
            self.row_drag = Some(RowDrag {
                name: String::new(),
                is_dir: false,
                is_up: true,
                press_x: self.mouse_x,
                press_y: self.mouse_y,
                moved: false,
            });
            return;
        }
        let entry_idx = if has_up { row - 1 } else { row };
        if let Some((name, is_dir)) = self.explorer.entries.get(entry_idx) {
            self.row_drag = Some(RowDrag {
                name: name.clone(),
                is_dir: *is_dir,
                is_up: false,
                press_x: self.mouse_x,
                press_y: self.mouse_y,
                moved: false,
            });
        }
    }

    /// A plain click on an Explorer row: ".." and folders navigate, files
    /// open in the editor.
    fn row_click(&mut self, drag: &RowDrag) {
        if drag.is_up {
            self.explorer.navigate(None);
        } else if drag.is_dir {
            self.explorer.navigate(Some(drag.name.clone()));
        } else {
            let path = self.explorer.path.clone();
            self.editor.open(&path, &drag.name);
            self.edit_open = true;
            self.focus(WinKind::Editor);
        }
    }
}

lazy_static! {
    static ref DESKTOP: Mutex<Desktop> = Mutex::new(Desktop::new());
}

/// The timer fires long before the heap (and thus the lazy `Desktop`)
/// exists — `tick` must stay a no-op until `init` has run.
static READY: AtomicBool = AtomicBool::new(false);

/// Switches into graphics mode and draws the desktop for the first time.
/// Interrupts are disabled while holding the lock — otherwise a keyboard or
/// mouse interrupt could try to lock DESKTOP again and deadlock.
pub fn init() {
    x86_64::instructions::interrupts::without_interrupts(|| {
        vga::init();
        let mut desktop = DESKTOP.lock();
        desktop.mark_dirty(Rect { x: 0, y: 0, w: WIDTH, h: HEIGHT });
        desktop.tick();
    });
    READY.store(true, Ordering::Release);
}

/// Called from the timer interrupt handler, 60 times per second.
pub fn tick() {
    if READY.load(Ordering::Acquire) {
        DESKTOP.lock().tick();
    }
}

/// Called from the keyboard interrupt handler.
pub fn handle_key(c: char) {
    if READY.load(Ordering::Acquire) {
        DESKTOP.lock().handle_key(c);
    }
}

/// Called from the keyboard interrupt handler for the arrow keys.
pub fn handle_arrow_key(arrow: Arrow) {
    if READY.load(Ordering::Acquire) {
        DESKTOP.lock().handle_arrow_key(arrow);
    }
}

/// Snapshot of every desktop icon's name and position, for the filesystem
/// sync to persist. Main thread only; takes the DESKTOP lock with interrupts
/// off (gotcha #22).
pub fn icon_positions() -> Vec<(String, usize, usize)> {
    if !READY.load(Ordering::Acquire) {
        return Vec::new();
    }
    x86_64::instructions::interrupts::without_interrupts(|| {
        DESKTOP
            .lock()
            .icons
            .iter()
            .map(|icon| (icon.name.clone(), icon.x, icon.y))
            .collect()
    })
}

/// Called from the mouse interrupt handler.
pub fn handle_mouse(event: MouseEvent) {
    if READY.load(Ordering::Acquire) {
        DESKTOP.lock().handle_mouse(event);
    }
}

/// Writes text into the terminal from the **main thread** (LLM output).
/// Interrupts must be disabled while holding DESKTOP (gotcha #22), otherwise
/// a keyboard/mouse/timer interrupt would deadlock on the lock.
pub fn term_print(s: &str) {
    if !READY.load(Ordering::Acquire) {
        return;
    }
    x86_64::instructions::interrupts::without_interrupts(|| {
        let mut desktop = DESKTOP.lock();
        use core::fmt::Write;
        let _ = desktop.term.write_str(s);
        desktop.scene_dirty = true;
        let content = desktop.content_rect();
        desktop.mark_dirty(content);
    });
}
