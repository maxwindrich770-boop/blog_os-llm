//! Shell command logic, independent of where the output goes.
//!
//! The desktop's terminal window implements `Console`, so commands write into
//! the window's own buffer instead of directly to the VGA screen.
//!
//! The shell has one piece of state: the current working directory (`CWD`).
//! Like the FS lock it is only ever taken from the keyboard interrupt (and
//! for the prompt, also under the DESKTOP lock) — never from the main thread.

use crate::fs;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;
use spin::Mutex;

static CWD: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The working directory as a display string (`/` or `/foo/bar`), used by
/// the terminal prompt.
pub fn cwd_display() -> String {
    let mut s = String::from("/");
    s.push_str(&CWD.lock().join("/"));
    s
}

/// Resolves a typed path against the CWD: leading `/` = absolute, `.` is
/// ignored, `..` pops (a no-op at the root). The result may not exist.
fn resolve(arg: &str) -> Vec<String> {
    let mut parts = if arg.starts_with('/') { Vec::new() } else { CWD.lock().clone() };
    for seg in arg.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s.to_string()),
        }
    }
    parts
}

/// Splits a path argument into (parent directory, entry name).
/// `None` when the path is the root itself.
fn split_parent(arg: &str) -> Option<(Vec<String>, String)> {
    let mut parts = resolve(arg);
    let name = parts.pop()?;
    Some((parts, name))
}

/// Something a shell can run inside: text output plus a clearable screen.
pub trait Console: fmt::Write {
    fn clear(&mut self);
}

/// Everything `execute` understands, for tab completion.
const COMMANDS: &[&str] = &[
    "about", "cat", "cd", "clear", "cp", "echo", "help", "llm", "ls", "mkdir", "mv", "pwd",
    "rm", "touch", "uptime", "write",
];

/// What pressing Tab should do to the input line.
pub enum Completion {
    /// Nothing matches (or an LLM session owns the line).
    None,
    /// Unambiguous (at least as a common prefix): append this to the input.
    Append(String),
    /// Ambiguous: print the candidates, input stays as it is.
    Options(Vec<String>),
}

/// Completes the input's last token: the command itself for the first word,
/// otherwise a filesystem path relative to the CWD. Directories complete
/// with a trailing `/`, finished commands/files with a space.
pub fn complete(line: &str) -> Completion {
    if crate::llm::job::in_session() {
        return Completion::None;
    }
    let (before, token) = match line.rsplit_once(' ') {
        Some((b, t)) => (Some(b), t),
        None => (None, line),
    };

    // Candidates as (name, suffix once the match is unambiguous).
    let (candidates, prefix): (Vec<(String, &str)>, &str) = if before.is_none() {
        let matches = COMMANDS
            .iter()
            .filter(|c| c.starts_with(token))
            .map(|c| (c.to_string(), " "))
            .collect();
        (matches, token)
    } else {
        let (dir, prefix) = match token.rsplit_once('/') {
            // "/foo" — the empty left side means the root, not the CWD.
            Some(("", p)) => ("/", p),
            Some((d, p)) => (d, p),
            None => ("", token),
        };
        let base = resolve(dir);
        if !fs::dir_exists(&base) {
            return Completion::None;
        }
        let matches = fs::list(&base)
            .into_iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(name, is_dir)| (name, if is_dir { "/" } else { " " }))
            .collect();
        (matches, prefix)
    };

    match candidates.len() {
        0 => Completion::None,
        1 => {
            let (name, suffix) = &candidates[0];
            let mut append = name[prefix.len()..].to_string();
            append.push_str(suffix);
            Completion::Append(append)
        }
        _ => {
            // Extend to the longest common prefix; if that adds nothing,
            // show the options instead.
            let first = &candidates[0].0;
            let mut common = first.len();
            for (name, _) in &candidates[1..] {
                common = common
                    .min(name.len())
                    .min(first.bytes().zip(name.bytes()).take_while(|(a, b)| a == b).count());
            }
            if common > prefix.len() {
                Completion::Append(first[prefix.len()..common].to_string())
            } else {
                Completion::Options(
                    candidates
                        .into_iter()
                        .map(|(name, s)| if s == "/" { name + "/" } else { name })
                        .collect(),
                )
            }
        }
    }
}

/// Runs a single command line, writing any output to the given console.
pub fn execute(line: &str, con: &mut dyn Console) {
    // llm subcommands work everywhere; anything else typed during an LLM
    // session is a prompt for the model, not a shell command.
    if line == "llm" || line.starts_with("llm ") {
        execute_llm(line, con);
        return;
    }
    if crate::llm::job::in_session() {
        if !line.is_empty() {
            crate::llm::job::request(crate::llm::job::Request::Prompt(line.into()));
        }
        return;
    }

    // The CWD can vanish under us (deleted via the desktop or an rm with an
    // absolute path) — fall back to the root instead of failing weirdly.
    if !fs::dir_exists(&CWD.lock()) {
        CWD.lock().clear();
        let _ = writeln!(con, "(working directory is gone - back to /)");
    }

    // Everything before the first space is the command, the rest the
    // argument text.
    let (cmd, arg) = match line.split_once(' ') {
        Some((c, r)) => (c, r.trim()),
        None => (line, ""),
    };

    let _ = match cmd {
        "" => Ok(()),
        "help" => writeln!(
            con,
            "Commands: help, about, clear, echo, uptime,\n  \
             pwd, ls, cd, cat, mkdir, touch, rm, mv, cp, write,\n  \
             llm <list|run|stop|info>"
        ),
        "about" => writeln!(
            con,
            "blog_os - a toy kernel in Rust, following the phil-opp tutorial."
        ),
        "clear" => {
            con.clear();
            Ok(())
        }
        "echo" => writeln!(con, "{}", arg),
        "uptime" => {
            let ticks = crate::pit::ticks();
            let total = ticks / crate::pit::FREQUENCY as u64;
            writeln!(
                con,
                "up {}m {}s ({} timer ticks at {} Hz)",
                total / 60,
                total % 60,
                ticks,
                crate::pit::FREQUENCY
            )
        }
        "pwd" => writeln!(con, "{}", cwd_display()),
        "ls" => {
            let path = if arg.is_empty() { CWD.lock().clone() } else { resolve(arg) };
            if fs::dir_exists(&path) {
                for (name, is_dir) in fs::list(&path) {
                    let _ = writeln!(con, "{}{}", name, if is_dir { "/" } else { "" });
                }
                Ok(())
            } else {
                writeln!(con, "ls: no such directory")
            }
        }
        "cd" => {
            let path = if arg.is_empty() { Vec::new() } else { resolve(arg) };
            if fs::dir_exists(&path) {
                *CWD.lock() = path;
                Ok(())
            } else {
                writeln!(con, "cd: no such directory: {}", arg)
            }
        }
        "cat" => match split_parent(arg) {
            Some((parent, name)) => match fs::read(&parent, &name) {
                Some(body) => writeln!(con, "{}", body),
                None => writeln!(con, "cat: no such file: {}", arg),
            },
            None => writeln!(con, "usage: cat FILE"),
        },
        "mkdir" | "touch" => match split_parent(arg) {
            Some((parent, name)) => {
                if fs::create(&parent, &name, cmd == "mkdir") {
                    Ok(())
                } else {
                    writeln!(con, "{}: cannot create '{}' (exists? bad name? no such dir?)", cmd, arg)
                }
            }
            None => writeln!(con, "usage: {} NAME", cmd),
        },
        "rm" => match split_parent(arg) {
            Some((parent, name)) => {
                if fs::remove(&parent, &name) {
                    Ok(())
                } else {
                    writeln!(con, "rm: no such file or directory: {}", arg)
                }
            }
            None => writeln!(con, "usage: rm NAME"),
        },
        "mv" => execute_mv(arg, con),
        "cp" => execute_cp(arg, con),
        "write" => {
            // write FILE TEXT — overwrites the body, creates the file if new.
            let (file, text) = match arg.split_once(' ') {
                Some((f, t)) => (f, t),
                None => (arg, ""),
            };
            match split_parent(file) {
                Some((parent, name)) if !file.is_empty() => {
                    if !fs::write(&parent, &name, text)
                        && !(fs::create(&parent, &name, false) && fs::write(&parent, &name, text))
                    {
                        writeln!(con, "write: cannot write '{}'", file)
                    } else {
                        Ok(())
                    }
                }
                _ => writeln!(con, "usage: write FILE TEXT"),
            }
        }
        other => writeln!(con, "Unknown command: '{}'. Type 'help'.", other),
    };
}

/// `mv SRC DST`: DST an existing directory moves SRC into it; otherwise DST
/// is a new name in the same directory (a rename).
fn execute_mv(arg: &str, con: &mut dyn Console) -> fmt::Result {
    let (src, dst) = match arg.split_once(' ') {
        Some((s, d)) => (s.trim(), d.trim()),
        None => return writeln!(con, "usage: mv SRC DST"),
    };
    let Some((src_parent, src_name)) = split_parent(src) else {
        return writeln!(con, "mv: invalid source: {}", src);
    };
    let dst_path = resolve(dst);
    if fs::dir_exists(&dst_path) {
        if fs::move_entry(&src_parent, &src_name, &dst_path) {
            return Ok(());
        }
        return writeln!(con, "mv: cannot move '{}' to '{}'", src, dst);
    }
    match split_parent(dst) {
        Some((dst_parent, dst_name)) if dst_parent == src_parent => {
            if fs::rename(&src_parent, &src_name, &dst_name) {
                Ok(())
            } else {
                writeln!(con, "mv: cannot rename '{}' to '{}'", src, dst)
            }
        }
        _ => writeln!(con, "mv: no such directory: {}", dst),
    }
}

/// `cp SRC DST`: DST an existing directory copies SRC into it under its own
/// name; otherwise DST names the copy (which may live in another directory).
/// Directories copy with all their contents.
fn execute_cp(arg: &str, con: &mut dyn Console) -> fmt::Result {
    let (src, dst) = match arg.split_once(' ') {
        Some((s, d)) => (s.trim(), d.trim()),
        None => return writeln!(con, "usage: cp SRC DST"),
    };
    let Some((src_parent, src_name)) = split_parent(src) else {
        return writeln!(con, "cp: invalid source: {}", src);
    };
    let dst_path = resolve(dst);
    if fs::dir_exists(&dst_path) {
        if fs::copy_entry(&src_parent, &src_name, &dst_path, &src_name) {
            return Ok(());
        }
        return writeln!(con, "cp: cannot copy '{}' to '{}'", src, dst);
    }
    match split_parent(dst) {
        Some((dst_parent, dst_name)) => {
            if fs::copy_entry(&src_parent, &src_name, &dst_parent, &dst_name) {
                Ok(())
            } else {
                writeln!(con, "cp: cannot copy '{}' to '{}'", src, dst)
            }
        }
        None => writeln!(con, "cp: invalid destination: {}", dst),
    }
}

/// `llm ...` subcommands. Model loading and generation happen on the main
/// thread (see llm::job); this only queues requests and lists the disk.
fn execute_llm(line: &str, con: &mut dyn Console) {
    use crate::llm::job::{self, Request};

    let _ = match line {
        "llm list" => {
            match crate::llmdisk::list() {
                Ok(entries) if entries.is_empty() => {
                    writeln!(con, "model disk is empty (tools/llm_install.py)")
                }
                Ok(entries) => {
                    for e in &entries {
                        let _ = writeln!(
                            con,
                            "  {}  {} KB{}",
                            e.name,
                            e.model_size / 1024,
                            if e.model_format == crate::llmdisk::FORMAT_F32 { "" } else { " (q8)" },
                        );
                    }
                    Ok(())
                }
                Err(e) => writeln!(con, "error: {}", e),
            }
        }
        "llm stop" => {
            job::stop();
            Ok(())
        }
        "llm info" => {
            if job::in_session() {
                job::request(Request::Info);
                Ok(())
            } else {
                writeln!(con, "no model loaded")
            }
        }
        _ => {
            if let Some(name) = line.strip_prefix("llm run ") {
                if job::in_session() {
                    writeln!(con, "a model is already loaded ('llm stop' first)")
                } else {
                    job::request(Request::Load(name.trim().into()));
                    Ok(())
                }
            } else {
                writeln!(con, "usage: llm <list|run NAME|stop|info>")
            }
        }
    };
}
