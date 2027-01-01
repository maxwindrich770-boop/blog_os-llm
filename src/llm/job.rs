//! Generation driver: runs on the main thread's idle loop, one token per
//! `step()` call, so the 60 Hz desktop stays responsive during inference.
//!
//! The shell (running inside the keyboard interrupt) never touches the model
//! directly — commands are queued in REQUEST and picked up by `step()`. The
//! only lock shared with the interrupt side is REQUEST, and the main thread
//! takes it exclusively inside `without_interrupts` (gotcha #22).

use super::model::Model;
use super::sampler::Sampler;
use super::tokenizer::{ChatTemplate, Tokenizer, BOS, EOS};
use crate::llmdisk::{self, FORMAT_F32, FORMAT_Q8};
use crate::{desktop, pit};
use alloc::format;
use alloc::string::String;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

pub enum Request {
    Load(String),
    Prompt(String),
    Info,
}

/// Written by the shell (interrupt context), drained by `step()` (main
/// thread, interrupts disabled while holding the lock).
static REQUEST: Mutex<Option<Request>> = Mutex::new(None);
/// "llm stop": stop generating, or unload the model when idle.
static STOP: AtomicBool = AtomicBool::new(false);
/// A model is loaded; the shell routes plain input lines to the LLM.
static IN_SESSION: AtomicBool = AtomicBool::new(false);
/// Output will come from the main thread; the terminal suppresses its own
/// prompt and `step()` prints one when it's done.
static PENDING: AtomicBool = AtomicBool::new(false);
/// Last generation: token count and duration in timer ticks (for llm info).
static LAST_TOKENS: AtomicU64 = AtomicU64::new(0);
static LAST_TICKS: AtomicU64 = AtomicU64::new(0);

struct Gen {
    tokens: alloc::vec::Vec<usize>, // prompt tokens, then generated ones
    pos: usize,
    token: usize,
    prompt_len: usize,
    start_ticks: u64,
    generated: u64,
}

struct Session {
    name: String,
    model: Model,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    sampler: Sampler,
    gen_state: Option<Gen>,
}

/// Main-thread only — never locked from interrupt context.
static SESSION: Mutex<Option<Session>> = Mutex::new(None);

// ---- interrupt-side API (called by the shell) ----

pub fn request(r: Request) {
    *REQUEST.lock() = Some(r);
    PENDING.store(true, Ordering::Release);
}

pub fn stop() {
    STOP.store(true, Ordering::Release);
    PENDING.store(true, Ordering::Release);
}

pub fn in_session() -> bool {
    IN_SESSION.load(Ordering::Acquire)
}

pub fn output_pending() -> bool {
    PENDING.load(Ordering::Acquire)
}

// ---- main-thread side ----

fn print(s: &str) {
    desktop::term_print(s);
}

/// Prints the shell prompt and hands control back to the keyboard.
fn finish(session_active: bool) {
    print(if session_active { "\nllm> " } else { "\n> " });
    PENDING.store(false, Ordering::Release);
}

/// Does at most one unit of work (handle a command / generate one token).
/// Returns false when idle so the caller can `hlt`.
pub fn step() -> bool {
    let request =
        x86_64::instructions::interrupts::without_interrupts(|| REQUEST.lock().take());
    let mut session = SESSION.lock();

    if let Some(req) = request {
        match req {
            Request::Load(name) => match load(&name) {
                Ok(new) => {
                    *session = Some(new);
                    IN_SESSION.store(true, Ordering::Release);
                    print("type a prompt; 'llm stop' unloads");
                    finish(true);
                }
                Err(e) => {
                    print(&format!("error: {}", e));
                    finish(session.is_some());
                }
            },
            Request::Prompt(text) => {
                if let Some(s) = session.as_mut() {
                    s.model.reset();
                    // Chat models get their template (ChatML/Zephyr); story
                    // models treat the input as a plain continuation prompt.
                    let tokens = if s.template.is_chat() {
                        s.tokenizer.encode_chat(&s.template, &text)
                    } else {
                        s.tokenizer.encode(&text, true)
                    };
                    s.gen_state = Some(Gen {
                        token: tokens[0],
                        prompt_len: tokens.len(),
                        tokens,
                        pos: 0,
                        start_ticks: pit::ticks(),
                        generated: 0,
                    });
                }
            }
            Request::Info => {
                if let Some(s) = session.as_ref() {
                    let c = &s.model.config;
                    let mut out = String::new();
                    let _ = write!(
                        out,
                        "{}: dim={} hidden={} layers={} heads={}/{} vocab={} seq={}",
                        s.name, c.dim, c.hidden_dim, c.n_layers, c.n_heads,
                        c.n_kv_heads, c.vocab_size, c.seq_len,
                    );
                    let (tok, ticks) =
                        (LAST_TOKENS.load(Ordering::Relaxed), LAST_TICKS.load(Ordering::Relaxed));
                    if ticks > 0 {
                        let per_min = tok * 60 * pit::FREQUENCY as u64 / ticks;
                        let _ = write!(
                            out,
                            "\nlast reply: {} tokens in {}s ({}.{} tokens/s)",
                            tok,
                            ticks / pit::FREQUENCY as u64,
                            per_min / 60,
                            (per_min % 60) * 10 / 60,
                        );
                    }
                    print(&out);
                }
                finish(session.is_some());
            }
        }
        return true;
    }

    if STOP.swap(false, Ordering::AcqRel) {
        let generating = session.as_ref().is_some_and(|s| s.gen_state.is_some());
        if generating {
            end_generation(session.as_mut().unwrap());
        } else if session.is_some() {
            *session = None;
            IN_SESSION.store(false, Ordering::Release);
            print("model unloaded");
            finish(false);
        } else {
            print("no model loaded");
            finish(false);
        }
        return true;
    }

    // Generate exactly one token, then yield.
    if let Some(s) = session.as_mut() {
        if s.gen_state.is_some() {
            generate_token(s);
            return true;
        }
    }
    false
}

fn generate_token(s: &mut Session) {
    let g = s.gen_state.as_mut().unwrap();
    let seq_len = s.model.config.seq_len;

    let logits = s.model.forward(g.token, g.pos);
    let next = if g.pos + 1 < g.prompt_len {
        g.tokens[g.pos + 1] // still feeding the prompt
    } else {
        let mut logits = logits.to_vec();
        s.sampler.sample(&mut logits)
    };
    g.pos += 1;

    let done_by_token = g.pos >= g.prompt_len && (next == BOS || next == EOS);
    if !done_by_token {
        if g.pos >= g.prompt_len {
            print(&s.tokenizer.decode(g.token, next));
            g.generated += 1;
        }
        g.token = next;
        g.tokens.push(next);
    }
    if done_by_token || g.pos + 1 >= seq_len {
        end_generation(s);
    }
}

fn end_generation(s: &mut Session) {
    if let Some(g) = s.gen_state.take() {
        LAST_TOKENS.store(g.generated, Ordering::Relaxed);
        LAST_TICKS.store(pit::ticks() - g.start_ticks, Ordering::Relaxed);
    }
    finish(true);
}

fn load(name: &str) -> Result<Session, &'static str> {
    let entry = llmdisk::find(name)?;
    if entry.model_format != FORMAT_F32 && entry.model_format != FORMAT_Q8 {
        return Err("unknown model format (rebuild models.img?)");
    }
    print(&format!(
        "loading {} ({} KB from disk)",
        name,
        entry.model_size / 1024
    ));

    let load_start = pit::ticks();
    let mut last_bucket = 0;
    let buf = llmdisk::load_blob(entry.model_offset, entry.model_size, |pct| {
        // A dot per 10% so big models visibly make progress (PIO is slow).
        if pct / 10 > last_bucket {
            last_bucket = pct / 10;
            print(".");
        }
    })?;
    let model = if entry.model_format == FORMAT_Q8 {
        Model::from_q8(buf)?
    } else {
        Model::from_checkpoint(buf)?
    };

    let tok_buf = llmdisk::load_blob(entry.tok_offset, entry.tok_size, |_| {})?;
    let tokenizer =
        Tokenizer::parse(tok_buf.as_bytes(), model.config.vocab_size, entry.tok_format)?;

    let load_ticks = (pit::ticks() - load_start).max(1);
    let load_secs = load_ticks / pit::FREQUENCY as u64;
    let kb_per_s = (entry.model_size + entry.tok_size) / 1024 * pit::FREQUENCY as u64 / load_ticks;
    let c = &model.config;
    print(&format!(
        " ok ({} s, {} KB/s)\n{}: dim={} layers={} heads={}/{} vocab={} seq={}\n",
        load_secs, kb_per_s, name, c.dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len
    ));

    Ok(Session {
        name: String::from(name),
        model,
        tokenizer,
        template: ChatTemplate::for_model(name),
        sampler: Sampler::new(pit::ticks() | 1),
        gen_state: None,
    })
}
