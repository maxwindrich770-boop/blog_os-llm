//! Local LLM inference in the kernel: a no_std port of karpathy's llama2.c.
//!
//! Models live on a second IDE disk (see `llmdisk`), get loaded onto the
//! heap in full, and run pure soft-float CPU inference. Generation happens
//! on the main thread, one token per `job::step()` call, so interrupts
//! (and with them the 60 Hz desktop) keep running between tokens.

pub mod job;
pub mod model;
pub mod sampler;
pub mod tokenizer;
