//! Llama-2 transformer: checkpoint parsing and the forward pass.
//!
//! Port of llama2.c's `Transformer`. Two checkpoint formats:
//!
//! f32 (llama2.c): a 28-byte header of seven i32s, then all weights as f32
//! in a fixed order. A negative vocab_size in the header means the
//! classifier has its own weights; positive means it shares the token
//! embedding.
//!
//! Q8_0 (tools/quantize_q8.py / tools/export_hf.py, llmdisk model_format 1):
//! 12 x i32 header (config, group_size, rope_theta, three reserved zeros),
//! RMSNorm weights as f32, then each big tensor as
//! int8 values followed by one f32 scale per group. The forward pass
//! quantizes activations per group before each matmul (like runq.c), so the
//! hot loop is int8 x int8 integer math with one scale multiply per group.

use crate::llmdisk::AlignedBuf;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;
use libm::{cosf, expf, powf, sinf, sqrtf};

#[derive(Clone, Copy)]
pub struct Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub shared_weights: bool,
    /// RoPE base frequency: 10000 for llama2.c models, 100000 for SmolLM2.
    pub rope_theta: f32,
}

/// f32-index ranges of each weight tensor inside the checkpoint buffer.
struct Weights {
    token_embedding: Range<usize>, // (vocab, dim)
    rms_att: Range<usize>,         // (layers, dim)
    wq: Range<usize>,              // (layers, dim, dim)
    wk: Range<usize>,              // (layers, kv_dim, dim) row-major out×in
    wv: Range<usize>,
    wo: Range<usize>,   // (layers, dim, dim)
    rms_ffn: Range<usize>,
    w1: Range<usize>,   // (layers, hidden, dim)
    w2: Range<usize>,   // (layers, dim, hidden)
    w3: Range<usize>,   // (layers, hidden, dim)
    rms_final: Range<usize>, // (dim,)
    wcls: Range<usize>, // (vocab, dim)
}

/// One Q8_0 tensor inside the checkpoint: int8 values, then one f32 scale
/// per `group_size` values. Both ranges are byte offsets into the buffer.
struct QTensor {
    q: Range<usize>,
    s: Range<usize>,
}

/// Byte/f32 offsets of the Q8_0 checkpoint sections.
struct QWeights {
    group_size: usize,
    rms_att: Range<usize>, // f32 byte ranges
    rms_ffn: Range<usize>,
    rms_final: Range<usize>,
    tok: QTensor, // (vocab, dim) — dequantized per row for embeddings
    wq: QTensor,
    wk: QTensor,
    wv: QTensor,
    wo: QTensor,
    w1: QTensor,
    w2: QTensor,
    w3: QTensor,
    wcls: QTensor,
}

enum WeightsKind {
    F32(Weights),
    Q8(QWeights),
}

/// Scratch buffers + KV cache for one generation stream.
struct RunState {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    q: Vec<f32>,
    att: Vec<f32>,       // (n_heads, seq_len)
    logits: Vec<f32>,    // (vocab,)
    key_cache: Vec<f32>, // (layers, seq_len, kv_dim)
    value_cache: Vec<f32>,
    // Quantized activations (q8 models only, empty otherwise).
    xq: Vec<i8>,
    xqs: Vec<f32>, // dim / group_size scales
    hq: Vec<i8>,
    hqs: Vec<f32>,
}

pub struct Model {
    buf: AlignedBuf,
    pub config: Config,
    weights: WeightsKind,
    state: RunState,
}

fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    ss = 1.0 / sqrtf(ss / x.len() as f32 + 1e-5);
    for i in 0..out.len() {
        out[i] = weight[i] * (ss * x[i]);
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = expf(*v - max);
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// out[d] = W(d,n) · x — the f32 hot loop.
fn matmul(out: &mut [f32], x: &[f32], w: &[f32]) {
    let n = x.len();
    for (i, o) in out.iter_mut().enumerate() {
        let row = &w[i * n..i * n + n];
        let mut val = 0.0f32;
        for j in 0..n {
            val += row[j] * x[j];
        }
        *o = val;
    }
}

/// Quantizes activations to Q8_0: per group, scale = max|x| / 127.
fn quantize(x: &[f32], xq: &mut [i8], xs: &mut [f32], gs: usize) {
    for (g, s) in xs.iter_mut().enumerate() {
        let group = &x[g * gs..(g + 1) * gs];
        let max = group.iter().fold(0.0f32, |m, &v| {
            let a = if v < 0.0 { -v } else { v };
            if a > m { a } else { m }
        });
        let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
        *s = scale;
        for j in 0..gs {
            // In-range by construction; `as` saturates anyway.
            xq[g * gs + j] = (group[j] / scale) as i8;
        }
    }
}

/// Q8_0 matmul: integer dot products per group, one f32 multiply per group.
fn matmul_q8(
    out: &mut [f32],
    xq: &[i8],
    xs: &[f32],
    wq: &[i8],
    ws: &[f32],
    gs: usize,
) {
    let n = xq.len();
    let groups = n / gs;
    for (i, o) in out.iter_mut().enumerate() {
        let row = &wq[i * n..i * n + n];
        let row_s = &ws[i * groups..i * groups + groups];
        let mut val = 0.0f32;
        for g in 0..groups {
            let mut acc = 0i32;
            let base = g * gs;
            for j in 0..gs {
                acc += row[base + j] as i32 * xq[base + j] as i32;
            }
            val += acc as f32 * row_s[g] * xs[g];
        }
        *o = val;
    }
}

/// Reinterprets a byte range of the checkpoint as f32s (4-aligned: every
/// section in both formats is a multiple of 4 bytes from an 8-aligned base).
fn f32s(bytes: &[u8], r: Range<usize>) -> &[f32] {
    let b = &bytes[r];
    unsafe { core::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

fn i8s(bytes: &[u8], r: Range<usize>) -> &[i8] {
    let b = &bytes[r];
    unsafe { core::slice::from_raw_parts(b.as_ptr() as *const i8, b.len()) }
}

impl RunState {
    /// `gs` = quantization group size; 0 for f32 models (no activation
    /// quantization buffers needed).
    fn new(c: &Config, kv_dim: usize, gs: usize) -> RunState {
        RunState {
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            xb2: vec![0.0; c.dim],
            hb: vec![0.0; c.hidden_dim],
            hb2: vec![0.0; c.hidden_dim],
            q: vec![0.0; c.dim],
            att: vec![0.0; c.n_heads * c.seq_len],
            logits: vec![0.0; c.vocab_size],
            key_cache: vec![0.0; c.n_layers * c.seq_len * kv_dim],
            value_cache: vec![0.0; c.n_layers * c.seq_len * kv_dim],
            xq: vec![0; if gs > 0 { c.dim } else { 0 }],
            xqs: vec![0.0; if gs > 0 { c.dim / gs } else { 0 }],
            hq: vec![0; if gs > 0 { c.hidden_dim } else { 0 }],
            hqs: vec![0.0; if gs > 0 { c.hidden_dim / gs } else { 0 }],
        }
    }
}

impl Model {
    /// Parses a llama2.c f32 checkpoint. The buffer stays owned by the model;
    /// weights are read in place (no copy).
    pub fn from_checkpoint(buf: AlignedBuf) -> Result<Model, &'static str> {
        let bytes = buf.as_bytes();
        if bytes.len() < 28 {
            return Err("checkpoint too short");
        }
        let mut h = [0i32; 7];
        for (i, v) in h.iter_mut().enumerate() {
            *v = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let shared_weights = h[5] > 0;
        let config = Config {
            dim: h[0] as usize,
            hidden_dim: h[1] as usize,
            n_layers: h[2] as usize,
            n_heads: h[3] as usize,
            n_kv_heads: h[4] as usize,
            vocab_size: h[5].unsigned_abs() as usize,
            seq_len: h[6] as usize,
            shared_weights,
            rope_theta: 10000.0, // llama2.c format has no theta field
        };
        let c = &config;
        let head_size = c.dim / c.n_heads;
        let kv_dim = c.dim * c.n_kv_heads / c.n_heads;

        // Walk the fixed llama2.c weight order (memory_map_weights).
        let mut pos = 7; // in f32 units, right after the header
        let mut take = |len: usize| {
            let r = pos..pos + len;
            pos += len;
            r
        };
        let token_embedding = take(c.vocab_size * c.dim);
        let rms_att = take(c.n_layers * c.dim);
        let wq = take(c.n_layers * c.dim * c.dim);
        let wk = take(c.n_layers * c.dim * kv_dim);
        let wv = take(c.n_layers * c.dim * kv_dim);
        let wo = take(c.n_layers * c.dim * c.dim);
        let rms_ffn = take(c.n_layers * c.dim);
        let w1 = take(c.n_layers * c.dim * c.hidden_dim);
        let w2 = take(c.n_layers * c.dim * c.hidden_dim);
        let w3 = take(c.n_layers * c.dim * c.hidden_dim);
        let rms_final = take(c.dim);
        let _freq_cis = take(c.seq_len * head_size); // real+imag, skipped
        let wcls = if shared_weights {
            token_embedding.clone()
        } else {
            take(c.vocab_size * c.dim)
        };

        if pos * 4 > bytes.len() {
            return Err("checkpoint truncated (weights past end of file)");
        }

        let state = RunState::new(c, kv_dim, 0);

        Ok(Model {
            buf,
            config,
            weights: WeightsKind::F32(Weights {
                token_embedding, rms_att, wq, wk, wv, wo,
                rms_ffn, w1, w2, w3, rms_final, wcls,
            }),
            state,
        })
    }

    /// Parses a Q8_0 checkpoint written by tools/quantize_q8.py or
    /// tools/export_hf.py: 12 x i32 header (config, group_size, rope_theta,
    /// three reserved), then the weight sections.
    pub fn from_q8(buf: AlignedBuf) -> Result<Model, &'static str> {
        let bytes = buf.as_bytes();
        if bytes.len() < 48 {
            return Err("checkpoint too short");
        }
        let mut h = [0i32; 12];
        for (i, v) in h.iter_mut().enumerate() {
            *v = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let shared_weights = h[5] > 0;
        let config = Config {
            dim: h[0] as usize,
            hidden_dim: h[1] as usize,
            n_layers: h[2] as usize,
            n_heads: h[3] as usize,
            n_kv_heads: h[4] as usize,
            vocab_size: h[5].unsigned_abs() as usize,
            seq_len: h[6] as usize,
            shared_weights,
            rope_theta: if h[8] > 0 { h[8] as f32 } else { 10000.0 },
        };
        let gs = h[7] as usize;
        let c = &config;
        let kv_dim = c.dim * c.n_kv_heads / c.n_heads;
        if gs == 0 || c.dim % gs != 0 || c.hidden_dim % gs != 0 || kv_dim % gs != 0 {
            return Err("q8 checkpoint: bad group size");
        }

        // Walk the section order written by the quantizer (byte offsets).
        let mut pos = 48;
        let mut take_f32 = |len: usize| {
            let r = pos..pos + len * 4;
            pos += len * 4;
            r
        };
        let rms_att = take_f32(c.n_layers * c.dim);
        let rms_ffn = take_f32(c.n_layers * c.dim);
        let rms_final = take_f32(c.dim);
        let mut take_q8 = |len: usize| {
            let q = pos..pos + len;
            let s = pos + len..pos + len + len / gs * 4;
            pos = s.end;
            QTensor { q, s }
        };
        let tok = take_q8(c.vocab_size * c.dim);
        let wq = take_q8(c.n_layers * c.dim * c.dim);
        let wk = take_q8(c.n_layers * c.dim * kv_dim);
        let wv = take_q8(c.n_layers * c.dim * kv_dim);
        let wo = take_q8(c.n_layers * c.dim * c.dim);
        let w1 = take_q8(c.n_layers * c.dim * c.hidden_dim);
        let w2 = take_q8(c.n_layers * c.dim * c.hidden_dim);
        let w3 = take_q8(c.n_layers * c.dim * c.hidden_dim);
        let wcls = if shared_weights {
            QTensor { q: tok.q.clone(), s: tok.s.clone() }
        } else {
            take_q8(c.vocab_size * c.dim)
        };

        if pos > bytes.len() {
            return Err("checkpoint truncated (weights past end of file)");
        }

        let state = RunState::new(c, kv_dim, gs);

        Ok(Model {
            buf,
            config,
            weights: WeightsKind::Q8(QWeights {
                group_size: gs,
                rms_att, rms_ffn, rms_final,
                tok, wq, wk, wv, wo, w1, w2, w3, wcls,
            }),
            state,
        })
    }

    /// One transformer step: token at position `pos` in, logits out.
    pub fn forward(&mut self, token: usize, pos: usize) -> &[f32] {
        match self.weights {
            WeightsKind::F32(_) => self.forward_f32(token, pos),
            WeightsKind::Q8(_) => self.forward_q8(token, pos),
        }
    }

    fn forward_f32(&mut self, token: usize, pos: usize) -> &[f32] {
        let c = self.config;
        let head_size = c.dim / c.n_heads;
        let kv_dim = c.dim * c.n_kv_heads / c.n_heads;
        let kv_mul = c.n_heads / c.n_kv_heads;
        // View the checkpoint as f32s via a raw pointer: the borrow checker
        // can't see that `buf` (read-only here) and `state` (mutated) are
        // disjoint fields. Alignment is guaranteed by AlignedBuf's u64
        // storage, and `buf` is never mutated while `f` lives.
        let f: &[f32] = {
            let bytes = self.buf.as_bytes();
            let (ptr, len) = (bytes.as_ptr(), bytes.len() / 4);
            unsafe { core::slice::from_raw_parts(ptr as *const f32, len) }
        };
        let WeightsKind::F32(w) = &self.weights else {
            unreachable!()
        };
        let s = &mut self.state;

        s.x.copy_from_slice(
            &f[w.token_embedding.clone()][token * c.dim..(token + 1) * c.dim],
        );

        for l in 0..c.n_layers {
            rmsnorm(&mut s.xb, &s.x, &f[w.rms_att.clone()][l * c.dim..(l + 1) * c.dim]);

            // qkv; k and v are written straight into the cache at (l, pos).
            let cache_off = l * c.seq_len * kv_dim + pos * kv_dim;
            matmul(&mut s.q, &s.xb, &f[w.wq.clone()][l * c.dim * c.dim..]);
            matmul(
                &mut s.key_cache[cache_off..cache_off + kv_dim],
                &s.xb,
                &f[w.wk.clone()][l * c.dim * kv_dim..],
            );
            matmul(
                &mut s.value_cache[cache_off..cache_off + kv_dim],
                &s.xb,
                &f[w.wv.clone()][l * c.dim * kv_dim..],
            );

            // RoPE: rotate consecutive pairs of q (all dims) and k (kv dims).
            for i in (0..c.dim).step_by(2) {
                let head_dim = (i % head_size) as f32;
                let freq = 1.0 / powf(c.rope_theta, head_dim / head_size as f32);
                let val = pos as f32 * freq;
                let (fcr, fci) = (cosf(val), sinf(val));
                let (q0, q1) = (s.q[i], s.q[i + 1]);
                s.q[i] = q0 * fcr - q1 * fci;
                s.q[i + 1] = q0 * fci + q1 * fcr;
                if i < kv_dim {
                    let k = &mut s.key_cache[cache_off..];
                    let (k0, k1) = (k[i], k[i + 1]);
                    k[i] = k0 * fcr - k1 * fci;
                    k[i + 1] = k0 * fci + k1 * fcr;
                }
            }

            // Multi-head attention over the cache (grouped-query: kv_mul
            // query heads share one kv head).
            for h in 0..c.n_heads {
                let q = &s.q[h * head_size..(h + 1) * head_size];
                let att = &mut s.att[h * c.seq_len..h * c.seq_len + pos + 1];
                let kv_head_off = (h / kv_mul) * head_size;
                for (t, a) in att.iter_mut().enumerate() {
                    let k_off = l * c.seq_len * kv_dim + t * kv_dim + kv_head_off;
                    let k = &s.key_cache[k_off..k_off + head_size];
                    let mut score = 0.0f32;
                    for i in 0..head_size {
                        score += q[i] * k[i];
                    }
                    *a = score / sqrtf(head_size as f32);
                }
                softmax(att);
                let out = &mut s.xb[h * head_size..(h + 1) * head_size];
                out.fill(0.0);
                for t in 0..=pos {
                    let v_off = l * c.seq_len * kv_dim + t * kv_dim + kv_head_off;
                    let v = &s.value_cache[v_off..v_off + head_size];
                    let a = s.att[h * c.seq_len + t];
                    for i in 0..head_size {
                        out[i] += a * v[i];
                    }
                }
            }

            matmul(&mut s.xb2, &s.xb, &f[w.wo.clone()][l * c.dim * c.dim..]);
            for i in 0..c.dim {
                s.x[i] += s.xb2[i];
            }

            // FFN: w2( silu(w1·x) ⊙ w3·x )
            rmsnorm(&mut s.xb, &s.x, &f[w.rms_ffn.clone()][l * c.dim..(l + 1) * c.dim]);
            matmul(&mut s.hb, &s.xb, &f[w.w1.clone()][l * c.dim * c.hidden_dim..]);
            matmul(&mut s.hb2, &s.xb, &f[w.w3.clone()][l * c.dim * c.hidden_dim..]);
            for i in 0..c.hidden_dim {
                let v = s.hb[i];
                s.hb[i] = v * (1.0 / (1.0 + expf(-v))) * s.hb2[i];
            }
            matmul(&mut s.xb, &s.hb, &f[w.w2.clone()][l * c.dim * c.hidden_dim..]);
            for i in 0..c.dim {
                s.x[i] += s.xb[i];
            }
        }

        let x_copy = s.x.clone();
        rmsnorm(&mut s.x, &x_copy, &f[w.rms_final.clone()]);
        matmul(&mut s.logits, &s.x, &f[w.wcls.clone()]);
        &s.logits
    }

    fn forward_q8(&mut self, token: usize, pos: usize) -> &[f32] {
        let c = self.config;
        let head_size = c.dim / c.n_heads;
        let kv_dim = c.dim * c.n_kv_heads / c.n_heads;
        let kv_mul = c.n_heads / c.n_kv_heads;
        // Same disjoint-fields raw-pointer trick as forward_f32.
        let bytes: &[u8] = {
            let b = self.buf.as_bytes();
            unsafe { core::slice::from_raw_parts(b.as_ptr(), b.len()) }
        };
        let WeightsKind::Q8(w) = &self.weights else {
            unreachable!()
        };
        let gs = w.group_size;
        let s = &mut self.state;

        // Dequantize the token's embedding row into x.
        {
            let q = i8s(bytes, w.tok.q.clone());
            let sc = f32s(bytes, w.tok.s.clone());
            let row = &q[token * c.dim..(token + 1) * c.dim];
            let row_s = &sc[token * (c.dim / gs)..(token + 1) * (c.dim / gs)];
            for i in 0..c.dim {
                s.x[i] = row[i] as f32 * row_s[i / gs];
            }
        }

        // Byte sub-ranges of layer `l` inside a whole-stack tensor of
        // (rows x n) per layer.
        let layer = |t: &QTensor, l: usize, rows: usize, n: usize| {
            let q0 = t.q.start + l * rows * n;
            let s0 = t.s.start + l * (rows * n / gs) * 4;
            (q0..q0 + rows * n, s0..s0 + (rows * n / gs) * 4)
        };

        for l in 0..c.n_layers {
            rmsnorm(
                &mut s.xb,
                &s.x,
                &f32s(bytes, w.rms_att.clone())[l * c.dim..(l + 1) * c.dim],
            );
            quantize(&s.xb, &mut s.xq, &mut s.xqs, gs);

            let cache_off = l * c.seq_len * kv_dim + pos * kv_dim;
            let (qr, sr) = layer(&w.wq, l, c.dim, c.dim);
            matmul_q8(&mut s.q, &s.xq, &s.xqs, i8s(bytes, qr), f32s(bytes, sr), gs);
            let (qr, sr) = layer(&w.wk, l, kv_dim, c.dim);
            matmul_q8(
                &mut s.key_cache[cache_off..cache_off + kv_dim],
                &s.xq, &s.xqs, i8s(bytes, qr), f32s(bytes, sr), gs,
            );
            let (qr, sr) = layer(&w.wv, l, kv_dim, c.dim);
            matmul_q8(
                &mut s.value_cache[cache_off..cache_off + kv_dim],
                &s.xq, &s.xqs, i8s(bytes, qr), f32s(bytes, sr), gs,
            );

            // RoPE — identical to the f32 path (state is f32 either way).
            for i in (0..c.dim).step_by(2) {
                let head_dim = (i % head_size) as f32;
                let freq = 1.0 / powf(c.rope_theta, head_dim / head_size as f32);
                let val = pos as f32 * freq;
                let (fcr, fci) = (cosf(val), sinf(val));
                let (q0, q1) = (s.q[i], s.q[i + 1]);
                s.q[i] = q0 * fcr - q1 * fci;
                s.q[i + 1] = q0 * fci + q1 * fcr;
                if i < kv_dim {
                    let k = &mut s.key_cache[cache_off..];
                    let (k0, k1) = (k[i], k[i + 1]);
                    k[i] = k0 * fcr - k1 * fci;
                    k[i + 1] = k0 * fci + k1 * fcr;
                }
            }

            // Attention — identical to the f32 path.
            for h in 0..c.n_heads {
                let q = &s.q[h * head_size..(h + 1) * head_size];
                let att = &mut s.att[h * c.seq_len..h * c.seq_len + pos + 1];
                let kv_head_off = (h / kv_mul) * head_size;
                for (t, a) in att.iter_mut().enumerate() {
                    let k_off = l * c.seq_len * kv_dim + t * kv_dim + kv_head_off;
                    let k = &s.key_cache[k_off..k_off + head_size];
                    let mut score = 0.0f32;
                    for i in 0..head_size {
                        score += q[i] * k[i];
                    }
                    *a = score / sqrtf(head_size as f32);
                }
                softmax(att);
                let out = &mut s.xb[h * head_size..(h + 1) * head_size];
                out.fill(0.0);
                for t in 0..=pos {
                    let v_off = l * c.seq_len * kv_dim + t * kv_dim + kv_head_off;
                    let v = &s.value_cache[v_off..v_off + head_size];
                    let a = s.att[h * c.seq_len + t];
                    for i in 0..head_size {
                        out[i] += a * v[i];
                    }
                }
            }

            quantize(&s.xb, &mut s.xq, &mut s.xqs, gs);
            let (qr, sr) = layer(&w.wo, l, c.dim, c.dim);
            matmul_q8(&mut s.xb2, &s.xq, &s.xqs, i8s(bytes, qr), f32s(bytes, sr), gs);
            for i in 0..c.dim {
                s.x[i] += s.xb2[i];
            }

            // FFN: w2( silu(w1·x) ⊙ w3·x )
            rmsnorm(
                &mut s.xb,
                &s.x,
                &f32s(bytes, w.rms_ffn.clone())[l * c.dim..(l + 1) * c.dim],
            );
            quantize(&s.xb, &mut s.xq, &mut s.xqs, gs);
            let (qr, sr) = layer(&w.w1, l, c.hidden_dim, c.dim);
            matmul_q8(&mut s.hb, &s.xq, &s.xqs, i8s(bytes, qr), f32s(bytes, sr), gs);
            let (qr, sr) = layer(&w.w3, l, c.hidden_dim, c.dim);
            matmul_q8(&mut s.hb2, &s.xq, &s.xqs, i8s(bytes, qr), f32s(bytes, sr), gs);
            for i in 0..c.hidden_dim {
                let v = s.hb[i];
                s.hb[i] = v * (1.0 / (1.0 + expf(-v))) * s.hb2[i];
            }
            quantize(&s.hb, &mut s.hq, &mut s.hqs, gs);
            let (qr, sr) = layer(&w.w2, l, c.dim, c.hidden_dim);
            matmul_q8(&mut s.xb, &s.hq, &s.hqs, i8s(bytes, qr), f32s(bytes, sr), gs);
            for i in 0..c.dim {
                s.x[i] += s.xb[i];
            }
        }

        let x_copy = s.x.clone();
        rmsnorm(&mut s.x, &x_copy, f32s(bytes, w.rms_final.clone()));
        quantize(&s.x, &mut s.xq, &mut s.xqs, gs);
        matmul_q8(
            &mut s.logits,
            &s.xq, &s.xqs,
            i8s(bytes, w.wcls.q.clone()),
            f32s(bytes, w.wcls.s.clone()),
            gs,
        );
        &s.logits
    }

    /// Resets the generation stream (KV cache positions become invalid).
    pub fn reset(&mut self) {
        // Nothing to zero: forward() overwrites cache slots by position, and
        // attention never looks past `pos`. Kept for clarity at call sites.
    }
}
