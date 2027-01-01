//! Two tokenizer formats behind one enum:
//!
//! Sp — sentencepiece-style BPE, llama2.c `tokenizer.bin` format (tok_format
//! 0): i32 max_token_length, then per token: f32 score, i32 len, `len`
//! bytes. Merging is greedy by score over result strings.
//!
//! Bpe — byte-level BPE for HF chat models (tok_format 1, written by
//! tools/export_hf.py, magic "BTK1"): raw-byte vocab plus an explicit merge
//! list in rank order; merging is greedy by lowest rank over token-id pairs
//! (GPT-2 style). Chat models also get a ChatML prompt wrapper here.

use alloc::string::String;
use alloc::vec::Vec;

pub const BOS: usize = 1;
pub const EOS: usize = 2;

/// Which prompt template a chat model expects. Decoupled from the tokenizer
/// type: TinyLlama-Chat sits on the Sp tokenizer but still needs a template.
pub enum ChatTemplate {
    None,
    ChatML,
    Zephyr,
}

impl ChatTemplate {
    /// Inferred from the model name for now; a per-model field in the LLMS
    /// TOC can replace this the next time the disk format changes anyway.
    pub fn for_model(name: &str) -> ChatTemplate {
        if name.contains("smollm") {
            ChatTemplate::ChatML
        } else if name.contains("tinyllama") {
            ChatTemplate::Zephyr
        } else {
            ChatTemplate::None
        }
    }

    pub fn is_chat(&self) -> bool {
        !matches!(self, ChatTemplate::None)
    }
}

pub enum Tokenizer {
    Sp(SpTokenizer),
    Bpe(BpeTokenizer),
}

impl Tokenizer {
    pub fn parse(
        bytes: &[u8],
        vocab_size: usize,
        tok_format: u32,
    ) -> Result<Tokenizer, &'static str> {
        match tok_format {
            0 => Ok(Tokenizer::Sp(SpTokenizer::parse(bytes, vocab_size)?)),
            1 => Ok(Tokenizer::Bpe(BpeTokenizer::parse(bytes, vocab_size)?)),
            _ => Err("unknown tokenizer format (rebuild models.img?)"),
        }
    }

    pub fn encode(&self, text: &str, bos: bool) -> Vec<usize> {
        match self {
            Tokenizer::Sp(t) => t.encode(text, bos),
            Tokenizer::Bpe(t) => t.encode(text),
        }
    }

    /// Wraps a user prompt in the model's chat template, then an open
    /// assistant turn for the model to complete. Generation stops when the
    /// model emits its end-of-turn token (EOS in both formats).
    ///
    /// ChatML (SmolLM2, Bpe): <|im_start|>role\n...<|im_end|>\n turns.
    /// Zephyr (TinyLlama, Sp): <|role|>\n...</s>\n turns — the role markers
    /// are plain text to the Llama-2 tokenizer, only </s> is the real EOS
    /// token (never spelled out as text).
    pub fn encode_chat(&self, template: &ChatTemplate, user: &str) -> Vec<usize> {
        match (template, self) {
            (ChatTemplate::ChatML, Tokenizer::Bpe(t)) => {
                let mut tokens = Vec::new();
                tokens.push(t.bos);
                tokens.extend(t.encode("system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"));
                tokens.push(t.eos);
                tokens.extend(t.encode("\n"));
                tokens.push(t.bos);
                tokens.extend(t.encode("user\n"));
                tokens.extend(t.encode(user));
                tokens.push(t.eos);
                tokens.extend(t.encode("\n"));
                tokens.push(t.bos);
                tokens.extend(t.encode("assistant\n"));
                tokens
            }
            (ChatTemplate::Zephyr, Tokenizer::Sp(t)) => {
                // HF encodes the whole rendered template in one pass, so the
                // sentencepiece dummy prefix appears once at the very start;
                // continuation segments must skip it (encode_cont).
                let mut tokens =
                    t.encode("<|system|>\nYou are a helpful assistant.", true);
                tokens.push(EOS);
                tokens.extend(t.encode_cont(&alloc::format!("\n<|user|>\n{}", user)));
                tokens.push(EOS);
                tokens.extend(t.encode_cont("\n<|assistant|>\n"));
                tokens
            }
            // Template/tokenizer mismatch or no template: plain encoding.
            _ => self.encode(user, true),
        }
    }

    pub fn decode(&self, prev: usize, token: usize) -> String {
        match self {
            Tokenizer::Sp(t) => t.decode(prev, token),
            Tokenizer::Bpe(t) => t.decode(token),
        }
    }
}

/// Keep the printable subset the terminal font can render.
fn printable(bytes: &[u8]) -> String {
    bytes
        .iter()
        .filter(|&&b| b == b'\n' || (0x20..=0x7e).contains(&b))
        .map(|&b| b as char)
        .collect()
}

pub struct SpTokenizer {
    vocab: Vec<Vec<u8>>,
    scores: Vec<f32>,
}

impl SpTokenizer {
    pub fn parse(bytes: &[u8], vocab_size: usize) -> Result<SpTokenizer, &'static str> {
        let mut pos = 4; // skip max_token_length
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut scores = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            if pos + 8 > bytes.len() {
                return Err("tokenizer file truncated");
            }
            let score = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let len =
                i32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if pos + len > bytes.len() {
                return Err("tokenizer file truncated");
            }
            scores.push(score);
            vocab.push(bytes[pos..pos + len].to_vec());
            pos += len;
        }
        Ok(SpTokenizer { vocab, scores })
    }

    fn lookup(&self, piece: &[u8]) -> Option<usize> {
        self.vocab.iter().position(|v| v == piece)
    }

    /// Text -> token ids, greedy BPE merge by score (llama2.c `encode`).
    pub fn encode(&self, text: &str, bos: bool) -> Vec<usize> {
        self.encode_impl(text, bos, true)
    }

    /// Continuation of already-encoded text (mid-template segments): no BOS,
    /// no dummy prefix.
    pub fn encode_cont(&self, text: &str) -> Vec<usize> {
        self.encode_impl(text, false, false)
    }

    fn encode_impl(&self, text: &str, bos: bool, dummy_prefix: bool) -> Vec<usize> {
        let mut tokens: Vec<usize> = Vec::new();
        if bos {
            tokens.push(BOS);
        }
        // sentencepiece's dummy prefix: a leading space token.
        if dummy_prefix && !text.is_empty() {
            if let Some(t) = self.lookup(b" ") {
                tokens.push(t);
            }
        }
        // One token per UTF-8 codepoint to start, byte fallback (+3) if the
        // codepoint isn't in the vocab.
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            let piece = ch.encode_utf8(&mut buf).as_bytes();
            match self.lookup(piece) {
                Some(t) => tokens.push(t),
                None => tokens.extend(piece.iter().map(|&b| b as usize + 3)),
            }
        }
        // Merge the best-scoring adjacent pair until none merges.
        loop {
            let mut best: Option<(f32, usize, usize)> = None; // score, token, index
            for i in 0..tokens.len().saturating_sub(1) {
                let mut merged = self.vocab[tokens[i]].clone();
                merged.extend_from_slice(&self.vocab[tokens[i + 1]]);
                if let Some(t) = self.lookup(&merged) {
                    if best.is_none() || self.scores[t] > best.unwrap().0 {
                        best = Some((self.scores[t], t, i));
                    }
                }
            }
            match best {
                Some((_, t, i)) => {
                    tokens[i] = t;
                    tokens.remove(i + 1);
                }
                None => break,
            }
        }
        tokens
    }

    /// Token id -> printable text (llama2.c `decode` + `safe_printf`).
    pub fn decode(&self, prev: usize, token: usize) -> String {
        let piece = &self.vocab[token];
        // Raw byte tokens are stored as "<0xXX>".
        let bytes: Vec<u8> = if piece.len() == 6 && piece.starts_with(b"<0x") && piece[5] == b'>'
        {
            let hex = core::str::from_utf8(&piece[3..5]).unwrap_or("00");
            match u8::from_str_radix(hex, 16) {
                Ok(b) => alloc::vec![b],
                Err(_) => piece.clone(),
            }
        } else if prev == BOS && piece.first() == Some(&b' ') {
            // sentencepiece glues a space onto the first word; drop it.
            piece[1..].to_vec()
        } else {
            piece.clone()
        };
        printable(&bytes)
    }
}

/// GPT-2-style byte-level BPE. Vocab entries are raw bytes (the export
/// script already undoes HF's bytes<->unicode mapping); merges are
/// (left_id, right_id) -> merged_id, ordered by rank (earlier = higher
/// priority), searched via a sorted table.
pub struct BpeTokenizer {
    vocab: Vec<Vec<u8>>,
    /// (left, right, merged, rank), sorted by (left, right) for binary search.
    merges: Vec<(u32, u32, u32, u32)>,
    /// Token id for each single byte 0..=255.
    byte_token: [u32; 256],
    pub bos: usize, // <|im_start|>
    pub eos: usize, // <|im_end|>
}

impl BpeTokenizer {
    pub fn parse(bytes: &[u8], vocab_size: usize) -> Result<BpeTokenizer, &'static str> {
        let u32_at = |pos: usize| -> Result<u32, &'static str> {
            bytes
                .get(pos..pos + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .ok_or("tokenizer file truncated")
        };
        if u32_at(0)? != u32::from_le_bytes(*b"BTK1") {
            return Err("bad BPE tokenizer magic");
        }
        let n_vocab = u32_at(4)? as usize;
        let n_merges = u32_at(8)? as usize;
        let bos = u32_at(12)? as usize;
        let eos = u32_at(16)? as usize;
        if n_vocab != vocab_size {
            return Err("tokenizer vocab size mismatch");
        }

        let mut pos = 20;
        let mut vocab = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            let len = u32_at(pos)? as usize;
            pos += 4;
            if pos + len > bytes.len() {
                return Err("tokenizer file truncated");
            }
            vocab.push(bytes[pos..pos + len].to_vec());
            pos += len;
        }

        let mut merges = Vec::with_capacity(n_merges);
        for rank in 0..n_merges {
            let left = u32_at(pos)?;
            let right = u32_at(pos + 4)?;
            let merged = u32_at(pos + 8)?;
            pos += 12;
            merges.push((left, right, merged, rank as u32));
        }
        merges.sort_unstable_by_key(|&(l, r, _, _)| (l, r));

        // SmolLM2's vocab lacks ~21 single-byte tokens (control chars and
        // invalid-UTF-8 bytes it never saw in training); u32::MAX marks
        // those and `encode` skips such input bytes.
        let mut byte_token = [u32::MAX; 256];
        for (id, piece) in vocab.iter().enumerate() {
            if piece.len() == 1 {
                byte_token[piece[0] as usize] = id as u32;
            }
        }

        Ok(BpeTokenizer { vocab, merges, byte_token, bos, eos })
    }

    fn merge_lookup(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        self.merges
            .binary_search_by_key(&(left, right), |&(l, r, _, _)| (l, r))
            .ok()
            .map(|i| (self.merges[i].2, self.merges[i].3))
    }

    /// Text -> token ids: one token per byte, then merge the lowest-rank
    /// adjacent pair until none applies (reference BPE algorithm).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut tokens: Vec<u32> = text
            .bytes()
            .map(|b| self.byte_token[b as usize])
            .filter(|&t| t != u32::MAX)
            .collect();
        loop {
            let mut best: Option<(u32, u32, usize)> = None; // rank, merged, index
            for i in 0..tokens.len().saturating_sub(1) {
                if let Some((merged, rank)) = self.merge_lookup(tokens[i], tokens[i + 1]) {
                    if best.is_none() || rank < best.unwrap().0 {
                        best = Some((rank, merged, i));
                    }
                }
            }
            match best {
                Some((_, merged, i)) => {
                    tokens[i] = merged;
                    tokens.remove(i + 1);
                }
                None => break,
            }
        }
        tokens.into_iter().map(|t| t as usize).collect()
    }

    pub fn decode(&self, token: usize) -> String {
        printable(&self.vocab[token])
    }
}
