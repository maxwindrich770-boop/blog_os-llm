#!/usr/bin/env python3
"""Export a Hugging Face Llama-architecture chat model to models.img.

Downloads config.json + model.safetensors + tokenizer.json, converts the
weights to the kernel's Q8_0 blob format (model_format=1, same layout as
tools/quantize_q8.py, including the rope_theta header field), and the
tokenizer to the byte-BPE "BTK1" format (tok_format=1):

  magic "BTK1" | u32 vocab_size | u32 n_merges | u32 bos_id | u32 eos_id
  vocab:  per token: u32 len | raw bytes (HF byte<->unicode mapping undone)
  merges: per merge, rank order: u32 left_id | u32 right_id | u32 merged_id

bos/eos are ChatML's <|im_start|>/<|im_end|>; the kernel hardcodes BOS=1 /
EOS=2, so models whose special tokens sit elsewhere are rejected here.

seq_len is capped at 2048 to keep the KV cache inside the kernel heap
(layers * seq * kv_dim * 2 * 4 bytes; SmolLM2-360M at 2048 is ~170 MB).

Usage: python3 tools/export_hf.py smollm2-135M   -> installs "smollm2-135M-q8"
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_install import CACHE_DIR, build_image, download, load_installed, save_installed
from quantize_q8 import quantize

SEQ_CAP = 2048

# name -> HF repo (Llama architecture, ChatML chat template)
KNOWN_HF = {
    "smollm2-135M": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smollm2-360M": "HuggingFaceTB/SmolLM2-360M-Instruct",
}


def hf_url(repo, filename):
    return f"https://huggingface.co/{repo}/resolve/main/{filename}"


def load_safetensors(path: Path):
    """name -> np.float32 array. Handles F32/F16/BF16."""
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    data = raw[8 + header_len :]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        buf = data[begin:end]
        dtype = info["dtype"]
        if dtype == "F32":
            t = np.frombuffer(buf, dtype=np.float32)
        elif dtype == "F16":
            t = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        elif dtype == "BF16":
            # bf16 = top 16 bits of an f32
            t = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(
                np.float32
            )
        else:
            sys.exit(f"unsupported dtype {dtype} for {name}")
        tensors[name] = t.reshape(info["shape"])
    return tensors


def permute_reverse(w, n_heads):
    """HF rotary layout (half-split per head) -> llama2.c (adjacent pairs)."""
    dim1, dim2 = w.shape
    return (
        w.reshape(n_heads, 2, dim1 // n_heads // 2, dim2)
        .swapaxes(1, 2)
        .reshape(dim1, dim2)
    )


def bytes_to_unicode():
    """GPT-2's byte -> unicode-char table (as used by HF byte-level BPE)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(
        range(0xAE, 0x100)
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def export_tokenizer(tok_json: dict) -> bytes:
    vocab = dict(tok_json["model"]["vocab"])  # token string -> id
    for added in tok_json.get("added_tokens", []):
        vocab.setdefault(added["content"], added["id"])
    n_vocab = max(vocab.values()) + 1

    char_to_byte = {c: b for b, c in bytes_to_unicode().items()}

    def to_bytes(token: str) -> bytes:
        if all(c in char_to_byte for c in token):
            return bytes(char_to_byte[c] for c in token)
        return token.encode()  # special tokens like <|im_start|>

    pieces = [b""] * n_vocab
    for token, tid in vocab.items():
        pieces[tid] = to_bytes(token)

    bos = vocab.get("<|im_start|>")
    eos = vocab.get("<|im_end|>")
    if bos != 1 or eos != 2:
        sys.exit(f"kernel expects <|im_start|>=1 / <|im_end|>=2, got {bos}/{eos}")

    merges = []
    for merge in tok_json["model"]["merges"]:
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        merged = vocab.get(left + right)
        if merged is not None and left in vocab and right in vocab:
            merges.append((vocab[left], vocab[right], merged))

    out = bytearray()
    out += b"BTK1"
    out += struct.pack("<IIII", n_vocab, len(merges), bos, eos)
    for piece in pieces:
        out += struct.pack("<I", len(piece)) + piece
    for left, right, merged in merges:
        out += struct.pack("<III", left, right, merged)
    return bytes(out)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in KNOWN_HF:
        sys.exit(__doc__ + f"\nknown: {', '.join(sorted(KNOWN_HF))}")
    name = sys.argv[1]
    repo = KNOWN_HF[name]

    hf_dir = CACHE_DIR / f"hf-{name}"
    for filename in ("config.json", "model.safetensors", "tokenizer.json"):
        download(hf_url(repo, filename), hf_dir / filename)

    config = json.loads((hf_dir / "config.json").read_text())
    dim = config["hidden_size"]
    hidden = config["intermediate_size"]
    layers = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    vocab = config["vocab_size"]
    seq = min(SEQ_CAP, config["max_position_embeddings"])
    theta = int(config.get("rope_theta", 10000))
    shared = config.get("tie_word_embeddings", False)
    kv_dim = dim * kv_heads // heads

    gs = 64
    while dim % gs or hidden % gs or kv_dim % gs:
        gs //= 2
    print(
        f"{name}: dim={dim} hidden={hidden} layers={layers} heads={heads}/{kv_heads} "
        f"vocab={vocab} seq={seq} theta={theta} shared={shared} group_size={gs}"
    )

    t = load_safetensors(hf_dir / "model.safetensors")

    def layer(fmt):
        return [t[fmt.format(i)] for i in range(layers)]

    tok = t["model.embed_tokens.weight"]
    rms_att = layer("model.layers.{}.input_layernorm.weight")
    wq = [permute_reverse(w, heads) for w in layer("model.layers.{}.self_attn.q_proj.weight")]
    wk = [permute_reverse(w, kv_heads) for w in layer("model.layers.{}.self_attn.k_proj.weight")]
    wv = layer("model.layers.{}.self_attn.v_proj.weight")
    wo = layer("model.layers.{}.self_attn.o_proj.weight")
    rms_ffn = layer("model.layers.{}.post_attention_layernorm.weight")
    w1 = layer("model.layers.{}.mlp.gate_proj.weight")
    w2 = layer("model.layers.{}.mlp.down_proj.weight")
    w3 = layer("model.layers.{}.mlp.up_proj.weight")
    rms_final = t["model.norm.weight"]
    wcls = None if shared else t["lm_head.weight"]

    def cat(ts):
        return np.concatenate([x.reshape(-1) for x in ts])

    out = bytearray()
    out += struct.pack(
        "<12i", dim, hidden, layers, heads, kv_heads,
        vocab if shared else -vocab, seq, gs, theta, 0, 0, 0,
    )
    for x in (cat(rms_att), cat(rms_ffn), rms_final.reshape(-1)):
        out += x.astype(np.float32).tobytes()
    tensors = [tok, cat(wq), cat(wk), cat(wv), cat(wo), cat(w1), cat(w2), cat(w3)]
    if wcls is not None:
        tensors.append(wcls)
    worst = 0.0
    for x in tensors:
        q, s, err = quantize(x.reshape(-1).astype(np.float32), gs)
        worst = max(worst, err)
        out += q.tobytes()
        out += s.tobytes()

    qname = f"{name}-q8"
    model_file = f"{qname}.bin"
    (CACHE_DIR / model_file).write_bytes(out)
    print(f"wrote {model_file}: {len(out):,} bytes, max quant error {worst:.5f}")

    tok_file = f"{name}.btok.bin"
    tok_blob = export_tokenizer(json.loads((hf_dir / "tokenizer.json").read_text()))
    (CACHE_DIR / tok_file).write_bytes(tok_blob)
    print(f"wrote {tok_file}: {len(tok_blob):,} bytes")

    installed = load_installed()
    installed[qname] = {
        "model_file": model_file,
        "tok_file": tok_file,
        "model_format": 1,
        "tok_format": 1,
    }
    save_installed(installed)
    build_image(installed)


if __name__ == "__main__":
    main()
