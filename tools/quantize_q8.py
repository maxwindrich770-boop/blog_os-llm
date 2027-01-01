#!/usr/bin/env python3
"""Quantize an installed llama2.c f32 model to Q8_0 and add it to models.img.

Q8_0 like llama2.c's runq.c: int8 weights + one f32 scale per group of
`group_size` values (scale = max|w| / 127). RMSNorm weights stay f32; the
token embedding is quantized and dequantized per row by the kernel.

Output blob layout (all little-endian, model_format=1 in the LLMS TOC):
  header:  12 x i32: dim, hidden_dim, n_layers, n_heads, n_kv_heads,
           vocab_size (negative = unshared classifier), seq_len, group_size,
           rope_theta (0 = default 10000), 3 x reserved (0)
  f32:     rms_att (L*dim) | rms_ffn (L*dim) | rms_final (dim)
  q8:      token_embedding | wq | wk | wv | wo | w1 | w2 | w3
           | wcls (only if unshared)
           each tensor: i8[n] then f32 scales[n / group_size]

group_size starts at 64 and halves until it divides both dim and hidden_dim
(mirrors llama2.c export.py), so quantization groups never cross rows.

Usage: python3 tools/quantize_q8.py stories15M   -> installs "stories15M-q8"
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_install import CACHE_DIR, build_image, load_installed, save_installed


def quantize(tensor: np.ndarray, gs: int):
    """f32 array -> (int8 array, f32 scales), groups of gs."""
    groups = tensor.reshape(-1, gs)
    scales = np.abs(groups).max(axis=1) / 127.0
    scales[scales == 0.0] = 1.0
    q = np.round(groups / scales[:, None]).clip(-127, 127).astype(np.int8)
    err = np.abs(q * scales[:, None] - groups).max()
    return q.reshape(-1), scales.astype(np.float32), err


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    installed = load_installed()
    if name not in installed or installed[name]["model_format"] != 0:
        sys.exit(f"'{name}' is not an installed f32 model")
    src = CACHE_DIR / installed[name]["model_file"]
    raw = src.read_bytes()

    dim, hidden, layers, heads, kv_heads, vocab_signed, seq = struct.unpack(
        "<7i", raw[:28]
    )
    vocab = abs(vocab_signed)
    shared = vocab_signed > 0
    kv_dim = dim * kv_heads // heads
    head_size = dim // heads

    gs = 64
    while dim % gs or hidden % gs or kv_dim % gs:
        gs //= 2
    print(f"{name}: dim={dim} hidden={hidden} layers={layers} vocab={vocab} "
          f"shared={shared} group_size={gs}")

    floats = np.frombuffer(raw, dtype=np.float32, offset=28)
    pos = 0

    def take(n):
        nonlocal pos
        t = floats[pos:pos + n]
        pos += n
        return t

    tok = take(vocab * dim)
    rms_att = take(layers * dim)
    wq = take(layers * dim * dim)
    wk = take(layers * dim * kv_dim)
    wv = take(layers * dim * kv_dim)
    wo = take(layers * dim * dim)
    rms_ffn = take(layers * dim)
    w1 = take(layers * dim * hidden)
    w2 = take(layers * dim * hidden)
    w3 = take(layers * dim * hidden)
    rms_final = take(dim)
    take(seq * head_size)  # legacy freq_cis, dropped
    wcls = tok if shared else take(vocab * dim)

    out = bytearray()
    out += struct.pack("<12i", dim, hidden, layers, heads, kv_heads,
                       vocab_signed, seq, gs, 10000, 0, 0, 0)
    for t in (rms_att, rms_ffn, rms_final):
        out += t.tobytes()
    tensors = [tok, wq, wk, wv, wo, w1, w2, w3]
    if not shared:
        tensors.append(wcls)
    worst = 0.0
    for t in tensors:
        q, s, err = quantize(t, gs)
        worst = max(worst, err)
        out += q.tobytes()
        out += s.tobytes()

    qname = f"{name}-q8"
    dest = CACHE_DIR / f"{qname}.bin"
    dest.write_bytes(out)
    print(f"wrote {dest.name}: {len(out):,} bytes "
          f"({len(raw):,} f32), max quant error {worst:.5f}")

    installed[qname] = {
        "model_file": dest.name,
        "tok_file": installed[name]["tok_file"],
        "model_format": 1,
        "tok_format": installed[name]["tok_format"],
    }
    save_installed(installed)
    build_image(installed)


if __name__ == "__main__":
    main()
