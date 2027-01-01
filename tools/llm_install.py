#!/usr/bin/env python3
"""Install llama2.c-format models from Hugging Face into models/models.img.

The kernel has no network; "installing" happens here on the host. Downloads
are cached in models/cache/, and the disk image is rebuilt from the set of
installed models on every change. QEMU attaches the image as the primary
slave IDE disk (see run-args in Cargo.toml); the kernel reads it via its
ATA PIO driver.

Image layout (all integers little-endian):
  header:  magic b"LLMS" | u32 version=1 | u32 count
  entries: name[24] (zero-padded) | u32 model_format | u32 tok_format
           | u64 model_offset | u64 model_size
           | u64 tok_offset   | u64 tok_size          (= 64 bytes each)
  data:    each blob starts on a 512-byte sector boundary

model_format: 0 = llama2.c f32 checkpoint, 1 = q8 (stage 3)
tok_format:   0 = llama2.c sentencepiece tokenizer.bin, 1 = byte-BPE (stage 3)

Usage:
  python3 tools/llm_install.py install stories260K
  python3 tools/llm_install.py list
  python3 tools/llm_install.py remove stories15M
"""

import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CACHE_DIR = MODELS_DIR / "cache"
IMAGE = MODELS_DIR / "models.img"
INSTALLED = MODELS_DIR / "installed.json"

SECTOR = 512
NAME_LEN = 24

# name -> (model_url, tokenizer_url, model_format, tok_format)
KNOWN = {
    "stories260K": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin",
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin",
        0,
        0,
    ),
    "stories15M": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
        "https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin",
        0,
        0,
    ),
    "stories42M": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin",
        "https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin",
        0,
        0,
    ),
    "stories110M": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin",
        "https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin",
        0,
        0,
    ),
}


def load_installed():
    if INSTALLED.exists():
        return json.loads(INSTALLED.read_text())
    return {}


def save_installed(installed):
    INSTALLED.write_text(json.dumps(installed, indent=2))


def download(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    print(f"  downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # curl instead of urllib: the python.org install on this Mac has no CA
    # bundle wired up, and curl follows the HF redirect to the CDN anyway.
    subprocess.run(
        ["curl", "-L", "--fail", "--progress-bar", "-o", str(tmp), url],
        check=True,
    )
    tmp.rename(dest)
    print(f"  saved: {dest.name} ({dest.stat().st_size:,} bytes)")


def align(n: int) -> int:
    return (n + SECTOR - 1) // SECTOR * SECTOR


def build_image(installed):
    """Rebuild models.img from the installed set (deterministic order)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(installed)
    entries = []
    blobs = []

    # 64 bytes per entry: name[24] + IIQQQQ (4+4+8+8+8+8).
    header_size = 12 + 64 * len(names)
    offset = align(header_size)
    for name in names:
        info = installed[name]
        model = (CACHE_DIR / info["model_file"]).read_bytes()
        tok = (CACHE_DIR / info["tok_file"]).read_bytes()
        model_off = offset
        offset = align(offset + len(model))
        tok_off = offset
        offset = align(offset + len(tok))
        entries.append(
            (name, info["model_format"], info["tok_format"],
             model_off, len(model), tok_off, len(tok))
        )
        blobs.append((model_off, model))
        blobs.append((tok_off, tok))

    with open(IMAGE, "wb") as img:
        img.write(b"LLMS")
        img.write(struct.pack("<II", 1, len(names)))
        for name, mfmt, tfmt, moff, msize, toff, tsize in entries:
            raw = name.encode()
            if len(raw) > NAME_LEN:
                sys.exit(f"model name too long (max {NAME_LEN} bytes): {name}")
            img.write(raw.ljust(NAME_LEN, b"\0"))
            img.write(struct.pack("<IIQQQQ", mfmt, tfmt, moff, msize, toff, tsize))
        for off, blob in blobs:
            img.seek(off)
            img.write(blob)
        # Pad to a full sector so QEMU accepts the file as a raw disk.
        img.seek(align(max(offset, SECTOR)) - 1)
        img.write(b"\0")

    total = IMAGE.stat().st_size
    print(f"built {IMAGE.relative_to(ROOT)}: {len(names)} model(s), {total:,} bytes")


def cmd_install(name):
    if name not in KNOWN:
        sys.exit(f"unknown model '{name}'. Known: {', '.join(sorted(KNOWN))}")
    model_url, tok_url, mfmt, tfmt = KNOWN[name]
    print(f"installing {name}:")
    model_file = f"{name}.bin"
    tok_file = f"{name}.tokenizer.bin"
    download(model_url, CACHE_DIR / model_file)
    download(tok_url, CACHE_DIR / tok_file)
    installed = load_installed()
    installed[name] = {
        "model_file": model_file,
        "tok_file": tok_file,
        "model_format": mfmt,
        "tok_format": tfmt,
    }
    save_installed(installed)
    build_image(installed)


def cmd_remove(name):
    installed = load_installed()
    if name not in installed:
        sys.exit(f"'{name}' is not installed")
    del installed[name]
    save_installed(installed)
    build_image(installed)


def cmd_list():
    installed = load_installed()
    if not installed:
        print("no models installed")
    for name, info in sorted(installed.items()):
        size = (CACHE_DIR / info["model_file"]).stat().st_size
        print(f"  {name:24} {size:>12,} bytes")
    print(f"available: {', '.join(sorted(set(KNOWN) - set(installed)))}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "install" and len(sys.argv) == 3:
        cmd_install(sys.argv[2])
    elif cmd == "remove" and len(sys.argv) == 3:
        cmd_remove(sys.argv[2])
    elif cmd == "list":
        cmd_list()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
