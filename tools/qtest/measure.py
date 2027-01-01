#!/usr/bin/env python3
"""Measure models headless. Run `cargo bootimage` first, then:

    mkdir /tmp/m && cp models/models.img /tmp/m/ && dd if=/dev/zero of=/tmp/m/fs.img bs=1048576 count=1
    python3 tools/qtest/measure.py /tmp/m stories15M smollm2-135M-q8

Boots the kernel once and, per model: llm run, one prompt, llm info, llm stop.
The numbers are the ones the kernel prints; each is kept as a PNG in the work
directory (PNG conversion uses macOS `sips`).
"""
import os, subprocess, sys, time

work = os.path.abspath(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(os.path.dirname(here))
sys.path.insert(0, here)
sys.dont_write_bytecode = True
os.environ["QOUT"] = work
os.environ["FSIMG"] = f"{work}/fs.img"
os.environ["MODELSIMG"] = f"{work}/models.img"
os.environ["QPORT"] = "45601"
from qtest import boot


def pixels(path):
    d = open(path, "rb").read()
    # P6\n<w> <h>\n255\n
    parts = d.split(b"\n", 3)
    return int(parts[1].split()[0]), parts[3]


def changed_box(a, b):
    w, pa = pixels(a)
    _, pb = pixels(b)
    row = w * 3
    ys, xs = [], []
    for y in range(len(pa) // row):
        ra, rb = pa[y * row:(y + 1) * row], pb[y * row:(y + 1) * row]
        if ra != rb:
            ys.append(y)
            diff = [i // 3 for i in range(row) if ra[i] != rb[i]]
            xs += [diff[0], diff[-1]]
    return None if not ys else (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)


def wait_idle(mon, tag, limit, window=8):
    """Idle = over `window` seconds nothing changes except at most the blinking caret."""
    t0 = time.time()
    while time.time() - t0 < limit:
        a = mon.shot(tag + "_w1")
        time.sleep(window)
        box = changed_box(a, mon.shot(tag + "_w2"))
        if box is None or (box[0] <= 18 and box[1] <= 18):
            return True
    return False


def keep(mon, name):
    ppm = mon.shot(name)
    subprocess.run(["sips", "-s", "format", "png", ppm, "--out", f"{work}/{name}.png"], capture_output=True)
    os.remove(ppm)


p, mon = boot(f"{repo}/target/x86_64-blog_os/debug/bootimage-blog_os.bin")
try:
    time.sleep(60)
    keep(mon, "00_boot")
    for model in sys.argv[2:]:
        chat = model.startswith("smollm")
        prompt = "What is the capital of France" if chat else "Once upon a time"
        print(f"[{time.strftime('%T')}] {model}: load", flush=True)
        mon.type(f"llm run {model}\n")
        time.sleep(10)
        ok = wait_idle(mon, model, 900)
        print(f"[{time.strftime('%T')}] {model}: loaded={ok}, generating", flush=True)
        mon.type(prompt + "\n")
        time.sleep(5)
        # Chat models print nothing while the prompt is processed, so wait for
        # the first reply text. Story models start at once (a fast one may
        # already be done), so this wait would never end for them.
        if chat:
            base = mon.shot(model + "_base")
            t0 = time.time()
            while time.time() - t0 < 900:
                time.sleep(5)
                box = changed_box(base, mon.shot(model + "_now"))
                if box and (box[0] > 18 or box[1] > 18):
                    break
            print(f"[{time.strftime('%T')}] {model}: first output after {time.time() - t0 + 5:.0f}s", flush=True)
        ok = wait_idle(mon, model, 1500, 30 if chat else 8)
        print(f"[{time.strftime('%T')}] {model}: generation finished={ok}", flush=True)
        mon.type("llm info\n")
        time.sleep(8)
        keep(mon, model)
        mon.type("llm stop\n")
        time.sleep(15)
        mon.type("clear\n")
        time.sleep(4)
finally:
    p.kill()
print("DONE", flush=True)
