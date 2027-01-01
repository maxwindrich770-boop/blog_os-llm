#!/usr/bin/env python3
"""MAX-9 scenario with fixed waits (measured: 135M = 139 MB loads in ~14 min
of ATA PIO, ~165 KB/s; generation of a short chat reply ~1.5 min).

  llm run MODEL -> chat prompt -> generation -> llm stop -> keyboard probe

The keyboard probe is what matters: type 'help' and see whether the screen
reacts. A frozen screen = the IRQ deadlock we are hunting.

Usage: run_scenario.py <bootimage> <tag> <model> <load_wait_s> [gen_wait_s]
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qtest import boot, digest

image, tag, model = sys.argv[1], sys.argv[2], sys.argv[3]
load_wait = int(sys.argv[4])
gen_wait = int(sys.argv[5]) if len(sys.argv) > 5 else 180

p, mon = boot(image)
try:
    print("boot ...", flush=True)
    time.sleep(60)
    mon.shot(tag + "_0_boot")

    print(f"llm run {model} — waiting {load_wait}s for the PIO load", flush=True)
    mon.type(f"llm run {model}\n")
    for i in range(load_wait // 60):
        time.sleep(60)
        mon.shot(tag + "_1_load")
        print(f"  load t={i+1}min", flush=True)
    time.sleep(load_wait % 60)
    mon.shot(tag + "_2_loaded")

    print(f"prompt -> generating (waiting {gen_wait}s)", flush=True)
    mon.type("What is the capital of France\n")
    time.sleep(gen_wait)
    mon.shot(tag + "_3_generated")

    print("llm info", flush=True)
    mon.type("llm info\n")
    time.sleep(10)
    mon.shot(tag + "_4_info")

    print("llm stop  (session drop: ~49k vocab frees on the main thread)", flush=True)
    mon.type("llm stop\n")
    time.sleep(30)
    mon.shot(tag + "_5_stopped")

    print("keyboard probe: 'help'", flush=True)
    before = digest(mon.shot(tag + "_6_pre"))
    mon.type("help\n")
    time.sleep(6)
    after = digest(mon.shot(tag + "_7_post"))
    print(f"pre={before} post={after}", flush=True)
    print("RESULT:", "KEYBOARD ALIVE" if before != after else "KEYBOARD DEAD / HUNG", flush=True)
finally:
    p.kill()
