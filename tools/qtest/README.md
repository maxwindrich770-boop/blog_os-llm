# Headless QEMU test harness

Drives the kernel without a QEMU window: telnet monitor, `sendkey` per
character, `screendump` per frame. A frame's md5 is the only observable — the
keyboard liveness probe is "type `help`, see whether the frame hash changes".
A frozen hash means the machine is dead (that is how the heap-lock deadlock
behind the `llm stop` bug was caught; see known-issues #81/#82 in the vault).

    python3 tools/qtest/run_scenario.py <bootimage> <tag> <model> <load_wait_s> [gen_wait_s]

    # verify the llm stop fix (135M loads in ~14 min cold, ~7 min warm)
    python3 tools/qtest/run_scenario.py \
        target/x86_64-blog_os/debug/bootimage-blog_os.bin FIX smollm2-135M-q8 960 180

    # 360M smoke test — 385 MB blob, budget ~40 min of ATA PIO
    python3 tools/qtest/run_scenario.py \
        target/x86_64-blog_os/debug/bootimage-blog_os.bin S360 smollm2-360M-q8 2700 300

`QPORT` picks the monitor port, `FSIMG` the filesystem image. Run `cargo
bootimage` first — `cargo build` alone leaves a stale `.bin` (gotcha #54).

Two VMs in parallel need **a copy of the boot image each** (QEMU write-locks
it), a port each, and an `fs.img` copy each (the kernel rewrites the whole
image on every FS change). Fixed waits beat frame-stability detection: the
blinking caret flips the frame hash ~0.5 Hz, so "the screen stopped changing"
never triggers at an idle prompt.

`measure.py` reproduces the numbers in the top-level README; usage is in its docstring.
