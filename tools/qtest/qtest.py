#!/usr/bin/env python3
"""Headless QEMU driver for blog_os: boot, type into the terminal, screendump."""
import socket, subprocess, sys, time, os, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORT = int(os.environ.get("QPORT", "45455"))
OUT = os.environ.get("QOUT", os.getcwd())

KEYMAP = {" ": "spc", "-": "minus", "\n": "ret", ".": "dot", "/": "slash", "_": "shift-minus"}


class Mon:
    def __init__(self, port):
        for _ in range(50):
            try:
                self.s = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                time.sleep(0.2)
        else:
            sys.exit("monitor connect failed")
        time.sleep(0.3)
        self.s.recv(65536)

    def cmd(self, c, wait=0.15):
        self.s.sendall((c + "\n").encode())
        time.sleep(wait)
        try:
            self.s.settimeout(1.0)
            return self.s.recv(65536).decode(errors="replace")
        except socket.timeout:
            return ""

    def type(self, text):
        for ch in text:
            if ch in KEYMAP:
                k = KEYMAP[ch]
            elif ch.isupper():
                k = "shift-" + ch.lower()
            else:
                k = ch
            self.cmd("sendkey " + k, wait=0.06)

    def shot(self, name):
        path = f"{OUT}/{name}.ppm"
        if os.path.exists(path):
            os.remove(path)
        self.cmd("screendump " + path, wait=1.2)
        return path


def digest(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:10]


def boot(image):
    # Each VM gets its own writable fs.img copy — the kernel rewrites the whole
    # image on every FS change, so two VMs sharing one file would corrupt it.
    fsimg = os.environ.get("FSIMG", f"{ROOT}/fs.img")
    # models.img is read-only for the kernel, but QEMU still write-locks it —
    # parallel VMs need their own copy (or MODELSIMG override), see gotcha #83.
    modelsimg = os.environ.get("MODELSIMG", f"{ROOT}/models/models.img")
    qemu = [
        "qemu-system-x86_64",
        "-drive", f"format=raw,file={image}",
        "-m", "4G",
        "-drive", f"file={modelsimg},format=raw,if=ide,index=1",
        "-drive", f"file={fsimg},format=raw,if=ide,index=2",
        "-display", "none",
        "-monitor", f"telnet:127.0.0.1:{PORT},server,nowait",
    ]
    p = subprocess.Popen(qemu, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return p, Mon(PORT)


def alive(mon, tag):
    """The cursor blinks at 60 Hz ticks — two identical frames 1.5 s apart
    means the desktop (and therefore the timer IRQ) is dead."""
    a = digest(mon.shot(tag + "_a"))
    time.sleep(1.5)
    b = digest(mon.shot(tag + "_b"))
    return a != b, a, b
