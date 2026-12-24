"""Lets another program of the same user play the open piano (the MCP server does). JSON over a Windows named pipe:
no network port is opened. Score is run by the audio thread, Remote answers on a thread of its own."""
import json, threading
from multiprocessing.connection import Client, Listener
PIPE = r"\\.\pipe\npu-fm-piano"
LEAD = 0.15                               # s between the order and the first note


def ask(cmd, **a):
    """One question to the open window; FileNotFoundError when there is none."""
    with Client(PIPE, "AF_PIPE") as c:
        c.send_bytes(json.dumps({"cmd": cmd, **a}).encode())
        if not c.poll(10): raise TimeoutError("the piano window did not answer")
        r = json.loads(c.recv_bytes())
    if "error" in r: raise RuntimeError(r["error"])
    return r


class Score:
    """Events [seconds, "on", midi, velocity] / [s, "off", midi] / [s, "pedal", bool], sorted by time.
    load, stop and step belong to the audio thread."""
    def __init__(self, sr):
        self.sr = sr; self.list = []; self.i = 0; self.now = 0; self.end = 0; self.on = {}; self.pedal = False

    playing = property(lambda s: s.now < s.end)

    def load(self, ev, seconds, after):
        if after and self.playing: t = self.end; self.list = self.list[self.i:]
        else: self.now = 0; t = int(LEAD * self.sr); self.list = []
        self.i = 0; self.list += [(t + int(e[0] * self.sr), *e[1:]) for e in ev]; self.end = t + int(seconds * self.sr)

    def step(self, n):
        """The events due before the next n samples have passed."""
        self.now += n; o = []
        while self.i < len(self.list) and self.list[self.i][0] < self.now: o.append(self.list[self.i][1:]); self.i += 1
        return o

    def stop(self):
        self.list = []; self.i = 0; self.now = self.end = 0


class Remote:
    def __init__(self, handle):
        """handle(cmd, args) -> dict; what it raises goes back as the error."""
        self.handle = handle
        try: self.l = Listener(PIPE, "AF_PIPE", backlog=4)
        except OSError as e: print("remote control is off (another piano is open?):", e, flush=True); return
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try: c = self.l.accept()
            except OSError: continue
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        try:
            with c:
                while True:
                    q = json.loads(c.recv_bytes(1 << 24))
                    try: r = self.handle(q.pop("cmd"), q)
                    except Exception as e: r = {"error": f"{e}" or repr(e)}
                    c.send_bytes(json.dumps(r).encode())
        except (EOFError, OSError, ValueError): pass
