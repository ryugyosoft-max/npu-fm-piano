"""CPU piano: every note is a sum of damped oscillations fitted to the recording (modes.npz), computed
by a small Rust core (core/src/lib.rs) with one complex multiplication per mode and sample.
  python cpu/piano.py            play (Tab: CPU / REAL, A: string resonance, Space: pedal)
  python cpu/piano.py --bench    speed
Keys: Z../ left hand, Q..P right hand (drag the coloured bars to move them), arrows: octave / strength, Esc: quit"""
import ctypes as C, json, math, os, queue, sys, threading, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import fmpiano as fp                      # REAL engine (Sampler), key map, note names
SR = 48000
N = 128                                   # samples per audio callback (2.7 ms)
AHEAD = 6                                 # blocks kept ready (16 ms): Windows asks for ~4 at once, 2 were too few
LAYERS = np.array([4, 8, 12, 16])
BANDC = np.log2(30 * 2 ** ((np.arange(28) + 0.5) / 3))      # band centres, log2 Hz (see fit_all.py)
RESONANCE = 0.2                           # sympathetic strings with the pedal down (a guess: neither measured nor tuned by ear)


def _core():
    own = os.path.join(HERE, "core", "target", "release", "pianocore.dll")      # built here, else the one in the repository
    d = C.CDLL(own if os.path.exists(own) else os.path.join(HERE, "core", "bin", "pianocore.dll")); P, I, D, F = C.c_void_p, C.c_int, C.c_double, C.c_float
    for name, res, *args in (("core_new", P), ("core_ok", I, P), ("core_free", None, P), ("core_note_on", None, P, I, D, P, C.c_size_t),
                             ("core_note_on_fm", None, P, I, D, P, C.c_size_t, P, C.c_size_t), ("core_mod_depth", None, P, F),
                             ("core_release", None, P, I, D), ("core_set_resonance", None, P, P, C.c_size_t, D), ("core_pedal", None, P, I, F),
                             ("core_render", None, P, P, C.c_size_t), ("core_active", I, P, P, C.c_size_t, P), ("core_reset", None, P)):
        f = getattr(d, name); f.restype = res; f.argtypes = args
    return d


def limit(o):
    """Untouched below 0.7, soft limit above (never reaches 1)."""
    a = np.abs(o); hot = a > 0.7
    if hot.any(): o[hot] = np.sign(o[hot]) * (0.7 + 0.3 * np.tanh((a[hot] - 0.7) / 0.3))
    return o


class Piano:
    """Same interface as the NPU synth: note_on / note_off / set_sustain / render / note / reset."""
    device = "CPU"; FILE = os.path.join(HERE, "modes.npz")

    def __init__(self, block=N):
        self.lib = _core(); self.h = self.lib.core_new(); self.block = block
        if not self.lib.core_ok(self.h):
            raise SystemExit("This CPU has no AVX2/FMA.")
        z = np.load(self.FILE); self.data = {k: z[k] for k in z.files}
        self.notes = np.array(sorted({int(k[1:].split("_")[0]) for k in self.data if k[0] == "p"}))
        an = {(r["midi"], r["layer"]): r for r in json.load(open(os.path.join(ROOT, "analysis.json")))}
        self.f0 = {m: an[int(m), 12]["f0"] for m in self.notes}; self.B = {m: an[int(m), 12]["B"] for m in self.notes}
        self.next = 0; self.live = {}     # voice id -> [midi, key held]
        self.sustain = False; self.res_on = True; self.load = 0.0; self.modes = 0
        self._ids = np.zeros(1024, np.int32); self._resonators()

    def _near(self, m):
        return int(self.notes[np.argmin(np.abs(self.notes - m))])

    def _resonators(self):
        rows = []
        for m in range(21, 90):                                            # strings that have a damper
            q = self._near(m); f0 = self.f0[q] * 2 ** ((m - q) / 12); pan = (m - 21) / 87
            for k in range(1, 9):
                f = k * f0 * math.sqrt(1 + self.B[q] * k * k)
                if f < 6000:
                    d = 0.25 * (f / 100) ** 0.7
                    rows.append((m, f, d, d / SR, math.cos(pan * math.pi / 2) * 1.2, math.sin(pan * math.pi / 2) * 1.2))
        p = np.array(rows, np.float32).T.copy(); self.lib.core_set_resonance(self.h, p.ctypes.data, p.shape[1], 25.0)

    def mix(self, m, vel):
        """Nearest recording, its layer, the pitch ratio and the smooth per-band gain (dB) between layers."""
        q = self._near(m); v = 16 * vel; pos = np.interp(v, LAYERS, np.arange(4)); j = int(round(pos)); r = 2 ** ((m - q) / 12)
        i = min(int(pos), 2); w = pos - i; lev = [self.data[f"l{q}_{l}"] for l in LAYERS]
        g = (1 - w) * lev[i] + w * lev[i + 1] - lev[j]
        if v < 4:                                                          # softer than the softest recording
            g = g + 30 * math.log10(max(v, 0.3) / 4) * (1 + 0.02 * np.maximum(np.arange(28) - 12, 0))
        g = np.convolve(np.pad(g, 1, "edge"), [.25, .5, .25], "valid")     # smooth: neighbouring modes stay together
        return q, j, r, g

    def params(self, m, vel):
        """Modes of note m at a velocity: those of the nearest recording, moved to the pitch of m, with a
        smooth per-band gain that takes the levels to where they lie between the recorded layers."""
        q, j, r, g = self.mix(m, vel); p = self.data[f"p{q}_{LAYERS[j]}"].copy()
        gain = 10 ** (np.interp(np.log2(np.maximum(p[0], 20)), BANDC, g) / 20) * fp.MASTER
        p[2:] *= gain; p[0] *= r; p[1] *= r
        return p[:, p[0] < 21000], self.f0[q] * r

    def note_on(self, m, vel=0.8):
        for i, (n, _) in list(self.live.items()):
            if n == m:                                                     # struck again: the old sound dies fast
                self.release(i, 60.0); self.live[i] = [-1, False]
        i = self.next; self.next += 1; self._start(i, m, vel); self.live[i] = [m, True]

    def _start(self, i, m, vel):
        p, f0 = self.params(m, vel); p = np.ascontiguousarray(p, np.float32)
        self.lib.core_note_on(self.h, i, f0, p.ctypes.data, p.shape[1])

    def release(self, i, rate):
        self.lib.core_release(self.h, i, rate)

    def _damp(self, i):
        m = self.live[i][0]
        if 0 <= m < 89:
            self.release(i, 6.91 / (0.10 + 0.25 * (1 - (m - 21) / 87))); self.live[i] = [-1, False]

    def note_off(self, m):
        for i, (n, held) in list(self.live.items()):
            if n == m and held:
                self.live[i][1] = False
                if not self.sustain: self._damp(i)

    def _pedal(self):
        self.lib.core_pedal(self.h, int(self.sustain and self.res_on), RESONANCE if self.res_on else 0.0)

    def set_sustain(self, on):
        self.sustain = on; self._pedal()
        if not on:
            for i, (n, held) in list(self.live.items()):
                if n >= 0 and not held: self._damp(i)

    def render(self, n=None):
        n = n or self.block; o = np.empty((n, 2), np.float32); t = time.perf_counter()
        self.lib.core_render(self.h, o.ctypes.data, n); dt = time.perf_counter() - t
        self.load = 0.95 * self.load + 0.05 * dt * SR / n
        nv = C.c_int(); self.modes = self.lib.core_active(self.h, self._ids.ctypes.data, 1024, C.byref(nv))
        if nv.value < len(self.live):
            on = set(self._ids[:nv.value].tolist()); self.live = {i: x for i, x in self.live.items() if i in on}
        return limit(o).T

    @property
    def note(self):
        return np.array([x[0] for x in list(self.live.values())] or [-1])

    def reset(self):
        self.lib.core_reset(self.h); self.live = {}


def pump():
    """Fetches the window's messages. While the window is dragged Windows does not return from this, and pygame would keep
    every other Python thread waiting, the sound too; a call through ctypes does not."""
    import pygame
    try: f = C.CDLL(os.path.join(os.path.dirname(pygame.__file__), "SDL2.dll")).SDL_PumpEvents
    except (OSError, AttributeError): return pygame.event.pump
    f.restype = None; f.argtypes = (); return f


def bench(s=None):
    s = s or Piano()
    for ch, tag in (([60], "1 note"), ([60, 64, 67], "chord"), (list(range(36, 100, 4)), "16 notes"), (list(range(24, 104)), "80 notes")):
        s.reset(); s.set_sustain(True); t = time.perf_counter()
        for m in ch: s.note_on(m, 1.0)
        on = (time.perf_counter() - t) / len(ch) * 1e3; ts = []; mx = 0; pk = 0
        for _ in range(750):
            t = time.perf_counter(); y = s.render(); ts.append(time.perf_counter() - t); mx = max(mx, s.modes); pk = max(pk, np.abs(y).max())
        ts = np.array(ts) * 1e3
        print(f"{tag:9s} modes {mx:6d} at the strike, {s.modes:5d} after 2 s | block {N} = {N / SR * 1e3:.2f} ms: first {ts[0]:.2f}  median {np.median(ts):.3f}  max {ts.max():.2f} ms | note_on {on:.2f} ms | peak {pk:.2f}")


def play(first=None):
    """first: (tag, engine, label, colour) placed before CPU and REAL in the Tab order."""
    import pygame, sounddevice as sd, remote, samples, ui as gui
    sys.setswitchinterval(0.0005)                       # the audio thread must not wait for the drawing
    fp.N = N; real = fp.Sampler(); engines = {"cpu": Piano(), "real": real}
    label = {"cpu": ("CPU  (modal synthesis)", (120, 220, 170)), "real": ("REAL  (Yamaha C5 samples)", (255, 190, 90))}
    if first: engines = {first[0]: first[1], **engines}; label[first[0]] = first[2:]
    order = list(engines)
    events = queue.Queue(); under = [0]; ring = queue.Queue(maxsize=AHEAD); stop = threading.Event()
    score = remote.Score(SR); shown = queue.SimpleQueue(); foot = {"user": False, "score": False}; device = [""]

    def pedal(who, on):
        old = any(foot.values()); foot[who] = on; on = any(foot.values())
        if on != old:
            for e in engines.values(): e.set_sustain(on)

    def lift():                                         # every key and the pedal the score holds
        for m, g in score.on.items(): engines[g].note_off(m); shown.put(("off", m))
        score.on = {}; pedal("score", False); shown.put(("pedal", False))

    def perform(k, *a):                                 # one event of the score
        if k == "on":
            g = score.on[a[0]] = view.mode; engines[g].note_on(*a)
        elif k == "off":
            if a[0] in score.on: engines[score.on.pop(a[0])].note_off(a[0])
        else: pedal("score", a[0])
        shown.put((k, *a))

    def producer():
        while not stop.is_set():
            while True:
                try: k, *a = events.get_nowait()
                except queue.Empty: break
                if k == "resonance":
                    for q in order[:-1]: engines[q].res_on = a[1]; engines[q].set_sustain(engines[q].sustain)
                elif k == "pedal": pedal("user", a[0])
                elif k == "load":
                    if not a[2]: lift()
                    score.load(*a)
                elif k == "stop": lift(); score.stop()
                else: getattr(engines[a[0]], k)(*a[1:])
            if score.playing:
                for x in score.step(N): perform(*x)
            o = limit(sum(e.render() for e in engines.values())).astype(np.float32)
            t = view.tap; t[:-N] = t[N:]; t[-N:] = o.sum(0) * 0.5              # what the window draws
            ring.put(o)

    def callback(out, frames, tinfo, status):
        try: out[:] = ring.get_nowait().T
        except queue.Empty: out.fill(0); under[0] += 1

    view = gui.UI(order[0].upper() + " PIANO", order, label, lambda k, *a: events.put((k, *a)))
    view.has_depth = bool(first); view.layout()
    view.gate = samples.Samples(done=lambda: threading.Thread(target=real._load, daemon=True).start())
    view.draw(set(), "")                                # loads the fonts (40 ms) before there is sound to interrupt
    threading.Thread(target=producer, daemon=True).start()
    while ring.qsize() < ring.maxsize: time.sleep(0.001)

    def order_from(cmd, a):                             # what the MCP server asks (remote.py)
        r = {}
        if cmd == "play":
            left = (score.end - score.now) / SR if a["after"] and score.playing else 0
            events.put(("load", a["events"], a["seconds"], a["after"])); r = {"starts_in_seconds": round(left or remote.LEAD, 2)}
        elif cmd == "stop": events.put(("stop",))
        elif cmd == "set":
            g = a.get("engine"); d = a.get("modulation"); q = a.get("resonance")
            if g is not None and g not in order: raise ValueError(f"this window has the engines {', '.join(order)}")
            if g == "real" and not view.gate.ready: raise ValueError("the recordings are not on this computer: the user can download them (186 MB) by clicking REAL in the window")
            if d is not None and (not first or d not in (0, 1, 2)): raise ValueError("modulation must be 0, 1 or 2 and needs an FM engine")
            if q is not None and not isinstance(q, bool): raise ValueError("resonance must be true or false")
            if g is not None: view.mode = g
            if d is not None: events.put(("set_depth", order[0], float(d))); r["modulation"] = d
            if q is not None and q != view.res: view.press("res")
        elif cmd != "status": raise ValueError("unknown command: " + cmd)
        if cmd in ("set", "status"):
            r = {"window": "open", "engine": view.mode, "engines": [k for k in order if not view.locked(k)], "resonance": view.res, **({"modulation": view.depth} if first else {}), **r}
        if cmd == "status":
            r |= {"playing": score.playing, "seconds_played": round(score.now / SR, 1), "seconds_left": round(max(0, score.end - score.now) / SR, 1) if score.playing else 0,
                  "keys_down": sorted(score.on), "dropouts": under[0], "output": device[0]}
        return r

    def default_id():
        try:
            from pycaw.pycaw import AudioUtilities
            return AudioUtilities.GetSpeakers().id
        except Exception:
            return None

    def open_stream():                                  # follow the Windows default output
        sd._terminate(); sd._initialize()
        try:
            st = sd.OutputStream(SR, N, sd.query_hostapis(2)["default_output_device"], 2, "float32", "low", callback=callback,
                                 extra_settings=sd.WasapiSettings(exclusive=False, auto_convert=True))
        except Exception as e:
            print("WASAPI failed, using default device:", e); st = sd.OutputStream(SR, N, None, 2, "float32", "low", callback=callback)
        st.start(); return st, sd.query_devices(st.device)["name"]

    cur = default_id(); stream, out_name = open_stream(); checked = time.time(); print("audio ->", out_name, f"latency {stream.latency * 1e3:.0f} ms", flush=True)
    device[0] = out_name; remote.Remote(order_from)
    clock = pygame.time.Clock(); synth = order[:-1]; fetch = pump()
    while view.run:
        fetch()
        for e in pygame.event.get(pump=False): view.handle(e)
        if time.time() - checked > 1.0:
            checked = time.time(); nid = default_id()
            if nid != cur or not stream.active:
                cur = nid
                try: stream.stop(); stream.close()
                except Exception: pass
                stream, out_name = open_stream(); device[0] = out_name
        while not shown.empty(): view.show(*shown.get())
        if first: view.depth = engines[order[0]].depth
        view.draw({int(n) for g in engines.values() for n in g.note if n >= 0},
                  f"発振器 {sum(engines[k].modes for k in synth):,}   鳴っている音 {sum(len(engines[k].live) for k in synth)}   CPU {sum(engines[k].load for k in synth) * 100:.0f}%   音切れ {under[0]}",
                  f"録音を読み込み中 {len(real.bank)}/{real.total}" if view.mode == "real" and len(real.bank) < real.total else "録音：" + samples.CREDIT if view.mode == "real" else "", out_name)
        clock.tick(60)
    view.save()
    stop.set(); stream.stop(); pygame.quit()


if __name__ == "__main__":
    bench() if "--bench" in sys.argv else play()
