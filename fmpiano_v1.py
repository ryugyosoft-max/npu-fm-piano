"""NPU FM Piano — FM synthesis computed on the Intel NPU (OpenVINO), played from a QWERTY keyboard.

  python fmpiano.py                # play (pygame window)
  python fmpiano.py --demo         # render demo_npu.wav offline
  python fmpiano.py --device CPU   # same graph on CPU, for comparison

Division of labour (like a real FM chip)
  CPU : phase accumulators + envelope generators at control rate (every L samples), voice allocation.
  NPU : every audio-rate operator: modulator sine, FM, carrier sine, summing all operators,
        per-sample attack, stereo panning (matmul).  One inference = one audio block for all voices.
  Sines are odd polynomials (mul/add): the NPU's own Sin op runs ~10x slower on its DSP path.
"""
import argparse, math, os, queue, sys, threading, time
import numpy as np
import openvino as ov
import openvino.opset13 as op

SR = 48000
N = 256                  # samples per block (5.3 ms)
L = 16                   # control-rate step; N = H * L
H = N // L
V = 24                   # polyphony
S = 3                    # strings per note (unison, detuned); they share one modulator
K = 12                   # partials per string = FM pairs per string
T = 4                    # hammer-noise FM pairs per voice
HERE = os.path.dirname(os.path.abspath(__file__))
F32 = np.float32


# ----------------------------------------------------------------------------- NPU graph
_u = np.linspace(-1, 1, 20001)
SIN_C = np.linalg.lstsq(np.stack([_u ** p for p in (1, 3, 5, 7, 9)], 1), np.sin(np.pi * _u), rcond=None)[0]

INPUTS = {  # name: shape
    "cA": [V, S, K, H, 1], "cB": [V, S, K, 1, L], "Ec": [V, S, K, H, 1],
    "mA": [V, 1, K, H, 1], "mB": [V, 1, K, 1, L], "Ic": [V, 1, K, H, 1],
    "tcA": [V, T, H, 1], "tcB": [V, T, 1, L], "tEc": [V, T, H, 1],
    "tmA": [V, T, H, 1], "tmB": [V, T, 1, L], "tIc": [V, T, H, 1],
    "a0": [V, 1], "pan": [2, V],
}


def build_model():
    p = {k: op.parameter(s, ov.Type.f32, name=k) for k, s in INPUTS.items()}
    c = lambda x: op.constant(F32(x))

    def psin(x):     # x in [-pi, pi]; polynomial in u = x/pi (coefs O(1), fp16-safe)
        u = op.multiply(x, c(1 / np.pi)); u2 = op.multiply(u, u)
        acc = c(SIN_C[-1])
        for k in SIN_C[-2::-1]:
            acc = op.add(op.multiply(acc, u2), c(k))
        return op.multiply(acc, u)

    def wrap(x):     # to [-pi, pi]
        k = op.floor(op.add(op.multiply(x, c(1 / (2 * np.pi))), c(0.5)))
        return op.subtract(x, op.multiply(k, c(2 * np.pi)))

    def fm(cA, cB, E, mA, mB, I):   # E * sin(carrier + I * sin(modulator))
        mod = op.multiply(I, psin(wrap(op.add(mA, mB))))
        return op.multiply(E, psin(wrap(op.add(op.add(cA, cB), mod))))

    y = fm(p["cA"], p["cB"], p["Ec"], p["mA"], p["mB"], p["Ic"])            # [V,S,K,H,L]
    v = op.reduce_sum(y, op.constant(np.array([1, 2], np.int64)), False)     # [V,H,L]
    ty = fm(p["tcA"], p["tcB"], p["tEc"], p["tmA"], p["tmB"], p["tIc"])     # [V,T,H,L]
    v = op.add(v, op.reduce_sum(ty, op.constant(np.int64(1)), False))
    v = op.reshape(v, op.constant(np.array([V, N], np.int64)), False)
    n2 = op.constant(np.arange(N, dtype=F32).reshape(1, N))
    att = op.subtract(c(1), op.multiply(p["a0"], op.exp(op.multiply(n2, c(-1 / (0.0012 * SR))))))
    out = op.matmul(p["pan"], op.multiply(v, att), False, False)            # [2, N]
    return ov.Model([out], list(p.values()), "fm_piano")


# ----------------------------------------------------------------------------- piano voice design
def note_params(m, vel, rng):
    """Parameters for one piano note: string pairs [S,K], shared modulators [K], hammer pairs [T]."""
    f0 = 440.0 * 2 ** ((m - 69) / 12)
    t = (m - 21) / 87.0                                    # 0 = A0, 1 = C8
    B = 10 ** (-4.0 + 2.2 * t)                            # string stiffness (inharmonicity)
    T60 = 28.0 * math.exp(-2.9 * t) + 0.4                  # fundamental decay time, s
    tauI = 0.30 * math.exp(-2.2 * t) + 0.015              # hammer brightness decay, s
    nyq = 0.45 * SR
    z = np.zeros
    fc, E0, Ed = z((S, K)), z((S, K)), z((S, K))
    fm, I0, Id = z(K), z(K), z(K)

    detune = rng.uniform(0.4, 1.4) * (1 - 0.5 * t)         # cents between unison strings
    str_cents = [-detune, 0.15 * rng.uniform(-1, 1), detune]
    str_gain = [0.30, 0.40, 0.30]
    str_decay = [2.2, 1.0, 0.8]                            # string 0 = fast "prompt sound"
    hammer = 1 / 7.6                                       # strike position on string
    bright = 0.25 + 0.75 * vel
    for k in range(1, K + 1):
        fk = k * f0 * math.sqrt(1 + B * k * k)
        if fk * 1.01 > nyq:
            continue
        fm[k - 1] = fk                                     # 1:1 FM, modulator shared by strings
        I0[k - 1] = bright * 1.6 / (1 + 0.35 * (k - 1)) * min(1.0, 2500 / fk)
        Id[k - 1] = 1 / ((tauI / (1 + 0.1 * k)) * SR)
        a = abs(math.sin(math.pi * k * hammer)) / k ** 0.85
        a *= math.exp(-(k - 1) * (1.15 - vel) * 0.35)      # soft = darker
        a /= 1 + (fk / 5000) ** 2
        for s in range(S):
            fc[s, k - 1] = fk * 2 ** (str_cents[s] / 1200)
            E0[s, k - 1] = a * str_gain[s]
            Ed[s, k - 1] = 6.91 / (T60 / (1 + 0.22 * (k - 1) + (fk / 1800) ** 2) / str_decay[s] * SR)
    # hammer thump / noise: FM with inharmonic ratio + large, very fast-decaying index
    thump = [(min(2.7 * f0, 3500), 3.71, 7.0, 0.010, 0.10),
             (min(1.0 * f0, 160) + 60, 1.414, 2.5, 0.035, 0.18),
             (min(6.3 * f0, 6000), 2.17, 5.0, 0.004, 0.05)]
    tfc, tfm, tI0, tId, tE0, tEd = z(T), z(T), z(T), z(T), z(T), z(T)
    for j, (f, ratio, ix, tau, g) in enumerate(thump):
        tfc[j], tfm[j], tI0[j], tId[j] = f, f * ratio, ix, 1 / (tau * 3 * SR)
        tE0[j], tEd[j] = g * vel ** 1.5, 1 / (tau * SR)
    loud = (0.15 + 0.85 * vel) ** 1.7 * (1.0 + 0.6 * (1 - t))
    return dict(fc=fc / SR, E0=E0 * loud, Ed=Ed, fm=fm / SR, I0=I0, Id=Id,
                tfc=tfc / SR, tfm=tfm / SR, tI0=tI0, tId=tId, tE0=tE0 * loud, tEd=tEd,
                damp=6.91 / ((0.10 + 0.25 * (1 - t)) * SR), pan=0.25 + 0.5 * t, has_damper=m < 89)


class Reverb:
    """Small Schroeder reverb. Every delay >= block size, so each block is pure numpy."""
    def __init__(self, wet=0.14):
        self.wet = wet
        self.combs = [(d, 0.80) for d in (1557, 1617, 1491, 1422, 1277, 1356)]
        self.aps = [(556, 0.5), (441, 0.5), (341, 0.5), (277, 0.5)]
        self.cbuf = [np.zeros((2, d)) for d, _ in self.combs]
        self.abuf = [np.zeros((2, d)) for d, _ in self.aps]
        self.lp = np.zeros(2)

    def _delay(self, buf, x):  # returns delayed signal, pushes x
        d = buf.shape[1]; y = buf[:, :N].copy()
        buf[:, :d - N] = buf[:, N:]; buf[:, d - N:] = x
        return y

    def __call__(self, x):
        # one-pole lowpass on the input (absorbs highs), done block-wise
        xin = x * 0.5
        acc = np.zeros_like(x)
        for (d, g), buf in zip(self.combs, self.cbuf):
            yd = self._delay(buf, np.zeros_like(x))   # y[n-D]
            y = xin + g * yd
            buf[:, d - N:] = y
            acc += y
        y = acc / len(self.combs)
        for (d, g), buf in zip(self.aps, self.abuf):
            xd_and = self._delay(buf, np.zeros_like(y))
            # allpass via w[n] = x[n] + g w[n-D]; y = -g w[n] + w[n-D]
            w = y + g * xd_and
            buf[:, d - N:] = w
            y = -g * w + xd_and
        return x + self.wet * y


# ----------------------------------------------------------------------------- synth engine
class Synth:
    STATE = {"phc": (S, K), "fc": (S, K), "E0": (S, K), "Ed": (S, K),
             "phm": (K,), "fm": (K,), "I0": (K,), "Id": (K,),
             "tphc": (T,), "tfc": (T,), "tphm": (T,), "tfm": (T,),
             "tE0": (T,), "tEd": (T,), "tI0": (T,), "tId": (T,)}

    def __init__(self, device="NPU"):
        core = ov.Core()
        core.set_property({"CACHE_DIR": os.path.join(HERE, "cache")})
        t = time.perf_counter()
        self.req = core.compile_model(build_model(), device).create_infer_request()
        print(f"[{device}] compiled in {time.perf_counter() - t:.1f}s   "
              f"{V} voices x ({S}x{K} + {T}) FM pairs = {V * (S * K + T)} pairs, {N} samples/block")
        self.device = device
        self.rng = np.random.default_rng(1)
        for k, s in self.STATE.items():
            setattr(self, k, np.zeros((V,) + s))
        self.a0 = np.zeros((V, 1)); self.pan = np.zeros((2, V))
        self.note = np.full(V, -1); self.held = np.zeros(V, bool)
        self.damp = np.zeros(V); self.has_damper = np.ones(V, bool)
        self.sustain = False
        self.hh = np.arange(H) * L; self.ll = np.arange(L)
        self.dc = np.zeros(2); self.rev = Reverb()
        self.npu_ms = 0.0

    def reset(self):
        for k in self.STATE:
            getattr(self, k)[:] = 0
        self.a0[:] = 0; self.note[:] = -1; self.held[:] = False; self.dc[:] = 0
        self.rev = Reverb(self.rev.wet)

    def level(self):
        return self.E0.max((1, 2))

    # --- events
    def note_on(self, m, vel=0.8):
        for v in np.where((self.note == m) & (self.level() > 0))[0]:
            self._release(v, hard=True)                     # re-strike: damp old voice
        free = np.where(self.level() < 1e-5)[0]
        v = free[0] if len(free) else int(np.argmin(self.level()))
        p = note_params(m, vel, self.rng)
        for k in self.STATE:
            if k in p:
                getattr(self, k)[v] = p[k]
        self.phc[v] = self.rng.random((S, K)); self.phm[v] = 0
        self.tphc[v] = self.rng.random(T); self.tphm[v] = 0
        self.a0[v] = 1.0; self.damp[v] = p["damp"]; self.has_damper[v] = p["has_damper"]
        th = p["pan"] * math.pi / 2
        self.pan[:, v] = (math.cos(th), math.sin(th))
        self.note[v] = m; self.held[v] = True

    def note_off(self, m):
        for v in np.where((self.note == m) & self.held)[0]:
            self.held[v] = False
            if not self.sustain:
                self._release(v)

    def set_sustain(self, on):
        self.sustain = on
        if not on:
            for v in np.where(~self.held & (self.note >= 0))[0]:
                self._release(v)

    def _release(self, v, hard=False):
        if self.has_damper[v] or hard:
            self.Ed[v] = np.maximum(self.Ed[v], self.damp[v] * (4 if hard else 1))
            self.held[v] = False

    # --- one block
    def render(self):
        hh, ll = self.hh, self.ll
        wrap = lambda x: ((x - np.round(x)) * 2 * np.pi).astype(F32)
        coarse = lambda ph, f: wrap(ph[..., None] + f[..., None] * hh)[..., None]     # [...,H,1]
        fine = lambda f: wrap(f[..., None] * ll)[..., None, :]                       # [...,1,L]
        eg = lambda x0, d: (x0[..., None] * np.exp(-d[..., None] * hh))[..., None].astype(F32)
        e1 = lambda x: x[:, None]                                                    # add string axis
        feed = {
            "cA": coarse(self.phc, self.fc), "cB": fine(self.fc), "Ec": eg(self.E0, self.Ed),
            "mA": e1(coarse(self.phm, self.fm)), "mB": e1(fine(self.fm)), "Ic": e1(eg(self.I0, self.Id)),
            "tcA": coarse(self.tphc, self.tfc), "tcB": fine(self.tfc), "tEc": eg(self.tE0, self.tEd),
            "tmA": coarse(self.tphm, self.tfm), "tmB": fine(self.tfm), "tIc": eg(self.tI0, self.tId),
            "a0": self.a0.astype(F32), "pan": self.pan.astype(F32),
        }
        t = time.perf_counter()
        out = self.req.infer(feed)[0].astype(np.float64)         # [2, N]
        self.npu_ms = 0.9 * self.npu_ms + 0.1 * (time.perf_counter() - t) * 1e3
        # advance phase accumulators and envelope generators by one block
        for ph, f in (("phc", "fc"), ("phm", "fm"), ("tphc", "tfc"), ("tphm", "tfm")):
            setattr(self, ph, (getattr(self, ph) + getattr(self, f) * N) % 1.0)
        for x, d in (("E0", "Ed"), ("I0", "Id"), ("tE0", "tEd"), ("tI0", "tId")):
            getattr(self, x)[:] *= np.exp(-getattr(self, d) * N)
        self.a0 *= math.exp(-N / (0.0012 * SR))
        dead = (self.level() < 1e-5) & (self.note >= 0)
        self.E0[dead] = 0; self.tE0[dead] = 0; self.note[dead] = -1
        # DC blocker (1:1 FM has a 0 Hz sideband), reverb, soft clip
        self.dc = 0.995 * self.dc + 0.005 * out.mean(1)
        y = self.rev((out - self.dc[:, None]) * 0.40)
        return np.tanh(y * 1.2).astype(F32)


# ----------------------------------------------------------------------------- demo render
def demo(synth, path):
    import wave
    evs = []  # (time s, kind, note, vel)
    t = 0.0
    for i, m in enumerate([60, 62, 64, 65, 67, 69, 71, 72]):
        evs += [(t, "on", m, 0.55 + 0.04 * i), (t + 0.35, "off", m, 0)]; t += 0.4
    t += 0.3
    for ch in ([48, 55, 60, 64, 67], [45, 52, 57, 60, 64], [41, 48, 53, 57, 60], [43, 50, 55, 59, 62]):
        for j, m in enumerate(ch):
            evs.append((t + j * 0.03, "on", m, 0.7))
        evs += [(t + 1.6, "off", m, 0) for m in ch]; t += 1.8
    evs += [(t, "on", 24, 0.9), (t, "on", 36, 0.9), (t + 4.0, "off", 24, 0), (t + 4.0, "off", 36, 0)]
    evs += [(t + 0.8 + 0.25 * i, "on", 84 + d, 0.5) for i, d in enumerate([0, 4, 7, 12, 7, 4])]
    evs += [(t + 1.1 + 0.25 * i, "off", 84 + d, 0) for i, d in enumerate([0, 4, 7, 12, 7, 4])]
    t += 6.0
    for i, vel in enumerate([0.2, 0.4, 0.6, 0.8, 1.0]):
        evs += [(t + 0.5 * i, "on", 57, vel), (t + 0.5 * i + 0.45, "off", 57, 0)]
    t += 4.0
    evs.sort(key=lambda e: e[0])
    blocks = int(t * SR / N); out = []; ei = 0
    for b in range(blocks):
        now = b * N / SR
        while ei < len(evs) and evs[ei][0] <= now:
            _, k, m, vel = evs[ei]; ei += 1
            synth.note_on(m, vel) if k == "on" else synth.note_off(m)
        out.append(synth.render())
    a = np.concatenate(out, axis=1).T
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
    print(f"wrote {path}  ({t:.1f}s, {synth.device} {synth.npu_ms:.2f} ms/block, budget {N / SR * 1e3:.2f} ms)")


# ----------------------------------------------------------------------------- live play
LOWER = "zsxdcvgbhnjm,l.;/"          # C .. E (one octave + 4)
UPPER = "q2w3er5t6y7ui9o0p"          # C .. E
KEYMAP = {**{c: i for i, c in enumerate(LOWER)}, **{c: 12 + i for i, c in enumerate(UPPER)}}


def play(synth):
    import pygame, sounddevice as sd
    events = queue.Queue()
    ring = queue.Queue(maxsize=3)
    stop = threading.Event()

    def producer():
        while not stop.is_set():
            while True:
                try:
                    ev = events.get_nowait()
                except queue.Empty:
                    break
                k, *a = ev
                getattr(synth, k)(*a)
            ring.put(synth.render())

    under = [0]
    def callback(outdata, frames, tinfo, status):
        try:
            outdata[:] = ring.get_nowait().T
        except queue.Empty:
            outdata.fill(0); under[0] += 1

    threading.Thread(target=producer, daemon=True).start()
    while ring.qsize() < ring.maxsize:        # prefill so the stream starts without underruns
        time.sleep(0.001)
    try:
        extra = sd.WasapiSettings(exclusive=False, auto_convert=True)
        dev = sd.query_hostapis(2)["default_output_device"]
        stream = sd.OutputStream(SR, N, dev, 2, "float32", "low", callback=callback, extra_settings=extra)
    except Exception as e:
        print("WASAPI failed, using default device:", e)
        stream = sd.OutputStream(SR, N, None, 2, "float32", "low", callback=callback)
    stream.start()
    print(f"audio latency {stream.latency * 1e3:.0f} ms + {ring.maxsize} blocks")

    pygame.init()
    W, Hh = 980, 300
    scr = pygame.display.set_mode((W, Hh)); pygame.display.set_caption(f"NPU FM Piano  [{synth.device}]")
    font = pygame.font.SysFont("meiryo,consolas", 16)
    octave, vel = 4, 0.75
    down = {}                     # keycode -> midi note
    clock = pygame.time.Clock()
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                ch = e.unicode.lower() if e.unicode else ""
                if e.key == pygame.K_ESCAPE: running = False
                elif e.key == pygame.K_LEFT: octave = max(1, octave - 1)
                elif e.key == pygame.K_RIGHT: octave = min(7, octave + 1)
                elif e.key == pygame.K_UP: vel = min(1.0, vel + 0.1)
                elif e.key == pygame.K_DOWN: vel = max(0.1, vel - 0.1)
                elif e.key == pygame.K_SPACE: events.put(("set_sustain", True))
                elif ch in KEYMAP and e.key not in down:
                    m = 12 * octave + KEYMAP[ch]            # Z = C3 (MIDI 48) when octave=4
                    down[e.key] = m; events.put(("note_on", m, vel))
            elif e.type == pygame.KEYUP:
                if e.key == pygame.K_SPACE:
                    events.put(("set_sustain", False))
                elif e.key in down:
                    events.put(("note_off", down.pop(e.key)))
        # draw
        scr.fill((18, 18, 24))
        sounding = set(int(n) for n in synth.note if n >= 0)
        lo = 12 * octave
        wk = [0, 2, 4, 5, 7, 9, 11]; ww = W // 21
        for i in range(21):
            m = lo + 12 * (i // 7) + wk[i % 7]
            col = (250, 200, 90) if m in down.values() else (120, 180, 255) if m in sounding else (235, 235, 235)
            pygame.draw.rect(scr, col, (i * ww + 2, 90, ww - 3, 190))
        for i in range(21):
            if i % 7 in (0, 1, 3, 4, 5):
                m = lo + 12 * (i // 7) + wk[i % 7] + 1
                col = (250, 170, 40) if m in down.values() else (60, 110, 210) if m in sounding else (20, 20, 20)
                pygame.draw.rect(scr, col, (i * ww + ww * 0.65, 90, ww * 0.7, 115))
        info = (f"{synth.device}: {synth.npu_ms:4.2f} ms / block (budget {N / SR * 1e3:.2f} ms)   "
                f"voices {len(sounding)}/{V}   underruns {under[0]}")
        info2 = (f"Octave {octave} (←→)   Velocity {vel:.1f} (↑↓)   Sustain {'ON' if synth.sustain else 'off'} (Space)   "
                 f"Z..M=lower  Q..U=upper")
        scr.blit(font.render(info, True, (200, 220, 200)), (12, 14))
        scr.blit(font.render(info2, True, (200, 200, 220)), (12, 44))
        pygame.display.flip(); clock.tick(60)
    stop.set(); stream.stop(); pygame.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="NPU")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    s = Synth(a.device)
    if a.demo:
        demo(s, os.path.join(HERE, f"demo_{a.device.lower()}.wav"))
    else:
        play(s)
