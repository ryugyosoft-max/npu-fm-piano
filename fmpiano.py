"""NPU FM Piano — FM synthesis computed on the Intel NPU (OpenVINO), played from a QWERTY keyboard.
Voice data measured from the Salamander Grand Piano (Yamaha C5, Alexander Holm, CC-BY 3.0): see analyze.py.

  python fmpiano.py                # play (pygame window)
  python fmpiano.py --demo         # render demo_npu.wav offline
  python fmpiano.py --device CPU   # same graph on CPU, for comparison

Division of labour (like a real FM chip)
  CPU : phase accumulators + envelope generators at control rate (every L samples), voice allocation.
  NPU : every audio-rate operator, FM, summing all operators, per-sample attack, stereo pan (matmul).
  Sines are odd polynomials (mul/add): the NPU's own Sin op runs ~10x slower on its DSP path.

Per voice: CA sine operators (= FM carriers with index 0, DX7 algorithm-32 style) for the low partials
(each with a multi-segment EG replaying the measured envelope of that partial), and
CB 2-op FM pairs: dense high-partial bands of bass notes as FM sideband clusters, plus hammer noise.
"""
import argparse, math, os, queue, sys, threading, time
import numpy as np
import openvino as ov
import openvino.opset13 as op
from pianodata import PianoData, TB, noise_bands

SR = 48000
N = 256                  # samples per block (5.3 ms)
L = 16                   # control-rate step; N = H * L
H = N // L
V = 16                   # polyphony (stereo doubles the sine operators; 24 voices miss the block budget)
CA = 40                  # sine operators per voice and per stereo channel
CS = 2 * CA              # left bank + right bank: each partial has its own level and phase per mic
CB = 8                   # 2-op FM pairs per voice (5 partial clusters + 3 hammer noise)
HERE = os.path.dirname(os.path.abspath(__file__))
F32 = np.float32
MASTER = 0.5             # output gain of both engines (headroom for chords before the soft clip)
TAU_B = 0.0012           # attack time constant of the FM pairs, s
# Hammer knock = noise. A pair's carrier is phase-modulated by band-limited noise (a looping table
# from the CPU, shared by all voices) instead of a sine: a smooth noise band around the carrier,
# with no metallic FM lines and no hiss far above it.
SLOT_BAND = (1, 2, 1, 2, 1, 0, 1, 2)                       # pair slot -> knock band
NZ_W = (45.0, 300.0, 1100.0)                               # noise bandwidth per band, Hz
NZ_RMS = 2.0                                               # phase deviation, rad (carrier line -17 dB)
NT = 1 << 17                                               # table length (2.7 s loop), multiple of N


def noise_tables():
    rng = np.random.default_rng(7); f = np.fft.rfftfreq(NT, 1 / SR); out = np.zeros((CB, NT))
    for j, b in enumerate(SLOT_BAND):
        X = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * (f < NZ_W[b]) * (f > 0)
        x = np.fft.irfft(X, NT)
        out[j] = np.clip(x / x.std() * NZ_RMS, -6, 6)
    return out.astype(F32)


NSEG = len(TB) + 1      # envelope segments (measured breakpoints, like a multi-rate FM EG)


# ----------------------------------------------------------------------------- NPU graph
_u = np.linspace(-1, 1, 20001)
SIN_C = np.linalg.lstsq(np.stack([_u ** p for p in (1, 3, 5, 7, 9)], 1), np.sin(np.pi * _u), rcond=None)[0]

INPUTS = {  # name: shape
    "cA": [V, CS, H, 1], "cB": [V, CS, 1, L], "Ec": [V, CS, H, 1], "Ef": [V, CS, 1, L],     # sine ops: left bank, right bank
    "tcA": [V, CB, H, 1], "tcB": [V, CB, 1, L], "tEc": [V, CB, H, 1], "tEf": [V, CB, 1, L],
    "tmA": [V, CB, H, 1], "tmB": [V, CB, 1, L], "tIc": [V, CB, H, 1],
    "tNc": [V, CB, 1, 1], "nz": [1, CB, H, L],
    "att": [V, 1, N], "tatt": [V, N], "gw": [V, 1, 1], "pan": [2, V],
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

    y = op.multiply(p["Ec"], op.multiply(p["Ef"], psin(wrap(op.add(p["cA"], p["cB"])))))   # [V,2*CA,H,L]
    mod = op.add(op.multiply(p["tIc"], psin(wrap(op.add(p["tmA"], p["tmB"])))),
                 op.multiply(p["tNc"], p["nz"]))      # nz: random-walk phase -> true band noise
    ty = op.multiply(p["tEc"], op.multiply(p["tEf"], psin(wrap(op.add(op.add(p["tcA"], p["tcB"]), mod)))))  # [V,CB,H,L]
    ax = lambda i: op.constant(np.int64(i))
    # sine banks -> [V, 2(L/R), N]; delayed onset (from the CPU), voice level, then sum the voices
    v = op.reduce_sum(op.reshape(y, op.constant(np.array([V, 2, CA, N], np.int64)), False), ax(2), False)
    sines = op.reduce_sum(op.multiply(op.multiply(v, p["att"]), p["gw"]), ax(0), False)          # [2, N]
    # FM pairs (bass clusters, knock noise) stay mono per voice and are panned
    tv = op.reshape(op.reduce_sum(ty, ax(1), False), op.constant(np.array([V, N], np.int64)), False)
    out = op.add(sines, op.matmul(p["pan"], op.multiply(tv, p["tatt"]), False, False))            # [2, N]
    return ov.Model([out], list(p.values()), "fm_piano")


# ----------------------------------------------------------------------------- piano voice design
def note_params(m, vel, rng, data):
    """Map measured partial data of note m onto CA sine operators + CB FM pairs."""
    f0 = 440.0 * 2 ** ((m - 69) / 12) * 2 ** (data.cents(m) / 1200)     # stretch tuning
    B = data.B(m)
    a2, rates2, nrms, ndec, pre, on2 = data.params(m, vel)  # on2 [2,KM]: level at the strike / a2       # a2 [2,KM], rates2 [2,KM,NSEG]: per mic
    gcal = data.gain(m); a2, nrms, pre = a2 * gcal, nrms * gcal, pre * gcal
    a = np.sqrt((a2 ** 2).mean(0)); rates = rates2.mean(0)   # both mics together, for choosing partials
    k = np.arange(1, len(a) + 1)
    fk = k * f0 * np.sqrt(1 + B * k * k)
    ks = np.where((fk < 0.45 * SR) & (a > a.max() * 10 ** (-70 / 20)))[0]
    direct, rest = ks[:CA], ks[CA:]

    # One operator per partial and per stereo channel: its level, its strike phase and its envelope
    # (a multi-rate EG replaying the measured envelope segment by segment) are those of that
    # microphone, so the two channels differ the way the two microphones do.
    fc, E0, Eds, phc = np.zeros(CS), np.zeros(CS), np.ones((CS, NSEG)), np.zeros(CS)
    n = len(direct)
    ph0 = data.phases(m, vel)
    # Spare operators (plenty in the treble) ring the soundboard: decaying sines at the measured
    # mode frequencies of the board, the same for every key, strongest first; independent phase
    # per channel (a diffuse source).
    mf, ma, mr, ml = data.modes(m, vel)
    order = [i for i in np.argsort(-ma) if ma[i] * gcal > 1e-5][:CA - n]
    for c in (0, 1):
        o = c * CA
        fc[o:o + n], E0[o:o + n], Eds[o:o + n], phc[o:o + n] = fk[direct], a2[c, direct] * on2[c, direct], rates2[c, direct], ph0[c, direct]
        for j, i in enumerate(order, start=o + n):
            fc[j], E0[j], phc[j] = mf[i], ma[i] * gcal, rng.random()
            Eds[j] = np.where(np.concatenate([[0.0], TB]) < 0.6 - 1e-6, mr[i], ml[i])     # two-stage ring

    tfc, tfm, tI0, tId, tE0 = (np.zeros(CB) for _ in range(5))
    tEds = np.ones((CB, NSEG))
    # dense upper partials of bass notes -> FM sideband clusters:
    # carrier at band centre, modulator = local partial spacing
    groups = np.array_split(rest, min(5, len(rest))) if len(rest) else []
    for j, g in enumerate(groups):
        ag = a[g]; wgt = ag ** 2 / (ag ** 2).sum()
        cc = float((wgt * (g + 1)).sum())
        tfc[j] = cc * f0 * math.sqrt(1 + B * cc * cc)
        tfm[j] = f0 * (1 + 2 * B * cc * cc) / math.sqrt(1 + B * cc * cc)
        tI0[j] = max(0.3, (len(g) - 1) / 2 - 0.7)
        tE0[j] = math.sqrt((ag ** 2).sum()) * math.exp(float((wgt * np.log(np.maximum(on2[:, g], 1e-6)).mean(0)).sum()))
        tEds[j] = (wgt[:, None] * rates[g]).sum(0)
    # hammer knock: measured residual in 3 bands (treated as an upper bound: partials leak into it).
    # Free FM pairs are spread over the bands with unrelated carriers/modulators -> dense, unpitched.
    bands = noise_bands(f0)
    # top octaves: the 2-8 kHz band holds the note's own partials, whose onset leaks into the knock
    # measurement; against the real spectrum above 6 kHz that is ~14 dB too much hiss -> fade it out
    hf = 10 ** (-14 * float(np.clip((f0 - 1000) / 1000, 0, 1)) / 20)
    # The 2-8 kHz burst before the tone is mis-measured where the note's own partials reach into the
    # band, by an amount that differs from note to note -> calibrated per note (calibrate.py)
    nrms = nrms * np.array([1, 1, hf]); pre = pre * np.array([1, data.click(m, vel)])
    tN = np.zeros(CB)
    free = list(range(len(groups), CB))
    if data.banded(m):
        pre = pre * np.array([0.0, 1.0])       # already contained in the band-wise onset of the partials
    for bnd, ((lo, hi), r, dec) in enumerate(zip(bands, nrms, ndec)):
        mine = [j for j in free if SLOT_BAND[j] == bnd]
        if hi - lo < 10 or not mine or max(r, pre[bnd - 1] if bnd else 0) < 1e-5:
            continue
        # one pair of bands 1/2 is the precursor: the short burst heard before the string tone enters
        burst = mine.pop() if bnd > 0 and len(mine) > 1 else None
        for j in mine:
            tfc[j] = math.sqrt(max(lo, 60) * hi) * rng.uniform(0.85, 1.18)
            tN[j] = 1.0
            tE0[j] = r * math.sqrt(2 / len(mine))
            tEds[j] = max(dec, 12.0 if bnd == 0 else 40.0)
        if burst is not None:
            tfc[burst] = math.sqrt(lo * hi); tN[burst] = 1.0
            tE0[burst] = pre[bnd - 1] * math.sqrt(2); tEds[burst] = 150.0
        elif bnd > 0:
            j = mine[0]; pb = pre[bnd - 1] * math.sqrt(2)
            if pb > tE0[j]:
                tEds[j] = 150.0                # mostly precursor: short, or it lingers as breath noise
            tE0[j] = math.hypot(tE0[j], pb)
    t = (m - 21) / 87.0
    return dict(fc=fc / SR, E0=E0, Eds=Eds / SR, phc=phc, atk=data.attack(m),
                tfc=tfc / SR, tfm=tfm / SR, tI0=tI0, tId=tId / SR, tE0=tE0, tEds=tEds / SR,
                tphc=rng.random(CB), tphm=rng.random(CB), tN=tN,
                damp=6.91 / ((0.10 + 0.25 * (1 - t)) * SR), pan=0.3 + 0.4 * t, has_damper=m < 89)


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
    STATE = {"phc": (CS,), "fc": (CS,), "E0": (CS,), "Eds": (CS, NSEG),
             "tphc": (CB,), "tfc": (CB,), "tphm": (CB,), "tfm": (CB,),
             "tE0": (CB,), "tEds": (CB, NSEG), "tI0": (CB,), "tId": (CB,), "tN": (CB,)}

    def __init__(self, device="NPU"):
        core = ov.Core()
        core.set_property({"CACHE_DIR": os.path.join(HERE, "cache")})
        t = time.perf_counter()
        self.req = core.compile_model(build_model(), device).create_infer_request()
        print(f"[{device}] compiled in {time.perf_counter() - t:.1f}s   "
              f"{V} voices x ({CS} sine ops (stereo) + {CB} FM pairs) = {V * (CS + 2 * CB)} operators, {N} samples/block")
        self.data = PianoData()
        self.device = device
        self.rng = np.random.default_rng(1)
        for k, s in self.STATE.items():
            setattr(self, k, np.zeros((V,) + s))
        self.a0 = np.zeros((V, 1)); self.b0 = np.zeros((V, 1)); self.atk = np.tile([0.0, 0.003], (V, 1)); self.pan = np.zeros((2, V))
        self.note = np.full(V, -1); self.held = np.zeros(V, bool)
        self.damp = np.zeros(V); self.has_damper = np.ones(V, bool)
        self.age = np.zeros(V); self.rel = np.zeros(V)      # seconds since strike; damper rate
        self.sustain = False
        self.nn = np.arange(N)[None, :]; self.hh = np.arange(H) * L; self.ll = np.arange(L)
        self.dc = np.zeros(2); self.rev = Reverb()
        self.npu_ms = 0.0
        self.ntab = noise_tables(); self.npos = 0

    def reset(self):
        for k in self.STATE:
            getattr(self, k)[:] = 0
        self.a0[:] = 0; self.b0[:] = 0; self.note[:] = -1; self.held[:] = False; self.dc[:] = 0
        self.age[:] = 0; self.rel[:] = 0
        self.rev = Reverb(self.rev.wet)

    def level(self):
        return np.maximum(self.E0.max(1), self.tE0.max(1))

    # --- events
    def note_on(self, m, vel=0.8):
        for v in np.where((self.note == m) & (self.level() > 0))[0]:
            self._release(v, hard=True)                     # re-strike: damp old voice
        free = np.where(self.level() < 1e-5)[0]
        v = free[0] if len(free) else int(np.argmin(self.level()))
        p = note_params(m, vel, self.rng, self.data)
        for k in self.STATE:
            if k in p:
                getattr(self, k)[v] = p[k]
        self.age[v] = 0; self.rel[v] = 0
        self.a0[v] = 1.0; self.b0[v] = 1.0; self.atk[v] = p["atk"]; self.damp[v] = p["damp"]; self.has_damper[v] = p["has_damper"]
        th = p["pan"] * math.pi / 2
        # FM pairs are mono per voice; sqrt(2): their levels are measured per channel (rms of the mics)
        self.pan[:, v] = (math.sqrt(2) * math.cos(th), math.sqrt(2) * math.sin(th))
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
            self.rel[v] = max(self.rel[v], self.damp[v] * (4 if hard else 1))
            self.held[v] = False

    def tone_att(self):
        """String-tone onset per voice [V,N]: silent until the measured start, then a smoothstep."""
        t = self.age[:, None] + self.nn / SR
        u = np.clip((t - self.atk[:, :1]) / (self.atk[:, 1:] - self.atk[:, :1]), 0, 1)
        return u * u * (3 - 2 * u)

    # --- one block
    def render(self):
        # Always infer, even when silent: an idle NPU powers down and the first block after
        # waking is late -> audible glitch on the next note.
        hh, ll = self.hh, self.ll
        wrap = lambda x: ((x - np.round(x)) * 2 * np.pi).astype(F32)
        coarse = lambda ph, f: wrap(ph[..., None] + f[..., None] * hh)[..., None]     # [...,H,1]
        fine = lambda f: wrap(f[..., None] * ll)[..., None, :]                       # [...,1,L]
        eg = lambda x0, d: (x0[..., None] * np.exp(-d[..., None] * hh))[..., None].astype(F32)
        # envelope inside a control step: held levels would be a staircase, i.e. a 3 kHz buzz on fast onsets
        egf = lambda d: np.exp(-d[..., None] * ll)[..., None, :].astype(F32)          # [...,1,L]
        # multi-segment EG: pick each voice's current decay rates by its age; damper overrides
        seg = np.searchsorted(TB, self.age + 1e-6, side="right")[:, None, None]
        rel = self.rel[:, None]                  # segment rates may be negative (recovery after a dip)
        Ed = np.take_along_axis(self.Eds, seg, 2)[..., 0]; tEd = np.take_along_axis(self.tEds, seg, 2)[..., 0]
        self.Ed = np.where(rel > 0, np.maximum(Ed, rel), Ed)
        self.tEd = np.where(rel > 0, np.maximum(tEd, rel), tEd)
        # fp16 range: the NPU flushes amplitudes below about -84 dB to zero, which would cut off
        # every long tail. So each voice is computed at full scale (envelopes / g) and its level is
        # restored in the pan matrix, itself normalised to the loudest voice (G, applied on the CPU).
        g = np.maximum(self.level(), 1e-9); G = float(g.max())
        gn = g[:, None]
        walk = self.ntab[:, self.npos:self.npos + N]; self.npos = (self.npos + N) % NT
        feed = {
            "tNc": self.tN[:, :, None, None].astype(F32), "nz": walk.reshape(1, CB, H, L),
            "cA": coarse(self.phc, self.fc), "cB": fine(self.fc), "Ec": eg(self.E0 / gn, self.Ed), "Ef": egf(self.Ed),
            "tcA": coarse(self.tphc, self.tfc), "tcB": fine(self.tfc), "tEc": eg(self.tE0 / gn, self.tEd), "tEf": egf(self.tEd),
            "tmA": coarse(self.tphm, self.tfm), "tmB": fine(self.tfm), "tIc": eg(self.tI0, self.tId),
            "att": self.tone_att()[:, None, :].astype(F32), "gw": (g / G)[:, None, None].astype(F32),
            "tatt": (1 - self.b0 * np.exp(-self.nn / (TAU_B * SR))).astype(F32), "pan": (self.pan * g[None, :] / G).astype(F32),
        }
        t = time.perf_counter()
        out = self.req.infer(feed)[0].astype(np.float64) * G     # [2, N]
        self.npu_ms = 0.9 * self.npu_ms + 0.1 * (time.perf_counter() - t) * 1e3
        # advance phase accumulators and envelope generators by one block
        for ph, f in (("phc", "fc"), ("tphc", "tfc"), ("tphm", "tfm")):
            setattr(self, ph, (getattr(self, ph) + getattr(self, f) * N) % 1.0)
        for x, d in (("E0", "Ed"), ("tE0", "tEd"), ("tI0", "tId")):
            getattr(self, x)[:] *= np.exp(-getattr(self, d) * N)
        self.b0 *= math.exp(-N / (TAU_B * SR)); self.age += N / SR
        dead = (self.level() < 1e-5) & (self.note >= 0) & (self.age > 0.2)
        self.E0[dead] = 0; self.tE0[dead] = 0; self.note[dead] = -1
        # DC blocker (1:1 FM has a 0 Hz sideband), reverb, soft clip
        self.dc = 0.995 * self.dc + 0.005 * out.mean(1)
        y = self.rev((out - self.dc[:, None]) * MASTER)
        return np.tanh(y).astype(F32)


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


# ----------------------------------------------------------------------------- real piano (A/B reference)
class Sampler:
    """Plays the Salamander samples themselves (the recordings the FM voice was measured from),
    so the FM piano can be A/B-compared key by key. Notes between the sampled ones are resampled."""
    LAYERS = (4, 8, 12, 16)
    NOTES = {"C": 0, "D#": 3, "F#": 6, "A": 9}
    DUR = 8.0

    def __init__(self):
        self.bank = {}                       # (midi, layer) -> int16 [n, 2]
        self.voices = []                     # dicts: m, x, pos, step, gain, rel, held
        self.sustain = False
        self.total = 30 * len(self.LAYERS)
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        import soundfile as sf
        d = os.path.join(HERE, "samples", "salamander")
        for o in range(0, 9):
            for nm, off in self.NOTES.items():
                for lay in self.LAYERS:
                    p = os.path.join(d, f"{nm}{o}v{lay}.flac")
                    if not os.path.exists(p):
                        continue
                    x, sr = sf.read(p, frames=int((self.DUR + 1) * SR), dtype="float32", always_2d=True)
                    mono = np.abs(x).max(1)
                    on = max(0, int(np.argmax(mono > 0.05 * mono.max())) - 48)
                    x = x[on:on + int(self.DUR * SR)]
                    nf = min(len(x), int(0.3 * SR)); x[-nf:] *= np.linspace(1, 0, nf)[:, None]
                    self.bank[(12 * (o + 1) + off, lay)] = (x * 32767).astype(np.int16)

    @property
    def note(self):
        return np.array([v["m"] for v in self.voices] or [-1])

    def note_on(self, m, vel=0.8):
        lay = min(self.LAYERS, key=lambda l: abs(l - 16 * vel))
        cands = [k for k in self.bank if k[1] == lay and abs(k[0] - m) <= 1]
        if not cands:
            return
        k = min(cands, key=lambda k: abs(k[0] - m))
        for v in self.voices:
            if v["m"] == m:
                v["held"] = False; v["rel"] = 60.0
        t = (m - 21) / 87.0
        self.voices.append(dict(m=m, x=self.bank[k], pos=0.0, step=2 ** ((m - k[0]) / 12), amp=1.0,
                                gain=MASTER / 32767 * (16 * vel / lay) ** 1.5, rel=0.0, held=True,
                                damp=6.91 / (0.10 + 0.25 * (1 - t)), has_damper=m < 89))
        if len(self.voices) > V:
            self.voices.pop(0)

    def note_off(self, m):
        for v in self.voices:
            if v["m"] == m and v["held"]:
                v["held"] = False
                if not self.sustain and v["has_damper"]:
                    v["rel"] = v["damp"]

    def set_sustain(self, on):
        self.sustain = on
        if not on:
            for v in self.voices:
                if not v["held"] and v["has_damper"]:
                    v["rel"] = max(v["rel"], v["damp"])

    def render(self):
        out = np.zeros((2, N))
        n = np.arange(N)
        for v in self.voices:
            idx = v["pos"] + v["step"] * n
            i0 = idx.astype(int); ok = i0 < len(v["x"]) - 1
            i0 = i0[ok]; fr = (idx[ok] - i0)[:, None]
            seg = v["x"][i0] * (1 - fr) + v["x"][i0 + 1] * fr
            env = v["amp"] * np.exp(-v["rel"] / SR * n[:len(i0)])
            out[:, :len(i0)] += (seg * (v["gain"] * env)[:, None]).T
            v["pos"] += v["step"] * N; v["amp"] *= math.exp(-v["rel"] * N / SR)
        self.voices = [v for v in self.voices if v["pos"] < len(v["x"]) - 1 and v["amp"] > 1e-4]
        return out


# ----------------------------------------------------------------------------- live play
LOWER = "zsxdcvgbhnjm,l.;/"          # C .. E (one octave + 4)
UPPER = "q2w3er5t6y7ui9o0p"          # C .. E
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
note_name = lambda m: f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"     # MIDI 60 = C4
KEYMAP = {**{c: i for i, c in enumerate(LOWER)}, **{c: 12 + i for i, c in enumerate(UPPER)}}


def single_instance():
    """True if this is the only running player. Two players share the NPU, each block then misses
    its 5.3 ms budget and every note crackles."""
    import ctypes
    k = ctypes.windll.kernel32
    single_instance.handle = k.CreateMutexW(None, False, "npu_fm_piano_player")
    return k.GetLastError() != 183            # ERROR_ALREADY_EXISTS


def play(synth):
    import pygame, sounddevice as sd
    events = queue.Queue()
    ring = queue.Queue(maxsize=3)
    stop = threading.Event()
    real = Sampler()
    engines = {"fm": synth, "real": real}

    def producer():
        while not stop.is_set():
            while True:
                try:
                    ev = events.get_nowait()
                except queue.Empty:
                    break
                k, *a = ev
                getattr(engines[a[0]], k)(*a[1:])
            # both engines always run: the NPU stays warm, and tails ring on after a swap
            ring.put(np.clip(synth.render() + real.render(), -1, 1).astype(F32))

    under = [0]
    def callback(outdata, frames, tinfo, status):
        try:
            outdata[:] = ring.get_nowait().T
        except queue.Empty:
            outdata.fill(0); under[0] += 1

    threading.Thread(target=producer, daemon=True).start()
    while ring.qsize() < ring.maxsize:        # prefill so the stream starts without underruns
        time.sleep(0.001)
    # Output follows the Windows default device: PortAudio only sees the default at init time,
    # so we watch the default endpoint id (pycaw) and re-open the stream when it changes.
    def default_id():
        try:
            from pycaw.pycaw import AudioUtilities
            return AudioUtilities.GetSpeakers().id
        except Exception:
            return None

    def open_stream():
        sd._terminate(); sd._initialize()            # re-enumerate devices / current default
        try:
            dev = sd.query_hostapis(2)["default_output_device"]
            st = sd.OutputStream(SR, N, dev, 2, "float32", "low", callback=callback,
                                 extra_settings=sd.WasapiSettings(exclusive=False, auto_convert=True))
        except Exception as e:
            print("WASAPI failed, using default device:", e)
            dev = None
            st = sd.OutputStream(SR, N, None, 2, "float32", "low", callback=callback)
        st.start()
        name = sd.query_devices(st.device)["name"]
        print(f"audio -> {name}  latency {st.latency * 1e3:.0f} ms + {ring.maxsize} blocks")
        return st, name

    cur_id = default_id()
    stream, out_name = open_stream()
    last_check = time.time()
    pygame.init()
    W, Hh = 980, 310
    scr = pygame.display.set_mode((W, Hh)); pygame.display.set_caption(f"NPU FM Piano  [{synth.device}]")
    font = pygame.font.SysFont("meiryo,consolas", 16)
    small = pygame.font.SysFont("consolas", 12, bold=True)
    last = "-"; mode = "fm"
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
                elif e.key == pygame.K_SPACE:
                    for k in engines: events.put(("set_sustain", k, True))
                elif e.key == pygame.K_TAB: mode = "real" if mode == "fm" else "fm"
                elif ch in KEYMAP and e.key not in down:
                    m = 12 * octave + KEYMAP[ch]            # Z = C3 (MIDI 48) when octave=4
                    down[e.key] = (m, mode); events.put(("note_on", mode, m, vel))
                    last = f"{note_name(m)}  vel {vel:.1f}"
            elif e.type == pygame.KEYUP:
                if e.key == pygame.K_SPACE:
                    for k in engines: events.put(("set_sustain", k, False))
                elif e.key in down:
                    m, md = down.pop(e.key); events.put(("note_off", md, m))
        # follow Windows default output device (and recover if the device went away)
        if time.time() - last_check > 1.0:
            last_check = time.time()
            nid = default_id()
            if nid != cur_id or not stream.active:
                cur_id = nid
                try:
                    stream.stop(); stream.close()
                except Exception:
                    pass
                stream, out_name = open_stream()
        # draw
        scr.fill((18, 18, 24))
        sounding = set(int(n) for eng in engines.values() for n in eng.note if n >= 0)
        held = set(m for m, _ in down.values())
        lo = 12 * octave
        wk = [0, 2, 4, 5, 7, 9, 11]; ww = W // 21
        for i in range(21):
            m = lo + 12 * (i // 7) + wk[i % 7]
            col = (250, 200, 90) if m in held else (120, 180, 255) if m in sounding else (235, 235, 235)
            pygame.draw.rect(scr, col, (i * ww + 2, 100, ww - 3, 190))
            lab = font.render(note_name(m), True, (40, 40, 40))
            scr.blit(lab, (i * ww + (ww - lab.get_width()) // 2, 264))
        for i in range(21):
            if i % 7 in (0, 1, 3, 4, 5):
                m = lo + 12 * (i // 7) + wk[i % 7] + 1
                col = (250, 170, 40) if m in held else (60, 110, 210) if m in sounding else (20, 20, 20)
                pygame.draw.rect(scr, col, (i * ww + ww * 0.65, 100, ww * 0.7, 115))
                lab = small.render(note_name(m), True, (255, 255, 255))
                scr.blit(lab, (i * ww + ww - lab.get_width() // 2, 196))
        info = (f"{synth.device}: {synth.npu_ms:4.2f} ms / block (budget {N / SR * 1e3:.2f} ms)   "
                f"voices {len(sounding)}/{V}   underruns {under[0]}")
        info2 = (f"Octave {octave} (←→)   Velocity {vel:.1f} (↑↓)   Sustain {'ON' if synth.sustain else 'off'} (Space)   "
                 f"Z..M=lower  Q..U=upper   Last: {last}")
        scr.blit(font.render(info, True, (200, 220, 200)), (12, 14))
        tag = ("FM  (NPU synthesis)", (120, 180, 255)) if mode == "fm" else (
            "REAL  (Yamaha C5 samples)" + ("" if len(real.bank) >= real.total else f"  loading {len(real.bank)}/{real.total}"),
            (255, 190, 90))
        lab = font.render(f"[Tab]  {tag[0]}", True, tag[1]); scr.blit(lab, (W - lab.get_width() - 12, 66))
        scr.blit(font.render(info2, True, (200, 200, 220)), (12, 44))
        scr.blit(font.render(f"Output: {out_name}  (follows Windows default)", True, (170, 170, 170)), (12, 66))
        pygame.display.flip(); clock.tick(60)
    stop.set(); stream.stop(); pygame.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="NPU")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if not a.demo and not single_instance():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "NPU FM Piano is already running.\n(Two at once make the sound crackle.)",
                                         "NPU FM Piano", 0x30)
        sys.exit(0)
    s = Synth(a.device)
    if a.demo:
        demo(s, os.path.join(HERE, f"demo_{a.device.lower()}.wav"))
    else:
        play(s)
