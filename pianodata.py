"""Measured Yamaha C5 data (analysis.json from analyze.py), interpolated to any note & velocity."""
import json, math, os
import numpy as np

KM = 64
LAYERS = np.array([4, 8, 12, 16], float)
BLK = 256 / 48000                          # one synth block: the EG can only switch rate here
TB_E = np.array([1, 2, 3, 4, 6]) * BLK    # early breakpoints: the onset and its first undulations
# sustain breakpoints, s: dense enough to follow the slow beating of the unison strings
TB_S = np.concatenate([np.arange(1, 21) * 0.05, 1.0 + np.arange(1, 21) * 0.1, [3.5, 4.0, 5.0, 6.0, 8.0]])
TB = np.concatenate([TB_E, TB_S])          # all envelope breakpoints, s
NB = len(TB)
F_EARLY = 208.0                            # below this f0 the partials are too close to resolve the onset


def band_onset(f0):
    """Notes whose onset is matched to the recording band by band (closed loop in analyze.py); the
    others use a common onset window. Chosen by comparing both on all 30 recorded notes."""
    return f0 < 480 or 2900 < f0 < 4000


def noise_bands(f0):
    """Hammer-knock bands (Hz). In the treble the middle band stays below the fundamental."""
    return [(25, min(0.8 * f0, 300)), (300, 2000 if f0 < 700 else min(2000, 0.85 * f0)), (2000, 8000)]


class PianoData:
    def __init__(self, path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.json")):
        d = json.load(open(path))
        self.notes = np.array(sorted({r["midi"] for r in d}), float)
        nn, nl = len(self.notes), len(LAYERS)
        # everything about the partials is kept per microphone (axis 2: left, right)
        self.adb = np.full((nn, nl, 2, KM), -120.0)              # partial amplitude, dB re full scale
        self.drop = np.tile(6.0 * np.sqrt(TB), (nn, nl, 2, KM, 1))   # nepers below a0 at TB
        self.lrf = np.full((nn, nl, 2, KM), math.log(3.0))       # log final decay rate (1/s)
        self.e0 = np.zeros((nn, nl, 2, KM))                      # nepers below a0 at the strike (t=0)
        self.ndb = np.full((nn, nl, 3), -120.0)                  # residual noise bands: rms dB, decay
        self.nld = np.full((nn, nl, 3), math.log(20.0))
        self.modef = np.array(d[0].get("modef", []))             # soundboard modes: common frequencies,
        self.mdb = np.full((nn, nl, len(self.modef)), -160.0)    # per note amplitude (dB) and decay
        self.mrate = np.full((nn, nl, len(self.modef)), 8.0); self.mlate = self.mrate.copy()
        self.pdb = np.full((nn, nl, 2), -120.0)                  # precursor knock rms dB (bands 1, 2)
        tune, logB = [], []
        cp = os.path.join(os.path.dirname(path), "calib.json")       # level calibration (calibrate.py)
        cal = json.load(open(cp)) if os.path.exists(cp) else {}
        self.cal = np.array([cal.get(str(int(n)), 0.0) for n in self.notes])
        self.clk = np.array([cal.get("click", {}).get(str(int(n)), [0.0] * nl) for n in self.notes])   # [note, layer]
        self.ph = np.random.default_rng(3).random((nn, nl, 2, KM))   # strike phase per partial, cycles
        r50 = np.zeros((nn, nl)); r90 = np.zeros((nn, nl)); r10 = np.zeros((nn, nl))
        for r in d:
            i = int(np.searchsorted(self.notes, r["midi"])); j = int(np.where(LAYERS == r["layer"])[0][0])
            p = np.array(r["partials"])
            self.pdb[i, j] = [max(20 * math.log10(v + 1e-9), -120) for v in r.get("pre", [0, 0])]
            for k, (am, rt, lt) in enumerate(r.get("modes", [])):
                self.mlate[i, j, k] = lt
                self.mdb[i, j, k] = max(20 * math.log10(am + 1e-9), -160); self.mrate[i, j, k] = rt
            r10[i, j], r50[i, j], r90[i, j] = r["rise"]
            for c in (0, 1):
                for k, v in enumerate(r["phase"][c]):
                    if p[k, 2] > 0:
                        self.ph[i, j, c, k] = v
                for k, row in enumerate(r["chan"][c]):
                    if row[0] > 0:
                        self.adb[i, j, c, k] = 20 * math.log10(row[0])
                        self.e0[i, j, c, k] = row[1]
                        self.drop[i, j, c, k] = row[2:2 + NB]
                        self.lrf[i, j, c, k] = math.log(np.clip(row[2 + NB], 0.02, 60))
            for b, (lo, hi, rms, dec) in enumerate(r["noise"]):
                self.ndb[i, j, b] = max(20 * math.log10(rms + 1e-9), -120)
                self.nld[i, j, b] = math.log(dec)
            for row in p:
                k = int(row[0]) - 1
                pass
            nlive = int((p[:, 2] > 0).sum())
            if r["layer"] >= 12 and r["B"] > 0 and nlive >= 6 and r["midi"] <= 96:
                tune.append((r["midi"], 1200 * math.log2(r["f0"] / (440 * 2 ** ((r["midi"] - 69) / 12)))))
                logB.append((r["midi"], math.log10(r["B"])))
        self.t50, self.t90, self.t10 = (np.median(v, 1) for v in (r50, r90, r10))   # tone onset, s
        t = np.array(tune); b = np.array(logB)
        self.B_poly = np.polyfit(b[:, 0], b[:, 1], 3)         # log10 inharmonicity
        # tuning: each sampled note's own measured pitch (cents from equal temperament)
        cen = {}
        for r in d:
            if r["layer"] >= 8:
                # make the sounding fundamental exact: f0*sqrt(1+B) with this layer's own fit,
                # expressed for the smoothed B that the synth uses
                c = 1200 * math.log2(r["f0"] / (440 * 2 ** ((r["midi"] - 69) / 12)))
                c += 600 * math.log2((1 + r["B"]) / (1 + self.B(r["midi"])))
                cen.setdefault(r["midi"], []).append(c)
        self.cen = np.array([np.median(cen[int(n)]) for n in self.notes])

    def cents(self, m):
        """Tuning offset of note m: that of the nearest recorded note (as when a sampler transposes
        that recording), so the keys in between follow the real instrument's tuning too."""
        return float(self.cen[int(np.argmin(np.abs(self.notes - m)))])

    def B(self, m):
        return float(10 ** np.polyval(self.B_poly, np.clip(m, 21, 100)))

    def attack(self, m):
        """Tone onset window (start, end) in s. The string tone does not fade in from the strike:
        for the first few ms only the knock is heard, then the tone enters within a period or two."""
        t50 = float(self.t50[self.near(m)]); t90 = float(self.t90[self.near(m)])
        if not self.banded(m):   # the onset is in each partial's own envelope:
            # the EG takes over from the first block boundary; inside the first block the tone
            # enters with the measured timing (an EG segment alone would rise too late)
            t10 = float(np.clip(self.t10[self.near(m)], 0.0, 0.002))
            return t10, float(np.clip(2 * t50 - t10, t10 + 0.001, BLK))
        return 0.0, 0.001        # the onset is in the envelopes too (measured per band)

    def phases(self, m, vel):
        """Strike phases of the nearest measured note/layer (phases cannot be interpolated)."""
        i = int(np.argmin(np.abs(self.notes - m)))
        j = int(np.argmin(np.abs(LAYERS - np.clip(16 * vel, 4, 16))))
        return self.ph[i, j]

    def gain(self, m):
        """Level calibration against the real stereo recording (linear), smoothed over neighbours."""
        return float(10 ** (np.clip(self.cal[self.near(m)], -3, 12) / 20))

    def click(self, m, vel):
        """Calibrated gain of the 2-8 kHz knock before the tone (linear), per recorded note and layer."""
        return float(10 ** (np.interp(16 * vel, LAYERS, self.clk[self.near(m)]) / 20))

    def banded(self, m):
        """True if the note's onset is in its envelopes (see band_onset)."""
        return band_onset(440.0 * 2 ** ((self.notes[self.near(m)] - 69) / 12))

    def near(self, m):
        """Index of the nearest recorded note. Level, envelope, phase and tuning all come from the
        same recording: mixing levels of one note with envelopes of another fits neither."""
        return int(np.argmin(np.abs(self.notes - m)))

    def modes(self, m, vel):
        """Soundboard ring for this note: (frequencies, amplitudes, decay rates before / after 0.6 s)."""
        x = float(self.near(m))
        i0 = int(min(math.floor(x), len(self.notes) - 2)); fx = x - i0
        y = np.interp(np.clip(16 * vel, 4, 16), LAYERS, np.arange(len(LAYERS)))
        j0 = int(min(math.floor(y), len(LAYERS) - 2)); fy = y - j0
        bil = lambda a: ((1 - fx) * ((1 - fy) * a[i0, j0] + fy * a[i0, j0 + 1]) +
                         fx * ((1 - fy) * a[i0 + 1, j0] + fy * a[i0 + 1, j0 + 1]))
        soft = 20 * math.log10(max(16 * vel, 0.3) / 4) if 16 * vel < 4 else 0.0
        return self.modef, 10 ** ((bil(self.mdb) + soft) / 20), bil(self.mrate), bil(self.mlate)

    def params(self, m, vel):
        """Per microphone (L, R) and partial k=1..KM: amplitude [2,KM], decay rate (1/s) in each of the 5 envelope segments [KM,5];
        plus noise band rms [3] and decay [3]."""
        x = float(self.near(m))
        i0 = int(min(math.floor(x), len(self.notes) - 2)); fx = x - i0
        lp = np.clip(16 * vel, 4, 16)                         # velocity -> layer position
        y = np.interp(lp, LAYERS, np.arange(len(LAYERS)))
        j0 = int(min(math.floor(y), len(LAYERS) - 2)); fy = y - j0

        def bil(a):
            return ((1 - fx) * ((1 - fy) * a[i0, j0] + fy * a[i0, j0 + 1]) +
                    fx * ((1 - fy) * a[i0 + 1, j0] + fy * a[i0 + 1, j0 + 1]))
        adb = bil(self.adb); soft = 0.0
        if 16 * vel < 4:                                     # softer than the softest layer
            soft = 20 * math.log10(max(16 * vel, 0.3) / 4)
            adb = adb + soft * (1 + 0.04 * np.arange(KM))
        # envelope shapes (with their beats) cannot be blended between notes: nearest note / layer
        ni = int(np.argmin(np.abs(self.notes - m))); nj = int(np.argmin(np.abs(LAYERS - lp)))
        drop = self.drop[ni, nj]                              # [2, KM, NB]
        t = np.concatenate([[0.0], TB])
        e0 = self.e0[ni, nj]                                  # [2, KM]
        if not self.banded(m):           # first block: level of its end, shaped
            e0 = drop[..., 0]                                 # by the onset window (see attack())
        rates = np.diff(np.concatenate([e0[..., None], drop], 2), axis=2) / np.diff(t)
        rates = np.concatenate([rates, np.exp(bil(self.lrf))[..., None]], 2)
        return (10 ** (adb / 20), np.clip(rates, -1500.0, 1500.0),
                10 ** ((bil(self.ndb) + soft) / 20), np.exp(bil(self.nld)),
                10 ** ((bil(self.pdb) + soft) / 20), np.exp(-e0))
