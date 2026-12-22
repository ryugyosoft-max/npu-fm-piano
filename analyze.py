"""Measure the Salamander Grand Piano (Yamaha C5) samples: per note & velocity layer,
f0, inharmonicity B, and for every partial: frequency, initial amplitude, two-stage decay.

  python analyze.py            -> analysis.json, analysis.png
"""
import glob, json, math, os, re
import numpy as np
import soundfile as sf
from pianodata import noise_bands

HERE = os.path.dirname(os.path.abspath(__file__))
SDIR = os.path.join(HERE, "samples", "salamander")
LAYERS = (4, 8, 12, 16)
NAMES = {"C": 0, "D#": 3, "F#": 6, "A": 9}
SR = 48000
KMAX = 64
from pianodata import TB_S, TB_E, F_EARLY, band_onset
TB = tuple(float(v) for v in TB_S)     # sustain envelope breakpoints, s (STFT)
TE = np.concatenate([[0.0], TB_E])     # strike + early breakpoints, s (heterodyne, fine time resolution)


RES_T, RES_LEN, RES_NFFT = (0.03, 0.43, 1.2, -0.5), 0.3, 1 << 15      # residual windows for the soundboard
RES_BINS = int(4000 / (SR / RES_NFFT))
NMODE = 36


def soundboard(out):
    """Pick the soundboard mode frequencies common to all notes (peaks of the averaged residual of
    the treble notes, where the partials leave the low range free), then per note the amplitude at
    the strike and the decay rate of every mode."""
    fr = np.fft.rfftfreq(RES_NFFT, 1 / SR)[:RES_BINS]
    acc = np.zeros(RES_BINS)
    for r in out:
        if r["midi"] >= 72 and r["layer"] >= 8:
            acc += (r["_res"][0] / (np.linalg.norm(r["_res"][0]) + 1e-12)) ** 2
    acc[fr < 55] = 0
    modes = []
    for _ in range(NMODE):
        i = int(np.argmax(acc)); modes.append(float(fr[i]))
        acc[np.abs(fr - fr[i]) <= max(9.0, 0.035 * fr[i])] = 0
    modes.sort()
    dt = RES_T[1] - RES_T[0]
    for r in out:
        r["modef"] = modes; r["modes"] = []
        for f in modes:
            sel = np.abs(fr - f) <= max(4.0, 0.012 * f)
            a1, a2 = float(r["_res"][0][sel].max()), float(r["_res"][1][sel].max())
            rate = math.log(max(a1, 1e-12) / max(a2, 1e-12)) / dt
            if a1 <= 0 or rate < 1.5:                    # steady = noise / hum, not a struck resonance
                r["modes"].append([0.0, 8.0, 8.0]); continue
            rate = min(rate, 25.0)
            # second stage: the ring fades much more slowly after the first half second (the "room"
            # one hears behind treble notes); only where it is clearly above the recording's noise
            a3, a4 = float(r["_res"][2][sel].max()), float(r["_res"][3][sel].max())
            p3 = a3 ** 2 - a4 ** 2
            late = math.log(max(a2, 1e-12) / math.sqrt(p3)) / (RES_T[2] - RES_T[1]) if p3 > a4 ** 2 else rate
            r["modes"].append([a1 * math.exp(rate * (RES_T[0] + RES_LEN / 2)), rate, float(np.clip(late, 0.8, rate))])
        del r["_res"]


def midi_of(name):
    m = re.fullmatch(r"([A-G]#?)(\d)", name)
    return 12 * (int(m.group(2)) + 1) + NAMES[m.group(1)]


def peak_near(spec, df, f, halfwidth):
    """Parabolic-interpolated peak (freq, mag) of |spec| within f +- halfwidth."""
    lo, hi = int((f - halfwidth) / df), int((f + halfwidth) / df) + 1
    lo = max(lo, 1); hi = min(hi, len(spec) - 2)
    if hi <= lo:
        return None
    i = lo + int(np.argmax(spec[lo:hi]))
    a, b, c = np.log(spec[i - 1:i + 2] + 1e-20)
    p = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    return (i + p) * df, spec[i]


def analyze(path, midi):
    x, sr = sf.read(path)
    assert sr == SR
    xs = x if x.ndim == 2 else np.stack([x, x], 1)          # the two microphones, kept apart
    x = xs.mean(1)
    mx = np.abs(xs).max(1)                                  # strike = first sound at either mic (in the
    on = max(0, int(np.argmax(mx > 0.05 * mx.max())) - 48)  # mono mix it can cancel and be found late)
    x = x[on:]; xs = xs[on:]
    f_nom = 440 * 2 ** ((midi - 69) / 12)

    # --- partial frequencies from one long, zero-padded FFT (50 ms .. 1.5 s)
    seg = x[int(0.05 * SR):int(min(1.5, len(x) / SR) * SR)]
    nfft = 1 << 21
    i1, i2 = int(0.05 * SR), int(min(1.5, len(x) / SR) * SR)     # sum of both channels' magnitudes:
    spec = sum(np.abs(np.fft.rfft(xs[i1:i2, c] * np.hanning(len(seg)), nfft)) for c in (0, 1))   # no cancellation
    df = SR / nfft
    f0, B = f_nom, 0.0
    found = {}
    for k in range(1, KMAX + 1):
        pred = k * f0 * math.sqrt(1 + B * k * k)
        if pred > 0.45 * SR:
            break
        r = peak_near(spec, df, pred, min(0.25 * f_nom, 40 + 0.02 * pred))
        if r is None:
            continue
        found[k] = r
        ks = np.array([kk for kk in found]); fs = np.array([found[kk][0] for kk in ks])
        if len(ks) >= 4:   # (f_k/k)^2 = f0^2 + f0^2 B k^2, weighted to strong partials
            w = np.array([found[kk][1] for kk in ks]) ** 0.5
            A = np.stack([np.ones_like(ks, float), ks.astype(float) ** 2], 1)
            c = np.linalg.lstsq(A * w[:, None], (fs / ks) ** 2 * w, rcond=None)[0]
            if c[0] > 0 and c[1] >= 0:
                f0 = math.sqrt(c[0]); B = c[1] / c[0]

    if len(found) < 4 or (B == 0.0 and abs(f0 - f_nom) < 1e-9):
        # top octave: too few partials for the fit, and the strings are tuned far from equal
        # temperament (C8 is almost a semitone sharp) -> take the fundamental's peak directly
        lo, hi = int(f_nom * 2 ** (-1.6 / 12) / df), int(f_nom * 2 ** (1.6 / 12) / df)
        i = lo + int(np.argmax(spec[lo:hi]))
        f0, B = i * df, 0.0
    # --- per-partial amplitude envelopes from an STFT
    # window: as short as the partial spacing allows (Hann main lobe < f0/2) -> sharp attack
    nwin = int(2 ** np.clip(math.ceil(math.log2(4 * SR / f_nom)), 10, 14))
    hop = 480                                   # 10 ms
    win = np.hanning(nwin); norm = 2 / win.sum()
    def stft(sig):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(sig, (nwin // 2, nwin)), nwin)[::hop]
        return np.abs(np.fft.rfft(frames * win, axis=1)) * norm   # [T, bins], amplitude units
    SC = [stft(xs[:, 0]), stft(xs[:, 1])]
    S = np.sqrt((SC[0] ** 2 + SC[1] ** 2) / 2)                    # per-channel rms of the two mics
    t = np.arange(len(S)) * hop / SR
    dfs = SR / nwin
    floor = np.median(S[:, int(15000 / dfs):int(20000 / dfs)]) * 4 + 1e-7
    def early(sig, fk):
        """Envelope of one partial during the onset, by heterodyning (window ~2.5 periods of f0)."""
        ne = int(0.05 * SR); z = sig[:ne] * np.exp(-2j * np.pi * fk * np.arange(ne) / SR)
        w = np.hanning(int(np.clip(2.5 / f0, 0.003, 0.012) * SR) | 1); w /= w.sum()
        return 2 * np.abs(np.convolve(z, w, "same"))[(TE * SR).astype(int)]

    # Bass: single partials cannot be resolved in time during the onset, but bands can. The upper
    # bands sound almost at once while the fundamental takes 10-20 ms; one common fade-in for all
    # partials turned that into a breathy "tu" (knock noise first, tone swelling in after it).
    ONB = [20, 150, 300, 600, 1000, 1500, 2200, 3200, 5000, 20000]

    def measure(env, eh=None):
        """One partial's envelope -> [a0, drop at the strike and at each early breakpoint, drop at each
        TB (nepers below a0), final rate], or None if too weak. eh: early envelope at TE, if resolvable."""
        a0 = env[t < 0.08].max()
        if a0 < floor * 3:
            return None
        # local noise floor: this partial's own bin at the very end of the recording
        fl = max(floor, float(np.median(env[t > len(x) / SR - 0.8])))
        # The envelope itself, sampled at the breakpoints TB (nepers below a0, local median).
        # Not forced to be monotonic: the dip and recovery between prompt sound and aftersound
        # (beating unison strings) is part of the instrument. Below the noise floor: extrapolate
        # at the average rate so far.
        drops, pd, pt = [], 0.0, 0.0
        for tb in TB:
            i = int(round(tb * SR / hop))            # the envelope itself (3 frames), beats included
            lv = float(env[max(i - 1, 0):i + 2].mean()) if tb + 0.15 < len(x) / SR else 0.0
            if lv > fl * 1.5:
                d = math.log(a0 / lv)
            else:
                d = pd + float(np.clip(pd / pt if pt > 0 else 8.0, 0.3, 1.0)) * (tb - pt)
            drops.append(float(d)); pd, pt = d, tb
        sel = (t > TB[-1]) & (t < len(x) / SR - 0.3)
        if sel.any() and not (env[sel] > fl * 2).all():
            sel &= t < t[sel][np.argmin(env[sel] > fl * 2)]
        if sel.sum() > 30:
            rf = float(np.clip(-np.polyfit(t[sel], np.log(env[sel]), 1)[0], 0.05, 30))
        else:
            rf = float(np.clip(pd / pt, 0.3, 1.0))
        if eh is None:                    # unresolvable: straight line to the first sustain breakpoint
            ee = [drops[0] * te / TB[0] for te in TE]
        else:
            ee = [float(np.clip(math.log(a0 / max(v, 1e-12)), -1.0, 5.0)) for v in eh]
        return [float(a0)] + ee + drops + [rf]

    partials, chan = [], [[], []]        # both mics together (rms); and each microphone on its own
    zero = [0.0] * (len(TB) + len(TE) + 2)
    res_ok = f0 >= F_EARLY
    for k in range(1, KMAX + 1):
        fk = k * f0 * math.sqrt(1 + B * k * k)
        if fk > 0.45 * SR:
            break
        b = int(round(fk / dfs))
        eh = [early(xs[:, c], fk) for c in (0, 1)] if res_ok else [None, None]
        ehc = np.sqrt((eh[0] ** 2 + eh[1] ** 2) / 2) if res_ok else None
        partials.append([k, fk] + (measure(S[:, max(b - 1, 0):b + 2].max(1), ehc) or zero))
        for c in (0, 1):
            chan[c].append(measure(SC[c][:, max(b - 1, 0):b + 2].max(1), eh[c]) or zero)
    # --- residual (non-partial) noise: hammer knock / thump, in 3 bands, at 15 ms and 80 ms
    nz = 2048; dz = SR / nz
    fz = np.fft.rfftfreq(nz, 1 / SR)
    mask = np.ones(len(fz), bool)
    for k, fk, *_ in partials:
        mask &= np.abs(fz - fk) > max(3 * dz, 0.02 * fk)
    lo_hi = noise_bands(f0)
    noise = []
    for lo, hi in lo_hi:
        sel = mask & (fz >= lo) & (fz < hi)
        pw = []
        for t0 in (0.0, 0.065):
            # power averaged over the two mics (the knock is largely uncorrelated between them,
            # so the mono mix would lose up to half of it)
            P = sum(np.abs(np.fft.rfft(xs[int(t0 * SR):int(t0 * SR) + nz, c] * np.hanning(nz))) ** 2
                    for c in (0, 1)) / 2 * (2 / np.hanning(nz).sum()) ** 2 / 2
            # scale masked-band power up to the full band (the mask removed some bins)
            band = (fz >= lo) & (fz < hi)
            # median over the between-partial bins: robust against leakage of the partials
            pw.append(np.median(P[sel]) / 0.69 * band.sum() if sel.sum() >= 8
                      else P[sel].sum() * band.sum() / max(sel.sum(), 1))
        rms0 = math.sqrt(pw[0]); rms1 = math.sqrt(pw[1]) + 1e-9
        decay = float(np.clip(math.log(max(rms0 / rms1, 1.01)) / 0.065, 5, 200))
        noise.append([lo, hi, rms0, decay])
    # --- attack rise of the tonal part (analytic envelope above 0.85 f0)
    n = int(0.25 * SR); X = np.fft.fft(x[:n], n); ff = np.fft.fftfreq(n, 1 / SR)
    env = np.abs(np.fft.ifft(np.where((ff > 0.85 * f0) & (ff < min(12 * f0, 20000)), 2 * X, 0)))
    env = np.convolve(env, np.ones(48) / 48, "same"); pk = env[:int(0.08 * SR)].max()
    rise = [float(np.argmax(env > q * pk)) / SR for q in (0.1, 0.5, 0.9)]
    # --- precursor: what is heard before the string tone enters (hammer/key knock), per knock band.
    # Partials are notched out; rms over the first few ms.
    tp = int(np.clip(0.7 * rise[1], 0.002, 0.006) * SR)
    keep = np.ones(n, bool)
    for pp in partials:
        keep &= np.abs(np.abs(ff) - pp[1]) > max(20.0, 0.015 * pp[1])
    pre = []
    for lo, hi in lo_hi[1:]:
        pw = 0.0
        for c in (0, 1):
            Xc = np.fft.fft(xs[:n, c], n)
            xb = np.fft.ifft(np.where(keep & (np.abs(ff) >= lo) & (np.abs(ff) < hi), Xc, 0)).real
            pw += (xb[:tp] ** 2).mean() / 2
        pre.append(float(np.sqrt(pw)))
    # --- phase of every partial at the strike (least-squares sinusoid fit just after the attack):
    # the relative phases decide the shape of the waveform, i.e. how "struck" the onset looks
    i0 = int(0.006 * SR); nn = int(max(0.03, 3.5 / f0) * SR)
    tt = (i0 + np.arange(nn)) / SR
    live = [pp for pp in partials if pp[2] > 0]
    phase = [[0.0] * len(partials), [0.0] * len(partials)]          # per microphone
    if live:
        fl = np.array([pp[1] for pp in live])
        M = np.concatenate([np.cos(2 * np.pi * fl[None] * tt[:, None]), np.sin(2 * np.pi * fl[None] * tt[:, None])], 1)
        for c in (0, 1):
            sol = np.linalg.lstsq(M, xs[i0:i0 + nn, c], rcond=None)[0]
            for pp, ca, sa in zip(live, sol[:len(live)], sol[len(live):]):
                phase[c][int(pp[0]) - 1] = float(math.atan2(ca, sa) / (2 * math.pi) % 1.0)   # cycles, sine phase at t=0
    # --- onset, closed loop: sum this note's own partials (measured level, phase, envelope) per
    # band and correct the envelopes until the band's level follows the recording. Comparing the two
    # sums, not the recording with a steady level, keeps the partials' beating out of the correction.
    if band_onset(f_nom) and live:
        ne = int(0.1 * SR); pad = 2048; tn = np.arange(ne) / SR; te = (TE * SR).astype(int)
        fr = np.fft.rfftfreq(ne + 2 * pad, 1 / SR); tk = np.concatenate([TE, TB])
        for c in (0, 1):
            Xr = np.fft.rfft(np.pad(xs[:ne, c], pad))
            for lo, hi in zip(ONB[:-1], ONB[1:]):
                idx = [i for i, pp in enumerate(partials) if lo <= pp[1] < hi and chan[c][i][0] > 0]
                if not idx:
                    continue
                w = np.hanning(int(np.clip(1.5 / max(lo, 60), 0.003, 0.012) * SR) | 1); w /= w.sum()
                pr = np.convolve(np.fft.irfft(np.where((fr >= lo) & (fr < hi), Xr, 0), ne + 2 * pad) ** 2, w, "same")[pad + te]
                y = sum(chan[c][i][0] * np.exp(-np.interp(tn, tk, chan[c][i][1:-1]))
                        * np.sin(2 * np.pi * (partials[i][1] * tn + phase[c][int(partials[i][0]) - 1])) for i in idx)
                v = np.zeros(len(TE))
                for _ in range(6):
                    g = np.exp(-np.interp(tn, np.append(TE, TB[0]), np.append(v, 0.0)))
                    ps = np.convolve(np.pad(y * g, pad) ** 2, w, "same")[pad + te]
                    v = np.clip(v + 0.35 * np.log((ps + 1e-16) / (pr + 1e-16)), -0.8, 5.0)
                for i in idx:
                    for q in range(len(TE)):
                        chan[c][i][1 + q] = float(np.clip(chan[c][i][1 + q] + v[q], -1.0, 5.0))
    # --- soundboard / case ring: residual spectrum (partials notched) just after the strike and
    # half a second later, on a fixed grid. Mode frequencies are picked later, over all notes.
    res = []
    pfs = np.array([pp[1] for pp in partials if pp[2] > 0])
    for t0 in RES_T:
        nseg = int(RES_LEN * SR); w = np.hanning(nseg); R = 0.0
        for c in (0, 1):                                  # rms of the two mics
            i0r = int(t0 * SR) if t0 >= 0 else max(0, len(x) + int(t0 * SR))   # last one: noise floor
            seg = xs[i0r:i0r + nseg, c]
            seg = np.pad(seg, (0, nseg - len(seg)))
            R = R + (np.abs(np.fft.rfft(seg * w, RES_NFFT)) * 2 / w.sum()) ** 2 / 2
        R = np.sqrt(R)
        fr = np.fft.rfftfreq(RES_NFFT, 1 / SR)
        for q in pfs:
            R[np.abs(fr - q) <= max(12.0, 0.06 * q)] = 0      # wide: a decaying partial has broad skirts
        for hum in range(50, 2001, 50):                  # mains hum of the recording (50 Hz grid)
            R[np.abs(fr - hum) <= 2.5] = 0
        res.append(R[:RES_BINS])
    return dict(f0=f0, B=B, onset=on / SR, rise=rise, phase=phase, pre=pre, partials=partials, chan=chan, noise=noise,
                length=len(x) / SR, _res=res)


def main():
    out = []
    for path in sorted(glob.glob(os.path.join(SDIR, "*v*.flac"))):
        name = os.path.basename(path)[:-5]
        m = re.fullmatch(r"([A-G]#?\d)v(\d+)", name)
        if not m or int(m.group(2)) not in LAYERS:
            continue
        midi = midi_of(m.group(1))
        r = analyze(path, midi)
        r.update(name=name, midi=midi, layer=int(m.group(2)))
        out.append(r)
        p = np.array(r["partials"])
        live = p[p[:, 2] > 0]
        print(f"{name:7s} midi {midi:3d} f0 {r['f0']:8.2f} ({1200 * math.log2(r['f0'] / (440 * 2 ** ((midi - 69) / 12))):+5.1f}c) "
              f"B {r['B']:.2e}  partials {len(live):2d}  k1 drop dB: "
              + " ".join(f"{v * 8.686:4.0f}" for v in p[0, 3:3 + len(TE) + len(TB)]))
    out.sort(key=lambda r: (r["midi"], r["layer"]))
    soundboard(out)
    print("soundboard modes (Hz):", " ".join(f"{f:.0f}" for f in out[0]["modef"]))
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
