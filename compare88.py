"""Every key, REAL (sampler) against NPU (FM), as played in the window at the default velocity.

  python compare88.py [velocity] [--cpu | --fm | --npufm]  -> compare88_wave.png (attack waveforms), compare88_err.png (error per key),
                                     compare88.csv
--cpu: the modal CPU piano instead (files in cpu/); --fm: the all-FM piano (files in fm/); --npufm: the same on the NPU (files in npu/). null = how far the sound cancels when the two are
subtracted (0-0.5 s; 20 dB = 10 % of the amplitude left, 40 dB = 1 %).
No level alignment: a key that is too loud or too quiet shows up as such. Reverb off.
"""
import csv, os, sys, time
os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np
import fmpiano as fp

HERE = os.path.dirname(os.path.abspath(__file__))
SR, D = fp.SR, 2.0
CPU = "--cpu" in sys.argv; FM = "--fm" in sys.argv; NF = "--npufm" in sys.argv; _a = [q for q in sys.argv[1:] if q[:2] != "--"]; NAME = "CPU" if CPU else "FM" if FM else "NPU all-FM" if NF else "NPU"
VEL = float(_a[0]) if _a else 0.75
OUT = os.path.join(HERE, "cpu" if CPU else "fm" if FM else "npu") if CPU or FM or NF else HERE
KEYS = range(21, 109)
db = lambda z: 10 * np.log10((z ** 2).mean() + 1e-12)


def band_err(re, fm, a, b, f0, floor, lo=None):
    """Mean |dB| over 1/3-octave bands within 40 dB of the strongest one and at least 6 dB above the
    noise floor of the recording (its last second), both channels."""
    i, j = int(a * SR), int(b * SR); w = np.hanning(j - i); f = np.fft.rfftfreq(j - i, 1 / SR); out = []
    lo = lo or max(30.0, min(0.7 * f0, 120.0))         # below that the recording is mains hum and rumble
    edges = lo * 2 ** (np.arange(0, 31) / 3)
    for c in (0, 1):
        P, Q = (np.abs(np.fft.rfft(z[c, i:j] * w)) ** 2 for z in (re, fm))
        R, Y, F = [], [], []; fz = np.fft.rfftfreq(floor.shape[1], 1 / SR); wz = np.hanning(floor.shape[1])
        Z = np.abs(np.fft.rfft(floor[c] * wz)) ** 2 * (w ** 2).sum() / (wz ** 2).sum()   # as noise power density
        for e0, e1 in zip(edges[:-1], edges[1:]):
            s = (f >= e0) & (f < e1)
            if e1 < 16000 and s.sum() >= 1:
                R.append(P[s].sum()); Y.append(Q[s].sum())
                F.append(Z[(fz >= e0) & (fz < e1)].mean() * s.sum())
        R, Y = 10 * np.log10(np.array(R) + 1e-12), 10 * np.log10(np.array(Y) + 1e-12)
        m = (R > R.max() - 40) & (R > 10 * np.log10(np.array(F) + 1e-12) + 6)
        out += list(np.abs(R - Y)[m])
    return float(np.mean(out)) if out else float("nan")


def noise_floor(r, m):
    """Last second of the recording that the sampler uses for key m, at playback gain."""
    import soundfile as sf
    k = min((k for k in r.bank if abs(k[0] - m) <= 1), key=lambda k: (abs(k[1] - 16 * VEL), abs(k[0] - m)))
    p = os.path.join(HERE, "samples", "salamander", f"{fp.note_name(k[0])}v{k[1]}.flac")
    n = sf.info(p).frames
    x, _ = sf.read(p, start=max(0, n - int(1.1 * SR)), frames=SR)
    return x.T * fp.MASTER


def pitch(z, f0):
    best = (0, 0)
    for c in (0, 1):
        s = z[c, int(.03 * SR):int(1.0 * SR)]; X = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 19))
        f = np.fft.rfftfreq(1 << 19, 1 / SR)
        for k in (1, 2, 3):                             # bass: the fundamental itself is very weak
            sel = np.where(np.abs(np.log2(f[1:] / (k * f0))) < 1.7 / 12)[0] + 1
            i = sel[np.argmax(X[sel])]
            if X[i] > best[0]: best = (X[i], f[i] / k, k)
    return best


def main():
    import pygame
    if CPU:
        sys.path.insert(0, OUT); import piano; s = piano.Piano(fp.N)
    elif FM:
        sys.path.insert(0, OUT); import piano; s = piano.FMPiano(fp.N)
    elif NF:
        sys.path.insert(0, OUT); import piano; s = piano.NPUPiano(fp.N)
    else:
        s = fp.Synth("NPU"); s.rev.wet = 0.0
    r = fp.Sampler()
    t = time.time()
    while len(r.bank) < r.total and time.time() - t < 120: time.sleep(0.2)
    nb = int(D * SR / fp.N); rows, wav = [], []
    for m in KEYS:
        s.reset()
        if NF: s.render()                                # its first block is the pipeline's delay
        s.note_on(m, VEL)
        if NF: s.render()
        fm = np.concatenate([s.render() for _ in range(nb)], 1).astype(float)
        r.voices = []; r.note_on(m, VEL); re = np.concatenate([r.render() for _ in range(nb)], 1)
        f0 = 440 * 2 ** ((m - 69) / 12)
        x = noise_floor(r, m)
        pr = pitch(re, f0); pf = pitch(fm, f0)
        cents = 1200 * np.log2(pf[1] / pr[1]) if pr[2] == pf[2] else float("nan")
        n1 = SR
        rows.append(dict(key=fp.note_name(m), midi=m,
            level=db(fm[:, :n1]) - db(re[:, :n1]),
            balance=(db(fm[0, :n1]) - db(fm[1, :n1])) - (db(re[0, :n1]) - db(re[1, :n1])), cents=cents,
            attack=band_err(re, fm, 0, .04, f0, x), body=band_err(re, fm, .1, .6, f0, x), tail=band_err(re, fm, 1.0, 2.0, f0, x),
            click=max(db(hp(fm)[c, 48:240]) - db(hp(re)[c, 48:240]) for c in (0, 1)),
            null=nul(re, fm, 0, .5), null_strike=nul(re, fm, 0, .03),
            finite=bool(np.isfinite(fm).all())))
        wav.append((re[:, :int(.03 * SR)], fm[:, :int(.03 * SR)]))
    with open(os.path.join(OUT, "compare88.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows({k: round(v, 2) if isinstance(v, float) else v for k, v in q.items()} for q in rows)

    pygame.init(); font = pygame.font.SysFont("consolas", 13)
    # waveform sheet: 4 columns x 22 keys; each cell = left channel | right channel, black REAL, colour NPU
    cw, ch = 480, 92; img = pygame.Surface((4 * cw, 22 * ch + 22)); img.fill((255, 255, 255))
    img.blit(font.render(f"0-30 ms, velocity {VEL}.  black = REAL,  red = {NAME} left,  blue = {NAME} right", True, (0, 0, 0)), (6, 3))
    for q, (re, fm) in enumerate(wav):
        x0, y0 = (q // 22) * cw, 22 + (q % 22) * ch; mid = y0 + ch / 2
        sc = (ch / 2 - 8) / max(abs(re).max(), abs(fm).max()); n = re.shape[1]; hw = cw / 2 - 6
        pygame.draw.rect(img, (190, 190, 190), (x0, y0, cw, ch), 1)
        for c, col in ((0, (215, 40, 40)), (1, (20, 90, 210))):
            xx = x0 + 3 + c * cw / 2
            for z, cc in ((re[c], (0, 0, 0)), (fm[c], col)):
                pygame.draw.aalines(img, cc, False, [(float(xx + k * hw / n), float(mid - z[k] * sc)) for k in range(0, n, 2)])
        img.blit(font.render(rows[q]["key"], True, (0, 110, 0)), (x0 + 5, y0 + 2))
    pygame.image.save(img, os.path.join(OUT, "compare88_wave.png"))

    # error per key
    pan = [("level", f"level {NAME}-REAL, dB", 6), ("balance", "L/R balance error, dB", 6), ("cents", f"pitch {NAME}-REAL, cents", 20),
           ("click", f"2nd-5th ms above 3 kHz, {NAME}-REAL, dB (click)", 20), ("attack", "attack 0-40 ms, mean |dB|", 12),
           ("body", "body 0.1-0.6 s, mean |dB|", 12), ("tail", "tail 1-2 s, mean |dB|", 12)]
    bw, ph = 15, 105; img = pygame.Surface((88 * bw + 50, len(pan) * ph + 20)); img.fill((255, 255, 255))
    for i, (k, lab, lim) in enumerate(pan):
        top = i * ph; signed = i < 4; base = top + (ph / 2 + 8 if signed else ph - 4); h = (ph / 2 - 14) if signed else ph - 24
        pygame.draw.line(img, (120, 120, 120), (40, base), (40 + 88 * bw, base))
        img.blit(font.render(f"{lab}   (full scale {lim})", True, (180, 0, 0)), (44, top + 2))
        for q, row in enumerate(rows):
            v = row[k]
            if not np.isfinite(v): continue
            y = float(np.clip(v / lim, -1, 1) * h); x = 40 + q * bw
            pygame.draw.rect(img, (215, 60, 40) if abs(v) > lim / 2 else (70, 130, 190), (x + 2, base - max(y, 0), bw - 4, max(abs(y), 1)))
    for q, row in enumerate(rows):
        if row["key"].startswith("C") and "#" not in row["key"]:
            pygame.draw.line(img, (215, 215, 215), (40 + q * bw, 0), (40 + q * bw, len(pan) * ph))
            img.blit(font.render(row["key"], True, (0, 0, 0)), (40 + q * bw, len(pan) * ph + 2))
    pygame.image.save(img, os.path.join(OUT, "compare88_err.png"))

    print("key     level   L/R  cents  click attack  body  tail")
    for q in rows:
        print("%-5s %+6.1f %+6.1f %+6.1f %+6.1f %5.1f %5.1f %5.1f%s" % (q["key"], q["level"], q["balance"], q["cents"], q["click"],
              q["attack"], q["body"], q["tail"], "" if q["finite"] else "  NON-FINITE"))
    for k in ("null_strike", "null"):
        v = np.array([q[k] for q in rows]); print("%-11s cancels by: median %.1f dB   worst %.1f (%s)" % (k, np.median(v), v.min(), rows[int(v.argmin())]["key"]))
    for k, _, _ in pan:
        v = np.array([q[k] for q in rows]); print("median |%s| %.2f   worst %.2f (%s)" % (k, np.nanmedian(abs(v)), v[np.nanargmax(abs(v))], rows[int(np.nanargmax(abs(v)))]["key"]))


def nul(re, fm, a, b):
    i, j = int(a * SR), int(b * SR)
    return float(10 * np.log10((re[:, i:j] ** 2).sum() / max(((re - fm)[:, i:j] ** 2).sum(), 1e-20)))


def hp(z, fc=3000):
    X = np.fft.rfft(np.concatenate([np.zeros((2, 2048)), z[:, :4800] * np.concatenate([np.ones(3800), np.linspace(1, 0, 1000)])], 1))
    f = np.fft.rfftfreq(2048 + min(4800, z.shape[1]), 1 / SR); X[:, f < fc] = 0
    return np.fft.irfft(X, 2048 + min(4800, z.shape[1]))[:, 2048:]


if __name__ == "__main__":
    main()
