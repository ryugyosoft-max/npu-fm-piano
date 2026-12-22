"""One key, one frequency band, REAL against NPU: spectrogram, band-passed waveform, band level.
  python band_view.py C2 [lo hi] [velocity]  -> band_<note>.png"""
import os, sys, time
os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np, pygame
import fmpiano as fp
HERE = os.path.dirname(os.path.abspath(__file__)); SR = fp.SR
name = sys.argv[1]; LO, HI = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (1000., 4000.)
VEL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75
M = next(m for m in range(21, 109) if fp.note_name(m) == name)


def bp(x, lo=LO, hi=HI):
    n = len(x) + 4096; X = np.fft.rfft(np.concatenate([np.zeros(2048), x, np.zeros(2048)])); f = np.fft.rfftfreq(n, 1 / SR)
    g = np.clip((f - lo * .93) / (lo * .07), 0, 1) * np.clip((hi * 1.07 - f) / (hi * .07), 0, 1)
    return np.fft.irfft(X * g, n)[2048:-2048]


def spec(x, T, W, H, nw=768):          # 16 ms window: 60 Hz resolution, shows both onset and partials
    y = np.pad(x, (nw // 2, nw)); w = np.hanning(nw); out = np.zeros((W, H)); f = np.linspace(LO, HI, H)
    for c in range(W):
        i = int(c / W * T * SR); S = np.abs(np.fft.rfft(y[i:i + nw] * w, 8192)) * 2 / w.sum()
        out[c] = np.interp(f, np.fft.rfftfreq(8192, 1 / SR), S)
    return 20 * np.log10(out + 1e-9)


def main():
    s = fp.Synth("NPU"); s.rev.wet = 0; r = fp.Sampler()
    while len(r.bank) < r.total: time.sleep(.2)
    nb = 200
    s.note_on(M, VEL); fm = np.concatenate([s.render() for _ in range(nb)], 1).astype(float)
    r.note_on(M, VEL); re = np.concatenate([r.render() for _ in range(nb)], 1)
    rows = [("REAL L", re[0], (0, 0, 0)), ("NPU  L", fm[0], (200, 40, 40)), ("REAL R", re[1], (90, 90, 90)), ("NPU  R", fm[1], (20, 90, 200))]
    pygame.init(); font = pygame.font.SysFont("consolas", 15)
    W, Hh, T, TW = 700, 190, .4, .06; img = pygame.Surface((2 * W + 70, 4 * Hh + 330)); img.fill((255, 255, 255))
    sp = [spec(x, T, W, Hh - 22) for _, x, _ in rows]; top = max(z.max() for z in sp)
    B = [bp(x) for _, x, _ in rows]; pk = max(abs(b[:int(TW * SR)]).max() for b in B)
    for i, (nm, x, col) in enumerate(rows):
        y0 = i * Hh; v = np.clip((sp[i] - top + 50) / 50, 0, 1)[:, ::-1]
        rgb = np.stack([np.clip(v * 2.2, 0, 1), np.clip(v * 2.2 - .8, 0, 1), np.clip(np.where(v < .4, v * 1.5, 1.2 - v * 1.5) + np.clip(v * 4 - 3, 0, 1), 0, 1)], -1)
        img.blit(pygame.surfarray.make_surface((rgb * 255).astype(np.uint8)), (50, y0 + 20))
        img.blit(font.render(f"{name} {nm}  {LO:.0f}-{HI:.0f} Hz, 0-{T * 1000:.0f} ms (50 dB range)", True, (180, 0, 0)), (54, y0 + 2))
        for fq in np.arange(np.ceil(LO / 1000) * 1000, HI + 1, 1000):
            img.blit(font.render(f"{fq / 1000:.0f}k", True, (0, 0, 0)), (22, y0 + 12 + (1 - (fq - LO) / (HI - LO)) * (Hh - 22)))
        n = int(TW * SR); mid = y0 + Hh / 2 + 8
        pygame.draw.line(img, (210, 210, 210), (W + 65, mid), (2 * W + 65, mid))
        pygame.draw.aalines(img, col, False, [(float(W + 65 + k * W / n), float(mid - B[i][k] * (Hh / 2 - 16) / pk)) for k in range(n)])
        img.blit(font.render(f"{nm}  band waveform, 0-{TW * 1000:.0f} ms", True, (180, 0, 0)), (W + 69, y0 + 2))
    env = [np.sqrt(np.convolve(b ** 2, np.ones(144) / 144, "same")) for b in B]; e0 = max(e.max() for e in env)   # 3 ms
    for c in (0, 1):                                  # band level, REAL and NPU overlaid
        x0, y0, ww, hh = 50 + c * (W + 15), 4 * Hh + 24, W, 280; n = int(.12 * SR)
        img.blit(font.render(f"band level dB, 0-120 ms, {'left' if c == 0 else 'right'}  (grey/black REAL, colour NPU)", True, (180, 0, 0)), (x0 + 4, y0 - 20))
        for g in range(0, 51, 10):
            yy = y0 + g / 50 * hh; pygame.draw.line(img, (225, 225, 225), (x0, yy), (x0 + ww, yy)); img.blit(font.render(f"-{g}", True, (150, 150, 150)), (x0 + ww - 34, yy))
        for i in (2 * c, 2 * c + 1):
            pygame.draw.lines(img, rows[i][2], False, [(float(x0 + k * ww / n), float(y0 + min(-20 * np.log10(env[i][k] / e0 + 1e-9), 50) / 50 * hh)) for k in range(0, n, 24)], 2)
    pygame.image.save(img, os.path.join(HERE, f"band_{name.replace('#', 's')}.png"))
    for lo, hi in ((1000, 1500), (1500, 2000), (2000, 3000), (3000, 4000)):
        for i, (nm, x, _) in enumerate(rows):
            b = bp(x, lo, hi); print(f"{lo}-{hi} {nm} dB per 4 ms:", " ".join("%4.0f" % (10 * np.log10((b[k:k + 192] ** 2).mean() + 1e-14)) for k in range(0, 13 * 192, 192)))
    print("tE0 (dB), carrier Hz of the FM/noise pairs:")
    p = fp.note_params(M, VEL, np.random.default_rng(1), s.data)
    for j in range(fp.CB): print("  pair", j, "noise" if p["tN"][j] else "FM", "%.0f Hz  %.0f dB  decay %.0f/s  index %.1f" % (p["tfc"][j] * SR, 20 * np.log10(p["tE0"][j] * fp.MASTER + 1e-9), p["tEds"][j][0] * SR, p["tI0"][j]))
    print("sine ops up to %.0f Hz; onset window ms" % (p["fc"].max() * SR), [round(v * 1e3, 1) for v in p["atk"]])


if __name__ == "__main__":
    main()
