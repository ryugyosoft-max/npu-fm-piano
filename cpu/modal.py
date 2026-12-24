"""Decompose a recorded piano note into damped oscillations (modes), both microphones at once:
    x_c[n] = Re sum_k  a_ck * p_k^n ,   p_k = exp((-d_k + 2 pi i f_k) / SR),   c = L, R
Poles are found by subspace estimation (ESPRIT) on what is still unexplained, from the longest time
scale to the shortest; after every pass all amplitudes are solved again together (least squares).
A mode pair a few tenths of a Hz apart is the beating of two strings; short modes shape the strike."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math, sys
import numpy as np
SR = 48000
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def load(name, layer, dur):
    """The recording, cut exactly like the REAL engine cuts it (1 ms before the first sound)."""
    import soundfile as sf
    x, _ = sf.read(os.path.join(ROOT, "samples", "salamander", f"{name}v{layer}.flac"), frames=int((dur + 1) * SR), always_2d=True)
    mx = np.abs(x).max(1); on = max(0, int(np.argmax(mx > 0.05 * mx[:9 * SR].max())) - 48)
    return x[on:on + int(dur * SR)].T.copy()


def esprit(Y, order, fs, tol=1e-3):
    """Poles (per sample) of Y [channels, n], complex or real, sharing the same modes."""
    n = Y.shape[1]; m = n // 2 if n < 700 else 350
    H = np.concatenate([np.lib.stride_tricks.sliding_window_view(y, m) for y in Y], 0).T      # [m, snapshots]
    w, U = np.linalg.eigh(H @ H.conj().T)
    r = min(order, int((w > w[-1] * tol ** 2).sum()), m - 2)
    if r < 1:
        return np.zeros(0, complex)
    U = U[:, -r:]
    return np.linalg.eigvals(np.linalg.lstsq(U[:-1], U[1:], rcond=None)[0])


def powsum(lz, N):
    """sum_{n<N} exp(lz n), stable near lz = 0."""
    small = np.abs(lz) < 1e-9
    d = np.where(small, 1, -np.expm1(lz)); return np.where(small, N, -np.expm1(lz * N) / d)


def basis_dot(s, x, block=4096):
    """sum_n x_c[n] conj(exp(s_k n)): [channels, modes]"""
    e = np.exp(np.conj(s)[:, None] * np.arange(block)); out = np.zeros((len(x), len(s)), complex)
    for i in range(0, x.shape[1], block):
        seg = x[:, i:i + block]; out += (seg @ e[:, :seg.shape[1]].T) * np.exp(np.conj(s) * i)
    return out


def solve(s, x, ridge=1e-7):
    """Least-squares complex amplitudes of all modes for a real signal (closed-form Gram matrix)."""
    N = x.shape[1]; K = len(s)
    G = powsum(np.conj(s)[:, None] + s[None], N); Gc = powsum(np.conj(s)[:, None] + np.conj(s)[None], N)
    b = basis_dot(s, x)                                   # minimise |x - Re(E a)|^2, Re(Ea) = (Ea + conj)/2
    A = np.block([[(G.real + Gc.real), -(G.imag - Gc.imag)], [(G.imag + Gc.imag), (G.real - Gc.real)]]) / 2
    r = np.concatenate([b.real, b.imag], 1).T
    sc = 1 / np.sqrt(np.maximum(np.diag(A), 1e-12)); A = A * sc[:, None] * sc[None]
    z = np.linalg.solve(A + ridge * np.eye(2 * K), r * sc[:, None]) * sc[:, None]
    return (z[:K] + 1j * z[K:]).T                         # [channels, modes]


def synth(s, a, N, block=4096):
    e = np.exp(s[:, None] * np.arange(block)); out = np.zeros((len(a), N))
    for i in range(0, N, block):
        n = min(block, N - i); out[:, i:i + n] = ((a * np.exp(s * i)) @ e[:, :n]).real
    return out


def band_poles(x, t0, T, lo, hi, order, tol):
    """ESPRIT inside [lo, hi] Hz on x[t0:t0+T], decimated."""
    i0, n = int(t0 * SR), int(T * SR); seg = x[:, i0:i0 + n]; n = seg.shape[1]
    bw = hi - lo; fc = (lo + hi) / 2; q = max(1, int(SR / (bw * 1.6)))
    f = np.fft.fftfreq(n * 2, 1 / SR); X = np.fft.fft(seg, n * 2)                 # zero padded
    g = np.clip((bw * 0.72 - np.abs(f - fc)) / (bw * 0.22), 0, 1); g = g * g * (3 - 2 * g)
    y = np.fft.ifft(X * g)[:, :n] * np.exp(-2j * np.pi * fc * np.arange(n) / SR)
    edge = int(1.6 / bw * SR); y = y[:, edge:n - edge:q]
    if y.shape[1] < 12:
        return np.zeros(0, complex)
    p = esprit(y, order, SR / q, tol); p = p[np.abs(p) > 1e-6]
    s = np.log(p) / q + 2j * np.pi * fc / SR; fr = s.imag * SR / 2 / np.pi
    return s[(fr >= lo) & (fr < hi)]


def clean(s, dmin, dmax):
    d = -s.real * SR; f = s.imag * SR / 2 / np.pi
    s = s[(d > -2) & (d < dmax) & (f > 18) & (f < 20000)]
    return np.minimum(s.real, -dmin / SR) + 1j * s.imag


def depth(x, y, a=0, b=None):
    a, b = int(a * SR), None if b is None else int(b * SR)
    return 10 * math.log10((x[:, a:b] ** 2).sum() / max(((x - y)[:, a:b] ** 2).sum(), 1e-20))


def ceiling(x, noise, a, b):
    """Null depth at which only the recording's own background noise would remain."""
    a, b = int(a * SR), int(b * SR)
    return 10 * math.log10(max((x[:, a:b] ** 2).mean() / noise, 1e-9))


SPANS = ((0, .01), (.01, .05), (.05, .5), (.5, 3))


def psd(z, f_out):
    """Power density (both channels summed) of z, interpolated on f_out (1/3-octave-ish smoothing)."""
    n = 8192; w = np.hanning(n); P = 0; c = 0
    for i in range(0, z.shape[1] - n + 1, n // 2):
        P = P + (np.abs(np.fft.rfft(z[:, i:i + n] * w, axis=1)) ** 2).sum(0); c += 1
    P = P / (c * (w ** 2).sum() * SR / 2); f = np.fft.rfftfreq(n, 1 / SR)
    P = np.array([np.median(P[max(0, int(k / 1.12)):int(k * 1.12) + 3]) for k in range(len(f))])
    return np.interp(f_out, f, P)


def bandpower(z, lo, hi):
    n = z.shape[1]; w = np.hanning(n); f = np.fft.rfftfreq(n, 1 / SR)
    C = np.concatenate([[0], np.cumsum((np.abs(np.fft.rfft(z * w, axis=1)) ** 2).sum(0))]) * 2 / (n * (w ** 2).sum())
    return C[np.searchsorted(f, hi)] - C[np.searchsorted(f, lo)]


def fit(x, f0, tail, verbose=False):
    """x [2, n]: the note from the strike on; tail: the end of the recording (its background noise)."""
    N = x.shape[1]; s = np.zeros(0, complex); y = np.zeros_like(x); a = None
    def add(new, tag):
        nonlocal s, y, a
        s = np.concatenate([s, new]); a = solve(s, x); y = synth(s, a, N)
        if verbose: print(f"  {tag:14s} modes {len(s):4d}  null dB " + "  ".join(f"{u}-{v}s {depth(x, y, u, v):5.1f}" for u, v in SPANS))
    # bands hold one partial each in the bass; in the treble the band between two partials is split
    # further, so that board modes, longitudinal and duplex strings get their own estimates
    k = max(1, round(f0 / 160)); bw = max(f0 / k, 60.0)
    fast = min(1.0, (f0 / 262) ** -0.5)                       # treble decays faster: shorter windows
    for t0, T, order, most, tol, dmax in ((0.05, 6.0, 6, 6, 1e-2, 60), (0.03, 1.6, 6, 8, 1e-2, 150), (0.02, 0.45, 6, 20, 1e-2, 400),
                                          (0.02, 0.45, 4, 16, 1e-2, 400), (0.008, 0.15, 5, 14, 2e-2, 900)):
        r = x - y; new = []; los = np.arange(bw / 2, 14000, bw); edges = [(20.0, los[0])] + [(lo, lo + bw) for lo in los]
        T0, t00, skip = T, t0, 0.0
        for lo, hi in edges:
            if lo < skip - 1:
                continue
            q = 1.0 if hi < 0.75 * f0 else fast               # below the string's own sound: wood, slow
            T, t0 = max(T0 * q, 0.1), t00 * q; w = bw
            while w * T < 14: w *= 2                          # enough decimated samples per band
            if lo > 20: hi = lo + w
            skip = hi; seg = slice(int(t0 * SR), int((t0 + T) * SR)); ref = (x[:, seg] ** 2).mean() * 2
            # how much is left here, against the noise floor and against the whole sound
            left = bandpower(r[:, seg], lo, hi); snr = 10 * np.log10(left / max(bandpower(tail, lo, hi), 1e-16) + 1e-9)
            rel = 10 * np.log10(left / ref + 1e-12) + (6 if lo > 1500 else 0)          # the ear's best range
            if snr < 5 or rel < -75:
                continue
            o = int(np.clip(order * w / bw * (1 + (rel + 55) / 15), 2, most * max(1, w / bw)))
            new.append(band_poles(r, t0, T, lo, hi, o, tol))
        add(clean(np.concatenate(new or [np.zeros(0, complex)]), 0.05, dmax), f"bands {T0:.2f}s")
    for T, order in ((0.045, 110), (0.02, 90)):               # strike: full band, no filtering
        r = (x - y)[:, :int(T * SR)]; r = np.concatenate([r[:, :1], r[:, 1:] - 0.9 * r[:, :-1]], 1)
        p = esprit(r, order, SR, 1e-4); p = p[(p.imag > 0) & (np.abs(p) > .5)]
        add(clean(np.log(p), 5, 3000), f"strike {T * 1e3:.0f}ms")
    # drop what only describes the background: weak modes, and the recording's mains hum
    f, d = s.imag * SR / 2 / np.pi, -s.real * SR
    E = (np.abs(a) ** 2).sum(0) / (4 * d); hum = (np.abs(f - 50 * np.round(f / 50)) < 0.7) & (f > 40) & (f < 460) & (d < 0.3)
    hum &= (np.abs(a) ** 2).sum(0) / 2 * np.exp(-2 * d * N / SR) < 4 * np.array([bandpower(tail, q - 2, q + 2) for q in f])
    keep = (E > 2.0 * psd(tail, f)) & ~hum
    s = s[keep]; add(np.zeros(0, complex), "pruned")
    return s, a, y


NOTES = {f"{n}{o}": 12 * (o + 1) + q for o in range(9) for n, q in (("C", 0), ("D#", 3), ("F#", 6), ("A", 9)) if 21 <= 12 * (o + 1) + q <= 108}


def f0_of(midi, layer):
    global _AN
    if "_AN" not in globals():
        import json; _AN = {(r["midi"], r["layer"]): r["f0"] for r in json.load(open(os.path.join(ROOT, "analysis.json")))}
    return _AN[midi, layer]


def fit_note(name, layer, dur=8.0, verbose=False):
    import soundfile as sf
    f0 = f0_of(NOTES[name], layer); n = sf.info(os.path.join(ROOT, "samples", "salamander", f"{name}v{layer}.flac")).duration
    full = load(name, layer, min(n, 40)); L = full.shape[1]
    x = full[:, :int(min(dur, L / SR - 0.6) * SR)]; tail = full[:, max(0, L - int(1.2 * SR)):L - int(.05 * SR)]
    s, a, y = fit(x, f0, tail, verbose)
    return s, a, y, x, tail


if __name__ == "__main__":
    import time
    for nm in sys.argv[1:] or ("C2", "C6", "A7", "C8"):
        t = time.time(); print(nm); s, a, y, x, tail = fit_note(nm, 12, verbose=True); nz = (tail ** 2).mean()
        print("  ceiling (noise)           null dB " + "  ".join(f"{u}-{v}s {ceiling(x, nz, u, v):5.1f}" for u, v in SPANS))
        print("  %.1f s, max |a| %.2f (peak %.2f)" % (time.time() - t, np.abs(a).max(), np.abs(x).max()))
