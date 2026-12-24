"""Decompose every recorded note and velocity layer -> modes.npz (16 processes).
  python cpu/fit_all.py [note ...]   (with names: refit only those, keep the rest)"""
import modal as M                       # first: limits BLAS threads before numpy loads
import os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
LAYERS = (4, 8, 12, 16)
BANDS = 30 * 2 ** (np.arange(29) / 3)   # third-octave edges, 30 Hz .. 19 kHz
OUT = os.path.join(M.HERE, "modes.npz")


def job(a):
    name, lay = a
    s, amp, y, x, tail = M.fit_note(name, lay)
    nz = (tail ** 2).mean(); h = x[:, :M.SR // 2]
    lev = np.array([10 * np.log10(M.bandpower(h, lo, hi) + 1e-16) for lo, hi in zip(BANDS[:-1], BANDS[1:])])
    f, d = s.imag * M.SR / 2 / np.pi, -s.real * M.SR
    o = np.argsort(d)
    par = np.stack([f, d, amp[0].real, amp[0].imag, amp[1].real, amp[1].imag])[:, o].astype(np.float32)
    return name, lay, par, lev, [M.depth(x, y, u, v) for u, v in M.SPANS], [M.ceiling(x, nz, u, v) for u, v in M.SPANS], float(np.abs(amp).max() / np.abs(x).max())


if __name__ == "__main__":
    names = sys.argv[1:] or list(M.NOTES); t = time.time()
    out = dict(np.load(OUT)) if sys.argv[1:] and os.path.exists(OUT) else {}
    with ProcessPoolExecutor(16) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, (n, l)) for l in LAYERS[::-1] for n in names])):
            n, l, par, lev, dep, cl, am = fu.result(); key = f"{M.NOTES[n]}_{l}"
            out["p" + key], out["l" + key], out["d" + key] = par, lev.astype(np.float32), np.array([dep, cl], np.float32)
            print(f"{k + 1:3d} {n:4s}v{l:<2d} modes {par.shape[1]:4d}  null dB " + " ".join(f"{q:5.1f}" for q in dep) + "   noise limit " + " ".join(f"{q:5.1f}" for q in cl) + f"   amp/peak {am:.1f}   {time.time() - t:.0f}s", flush=True)
    np.savez(OUT, **out); print("saved", OUT, os.path.getsize(OUT) // 1024, "KB")
