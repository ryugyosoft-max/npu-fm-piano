"""Turn a decomposed piano note into FM operators only: every carrier is phase-modulated.

    y(t) = Re sum_g sum_k  A_gk exp((-d_k + i w_k) t) * exp(i I sin(m_g t))        (= |A| e^-dt sin(w t + phi + I sin(m t)))

A carrier with index I spreads into sidebands w + n m with levels J_n(I). To make the sum come out as a
given sound x, demand that the carriers alone make x(t) exp(-i I sin(m t)): undoing the modulation first.
|exp(i..)| = 1, so an error made there stays exactly as small in the final sound. Each oscillation of x then
asks for carriers at w - n m (level J_n); with m = the spacing of the partials these requests fall on top of
each other, and a rank-revealing selection keeps only the carriers that are really needed.
Carriers are split into frequency groups (one modulator each), so a group can have its own m."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "cpu"))
import modal as M
import math
import numpy as np
SR = M.SR
INDEX = 1.0                         # modulation index, rad: 41 % of an operator's power is in its sidebands
NS = 4                              # sidebands considered on each side (J5(1) = -72 dB)


def bessel(I, n):
    t = (np.arange(4096) + .5) * 2 * np.pi / 4096
    return float(np.cos(n * t - I * np.sin(t)).mean())


SEG = (0, .03, .1, .3, .8, 1.6, 3, 8)       # s; the error is held to the loudness of each of these spans: what is left
                                            # of the sidebands is a comb of tones, heard as a rattle once the note is quiet


def gram(s, u, w):
    """<e^(s t), e^(u t)>, the spans of SEG weighted by w."""
    z = np.conj(s)[:, None] + u[None]; G = 0
    for c, a, b in zip(w, SEG[:-1], SEG[1:]):
        a, b = int(a * SR), int(b * SR); G = G + c * np.exp(z * a) * M.powsum(z, b - a)
    return G


def select(C, tol, kmax):
    """Pivoted Cholesky of a Gram matrix: columns until every other one is explained to sqrt(tol)."""
    d = C.diagonal().real.copy(); L = np.zeros((len(d), kmax), complex); piv = []
    for k in range(kmax):
        i = int(np.argmax(d))
        if d[i] < tol: break
        v = (C[:, i] - L[:, :k] @ L[i, :k].conj()) / math.sqrt(d[i]); L[:, k] = v; d = d - np.abs(v) ** 2; d[i] = -1; piv.append(i)
    return np.array(piv, int)


EDGES = [0.0] + [120 * 1.35 ** k for k in range(20)]       # frequency groups, Hz


def groups(f):
    return [np.where((f >= u) & (f < v))[0] for u, v in zip(EDGES[:-1], EDGES[1:]) if ((f >= u) & (f < v)).any()]


def convert(par, f0, B, err_db=-56, index=INDEX, common=False):
    """par [6, n] (f, d, l.re, l.im, r.re, r.im) -> list of (f_mod, index, f_centre, par of the carriers)"""
    f, d = par[0].astype(float), par[1].astype(float); s = (-d + 2j * np.pi * f) / SR
    a = np.stack([par[2] + 1j * par[3], par[4] + 1j * par[5]]).astype(complex)
    one = np.eye(len(SEG) - 1); E = np.array([float(np.einsum("ci,ij,cj->", a.conj(), gram(s, s, w), a).real) for w in one])
    P = E / np.diff(SEG); w = 1 / (np.maximum(P, P.max() * 1e-7) * np.diff(SEG))           # below -70 dB nothing has to be exact
    div = max(1, round(f0 / 65)); f0, B = f0 / div, B / div ** 2      # modulator near 65 Hz = the pitch divided by a whole number
    J = {n: bessel(index, n) for n in range(-NS, NS + 1)}; out = []
    pw = (np.abs(a) ** 2).sum(0) / (d + 5); fa = float((pw * f).sum() / pw.sum())       # centre of the energy
    for g in groups(f):
        p = np.abs(a[:, g]) ** 2; fc = float((p.sum(0) * f[g]).sum() / p.sum())
        q = max((fa if common else fc) / f0, 0.0)                              # partial number here: local spacing of the partials
        k2 = (math.sqrt(1 + 4 * B * q * q) - 1) / (2 * B) if B > 1e-9 else q * q
        fm = f0 * (1 + 2 * B * k2) / math.sqrt(1 + B * k2)
        n = np.repeat(np.arange(-NS, NS + 1), len(g)); kk = np.tile(g, 2 * NS + 1)
        sc = s[kk] - 2j * np.pi * n * fm / SR
        # exp(-iI sin) = sum_n J_n(I) exp(-i n m t)
        ac = a[:, kk] * np.array([J[i] for i in n]); lev = np.sqrt((np.abs(ac) ** 2).sum(0))
        G = gram(sc, sc, w); own = lev ** 2 * G.diagonal().real; tol = 10 ** (err_db / 10) / 40
        c = own > tol / 30; sc, ac, lev, G = sc[c], ac[:, c], lev[c], G[np.ix_(c, c)]
        i = select(G * lev[:, None] * lev[None], tol, len(sc))
        if not len(i): continue
        Gs = G[np.ix_(i, i)]; nrm = 1 / np.sqrt(Gs.diagonal().real)
        A = np.linalg.solve(Gs * nrm[:, None] * nrm[None] + 1e-9 * np.eye(len(i)), (G[i] @ ac.T) * nrm[:, None]) * nrm[:, None]
        z = sc[i]; o = np.argsort(-z.real)
        out.append((fm, index, fc, np.stack([z.imag * SR / 2 / np.pi, -z.real * SR, A[:, 0].real, A[:, 0].imag, A[:, 1].real, A[:, 1].imag])[:, o]))
    return out


def synth(ops, N):
    t = np.arange(N) / SR; y = np.zeros((2, N))
    for fm, I, _, p in ops:
        s = (-p[1] + 2j * np.pi * p[0]) / SR; a = np.stack([p[2] + 1j * p[3], p[4] + 1j * p[5]]); m = np.exp(1j * I * np.sin(2 * np.pi * fm * t))
        e = np.exp(s[:, None] * np.arange(4096))
        for i in range(0, N, 4096):
            n = min(4096, N - i); y[:, i:i + n] += (((a * np.exp(s * i)) @ e[:, :n]) * m[i:i + n]).real
    return y


def job(a):
    name, lay, one = a; import json
    m = M.NOTES[name]; r = next(q for q in json.load(open(os.path.join(ROOT, "analysis.json"))) if q["midi"] == m and q["layer"] == lay)
    par = np.load(os.path.join(ROOT, "cpu", "modes.npz"))[f"p{m}_{lay}"]; ops = convert(par, r["f0"], r["B"], common=one)
    x = M.load(name, lay, 1.5); N = x.shape[1]; s = (-par[1].astype(float) + 2j * np.pi * par[0]) / SR
    y0 = M.synth(s, np.stack([par[2] + 1j * par[3], par[4] + 1j * par[5]]).astype(complex), N)
    y, off = synth(ops, N), synth([(q[0], 0.0, *q[2:]) for q in ops], N); sp = ((0, .03), (0, .5))
    return name, lay, par.shape[1], ops, [M.depth(x, q, u, v) for q in (y0, y, off) for u, v in sp]


if __name__ == "__main__":                                 # all notes -> fm.npz;  --one: a single modulator per note -> fm_one.npz (NPU)
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    one = "--one" in sys.argv; FILE = os.path.join(HERE, "fm_one.npz" if one else "fm.npz"); out = {}; t = time.time(); D = []
    with ProcessPoolExecutor(14) as ex:
        for fu in as_completed([ex.submit(job, (n, l, one)) for l in (16, 12, 8, 4) for n in M.NOTES]):
            n, l, k, ops, d = fu.result(); key = f"{M.NOTES[n]}_{l}"; D.append(d)
            out["p" + key] = np.concatenate([q[3] for q in ops], 1).astype(np.float32)
            out["g" + key] = np.array([(q[0], q[1], q[2], q[3].shape[1]) for q in ops], np.float32)    # modulator Hz, index, centre Hz, carriers
            print(f"{n:4s}v{l:<2d} {k:4d} sines -> {out['p' + key].shape[1]:4d} FM carriers, {len(ops):2d} modulators | null 0-30 ms / 0-0.5 s: additive {d[0]:.1f} {d[1]:.1f}   FM {d[2]:.1f} {d[3]:.1f}   modulation off {d[4]:.1f} {d[5]:.1f}   {time.time() - t:.0f}s", flush=True)
    z = np.load(os.path.join(ROOT, "cpu", "modes.npz")); out.update({k: z[k] for k in z.files if k[0] == "l"})     # band levels (velocity)
    np.savez(FILE, **out); print("median", np.round(np.median(D, 0), 1), os.path.getsize(FILE) // 1024, "KB")
