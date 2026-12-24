"""All-FM piano on the Intel NPU. Every carrier, its modulator, the FM and the mix are computed there.
  python npu/piano.py            play (Tab: NPU / CPU / REAL, 1: modulation x1 / off / x2, A: string resonance, Space: pedal)
  python npu/piano.py --bench    speed

An NPU cannot feed a result back into the next sample, and evaluating a sine per sample is slow there. But a decaying
sine over one block is a fixed table times its state at the block's start: exp(s (n0 + n)) = exp(s n) * exp(s n0).
So T tiles of K carriers become one matrix product [T, N, 2K] x [T, 2K, 4]; the table changes only at a strike."""
import ctypes as C, importlib.util, os, sys, time
from collections import deque
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
_s = importlib.util.spec_from_file_location("fmcpu", os.path.join(ROOT, "fm", "piano.py")); fc = importlib.util.module_from_spec(_s); _s.loader.exec_module(fc)
mp = fc.mp
T, K, N = 160, 256, 256                   # tiles x carriers per tile, samples per block (5.3 ms)
F16 = np.float16


def build(T=T, K=K):
    import openvino as ov, openvino.opset13 as op
    shp = dict(P=[T, 4, 2 * K], Q=[T, N, 2 * K], Cc=[T, N, 1], Cs=[T, N, 1], Sa=[T, 1, 1], Sb=[T, 1, 1], G=[T, 1, 1])
    p = {k: op.parameter(s, ov.Type.f16, name=k) for k, s in shp.items()}; f = {k: op.convert(v, "f32") for k, v in p.items()}
    c = lambda x: op.constant(np.float32(x)); i64 = lambda x: op.constant(np.array(x, np.int64))
    def poly(u, co):
        a = c(co[-1])
        for k in co[-2::-1]: a = op.add(op.multiply(a, u), c(k))
        return a
    y = op.matmul(f["Q"], f["P"], False, True)                              # carriers: L re, L im, R re, R im   [T, N, 4]
    x = op.add(op.multiply(f["Cc"], f["Sa"]), op.multiply(f["Cs"], f["Sb"]))   # index * sin(modulator)              [T, N, 1]
    t = np.linspace(-2.05, 2.05, 4001); fit = lambda z, w: np.linalg.lstsq(np.stack([w * t ** (2 * k) for k in range(6)], 1), z, rcond=None)[0]
    u = op.multiply(x, x); sn = op.multiply(x, poly(u, -fit(np.sin(t), t))); cs = poly(u, fit(np.cos(t), np.ones_like(t)))
    # Re(carriers * exp(i x)) = re cos x - im sin x = FM. Tiles are mixed before re and im are joined: a Gather or a
    # sum over the last axis makes the compiler leave the matrix units (11 ms instead of 0.9 ms).
    w = op.concat([op.multiply(q, f["G"]) for q in (cs, sn, cs, sn)], 2)
    z = op.reduce_sum(op.multiply(y, w), i64([0]), False)                    # [N, 4]
    return ov.Model([op.matmul(z, c([[1, 0], [1, 0], [0, 1], [0, 1]]), False, False)], list(p.values()))


class NPUPiano(fc.FMPiano):
    FILE = os.path.join(ROOT, "fm", "fm_one.npz"); device = "NPU"

    def __init__(self, block=N, device="NPU"):
        super().__init__(block); import openvino as ov; L = self.lib; P, I, D, S = C.c_void_p, C.c_int, C.c_double, C.c_size_t
        for name, res, *a in (("tiles_new", P, S, S, S), ("tiles_reset", None, P), ("tiles_note_on", None, P, I, D, D, D, P, S), ("tiles_release", None, P, I, D),
                              ("tiles_fill", D, P, C.c_uint, D, P, P, P, P, P, P, P), ("tiles_active", I, P, P, P, P), ("core_resonate", None, P, P, S)):
            f = getattr(L, name); f.restype = res; f.argtypes = a
        self.p = L.tiles_new(T, K, N); core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY", "NPU_TURBO": True} if device == "NPU" else {"INFERENCE_PRECISION_HINT": "f32"}
        cm = core.compile_model(build(), device, cfg); self.reqs = [cm.create_infer_request() for _ in range(2)]; self.ptr = []
        for q in self.reqs:
            v = [q.get_tensor(k).data for k in ("P", "Q", "Cc", "Cs", "Sa", "Sb", "G")]
            for x in v: x[:] = 0
            self.ptr.append([x.ctypes.data for x in v])
        self.fly = deque(); self.turn = 0; self.rest = np.zeros((2, 0), np.float32); self.stolen = 0; self.cpu_ms = 0.0

    def _start(self, i, m, vel):
        q, j, r, g = self.mix(m, vel); key = f"{q}_{mp.LAYERS[j]}"; p = self.data["p" + key]; b = self.data["g" + key]; n = b[:, 3].astype(int)
        gain = np.repeat(10 ** (np.interp(np.log2(np.maximum(b[:, 2], 20)), mp.BANDC, g) / 20) * mp.fp.MASTER, n)
        p = np.concatenate([p[:2] * r, p[2:] * gain, np.repeat(b[:, 2] * r, n)[None]]); p = np.ascontiguousarray(p[:, np.argsort(p[1])], np.float32)
        self.lib.tiles_note_on(self.p, i, self.f0[q] * r, float(b[0, 0]) * r, float(b[0, 1]), p.ctypes.data, p.shape[1])

    def release(self, i, rate):
        self.lib.tiles_release(self.p, i, rate)

    def next_depth(self):
        self.depth = {1.0: 0.0, 0.0: 2.0, 2.0: 1.0}[self.depth]

    def _block(self):
        """Two blocks are always under way: the NPU now and then answers 4 ms late, whatever the work."""
        t = time.perf_counter(); k = self.turn; self.turn ^= 1; q = self.reqs[k]
        g = self.lib.tiles_fill(self.p, k, self.depth, *self.ptr[k]); q.start_async(); self.fly.append((q, g)); dt = time.perf_counter() - t
        if len(self.fly) < 2: return np.zeros((2, N), np.float32)
        q, g = self.fly.popleft(); q.wait()
        t = time.perf_counter(); o = np.ascontiguousarray(q.get_output_tensor().data * g, np.float32)
        self.lib.core_resonate(self.h, o.ctypes.data, N)
        nv, st = C.c_int(), C.c_int(); a = self.lib.tiles_active(self.p, self._ids.ctypes.data, C.byref(nv), C.byref(st)); self.modes = nv.value; self.stolen = st.value
        on = set(self._ids[:a].tolist())
        if len(on) < len(self.live): self.live = {i: x for i, x in self.live.items() if i in on}
        dt += time.perf_counter() - t; self.load = 0.95 * self.load + 0.05 * dt * mp.SR / N; self.cpu_ms = dt * 1e3
        return mp.limit(o).T

    def render(self, n=None):
        n = n or self.block
        while self.rest.shape[1] < n: self.rest = np.concatenate([self.rest, self._block()], 1)
        o, self.rest = self.rest[:, :n], self.rest[:, n:]
        return o

    def reset(self):
        super().reset(); self.lib.tiles_reset(self.p)
        while self.fly: self.fly.popleft()[0].wait()
        self.rest = np.zeros((2, 0), np.float32)


def bench():
    s = NPUPiano(); s.render()
    for ch, tag in (([60], "1 note"), ([60, 64, 67], "chord"), (list(range(48, 72, 3)), "8 notes"), (list(range(36, 100, 4)), "16 notes")):
        s.reset(); s.set_sustain(True); t = time.perf_counter()
        for m in ch: s.note_on(m, 1.0)
        on = (time.perf_counter() - t) / len(ch) * 1e3; ts = []; cp = []; mx = 0
        for _ in range(400): t = time.perf_counter(); s.render(N); ts.append((time.perf_counter() - t) * 1e3); cp.append(s.cpu_ms); mx = max(mx, s.modes)
        print(f"{tag:9s} carriers {mx:6d} at the strike, {s.modes:5d} after 2 s, tiles given up {s.stolen} | block {N / mp.SR * 1e3:.2f} ms: mean {np.mean(ts):.2f}  p99 {np.percentile(ts, 99):.2f}  max {max(ts):.2f} | CPU share {np.median(cp):.2f}  max {max(cp):.2f} | note_on {on:.2f} ms")


def engine(): return "npu", NPUPiano(mp.N), "NPU  (all FM)", (150, 170, 255)


if __name__ == "__main__":
    if "--bench" in sys.argv: bench()
    else: mp.play(engine())
