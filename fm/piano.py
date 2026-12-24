"""FM piano: every operator is frequency-modulated (fm.npz, made by fmfit.py), played by the same Rust core.
  python fm/piano.py            play (Tab: FM / CPU / REAL, 1: modulation x1 / off / x2, A: string resonance, Space: pedal)
  python fm/piano.py --bench    speed"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cpu"))
import importlib.util
_s = importlib.util.spec_from_file_location("modalpiano", os.path.join(os.path.dirname(HERE), "cpu", "piano.py"))
mp = importlib.util.module_from_spec(_s); _s.loader.exec_module(mp)


class FMPiano(mp.Piano):
    FILE = os.path.join(HERE, "fm.npz"); depth = 1.0

    def _start(self, i, m, vel):
        q, j, r, g = self.mix(m, vel); key = f"{q}_{mp.LAYERS[j]}"; p = self.data["p" + key].copy(); b = self.data["g" + key].copy()
        # the sidebands of a group cancel each other: one gain for the whole group
        gain = 10 ** (np.interp(np.log2(np.maximum(b[:, 2], 20)), mp.BANDC, g) / 20) * mp.fp.MASTER
        p[2:] *= np.repeat(gain, b[:, 3].astype(int)); p[:2] *= r; b[:, 0] *= r; b[:, 2] *= r
        p = np.ascontiguousarray(p, np.float32); b = np.ascontiguousarray(b, np.float32)
        self.lib.core_note_on_fm(self.h, i, self.f0[q] * r, p.ctypes.data, p.shape[1], b.ctypes.data, len(b))

    def set_depth(self, d):
        self.depth = d; self.lib.core_mod_depth(self.h, d)

    def next_depth(self):
        self.set_depth({1.0: 0.0, 0.0: 2.0, 2.0: 1.0}[self.depth])


def engine(): return "fm", FMPiano(), "FM  (every operator modulated)", (255, 120, 160)


if __name__ == "__main__":
    if "--bench" in sys.argv: mp.bench(FMPiano())
    else: mp.play(engine())
