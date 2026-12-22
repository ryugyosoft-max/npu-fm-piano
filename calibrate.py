"""Level calibration: per sampled note, the gain (dB) that makes the FM voice as loud as the real
stereo recording over the first second.   python calibrate.py -> calib.json"""
import json, os
import numpy as np, soundfile as sf
import fmpiano as fp

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"C": 0, "D#": 3, "F#": 6, "A": 9}
SR, DUR = fp.SR, 1.0


def hf_power(z):
    """Power above 3 kHz from 1 to 5 ms after the strike (the 'click' region), both channels."""
    X = np.fft.rfft(np.concatenate([np.zeros((2, 2048)), z[:, :4800]], 1)); f = np.fft.rfftfreq(2048 + 4800, 1 / SR)
    X[:, f < 3000] = 0
    return (np.fft.irfft(X, 2048 + 4800)[:, 2048 + 48:2048 + 240] ** 2).mean()


def main():
    s = fp.Synth("NPU"); s.rev.wet = 0.0
    s.data.cal = np.zeros(len(s.data.notes))
    out, click = {}, {}
    s.data.clk = np.zeros((len(s.data.notes), 4))
    for i, m in enumerate(s.data.notes.astype(int)):
        nm = [k for k, v in NAMES.items() if v == m % 12][0] + str(m // 12 - 1)
        g = []
        for lay in (8, 12, 16):
            x, _ = sf.read(os.path.join(HERE, "samples", "salamander", f"{nm}v{lay}.flac"))
            mono = np.abs(x).max(1); on = max(0, int(np.argmax(mono > 0.05 * mono.max())) - 48)
            x = x[on:on + int(DUR * SR)]
            s.reset(); s.note_on(int(m), lay / 16)
            y = np.concatenate([s.render() for _ in range(int(DUR * SR / fp.N))], 1) / fp.MASTER
            g.append(10 * np.log10((x ** 2).mean() / ((y ** 2).mean() + 1e-12)))
        out[int(m)] = float(np.median(g)); s.data.cal[i] = out[int(m)]
        # click: P(gain) = P0 + gain^2 * P1; solve for the recording's power (mean of 4 strikes: noise)
        c = []
        for lay in (4, 8, 12, 16):
            x, _ = sf.read(os.path.join(HERE, "samples", "salamander", f"{nm}v{lay}.flac"), frames=SR)
            mono = np.abs(x).max(1); on = max(0, int(np.argmax(mono > 0.05 * mono.max())) - 48)
            target = hf_power(x[on:].T)
            p = []
            for db in (-80.0, 0.0):
                s.data.clk[i] = db; q = []
                for _ in range(4):
                    s.reset(); s.note_on(int(m), lay / 16)
                    q.append(hf_power(np.concatenate([s.render() for _ in range(20)], 1) / fp.MASTER))
                p.append(np.mean(q))
            c.append(10 * np.log10(np.clip((target - p[0]) / max(p[1] - p[0], 1e-15), 1e-3, 10)))
        click[int(m)] = [float(v) for v in c]; s.data.clk[i] = c
        print(nm, "level", " ".join(f"{v:+5.1f}" for v in g), "  click", " ".join(f"{v:+5.1f}" for v in c))
    json.dump({**out, "click": click}, open(os.path.join(HERE, "calib.json"), "w"))


if __name__ == "__main__":
    main()
