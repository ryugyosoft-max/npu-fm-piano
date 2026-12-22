"""A/B the NPU FM piano against the real Yamaha C5 samples.

  python compare.py   -> compare.wav (real, new, v1 for each note), compare.png, distance table
Distance = mean |dB difference| of 1/3-octave band envelopes over the first 3 s, per stereo channel
(level-aligned with one common offset, so left/right balance errors count).
"""
import math, os, sys, wave
import numpy as np, soundfile as sf
import fmpiano as fp
import fmpiano_v1 as fp1

HERE = os.path.dirname(os.path.abspath(__file__))
SR = fp.SR
DUR = 3.0
TESTS = ["A0v12", "C2v8", "C2v16", "F#3v12", "C4v4", "C4v12", "C4v16", "A4v8", "D#5v16", "C6v12", "C7v8"]
NAMES = {"C": 0, "D#": 3, "F#": 6, "A": 9}


def midi_of(name):
    n, o = name[:-1], int(name[-1])
    return 12 * (o + 1) + NAMES[n]


def real(test):
    x, _ = sf.read(os.path.join(HERE, "samples", "salamander", test + ".flac"))
    m = x.mean(1)
    on = max(0, int(np.argmax(np.abs(m) > 0.05 * np.abs(m).max())) - 48)
    return x[on:on + int(DUR * SR)]                    # stereo [n, 2]


def synth_note(s, midi, vel):
    s.reset()
    s.note_on(midi, vel)
    out = [s.render() for _ in range(int(DUR * SR / fp.N))]
    y = np.concatenate(out, 1).T                       # stereo [n, 2]
    m = y.mean(1)
    on = max(0, int(np.argmax(np.abs(m) > 0.05 * np.abs(m).max())) - 48)
    y = y[on:]
    return np.pad(y, ((0, int(DUR * SR) - len(y)), (0, 0)))


def bands(x):
    nf, hop = 4096, 1200
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, nf)), nf)[::hop]
    P = np.abs(np.fft.rfft(fr * np.hanning(nf), axis=1)) ** 2
    f = np.fft.rfftfreq(nf, 1 / SR)
    edges = 25 * 2 ** (np.arange(0, 30) / 3)
    B = np.stack([P[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in zip(edges[:-1], edges[1:])], 1)
    return 10 * np.log10(B + 1e-12)


def distance(ref, y):
    """Each stereo channel is scored on its own (one common level offset), then averaged."""
    off = 10 * np.log10((ref ** 2).sum() / ((y ** 2).sum() + 1e-12))   # level-align by total energy
    ds = []
    for c in (0, 1):
        R, Y = bands(ref[:, c]), bands(y[:, c])
        m = R > R.max() - 50                    # only where the real piano has energy
        ds.append(np.abs(R - Y - off)[m].mean())
    return float(np.mean(ds)), off


def spec_img(x):
    nf, hop = 4096, 256
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, nf)), nf)[::hop]
    db = 20 * np.log10(np.abs(np.fft.rfft(fr * np.hanning(nf), axis=1)) + 1e-9)
    f = np.fft.rfftfreq(nf, 1 / SR)
    idx = np.searchsorted(f, np.geomspace(25, 16000, 300))
    return np.clip((db[:, idx] - db.max() + 80) / 80, 0, 1)


def main():
    new = fp.Synth("NPU"); old = fp1.Synth("NPU")
    for s in (new, old):
        s.rev.wet = 0.0
    gap = np.zeros((int(0.4 * SR), 2))
    clips, imgs = [], []
    print(f"{'note':8s} {'new':>6s} {'v1':>6s}   (mean |dB| error of band envelopes, lower = closer)")
    tot = [0, 0]
    for t in TESTS:
        midi, vel = midi_of(t.split("v")[0]), int(t.split("v")[1]) / 16
        r = real(t)
        a = synth_note(new, midi, vel)
        b = synth_note(old, midi, vel)
        da, oa = distance(r, a); db, ob = distance(r, b)
        tot[0] += da; tot[1] += db
        print(f"{t:8s} {da:6.2f} {db:6.2f}   level offset new {oa:+5.1f} dB  v1 {ob:+5.1f} dB")
        g = lambda y, off: y * 10 ** (off / 20)
        for y in (r, g(a, oa), g(b, ob)):
            clips += [y, gap]
        imgs.append([spec_img(r.mean(1)), spec_img(g(a, oa).mean(1)), spec_img(g(b, ob).mean(1))])
    print(f"{'mean':8s} {tot[0] / len(TESTS):6.2f} {tot[1] / len(TESTS):6.2f}")

    y = np.concatenate(clips); y = y / np.abs(y).max() * 0.9
    with wave.open(os.path.join(HERE, "compare.wav"), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((y * 32767).astype(np.int16).tobytes())

    import pygame
    pygame.init()
    cw, ch, pad = 260, 150, 6
    surf = pygame.Surface((3 * (cw + pad) + 90, len(TESTS) * (ch + pad) + 30)); surf.fill((15, 15, 20))
    font = pygame.font.SysFont("consolas", 14)
    for c, lab in enumerate(["Yamaha C5 (real)", "NPU FM (measured)", "NPU FM v1"]):
        surf.blit(font.render(lab, True, (230, 230, 230)), (90 + c * (cw + pad), 8))
    for r_, (t, row) in enumerate(zip(TESTS, imgs)):
        surf.blit(font.render(t, True, (230, 230, 230)), (8, 30 + r_ * (ch + pad) + ch // 2))
        for c, im in enumerate(row):
            rgb = (np.stack([im ** 0.7, im ** 1.5, im ** 3], -1) * 255).astype(np.uint8)[:, ::-1]
            s = pygame.transform.smoothscale(pygame.surfarray.make_surface(rgb), (cw, ch))
            surf.blit(s, (90 + c * (cw + pad), 30 + r_ * (ch + pad)))
    pygame.image.save(surf, os.path.join(HERE, "compare.png"))
    print("wrote compare.wav, compare.png")


if __name__ == "__main__":
    main()
