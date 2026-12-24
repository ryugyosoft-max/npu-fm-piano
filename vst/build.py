"""Builds the VST3 plug-in:  python vst/build.py  (Rust, and the Python environment of the piano).
Packs the notes (fm/fm_one.npz) and the NPU's model into data/, which the plug-in carries inside itself."""
import json, os, shutil, struct, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); DATA = os.path.join(HERE, "data"); NAME = "NPU Piano.vst3"
sys.path.insert(0, ROOT)


def pack():
    """30 notes of (midi, f0), then for each of its 4 layers: 28 levels, n, banks, banks x 4, 6 x n. All 4 bytes, little endian."""
    z = np.load(os.path.join(ROOT, "fm", "fm_one.npz")); an = {(r["midi"], r["layer"]): r for r in json.load(open(os.path.join(ROOT, "analysis.json")))}
    notes = sorted({int(k[1:].split("_")[0]) for k in z.files if k[0] == "p"}); o = [struct.pack("<I", len(notes))]
    for m in notes:
        o.append(struct.pack("<iff", m, an[m, 12]["f0"], an[m, 12]["B"]))
        for l in (4, 8, 12, 16):
            p, g, v = (z[f"{k}{m}_{l}"].astype("<f4") for k in "pgl")
            assert v.shape == (28,) and p.shape[0] == 6 and g.shape[1] == 4 and int(g[:, 3].sum()) == p.shape[1]
            o += [v.tobytes(), struct.pack("<II", p.shape[1], len(g)), g.tobytes(), p.tobytes()]
    with open(os.path.join(DATA, "voices.bin"), "wb") as f: f.write(b"".join(o))


def model():
    import openvino as ov, launch
    ov.serialize(launch.load("npu").build(), os.path.join(DATA, "model.xml"), os.path.join(DATA, "model.bin"))


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True); pack(); model()
    subprocess.run(["cargo", "build", "--release"], cwd=HERE, check=True, env={**os.environ, "RUSTFLAGS": f"--remap-path-prefix={ROOT}=. --remap-path-prefix={os.path.expanduser('~')}=~"})
    to = os.path.join(HERE, NAME, "Contents", "x86_64-win"); os.makedirs(to, exist_ok=True)
    res = os.path.join(HERE, NAME, "Contents", "Resources"); os.makedirs(res, exist_ok=True)
    for f in ("LICENSE", "CREDITS.md"): shutil.copyfile(os.path.join(ROOT, f), os.path.join(res, f))      # they go where the plug-in goes
    shutil.copyfile(os.path.join(HERE, "target", "release", "npupiano.dll"), os.path.join(to, NAME)); print("built", os.path.join(to, NAME), os.path.getsize(os.path.join(to, NAME)))
