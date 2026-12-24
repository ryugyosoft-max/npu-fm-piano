"""Starts the piano: all FM on the NPU, or the same on the CPU where there is no usable Intel NPU.
  python launch.py           play
  python launch.py --check   say which one it would be
  python launch.py --icon F  write the window's icon to F (.ico)"""
import ctypes, importlib.util, os, struct, sys, traceback
ROOT = os.path.dirname(os.path.abspath(__file__))


def load(kind):
    s = importlib.util.spec_from_file_location(kind + "_piano", os.path.join(ROOT, kind, "piano.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def has_npu():
    try:
        import openvino as ov
        return "NPU" in ov.Core().available_devices
    except Exception:
        return False


def save_icon(path):
    import io, pygame as pg
    sys.path.insert(0, os.path.join(ROOT, "cpu")); import ui
    pg.init(); npu = has_npu(); png = []
    for n in (16, 24, 32, 48, 64, 128, 256):
        b = io.BytesIO(); pg.image.save(ui.icon("NPU" if npu else "FM", (150, 170, 255) if npu else (255, 120, 160), n), b, "x.png"); png.append((n, b.getvalue()))
    off = 6 + 16 * len(png); head = struct.pack("<3H", 0, 1, len(png))
    for n, d in png: head += struct.pack("<4B2H2I", n % 256, n % 256, 0, 0, 1, 32, len(d), off); off += len(d)
    with open(path, "wb") as f: f.write(head + b"".join(d for _, d in png))


def main():
    if "--check" in sys.argv: print("NPU" if has_npu() else "FM"); return
    if "--icon" in sys.argv: save_icon(sys.argv[sys.argv.index("--icon") + 1]); return
    if sys.stdout is None:                                  # pythonw: keep the messages for when something goes wrong
        sys.stdout = sys.stderr = open(os.path.join(ROOT, "piano.log"), "w", encoding="utf-8", buffering=1)
    say = lambda s: ctypes.windll.user32.MessageBoxW(None, s, "NPU PIANO", 0x30)
    ctypes.windll.kernel32.CreateMutexW(None, False, "npu_fm_piano_player")          # held until the process ends
    if ctypes.windll.kernel32.GetLastError() == 183: say("ピアノはもう起動しています。"); return
    try:
        m = None
        if has_npu():
            m = load("npu")
            try: first = m.engine()
            except Exception: traceback.print_exc(); m = None     # an NPU that cannot take this model
        if m is None: m = load("fm"); first = m.engine()
        m.mp.play(first)
    except (Exception, SystemExit) as e:
        traceback.print_exc(); say(f"起動できませんでした。\n\n{e}\n\n詳しい記録: {os.path.join(ROOT, 'piano.log')}")


if __name__ == "__main__": main()
