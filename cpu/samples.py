"""Fetches the piano recordings for the REAL mode from their own repository, when the player asks for it.
samples.json pins the version and lists every file with its size and git blob hash; nothing unchecked is kept."""
import hashlib, json, os, queue, threading, urllib.parse, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
CREDIT = "Salamander Grand Piano V3 / Alexander Holm（CC BY 3.0）"
SOURCE = """These recordings are from the Salamander Grand Piano V3 (Yamaha C5) by Alexander Holm.
Source:  https://github.com/sfzinstruments/SalamanderGrandPiano (original: https://archive.org/details/SalamanderGrandPianoV3)
License: Creative Commons Attribution 3.0 Unported, https://creativecommons.org/licenses/by/3.0/
The files are unchanged; 120 of them (30 notes, 4 of the 16 velocity layers) are used.
"""


class Samples:
    credit = CREDIT

    def __init__(self, done=lambda: None, folder=os.path.join(os.path.dirname(HERE), "samples", "salamander")):
        d = json.load(open(os.path.join(HERE, "samples.json"))); self.base, self.files = d["base"], d["files"]
        self.dir, self.done = folder, done; self.total = sum(f[1] for f in self.files); self.got = 0
        self.busy = False; self.error = ""; self._stop = threading.Event(); self.ready = not self.missing()

    def missing(self):
        size = lambda n: os.path.getsize(p) if os.path.exists(p := os.path.join(self.dir, n)) else -1
        return [f for f in self.files if size(f[0]) != f[1]]

    def toggle(self):
        """Start, or stop: finished files stay, so the next start goes on from there."""
        if self.ready: return
        if self.busy: self._stop.set(); return
        self.busy = True; self.error = ""; self._stop.clear(); threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, "SOURCE.txt"), "w", encoding="utf-8") as f: f.write(SOURCE)
            todo = queue.Queue(); left = self.missing(); self.got = self.total - sum(f[1] for f in left); lock = threading.Lock()
            for f in left: todo.put(f)

            def work():
                while not self._stop.is_set():
                    try: name, size, sha = todo.get_nowait()
                    except queue.Empty: return
                    part = os.path.join(self.dir, name + ".part"); n = 0
                    try:
                        h = hashlib.sha1(b"blob %d\0" % size)
                        with urllib.request.urlopen(self.base + urllib.parse.quote(name), timeout=20) as r, open(part, "wb") as o:
                            while (b := r.read(1 << 17)) and n <= size:
                                if self._stop.is_set(): break
                                o.write(b); h.update(b); n += len(b)
                                with lock: self.got += len(b)
                        if self._stop.is_set(): raise InterruptedError
                        if n != size or h.hexdigest() != sha: raise ValueError("ファイルの中身が一致しません")
                        os.replace(part, os.path.join(self.dir, name))
                    except Exception as e:
                        with lock: self.got -= n
                        if os.path.exists(part): os.remove(part)
                        if not isinstance(e, InterruptedError):
                            self.error = str(e) if isinstance(e, ValueError) else "配布元につながりません"
                            print("recordings:", name, repr(e), flush=True); self._stop.set()

            ts = [threading.Thread(target=work, daemon=True) for _ in range(4)]
            for t in ts: t.start()
            for t in ts: t.join()
            if not self.missing(): self.ready = True; self.done()
        except OSError as e: self.error = "保存できません"; print("recordings:", repr(e), flush=True)
        finally: self.busy = False
