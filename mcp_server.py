"""MCP server of the piano: an AI plays it, in the open window (which it starts if need be) or into a WAV file.
  venv\\Scripts\\python.exe mcp_server.py       over stdin / stdout; how to connect a client: README.md
Speaks protocol 2026-07-28 (no handshake) and the earlier ones (initialize). Nothing but the standard library is
needed for the protocol; no port is opened."""
import json, os, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, "cpu"))
import remote
# The protocol gets private copies of stdin and stdout. Nothing a library prints can get into it, and Windows would hang a
# DLL that looks at stdin while it loads (numpy's do) as long as this program waits for the next message there.
IN, OUT = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open(os.devnull, os.O_RDONLY), 0); os.dup2(2, 1); sys.stdout = sys.stderr
INFO = {"name": "npu-fm-piano", "title": "NPU PIANO", "version": "1.0.0"}
NEW = "2026-07-28"; OLD = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"); META = "io.modelcontextprotocol/"
HELP = ("A piano (Yamaha C5 rebuilt from about 2,400 FM operators per note, computed on the Intel NPU). play_notes sounds on the "
        "user's speakers, in a window that shows the keys. Write music with both hands, varied velocity and pedal; for a long piece "
        "send several parts with when=\"after\".")
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAX_NOTES, MAX_SEC = 20000, 1800

_num = lambda d, **k: {"type": "number", "description": d, **k}
SONG = {
    "notes": {"type": "array", "minItems": 1, "description": "Notes in any order.", "items": {"type": "object", "additionalProperties": False, "required": ["note", "start", "duration"], "properties": {
        "note": {"type": ["string", "integer"], "description": 'Name with octave ("C4" is middle C, "F#3", "Bb5"), several separated by spaces for a chord ("C4 E4 G4"), or a MIDI number. A0 to C8.'},
        "start": _num("Beat at which it starts, from 0.", minimum=0), "duration": _num("Beats the key is held.", exclusiveMinimum=0),
        "velocity": _num("0.05 (very soft) to 1 (hardest), default 0.6. It changes the timbre as well as the loudness.", minimum=0.05, maximum=1)}}},
    "bpm": _num("Beats per minute, default 120.", minimum=10, maximum=600),
    "pedal": {"type": "array", "description": "Sustain pedal, e.g. lifted and pressed again at each change of harmony.", "items": {"type": "object", "additionalProperties": False, "required": ["start", "end"], "properties": {
        "start": _num("Beat at which it goes down.", minimum=0), "end": _num("Beat at which it comes up.", exclusiveMinimum=0)}}}}
_obj = lambda p, *req: {"type": "object", "properties": p, "required": list(req), "additionalProperties": False}
_hint = lambda ro, idem: {"readOnlyHint": ro, "destructiveHint": False, "idempotentHint": idem, "openWorldHint": False}
TOOLS = [
    {"name": "play_notes", "title": "Play the piano", "description": "Play notes on the user's speakers and show them on the piano window (opened if it is closed). Returns at once with the length; the music goes on.",
     "inputSchema": _obj({**SONG, "when": {"type": "string", "enum": ["now", "after"], "description": '"now" (default) replaces what is being played, "after" adds this to its end.'}}, "notes"), "annotations": _hint(False, False)},
    {"name": "stop", "title": "Stop playing", "description": "Stop the music started by play_notes. What the user plays is not touched.", "inputSchema": _obj({}), "annotations": _hint(False, True)},
    {"name": "set_sound", "title": "Change the sound", "description": "Change the piano window's settings; those left out stay as they are.",
     "inputSchema": _obj({"engine": {"type": "string", "enum": ["npu", "fm", "cpu", "real"], "description": "npu: all FM on the NPU; fm: the same on the CPU (only where there is no NPU); cpu: sums of damped oscillations; real: the recordings (only if the user has downloaded them)."},
                          "modulation": {"type": "number", "enum": [0, 1, 2], "description": "FM depth: 1 is the piano, 0 the carriers alone, 2 too much."},
                          "resonance": {"type": "boolean", "description": "Sympathetic strings while the pedal is down."}}), "annotations": _hint(False, True)},
    {"name": "status", "title": "Look at the piano", "description": "Whether the window is open, what is playing and the settings. Does not open the window.", "inputSchema": _obj({}), "annotations": _hint(True, True)},
    {"name": "save_wav", "title": "Save as WAV", "description": "Compute the same kind of score into a new 48 kHz stereo 24-bit WAV file, without playing it. Never overwrites a file.",
     "inputSchema": _obj({**SONG, "path": {"type": "string", "description": "Absolute path of the new .wav file, in an existing folder."},
                          "engine": {"type": "string", "enum": ["auto", "npu", "fm", "cpu"], "description": "auto (default): npu, or fm without an NPU."}}, "notes", "path"), "annotations": _hint(False, False)}]


class Bad(Exception): pass


# ---------------------------------------------------------------------- the score
def midi(s):
    if isinstance(s, int) and not isinstance(s, bool): m = s
    else:
        t = str(s).strip().replace("♯", "#").replace("♭", "b"); i = 1
        try:
            m = STEP[t[0].upper()]
            while t[i] in "#b": m += 1 if t[i] == "#" else -1; i += 1
            m += 12 * (int(t[i:]) + 1)
        except (KeyError, IndexError, ValueError): raise Bad(f"not a note name: {s!r} (write C4, F#3, Bb5 ...)")
    if not 21 <= m <= 108: raise Bad(f"{s} is not on the piano (A0 to C8, MIDI 21 to 108)")
    return m


def number(d, k, lo, hi, default=None):
    v = d.get(k, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise Bad(f"{k} must be a number from {lo:g} to {hi:g}, got {v!r}")
    return float(v)


def score(a):
    """(events, seconds, number of notes) from the arguments of play_notes / save_wav."""
    beat = 60 / number(a, "bpm", 10, 600, 120); keys = {}; ev = []; end = 0.0
    if not isinstance(a.get("notes"), list) or not a["notes"]: raise Bad("notes must be a list with at least one note")
    if not isinstance(a.get("pedal", []), list) or not all(isinstance(n, dict) for n in a["notes"] + a.get("pedal", [])): raise Bad("every note and pedal must be an object")
    for n in a["notes"]:
        s = number(n, "start", 0, 1e6) * beat; d = max(number(n, "duration", 0, 1e6) * beat, 0.02); v = number(n, "velocity", 0.05, 1, 0.6); w = n.get("note")
        w = w.split() if isinstance(w, str) else [w]
        if not w: raise Bad("a note without a name")
        for x in w: keys.setdefault(midi(x), []).append((s, d, v))
        end = max(end, s + d)
    for m, l in keys.items():
        l.sort(); l = [x for i, x in enumerate(l) if i + 1 == len(l) or l[i + 1][0] - x[0] > 0.01]      # the same key twice at once
        for i, (s, d, v) in enumerate(l):
            e = min(s + d, l[i + 1][0]) if i + 1 < len(l) else s + d                                    # up before it is struck again
            ev += [(s, 2, ["on", m, v]), (e, 0, ["off", m])]
    ped = sorted((number(p, "start", 0, 1e6) * beat, number(p, "end", 0, 1e6) * beat) for p in a.get("pedal", [])); up = -1.0
    for i, (s, e) in enumerate(ped):
        if e <= s: raise Bad("a pedal must end after it starts")
        if s < up: raise Bad("pedals overlap")
        ev += [(s, 1, ["pedal", True]), (e, 0, ["pedal", False])]; up = e; end = max(end, e)
    c = sum(e[2][0] == "on" for e in ev)
    if c > MAX_NOTES or end > MAX_SEC: raise Bad(f"too long: at most {MAX_NOTES} notes and {MAX_SEC // 60} minutes at a time")
    ev.sort(key=lambda e: e[:2]); return [[round(t, 5), *x] for t, _, x in ev], end, c


# ---------------------------------------------------------------------- the piano
starting = threading.Lock()


def window(cmd, **a):
    """Ask the window; start it when there is none."""
    try: return remote.ask(cmd, **a)
    except FileNotFoundError: pass
    with starting:
        try: return remote.ask(cmd, **a)                    # another call has started it
        except FileNotFoundError: pass
        py = os.path.join(os.path.dirname(sys.executable), "pythonw.exe"); py = py if os.path.exists(py) else sys.executable
        run = lambda f: subprocess.Popen([py, os.path.join(ROOT, "launch.py")], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=f)
        try: p = run(subprocess.CREATE_BREAKAWAY_FROM_JOB)  # the window outlives the AI client
        except OSError: p = run(0)
        t = time.time()
        while time.time() - t < 60:
            time.sleep(0.2)
            try: return remote.ask(cmd, **a)
            except FileNotFoundError:
                if p.poll() is not None: break
        raise Bad("the piano window did not start; see piano.log in " + ROOT)


def save_wav(a, stop):
    import numpy as np, soundfile as sf, launch
    ev, sec, c = score(a); path = a.get("path"); kind = a.get("engine", "auto")
    if not isinstance(path, str) or not os.path.isabs(path) or not path.lower().endswith(".wav"): raise Bad("path must be absolute and end in .wav")
    if not os.path.isdir(os.path.dirname(path)): raise Bad("no such folder: " + os.path.dirname(path))
    if os.path.exists(path): raise Bad("the file exists already: " + path)
    if kind not in ("auto", "npu", "fm", "cpu"): raise Bad("engine must be auto, npu, fm or cpu")
    if kind == "auto": kind = "npu" if launch.has_npu() else "fm"
    m = launch.load(kind); e = m.engine()[1] if kind != "cpu" else m.Piano(); sr = 48000; n = e.block; i = 0; k = 0; new = False
    late = n if kind == "npu" else 0                        # the NPU's answer is one block behind
    try:
        with sf.SoundFile(path, "x", sr, 2, "PCM_24") as f:
            new = True
            while True:
                while i < len(ev) and ev[i][0] * sr < k + n:
                    _, w, *x = ev[i]; i += 1
                    if w == "on": e.note_on(*x)
                    elif w == "off": e.note_off(*x)
                    else: e.set_sustain(*x)
                y = e.render(); f.write(y.T[max(0, late - k):]); k += n
                if stop.is_set(): raise Bad("cancelled")
                if i == len(ev) and k > sec * sr and (np.abs(y).max() < 1e-4 or k > (sec + 12) * sr): break
    except BaseException:
        if new and os.path.exists(path): os.remove(path)
        raise
    return {"path": path, "seconds": round(k / sr, 2), "notes": c, "engine": kind}


def call(name, a, stop):
    if name == "play_notes":
        ev, sec, c = score(a); w = a.get("when", "now")
        if w not in ("now", "after"): raise Bad('when must be "now" or "after"')
        r = window("play", events=ev, seconds=sec, after=w == "after"); return {"notes": c, "seconds": round(sec, 2), **r}
    if name == "save_wav": return save_wav(a, stop)
    if name == "set_sound":
        bad = set(a) - {"engine", "modulation", "resonance"}
        if bad or not a: raise Bad("give engine, modulation or resonance")
        return window("set", **a)
    try: return remote.ask(name)
    except FileNotFoundError: return {"window": "closed"}


# ---------------------------------------------------------------------- the protocol
lock = threading.Lock(); busy = {}


def send(o):
    with lock: OUT.write(json.dumps({"jsonrpc": "2.0", **o}, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"); OUT.flush()


def tool(i, p, new):
    stop = busy[i]
    try: r = call(p["name"], p.get("arguments") or {}, stop); o = {"content": [{"type": "text", "text": json.dumps(r, ensure_ascii=False)}], "structuredContent": r, "isError": False}
    except Exception as e:
        if not isinstance(e, Bad): print(repr(e), file=sys.stderr, flush=True)
        o = {"content": [{"type": "text", "text": str(e) or repr(e)}], "isError": True}
    busy.pop(i, None)
    if not stop.is_set(): send({"id": i, "result": seal(o, new)})


def seal(r, new, cache=False):
    """What protocol 2026-07-28 wants in every result."""
    if new: r = {"resultType": "complete", **r, "_meta": {META + "serverInfo": INFO}}
    if new and cache: r.update(ttlMs=3600000, cacheScope="public")
    return r


def handle(q):
    if not isinstance(q, dict) or not isinstance(q.get("method"), str):
        if isinstance(q, dict) and ("result" in q or "error" in q): return
        return send({"id": None, "error": {"code": -32600, "message": "Invalid Request"}})
    w = q["method"]; p = q.get("params") or {}; i = q.get("id"); fail = lambda c, m, **d: send({"id": i, "error": {"code": c, "message": m, **({"data": d} if d else {})}})
    if not isinstance(p, dict): p = {}
    if "id" not in q:
        if w == "notifications/cancelled" and isinstance(p.get("requestId"), (str, int)) and p["requestId"] in busy: busy[p["requestId"]].set()
        return
    if not isinstance(i, (str, int)): return send({"id": None, "error": {"code": -32600, "message": "Invalid Request"}})
    meta = p.get("_meta"); meta = meta if isinstance(meta, dict) else {}; v = meta.get(META + "protocolVersion"); new = v is not None or w == "server/discover"
    if new:
        if not isinstance(v, str) or not isinstance(meta.get(META + "clientCapabilities"), dict): return fail(-32602, "Missing protocolVersion or clientCapabilities in _meta")
        if v != NEW: return fail(-32022, "Unsupported protocol version", supported=[NEW, *OLD], requested=v)
    if w == "server/discover": send({"id": i, "result": seal({"supportedVersions": [NEW, *OLD], "capabilities": {"tools": {}}, "instructions": HELP}, True, True)})
    elif w == "initialize" and not new:
        v = p.get("protocolVersion"); send({"id": i, "result": {"protocolVersion": v if v in OLD else OLD[0], "capabilities": {"tools": {}}, "serverInfo": INFO, "instructions": HELP}})
    elif w == "ping" and not new: send({"id": i, "result": {}})
    elif w == "tools/list": send({"id": i, "result": seal({"tools": TOOLS}, new, True)})
    elif w == "tools/call":
        if p.get("name") not in [t["name"] for t in TOOLS]: return fail(-32602, f"Unknown tool: {p.get('name')}")
        if not isinstance(p.get("arguments") or {}, dict): return fail(-32602, "arguments must be an object")
        if i in busy: return fail(-32600, "This id is in use")
        busy[i] = threading.Event(); threading.Thread(target=tool, args=(i, p, new), daemon=True).start()
    else: fail(-32601, "Method not found: " + w)


def main():
    for l in IN:
        if not l.strip(): continue
        try: q = json.loads(l)
        except ValueError: send({"id": None, "error": {"code": -32700, "message": "Parse error"}}); continue
        handle(q)
    for s in list(busy.values()): s.set()                   # the client has gone: a half-written WAV is removed
    t = time.time()
    while busy and time.time() - t < 3: time.sleep(0.02)


if __name__ == "__main__": main()
