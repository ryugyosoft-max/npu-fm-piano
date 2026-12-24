"""The piano window: 88 keys, a separate QWERTY position and strength for each hand, notes rising from the keys and
the spectrum of what is really being played, lined up with the keys. Drawing and input only; sound is in piano.py."""
import json, os, time
import numpy as np
import pygame as pg
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui_settings.json")
WHITE = [m for m in range(21, 109) if m % 12 in (0, 2, 4, 5, 7, 9, 11)]        # 52 white keys, A0..C8
SPAN = 10                                                                     # white keys under one hand
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
name = lambda m: f"{NAMES[m % 12]}{m // 12 - 1}"
# physical keys (scancodes, so neither the layout nor the IME matters): white row, black row; black i lies between white i and i + 1
_sc = lambda s: [getattr(pg, "KSCAN_" + k) for k in s.split()]
ROWS = {"L": (_sc("Z X C V B N M COMMA PERIOD SLASH"), _sc("S D F G H J K L SEMICOLON"), "ZXCVBNM,./", "SDFGHJKL;"),
        "R": (_sc("Q W E R T Y U I O P"), _sc("2 3 4 5 6 7 8 9 0"), "QWERTYUIOP", "234567890")}
BG, PANEL, LINE, INK, DIM = (15, 14, 19), (27, 25, 33), (58, 54, 68), (240, 236, 232), (158, 151, 164)
COL = {"L": (92, 172, 255), "R": (255, 122, 112), "M": (255, 208, 110), "A": (120, 226, 160)}      # A: played by a program
TITLE = {"L": "左手", "R": "右手"}
mixc = lambda a, b, t: tuple(int(x + (y - x) * t) for x, y in zip(a, b))



def icon(tag, col, n=64):
    """The window icon: the engine's name over a few piano keys."""
    s = pg.Surface((n * 4, n * 4), pg.SRCALPHA); u = n * 4 / 64; R = lambda x, y, w, h: pg.Rect(round(x * u), round(y * u), round(w * u), round(h * u))
    pg.draw.rect(s, (24, 22, 32), R(0, 0, 64, 64), border_radius=int(11 * u))
    for t, y, w, h, c in ((tag, 4, 56, 21, col), ("PIANO", 27, 54, 12, INK)):
        f = pg.font.SysFont("bahnschrift,arial", 200, bold=True).render(t, True, c); f = f.subsurface(f.get_bounding_rect())
        q = R(32 - w / 2, y, w, h); s.blit(pg.transform.smoothscale(f, q.size), q)
    for i in range(5): pg.draw.rect(s, (246, 242, 236), R(4.5 + i * 11, 42, 10, 18), border_radius=int(2 * u))
    for i in (0, 1, 3): pg.draw.rect(s, (24, 22, 32), R(11.5 + i * 11, 42, 7, 11))
    return pg.transform.smoothscale(s, (n, n))


class UI:
    def __init__(self, title, order, label, send, size=(1400, 720)):
        """send(name, engine, *args) hands an event to the audio thread."""
        pg.init(); pg.key.stop_text_input()
        try:                                                                    # else the taskbar shows Python's icon
            import ctypes; ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("npu-fm-piano." + order[0])
        except Exception: pass
        pg.display.set_icon(icon(order[0].upper(), label[order[0]][1]))
        self.scr = pg.display.set_mode(size, pg.RESIZABLE); pg.display.set_caption(title)
        self.title, self.order, self.label, self.send = title, order, label, send
        self.mode = order[0]; self.pos = {"L": WHITE.index(48), "R": WHITE.index(60)}; self.vel = {"L": 0.75, "R": 0.75}
        self.down = {}                    # source (scancode or "mouse") -> (midi, engine, hand)
        self.auto = set(); self.auto_pedal = False       # keys and pedal of the score (piano.py)
        self.trail = []                   # [midi, hand, start, end or None]
        self.space = self.latch = self.sus = False; self.res = True; self.depth = 1.0; self.has_depth = True
        self.gate = None                  # samples.Samples while the recordings may be missing
        self.drag = None; self.run = True; self._txt = {}; self._font = {}; self.spec = None
        self.tap = np.zeros(8192, np.float32); self.win = np.hanning(8192).astype(np.float32)
        try:
            d = json.load(open(FILE))
            for h in "LR":
                self.pos[h] = self._fit(int(d["pos"][h])); self.vel[h] = min(1.0, max(0.1, float(d["vel"][h])))
        except Exception: pass
        self.layout()

    def save(self):
        try: json.dump({"pos": self.pos, "vel": self.vel}, open(FILE, "w"))
        except OSError: pass

    # ------------------------------------------------------------------ geometry
    def layout(self):
        W, H = self.scr.get_size(); self.W, self.H = W, H
        self.ww = max(8, (W - 32) // 52); self.kx = (W - 52 * self.ww) // 2; self.kh = max(60, int(H * .25))
        self.ky = H - 118 - self.kh; self.top = 66; self.wx = {m: self.kx + i * self.ww for i, m in enumerate(WHITE)}
        self.bw = int(self.ww * .62); self.bh = int(self.kh * .62)
        self.lane = {"R": self.ky - 62, "L": self.ky - 33}; self.floor = self.ky - 68
        y = H - 92; self.btn = {}; x = 20
        for i, k in enumerate(self.order): self.btn["eng", k] = pg.Rect(20 + i * 92, 14, 88, 38)
        self.sl = {}
        for h in "LR": self.sl[h] = pg.Rect(x, y + 34, 170, 24); x += 200
        for k, w in (("pedal", 118), ("res", 118)) + ((("depth", 138),) if self.has_depth else ()):
            self.btn[k] = pg.Rect(x, y + 12, w, 46); x += w + 10
        self.scope = pg.Rect(x + 10, y, max(0, W - x - 30), 76)
        f = self.kx + np.arange(0, 52 * self.ww + 1, 4)
        # x of each semitone's centre -> frequency, so a partial stands over the key of the same pitch
        cx = [self.rect(m).centerx for m in range(21, 109)]
        self.sx = f; self.sf = 440 * 2 ** ((np.interp(f, cx, np.arange(21, 109)) - 69) / 12); self.spec = np.zeros(len(f)); self.keys = None
        n = max(1, self.floor - self.top); g = pg.Surface((1, n), pg.SRCALPHA)
        for i in range(n): g.set_at((0, i), (*BG, int(235 * max(0, 1 - i / (n * .6)))))
        self.fade = pg.transform.scale(g, (W, n))

    def rect(self, m):
        if m in self.wx: return pg.Rect(self.wx[m], self.ky, self.ww, self.kh)
        return pg.Rect(self.wx[m - 1] + self.ww - self.bw // 2, self.ky, self.bw, self.bh)

    def _fit(self, i): return max(0, min(52 - SPAN, i))

    def key_map(self):
        """scancode -> (midi, hand) for the present positions; a black key exists only where the piano has one."""
        o = {}
        for h, (w, b, *_) in ROWS.items():
            p = self.pos[h]
            for i, s in enumerate(w): o[s] = (WHITE[p + i], h)
            for i, s in enumerate(b):
                if WHITE[p + i + 1] - WHITE[p + i] == 2: o[s] = (WHITE[p + i] + 1, h)
        return o

    def band(self, h):
        return pg.Rect(self.kx + self.pos[h] * self.ww, self.lane[h], SPAN * self.ww, 25)

    def key_at(self, p):
        if not (self.ky <= p[1] < self.ky + self.kh): return None
        for m in range(21, 109):
            if m not in self.wx and self.rect(m).collidepoint(p): return m
        i = (p[0] - self.kx) // self.ww
        return WHITE[i] if 0 <= i < 52 else None

    # ------------------------------------------------------------------ playing
    def on(self, src, m, hand, vel):
        self.down[src] = (m, self.mode, hand); self.send("note_on", self.mode, m, vel)
        for t in self.trail:
            if t[0] == m and t[3] is None: t[3] = time.perf_counter()
        self.trail.append([m, hand, time.perf_counter(), None])

    def off(self, src):
        if src not in self.down: return
        m, md, _ = self.down.pop(src)
        if any(a == m and b == md for a, b, _ in self.down.values()): return    # the other hand still holds this key
        self.send("note_off", md, m)
        for t in self.trail:
            if t[0] == m and t[3] is None: t[3] = time.perf_counter()

    def pedal(self):
        s = self.space or self.latch
        if s != self.sus:
            self.sus = s; self.send("pedal", s)

    def show(self, k, m, vel=0):
        """Draw what the score plays; the sound is already made."""
        if k == "pedal": self.auto_pedal = m; return
        for t in self.trail:
            if t[0] == m and t[3] is None and (k == "on" or t[1] == "A"): t[3] = time.perf_counter()
        if k == "on": self.auto.add(m); self.trail.append([m, "A", time.perf_counter(), None])
        else: self.auto.discard(m)

    def move(self, h, i):
        i = self._fit(i)
        if i != self.pos[h]: self.pos[h] = i; self.keys = None

    def octave(self, d):
        """Both hands by an octave, but only if both have room: their distance stays as set."""
        if all(self._fit(p + 7 * d) == p + 7 * d for p in self.pos.values()):
            for h in "LR": self.move(h, self.pos[h] + 7 * d)

    def locked(self, k): return k == "real" and self.gate is not None and not self.gate.ready

    def press(self, k):
        if k[0] == "eng":
            if self.locked(k[1]): self.gate.toggle()
            else: self.mode = k[1]
        elif k == "pedal": self.latch = not self.latch; self.pedal()
        elif k == "res":
            self.res = not self.res; self.send("resonance", self.order[0], self.res)
        elif k == "depth" and self.has_depth: self.send("next_depth", self.order[0])

    def handle(self, e):
        if e.type == pg.QUIT: self.run = False
        elif e.type == pg.VIDEORESIZE: self.layout()
        elif e.type == pg.WINDOWFOCUSLOST:                                      # key-up events would never arrive
            for s in list(self.down): self.off(s)
            self.space = False; self.pedal(); self.drag = None
        elif e.type == pg.KEYDOWN:
            km = self.key_map()
            if e.key == pg.K_ESCAPE: self.run = False
            elif e.key == pg.K_LEFT: self.octave(-1)
            elif e.key == pg.K_RIGHT: self.octave(1)
            elif e.key in (pg.K_UP, pg.K_DOWN):
                for h in "LR": self.vel[h] = min(1.0, max(0.1, self.vel[h] + (.05 if e.key == pg.K_UP else -.05)))
            elif e.key == pg.K_SPACE: self.space = True; self.pedal()
            elif e.key == pg.K_TAB:
                o = [k for k in self.order if not self.locked(k)]; self.mode = o[(o.index(self.mode) + 1) % len(o)]
            elif e.scancode in km:
                if e.scancode not in self.down: m, h = km[e.scancode]; self.on(e.scancode, m, h, self.vel[h])
            elif e.scancode == pg.KSCAN_A: self.press("res")
            elif e.scancode == pg.KSCAN_1: self.press("depth")
        elif e.type == pg.KEYUP:
            if e.key == pg.K_SPACE: self.space = False; self.pedal()
            else: self.off(e.scancode)
        elif e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
            for k, r in self.btn.items():
                if r.collidepoint(e.pos): self.press(k); return
            for h, r in self.sl.items():
                if r.inflate(16, 22).collidepoint(e.pos): self.drag = ("vel", h); self._slide(e.pos); return
            for h in "LR":
                if self.lane[h] <= e.pos[1] < self.lane[h] + 27:
                    b = self.band(h)
                    if not b.collidepoint(e.pos): self.move(h, round((e.pos[0] - self.kx) / self.ww - SPAN / 2)); b = self.band(h)
                    self.drag = ("hand", h, e.pos[0] - b.x); return
            if self.key_at(e.pos): self.drag = ("keys",); self._touch(e.pos)
        elif e.type == pg.MOUSEMOTION and self.drag:
            if self.drag[0] == "vel": self._slide(e.pos)
            elif self.drag[0] == "hand": self.move(self.drag[1], round((e.pos[0] - self.drag[2] - self.kx) / self.ww))
            else: self._touch(e.pos)
        elif e.type == pg.MOUSEBUTTONUP and e.button == 1: self.drag = None; self.off("mouse")
        elif e.type == pg.MOUSEWHEEL:
            p = pg.mouse.get_pos()
            for h in "LR":
                if self.lane[h] <= p[1] < self.lane[h] + 27: self.move(h, self.pos[h] + (1 if e.y > 0 else -1))
                elif self.sl[h].inflate(16, 22).collidepoint(p): self.vel[h] = min(1.0, max(0.1, self.vel[h] + .05 * (1 if e.y > 0 else -1)))

    def _slide(self, p):
        r = self.sl[self.drag[1]]; self.vel[self.drag[1]] = round(min(1.0, max(0.1, .1 + .9 * (p[0] - r.x) / r.w)), 2)

    def _touch(self, p):
        m = self.key_at(p)
        if m == self.down.get("mouse", (None,))[0]: return
        self.off("mouse")
        if m: self.on("mouse", m, "M", .35 + .6 * (p[1] - self.ky) / self.rect(m).h)     # nearer the front edge = louder

    # ------------------------------------------------------------------ drawing
    def text(self, s, x, y, c=INK, size=15, bold=False, at="l", to=None):
        k = (s, c, size, bold)
        if k not in self._txt:
            if len(self._txt) > 600: self._txt.clear()
            f = self._font.get((size, bold)) or self._font.setdefault((size, bold), pg.font.SysFont("yugothicuisemibold,meiryo" if not bold else "meiryo,yugothicui", size, bold=bold))
            self._txt[k] = f.render(s, True, c).convert_alpha()
        t = self._txt[k]; (to or self.scr).blit(t, (x - {"l": 0, "c": t.get_width() // 2, "r": t.get_width()}[at], y - t.get_height() // 2))

    def _draw_keys(self):
        """The keyboard at rest with the letters on it: drawn once, until a hand moves."""
        s = self.keys = pg.Surface((self.W, self.kh + 8)); s.fill(BG); y0 = self.ky; o = {}
        for h, (w, b, wl, bl) in ROWS.items():
            p = self.pos[h]
            for i in range(SPAN): o.setdefault(WHITE[p + i], []).append((h, wl[i]))
            for i in range(SPAN - 1):
                if WHITE[p + i + 1] - WHITE[p + i] == 2: o.setdefault(WHITE[p + i] + 1, []).append((h, bl[i]))
        for m in WHITE:
            r = self.rect(m).move(0, -y0); hs = o.get(m, []); c = (246, 242, 236)
            pg.draw.rect(s, (150, 143, 140), r.inflate(-1, 0), border_radius=4); b = r.inflate(-2, 0); b.h -= 5
            pg.draw.rect(s, mixc(c, COL[hs[0][0]], .2) if hs else mixc(c, BG, .1), b, border_radius=4)
            if self.ww >= 20 or m % 12 == 0: self.text(name(m), r.centerx, r.bottom - 17, (92, 84, 90), 11, to=s, at="c")
            for i, (h, ch) in enumerate(hs):
                q = pg.Rect(0, 0, min(20, self.ww - 4), 20); q.center = (r.centerx, r.bottom - 38 - 22 * i)
                pg.draw.rect(s, mixc(COL[h], BG, .35), q, border_radius=5); self.text(ch, *q.center, (255, 255, 255), 13, True, "c", s)
        for m in range(21, 109):
            if m in self.wx: continue
            r = self.rect(m).move(0, -y0); pg.draw.rect(s, (8, 7, 10), r, border_bottom_left_radius=3, border_bottom_right_radius=3)
            t = r.inflate(-4, 0); t.h -= 7; pg.draw.rect(s, (48, 45, 54), t, border_radius=2); hs = o.get(m, [])
            for i, (h, ch) in enumerate(hs): self.text(ch, r.centerx, r.bottom - 20 - 17 * i, mixc(COL[h], INK, .25), 13, True, "c", s)
        pg.draw.rect(s, (150, 26, 44), (self.kx, 0, 52 * self.ww, 4))              # the red felt

    def button(self, k, s, on, c=(255, 208, 110), sub=None):
        r = self.btn[k]; hot = r.collidepoint(pg.mouse.get_pos())
        pg.draw.rect(self.scr, mixc(PANEL, c, .85 if on else .22 if hot else .06), r, border_radius=10)
        if not on: pg.draw.rect(self.scr, LINE, r, 1, border_radius=10)
        c = (24, 20, 26) if on else INK
        if sub: self.text(s, r.centerx, r.y + 16, c, 15, True, "c"); self.text(sub, r.centerx, r.y + 34, c if on else DIM, 12, at="c")
        else: self.text(s, *r.center, c, 15, True, "c")

    def gate_button(self):
        """REAL without its recordings: grey; a click fetches them and the button fills up."""
        g = self.gate; r = self.btn["eng", "real"]; hot = r.collidepoint(pg.mouse.get_pos()); s = self.scr; t = g.got / g.total if g.busy else 0
        pg.draw.rect(s, (42, 40, 48) if hot else (34, 32, 40), r, border_radius=10)
        if g.busy: pg.draw.rect(s, (92, 74, 48), (r.x, r.y, int(r.w * t), r.h), border_radius=10)
        pg.draw.rect(s, LINE, r, 1, border_radius=10); c = INK if g.busy or hot else (128, 122, 134)
        self.text("REAL", r.centerx, r.y + 13, c, 14, True, "c"); self.text(f"{t * 100:.0f}%" if g.busy else f"入手 {g.total / 1e6:.0f}MB", r.centerx, r.y + 28, c, 11, at="c")
        if g.busy: return f"録音をダウンロード中  {g.got / 1e6:.0f} / {g.total / 1e6:.0f} MB（もう一度押すと中断）"
        if g.error: return f"ダウンロードできませんでした：{g.error}。REAL を押すと続きから再開"
        return f"押すと本物のピアノの録音をダウンロード：{g.credit}" if hot else ""

    def draw(self, sounding, info, warn="", out=""):
        s = self.scr; now = time.perf_counter(); s.fill(BG); s.set_clip((0, self.top, self.W, self.floor - self.top))
        x = np.array(self.tap); h = self.floor - self.top
        db = 20 * np.log10(np.abs(np.fft.rfft(x * self.win)) / 2048 + 1e-9)
        v = np.clip((np.interp(self.sf, np.arange(len(db)) * 48000 / 8192, db) + 84) / 78, 0, 1); self.spec = np.maximum(v, self.spec * .9)
        for m in WHITE:
            if m % 12 == 0: pg.draw.line(s, (30, 28, 37), (self.wx[m], self.top), (self.wx[m], self.floor))
        pts = list(zip(self.sx.tolist(), (self.floor - self.spec * h * .8).tolist())); col = self.label[self.mode][1]
        pg.draw.polygon(s, mixc(BG, col, .16), [(self.sx[0], self.floor), *pts, (self.sx[-1], self.floor)]); pg.draw.aalines(s, mixc(BG, col, .6), False, pts)
        speed = 130; keep = []
        for t in self.trail:
            m, hand, a, b = t; r = self.rect(m); y0 = self.floor - (now - a) * speed; y1 = self.floor if b is None else self.floor - (now - b) * speed
            if y1 < self.top: continue
            keep.append(t); y0 = max(y0, self.top - 20); q = pg.Rect(r.centerx - self.bw // 2, int(y0), self.bw, max(6, int(y1 - y0)))
            c = COL[hand]; pg.draw.rect(s, mixc(BG, c, .35), q.inflate(6, 6), border_radius=8); pg.draw.rect(s, c if m in self.wx else mixc(c, BG, .22), q, border_radius=5)
        self.trail = keep; s.blit(self.fade, (0, self.top)); s.set_clip(None)
        # hands
        mp = pg.mouse.get_pos()
        for hd in "RL":
            y = self.lane[hd]; b = self.band(hd); c = COL[hd]; act = self.drag and self.drag[:2] == ("hand", hd)
            pg.draw.rect(s, PANEL, (self.kx, y + 9, 52 * self.ww, 7), border_radius=4)
            pg.draw.rect(s, mixc(c, INK, .35) if act else c if b.collidepoint(mp) else mixc(c, BG, .22), b, border_radius=8)
            for i in (-1, 0, 1):
                for ex in (b.x + 14, b.right - 14): pg.draw.line(s, (30, 26, 32), (ex + i * 4, y + 8), (ex + i * 4, y + 16))
            p = self.pos[hd]; self.text(f"{TITLE[hd]}  {name(WHITE[p])} ～ {name(WHITE[p + SPAN - 1])}", b.centerx, b.centery, (20, 17, 22), 14, True, "c")
        # keys
        if self.keys is None: self._draw_keys()
        s.blit(self.keys, (0, self.ky)); held = {m: "A" for m in self.auto} | {m: h for m, _, h in self.down.values()}
        for blk in (False, True):
            for m in sorted(set(sounding) | set(held)):
                if not 21 <= m <= 108 or (m not in self.wx) != blk: continue
                r = self.rect(m); c = COL[held[m]] if m in held else mixc(self.label[self.mode][1], (20, 18, 24) if blk else INK, .55)
                if blk: q = r.inflate(-4, 0); q.h -= 4; pg.draw.rect(s, c, q, border_radius=2)
                else:
                    q = r.inflate(-4, 0); q.top += self.bh + 3; q.h = self.kh - self.bh - 8 if m not in held else self.kh - self.bh - 5
                    pg.draw.rect(s, c, q, border_radius=4); self.text(name(m), r.centerx, r.bottom - 17, (40, 34, 40), 11, at="c")
                    ch = [k for h in "LR" for w, k in zip(range(SPAN), ROWS[h][2]) if WHITE[self.pos[h] + w] == m]
                    for i, k in enumerate(ch): self.text(k, r.centerx, r.bottom - 38 - 22 * i, (30, 25, 32), 13, True, "c")
        # panels
        pg.draw.rect(s, PANEL, (0, 0, self.W, self.top)); pg.draw.rect(s, PANEL, (0, self.H - 106, self.W, 106))
        for k in self.order:
            if self.locked(k): warn = self.gate_button() or warn
            else: self.button(("eng", k), k.upper(), k == self.mode, self.label[k][1])
        x = 20 + len(self.order) * 92 + 12; self.text(self.label[self.mode][0], x, 24, self.label[self.mode][1], 17, True); self.text(warn or "Tab で切り替え", x, 46, DIM, 13)
        self.text(info, self.W - 20, 24, INK, 14, at="r"); self.text(out, self.W - 20, 46, DIM, 13, at="r")
        for hd, r in self.sl.items():
            t = (self.vel[hd] - .1) / .9; self.text(f"{TITLE[hd]}の強さ", r.x, r.y - 16, INK, 14); self.text(f"{self.vel[hd]:.2f}", r.right, r.y - 16, COL[hd], 14, True, "r")
            pg.draw.rect(s, LINE, (r.x, r.centery - 3, r.w, 6), border_radius=3); pg.draw.rect(s, COL[hd], (r.x, r.centery - 3, int(r.w * t), 6), border_radius=3)
            pg.draw.circle(s, INK, (r.x + int(r.w * t), r.centery), 10); pg.draw.circle(s, COL[hd], (r.x + int(r.w * t), r.centery), 6)
        self.button("pedal", "ペダル", self.sus or self.auto_pedal, sub="Space"); self.button("res", "弦の共鳴", self.res, sub="A")
        if self.has_depth: self.button("depth", f"揺さぶり ×{self.depth:g}", self.depth > 0, self.label[self.order[0]][1], "1")
        r = self.scope
        if r.w > 120:
            pg.draw.rect(s, BG, r, border_radius=10); n = min(r.w - 16, 1200); wv = self.tap[-(n + 1600):].copy(); z = wv[:-n]
            up = np.flatnonzero((z[:-1] <= 0) & (z[1:] > 0)); i = int(up[-1]) if len(up) else 0; w = wv[i:i + n]; g = min(12.0, .85 / max(float(np.abs(w).max()), 1e-3))
            pg.draw.line(s, LINE, (r.x + 8, r.centery), (r.right - 8, r.centery)); pg.draw.aalines(s, col, False, list(zip(range(r.x + 8, r.x + 8 + n), (r.centery - w * g * (r.h / 2 - 4)).tolist())))
        pg.display.flip()
