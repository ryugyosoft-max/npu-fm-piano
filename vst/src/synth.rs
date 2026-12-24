//! The piano itself: which carriers a key gets (as cpu/, fm/ and npu/piano.py do it) and the two engines.
//! The core counts at 48 kHz. At another rate every frequency and decay is scaled instead, so nothing is resampled.
use crate::engine::{self as c, tiles as t};
use crate::npu::Npu;
use std::collections::VecDeque;
use std::f64::consts::PI;

pub const NPU_BLOCK: usize = 256;
pub const NPU_DELAY: usize = 640; // rounding to the block (128) + 512 samples for the NPU to answer
const CPU_BLOCK: usize = 64;
const CPU_DELAY: usize = 32;
const MASTER: f64 = 0.5;
const RESONANCE: f32 = 0.2;

struct Layer { lev: [f64; 28], bank: Vec<[f32; 4]>, p: Vec<f32>, n: usize }
struct Note { midi: i32, f0: f64, b: f64, layers: Vec<Layer> }
pub struct Voices(Vec<Note>);

impl Voices {
    pub fn load() -> Voices {
        let d = include_bytes!("../data/voices.bin"); let mut i = 0;
        let mut w = || { let x = u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]); i += 4; x };
        let count = w();
        Voices((0..count).map(|_| {
            let (midi, f0, b) = (w() as i32, f32::from_bits(w()) as f64, f32::from_bits(w()) as f64);
            Note { midi, f0, b, layers: (0..4).map(|_| {
                let mut lev = [0.0; 28]; for x in lev.iter_mut() { *x = f32::from_bits(w()) as f64; }
                let (n, nb) = (w() as usize, w() as usize);
                let bank = (0..nb).map(|_| { let mut r = [0f32; 4]; for x in r.iter_mut() { *x = f32::from_bits(w()); } r }).collect();
                Layer { lev, bank, p: (0..6 * n).map(|_| f32::from_bits(w())).collect(), n }
            }).collect() }
        }).collect())
    }
    fn near(&self, m: i32) -> &Note { self.0.iter().min_by_key(|n| (n.midi - m).abs()).unwrap() }
}

/// Linear interpolation in y at position x (in steps), flat beyond the ends.
fn at(y: &[f64], x: f64) -> f64 { let x = x.clamp(0.0, (y.len() - 1) as f64); let i = (x as usize).min(y.len() - 2); y[i] + (y[i + 1] - y[i]) * (x - i as f64) }

/// Carriers of one key: 7 rows (f, d, l.re, l.im, r.re, r.im, centre) and its banks, for a core that runs at 48 kHz.
struct Key { f0: f64, n: usize, p: Vec<f32>, bank: Vec<[f32; 4]> }

fn key(v: &Voices, m: i32, vel: f64, rate: f64) -> Key {
    let q = v.near(m); let r = 2f64.powf((m - q.midi) as f64 / 12.0); let s = 48000.0 / rate; let vv = 16.0 * vel;
    let pos = (vv / 4.0 - 1.0).clamp(0.0, 3.0); let j = pos.round_ties_even() as usize; let i = (pos as usize).min(2); let w = pos - i as f64;
    let mut g = [0.0; 28];
    for (k, x) in g.iter_mut().enumerate() {
        *x = (1.0 - w) * q.layers[i].lev[k] + w * q.layers[i + 1].lev[k] - q.layers[j].lev[k];
        if vv < 4.0 { *x += 30.0 * (vv.max(0.3) / 4.0).log10() * (1.0 + 0.02 * (k as f64 - 12.0).max(0.0)); }
    }
    let h = g; for k in 0..28 { g[k] = 0.25 * h[k.max(1) - 1] + 0.5 * h[k] + 0.25 * h[(k + 1).min(27)]; }
    let l = &q.layers[j]; let n = l.n; let mut p = vec![0f32; 7 * n]; let mut a = 0;
    for b in &l.bank {
        let c = b[2] as f64; let gain = (10f64.powf(at(&g, 3.0 * (c.max(20.0) / 30.0).log2() - 0.5) / 20.0) * MASTER) as f32;
        for i in a..(a + b[3] as usize).min(n) {
            let f = l.p[i] as f64 * r; let g = if f < rate / 2.0 { gain } else { 0.0 };
            p[i] = (f * s) as f32; p[n + i] = (l.p[n + i] as f64 * r * s) as f32;
            for k in 2..6 { p[k * n + i] = l.p[k * n + i] * g; }
            p[6 * n + i] = (c * r) as f32;
        }
        a += b[3] as usize;
    }
    let bank = l.bank.iter().map(|b| [(b[0] as f64 * r * s) as f32, b[1], (b[2] as f64 * r) as f32, b[3]]).collect();
    Key { f0: q.f0 * r, n, p, bank }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Ev { On(i32, f64), Off(i32), Pedal(bool) }

struct Flight { slot: usize, gain: f64, open: bool }

pub struct Synth {
    v: Voices, rate: f64, core: *mut c::Core, tiles: *mut t::Tiles, npu: bool,
    live: Vec<(i32, i32, bool)>, next: i32, sustain: bool, pub resonance: bool, pub depth: f64,
    ev: VecDeque<(i64, Ev)>, now: i64, made: i64, out: VecDeque<[f32; 2]>, fly: VecDeque<Flight>, turn: usize,
}

impl Synth {
    pub fn new() -> Synth {
        Synth { v: Voices::load(), rate: 48000.0, core: c::core_new(), tiles: t::tiles_new(crate::npu::T, crate::npu::K, NPU_BLOCK), npu: false, live: vec![], next: 0, sustain: false,
            resonance: true, depth: 1.0, ev: VecDeque::new(), now: 0, made: 0, out: VecDeque::new(), fly: VecDeque::new(), turn: 0 }
    }
    pub fn delay(npu: bool) -> usize { if npu { NPU_DELAY } else { CPU_DELAY } }
    /// The NPU must finish 256 samples in time: up to 48 kHz it does.
    pub fn npu_can(rate: f64) -> bool { rate <= 48000.0 }

    /// Silence, everything from the start, for this rate and engine.
    pub fn reset(&mut self, rate: f64, npu: Option<&Npu>) {
        if let Some(n) = npu { for f in self.fly.drain(..) { n.wait(f.slot); } }
        self.fly.clear(); self.npu = npu.is_some(); self.rate = rate; self.live.clear(); self.ev.clear(); self.now = 0; self.made = 0; self.turn = 0;
        self.out.clear(); self.out.extend(std::iter::repeat([0.0; 2]).take(Self::delay(self.npu)));
        unsafe { c::core_reset(self.core); t::tiles_reset(self.tiles); }
        self.strings();
    }

    fn strings(&mut self) {
        let s = 48000.0 / self.rate; let mut rows: [Vec<f32>; 6] = Default::default();
        for m in 21..90 {
            let q = self.v.near(m); let f0 = q.f0 * 2f64.powf((m - q.midi) as f64 / 12.0); let pan = (m - 21) as f64 / 87.0 * PI / 2.0;
            for k in 1..9 {
                let k = k as f64; let f = k * f0 * (1.0 + q.b * k * k).sqrt(); if f >= 6000.0 { continue; }
                let d = 0.25 * (f / 100.0).powf(0.7);
                for (r, x) in rows.iter_mut().zip([m as f64, f * s, d * s, d / self.rate, pan.cos() * 1.2, pan.sin() * 1.2]) { r.push(x as f32); }
            }
        }
        let n = rows[0].len(); let p = rows.concat(); unsafe { c::core_set_resonance(self.core, p.as_ptr(), n, 25.0 * s); }
    }

    fn release(&mut self, id: i32, rate: f64) {
        let r = rate * 48000.0 / self.rate; unsafe { if self.npu { t::tiles_release(self.tiles, id, r) } else { c::core_release(self.core, id, r) } }
    }
    fn damp(&mut self, id: i32, m: i32) { if m < 89 { self.release(id, 6.91 / (0.10 + 0.25 * (1.0 - (m - 21) as f64 / 87.0))); } }

    fn apply(&mut self, e: Ev) {
        match e {
            Ev::On(m, vel) => {
                while let Some(i) = self.live.iter().position(|x| x.1 == m) { let id = self.live.remove(i).0; self.release(id, 60.0); }
                let id = self.next; self.next = (self.next + 1) & 0x3fff_ffff; let mut k = key(&self.v, m, vel, self.rate); let n = k.n;
                if self.npu {
                    let mut o: Vec<usize> = (0..n).collect(); o.sort_by(|&a, &b| k.p[n + a].total_cmp(&k.p[n + b]));
                    k.p = (0..7).flat_map(|r| o.iter().map(move |&i| (r, i))).map(|(r, i)| k.p[r * n + i]).collect();
                    unsafe { t::tiles_note_on(self.tiles, id, k.f0, k.bank[0][0] as f64, k.bank[0][1] as f64, k.p.as_ptr(), n) }
                } else { unsafe { c::core_note_on_fm(self.core, id, k.f0, k.p.as_ptr(), n, k.bank.as_ptr() as *const f32, k.bank.len()) } }
                self.live.push((id, m, true));
            }
            Ev::Off(m) => if let Some(i) = self.live.iter().position(|x| x.1 == m && x.2) {
                self.live[i].2 = false; if !self.sustain { let (id, m, _) = self.live.remove(i); self.damp(id, m); }
            },
            Ev::Pedal(on) => { self.sustain = on; if !on { let l = std::mem::take(&mut self.live); for (id, m, held) in l { if held { self.live.push((id, m, held)) } else { self.damp(id, m) } } } }
        }
    }

    fn pedal(&self, open: bool) { unsafe { c::core_pedal(self.core, (open && self.resonance) as i32, if self.resonance { RESONANCE } else { 0.0 }) } }

    /// Computes the next block, or sends it to the NPU. Events are rounded to the nearest start of a block.
    fn make(&mut self, npu: Option<&Npu>) {
        let b = if self.npu { NPU_BLOCK } else { CPU_BLOCK } as i64;
        while self.ev.front().map_or(false, |e| e.0 < self.made + b / 2) { let e = self.ev.pop_front().unwrap().1; self.apply(e); }
        self.made += b; let open = self.sustain;
        match npu {
            Some(n) => {
                if self.fly.len() == n.slots() { self.land(n); }
                let s = self.turn; self.turn = (s + 1) % n.slots(); let [p, q, cc, cs, sa, sb, g] = n.inputs(s);
                let gain = unsafe { t::tiles_fill(self.tiles, s as u32, self.depth, p, q, cc, cs, sa, sb, g) };
                n.start(s); self.fly.push_back(Flight { slot: s, gain, open });
            }
            None => {
                self.pedal(open); let mut o = [0f32; 2 * CPU_BLOCK];
                unsafe { c::core_mod_depth(self.core, self.depth as f32); c::core_render(self.core, o.as_mut_ptr(), CPU_BLOCK); }
                self.out.extend(o.chunks_exact(2).map(|x| [x[0], x[1]]));
            }
        }
    }

    /// Takes the oldest block back from the NPU and adds the strings.
    fn land(&mut self, n: &Npu) {
        let Some(f) = self.fly.pop_front() else { return }; let mut o = [0f32; 2 * NPU_BLOCK];
        if n.wait(f.slot) { for (a, b) in o.iter_mut().zip(n.output(f.slot)) { *a = (*b as f64 * f.gain) as f32; } }
        self.pedal(f.open); unsafe { c::core_resonate(self.core, o.as_mut_ptr(), NPU_BLOCK); }
        self.out.extend(o.chunks_exact(2).map(|x| [x[0], x[1]]));
    }

    /// at: samples from the start of the coming process call, in rising order.
    pub fn event(&mut self, at: i32, e: Ev) { self.ev.push_back((self.now + at.max(0) as i64, e)); }

    pub fn process(&mut self, n: usize, npu: Option<&Npu>, mut put: impl FnMut(usize, [f32; 2])) {
        self.now += n as i64; let b = if self.npu { NPU_BLOCK } else { CPU_BLOCK } as i64;
        while self.made + b / 2 <= self.now { self.make(npu); }
        for i in 0..n {
            while self.out.is_empty() { match npu { Some(q) if !self.fly.is_empty() => self.land(q), _ => self.make(npu) } }
            put(i, self.out.pop_front().unwrap());
        }
    }
}
impl Drop for Synth { fn drop(&mut self) { unsafe { c::core_free(self.core); drop(Box::from_raw(self.tiles)); } } }
