//! NPU Piano as a VST 3 instrument. The interfaces are written out by hand (Steinberg's vst3_pluginterfaces 3.8,
//! MIT): one object is component, processor and controller. No window of its own: hosts show the parameters.
#[allow(dead_code)]
#[path = "../../cpu/core/src/lib.rs"]
mod engine;
mod npu;
mod synth;
use npu::Npu;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Mutex;
use synth::{Ev, Synth};

type P = *mut c_void;
type R = i32;
type Iid = [u8; 16];
const OK: R = 0;
const FALSE: R = 1;
const NO_INTERFACE: R = 0x80004002u32 as R;
const INVALID: R = 0x80070057u32 as R;
const NOT_IMPLEMENTED: R = 0x80004001u32 as R;

/// Four words to the 16 bytes of a Windows GUID.
const fn iid(a: u32, b: u32, c: u32, d: u32) -> Iid {
    let (a, b, c, d) = (a.to_le_bytes(), b.to_le_bytes(), c.to_be_bytes(), d.to_be_bytes());
    [a[0], a[1], a[2], a[3], b[2], b[3], b[0], b[1], c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]]
}
const UNKNOWN: Iid = iid(0, 0, 0xC0000000, 0x46);
const FACTORY: Iid = iid(0x7A4D811C, 0x52114A1F, 0xAED9D2EE, 0x0B43BF9F);
const FACTORY2: Iid = iid(0x0007B650, 0xF24B4C0B, 0xA464EDB9, 0xF00B2ABB);
const FACTORY3: Iid = iid(0x4555A2AB, 0xC1234E57, 0x9B122910, 0x36878931);
const BASE: Iid = iid(0x22888DDB, 0x156E45AE, 0x8358B348, 0x08190625);
const COMPONENT: Iid = iid(0xE831FF31, 0xF2D54301, 0x928EBBEE, 0x25697802);
const PROCESSOR: Iid = iid(0x42043F99, 0xB7DA453C, 0xA569E79D, 0x9AAEC33D);
const CONTEXT_REQ: Iid = iid(0x2A654303, 0xEF764E3D, 0x95B5FE83, 0x730EF6D0);
const CONTROLLER: Iid = iid(0xDCD7BBE3, 0x7742448D, 0xA874AACC, 0x979C759E);
const MIDI_MAP: Iid = iid(0xDF0FF9F7, 0x49B74669, 0xB63AB732, 0x7ADBF5E5);
const CID: Iid = iid(0x36fa02a6, 0xb83c4e90, 0xa1eb4b20, 0x74a49331);

// ---------------------------------------------------------------- structures of the interface
#[repr(C)] struct FactoryInfo { vendor: [u8; 64], url: [u8; 256], email: [u8; 128], flags: i32 }
#[repr(C)] struct ClassInfo { cid: Iid, cardinality: i32, category: [u8; 32], name: [u8; 64] }
#[repr(C)] struct ClassInfo2 { cid: Iid, cardinality: i32, category: [u8; 32], name: [u8; 64], flags: u32, sub: [u8; 128], vendor: [u8; 64], version: [u8; 64], sdk: [u8; 64] }
#[repr(C)] struct ClassInfoW { cid: Iid, cardinality: i32, category: [u8; 32], name: [u16; 64], flags: u32, sub: [u8; 128], vendor: [u16; 64], version: [u16; 64], sdk: [u16; 64] }
#[repr(C)] struct BusInfo { media: i32, dir: i32, channels: i32, name: [u16; 128], kind: i32, flags: u32 }
#[repr(C)] struct Setup { mode: i32, size: i32, max: i32, rate: f64 }
#[repr(C)] struct Buffers { channels: i32, silence: u64, data: *mut *mut f32 }
#[repr(C)] struct Data { mode: i32, size: i32, n: i32, inputs: i32, outputs: i32, input: *mut Buffers, output: *mut Buffers, params: P, params_out: P, events: P, events_out: P, context: P }
#[repr(C)] struct ParamInfo { id: u32, title: [u16; 128], short: [u16; 128], units: [u16; 128], steps: i32, default: f64, unit: i32, flags: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Event { bus: i32, offset: i32, ppq: f64, flags: u16, kind: u16, u: Union }
#[repr(C)] #[derive(Clone, Copy)] union Union { on: NoteOn, off: NoteOff, raw: [u64; 3] }
#[repr(C)] #[derive(Clone, Copy)] struct NoteOn { ch: i16, pitch: i16, tuning: f32, vel: f32, len: i32, id: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct NoteOff { ch: i16, pitch: i16, vel: f32, id: i32, tuning: f32 }
const _: () = assert!(size_of::<ClassInfo2>() == 440 && size_of::<ClassInfoW>() == 696 && size_of::<BusInfo>() == 276 && size_of::<Setup>() == 24 && size_of::<Buffers>() == 24
    && size_of::<Data>() == 80 && size_of::<ParamInfo>() == 792 && size_of::<Event>() == 48 && size_of::<FactoryInfo>() == 452);

fn s8<const N: usize>(s: &str) -> [u8; N] { let mut o = [0; N]; for (a, b) in o[..N - 1].iter_mut().zip(s.bytes()) { *a = b; } o }
fn s16<const N: usize>(s: &str) -> [u16; N] { let mut o = [0; N]; for (a, b) in o[..N - 1].iter_mut().zip(s.encode_utf16()) { *a = b; } o }

/// Method i of a host's object.
macro_rules! call { ($o:expr, $i:expr, ($($t:ty),*) -> $r:ty, $($a:expr),*) => {{ let o: P = $o; let f: unsafe extern "system" fn(P, $($t),*) -> $r = std::mem::transmute(*(*(o as *const *const P)).add($i)); f(o, $($a),*) }} }

// ---------------------------------------------------------------- parameters
const ENGINE: usize = 0; const DEPTH: usize = 1; const STRINGS: usize = 2; const VOLUME: usize = 3; const PEDAL: usize = 4;
struct Par { name: &'static str, units: &'static str, steps: i32, default: f64, flags: i32 }
const PARS: [Par; 5] = [
    Par { name: "Engine", units: "", steps: 1, default: 0.0, flags: 8 },               // a list; not automatable: it changes the latency
    Par { name: "FM Depth", units: "x", steps: 0, default: 0.5, flags: 1 },
    Par { name: "String Resonance", units: "", steps: 1, default: 1.0, flags: 1 },
    Par { name: "Volume", units: "dB", steps: 0, default: 2.0 / 3.0, flags: 1 },       // -30 .. +6 dB, -6
    Par { name: "Sustain Pedal", units: "", steps: 1, default: 0.0, flags: 1 },
];
const SAVED: usize = 4; // the pedal is not part of a preset
fn plain(i: usize, v: f64) -> f64 { match i { DEPTH => 2.0 * v, VOLUME => 36.0 * v - 30.0, _ => (v >= 0.5) as i32 as f64 } }
fn normal(i: usize, v: f64) -> f64 { (match i { DEPTH => v / 2.0, VOLUME => (v + 30.0) / 36.0, _ => v }).clamp(0.0, 1.0) }

struct State { synth: Synth, npu: bool, gain: f32 }

#[repr(C)]
struct Plug {
    vt: [*const c_void; 5], // component, processor, controller, MIDI mapping, context requirements
    refs: AtomicU32, par: [AtomicU64; 5], rate: AtomicU64, handler: Mutex<usize>,
    npu: AtomicPtr<Npu>, opening: Mutex<bool>, st: UnsafeCell<State>,
}

impl Plug {
    fn get(&self, i: usize) -> f64 { f64::from_bits(self.par[i].load(Relaxed)) }
    fn set(&self, i: usize, v: f64) { if v.is_finite() { self.par[i].store(v.clamp(0.0, 1.0).to_bits(), Relaxed); } }
    fn rate(&self) -> f64 { f64::from_bits(self.rate.load(Relaxed)) }
    fn want(&self) -> bool { self.get(ENGINE) < 0.5 && Synth::npu_can(self.rate()) }
    /// The NPU, if it is chosen, there, and fast enough for this sample rate.
    fn npu(&self) -> Option<&Npu> { if self.want() { unsafe { self.npu.load(Acquire).as_ref() } } else { None } }
    /// Takes a second or two the first time: never from the audio thread.
    fn open(&self) {
        if !self.want() { return; }
        let mut tried = self.opening.lock().unwrap_or_else(|e| e.into_inner());
        if !*tried { *tried = true; if let Some(n) = Npu::open() { self.npu.store(Box::into_raw(Box::new(n)), Release); } }
    }
    fn chosen(&self, before: usize) {
        self.open(); let h = *self.handler.lock().unwrap_or_else(|e| e.into_inner());
        if self.delay() != before && h != 0 { unsafe { call!(h as P, 6, (i32) -> R, 1 << 3); } } // latency changed
    }
    fn delay(&self) -> usize { Synth::delay(self.npu().is_some()) }
}
impl Drop for Plug { fn drop(&mut self) {
    let h = *self.handler.lock().unwrap_or_else(|e| e.into_inner()); if h != 0 { unsafe { call!(h as P, 2, () -> u32,); } }
    let n = self.npu.load(Acquire); if !n.is_null() { unsafe { drop(Box::from_raw(n)); } }
} }

unsafe fn me<'a, const I: usize>(this: P) -> &'a Plug { &*((this as *const *const c_void).sub(I) as *const Plug) }

unsafe extern "system" fn query<const I: usize>(this: P, id: *const Iid, out: *mut P) -> R {
    let k = match *id { UNKNOWN | BASE | COMPONENT => 0, PROCESSOR => 1, CONTROLLER => 2, MIDI_MAP => 3, CONTEXT_REQ => 4, _ => { *out = std::ptr::null_mut(); return NO_INTERFACE; } };
    let p = me::<I>(this); p.refs.fetch_add(1, Relaxed); *out = (p as *const Plug as *const *const c_void).add(k) as P; OK
}
unsafe extern "system" fn add<const I: usize>(this: P) -> u32 { me::<I>(this).refs.fetch_add(1, Relaxed) + 1 }
unsafe extern "system" fn release<const I: usize>(this: P) -> u32 {
    let p = me::<I>(this) as *const Plug; let n = (*p).refs.fetch_sub(1, AcqRel) - 1; if n == 0 { drop(Box::from_raw(p as *mut Plug)); } n
}
unsafe extern "system" fn yes(_: P) -> R { OK }
unsafe extern "system" fn yes_p(_: P, _: P) -> R { OK }
unsafe extern "system" fn yes_i(_: P, _: i32) -> R { OK }
unsafe extern "system" fn yes_b(_: P, _: u8) -> R { OK }

// ---------------------------------------------------------------- component
unsafe extern "system" fn controller_class(_: P, _: *mut Iid) -> R { NOT_IMPLEMENTED } // it is this very object
unsafe extern "system" fn bus_count(_: P, media: i32, dir: i32) -> i32 { ((media, dir) == (0, 1) || (media, dir) == (1, 0)) as i32 }
unsafe extern "system" fn bus_info(_: P, media: i32, dir: i32, i: i32, o: *mut BusInfo) -> R {
    if i != 0 || bus_count(o as P, media, dir) == 0 { return INVALID; }
    *o = BusInfo { media, dir, channels: if media == 0 { 2 } else { 16 }, name: s16(if media == 0 { "Output" } else { "MIDI" }), kind: 0, flags: 1 }; OK
}
unsafe extern "system" fn routing(_: P, _: P, _: P) -> R { NOT_IMPLEMENTED }
unsafe extern "system" fn activate_bus(_: P, media: i32, dir: i32, i: i32, _: u8) -> R { if i == 0 && bus_count(std::ptr::null_mut(), media, dir) == 1 { OK } else { INVALID } }
unsafe extern "system" fn set_active(this: P, on: u8) -> R {
    let p = me::<0>(this);
    if on != 0 { p.open(); let s = &mut *p.st.get(); fresh(p, s); s.gain = gain(p); }
    OK
}
unsafe extern "system" fn set_state<const I: usize>(this: P, s: P) -> R {
    if s.is_null() { return INVALID; }
    let p = me::<I>(this); let mut b = [0u8; 8 + 8 * SAVED]; let mut n = 0;
    while n < b.len() { let mut k = 0i32; let r = call!(s, 3, (P, i32, *mut i32) -> R, b.as_mut_ptr().add(n) as P, (b.len() - n) as i32, &mut k); if r != OK || k <= 0 { return FALSE; } n += k as usize; }
    if &b[..8] != b"NPUPNO\x01\0" { return FALSE; }
    let old = p.delay(); for i in 0..SAVED { p.set(i, f64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap())); }
    p.chosen(old); OK
}
unsafe extern "system" fn get_state(this: P, s: P) -> R {
    if s.is_null() { return INVALID; }
    let p = me::<0>(this); let mut b = b"NPUPNO\x01\0".to_vec(); for i in 0..SAVED { b.extend(p.get(i).to_le_bytes()); }
    let mut k = 0i32; let r = call!(s, 4, (P, i32, *mut i32) -> R, b.as_mut_ptr() as P, b.len() as i32, &mut k); if r == OK && k as usize == b.len() { OK } else { FALSE }
}

// ---------------------------------------------------------------- processor
unsafe extern "system" fn set_arrangements(_: P, _: *const u64, ni: i32, o: *const u64, no: i32) -> R { if ni == 0 && no == 1 && *o == 3 { OK } else { FALSE } }
unsafe extern "system" fn arrangement(_: P, dir: i32, i: i32, o: *mut u64) -> R { if dir == 1 && i == 0 { *o = 3; OK } else { INVALID } }
unsafe extern "system" fn can_size(_: P, size: i32) -> R { if size == 0 { OK } else { FALSE } }
unsafe extern "system" fn latency(this: P) -> u32 { me::<1>(this).delay() as u32 }
unsafe extern "system" fn setup(this: P, s: *const Setup) -> R {
    let s = &*s; if s.size != 0 || !(8000.0..=768000.0).contains(&s.rate) { return FALSE; }
    me::<1>(this).rate.store(s.rate.to_bits(), Relaxed); OK
}
unsafe extern "system" fn tail(this: P) -> u32 { (me::<1>(this).rate() * 10.0) as u32 }
fn gain(p: &Plug) -> f32 { 10f64.powf(plain(VOLUME, p.get(VOLUME)) / 20.0) as f32 }
fn fresh(p: &Plug, s: &mut State) {
    let n = p.npu(); s.synth.reset(p.rate(), n); s.npu = n.is_some(); if p.get(PEDAL) >= 0.5 { s.synth.event(0, Ev::Pedal(true)); }
}

unsafe extern "system" fn process(this: P, d: *mut Data) -> R {
    let p = me::<1>(this); let d = &mut *d; let mut csr = 0u32;
    std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr); let quick = csr | 0x8040; std::arch::asm!("ldmxcsr [{}]", in(reg) &quick); // no denormals
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(p, d)));
    std::arch::asm!("ldmxcsr [{}]", in(reg) &csr); if r.is_ok() { OK } else { FALSE }
}

unsafe fn run(p: &Plug, d: &mut Data) {
    let s = &mut *p.st.get(); let mut ev: Vec<(i32, Ev)> = Vec::new(); let n = d.n.max(0) as usize;
    if !d.params.is_null() {
        for i in 0..call!(d.params, 3, () -> i32,) {
            let q = call!(d.params, 4, (i32) -> P, i); if q.is_null() { continue; }
            let id = call!(q, 3, () -> u32,) as usize; if id >= PARS.len() { continue; }
            for j in 0..call!(q, 4, () -> i32,) {
                let (mut at, mut v) = (0i32, 0f64); if call!(q, 5, (i32, *mut i32, *mut f64) -> R, j, &mut at, &mut v) != OK { continue; }
                if id == PEDAL && (v >= 0.5) != (p.get(PEDAL) >= 0.5) { ev.push((at, Ev::Pedal(v >= 0.5))); }
                p.set(id, v);
            }
        }
    }
    if !d.events.is_null() {
        for i in 0..call!(d.events, 3, () -> i32,) {
            let mut e = Event { bus: 0, offset: 0, ppq: 0.0, flags: 0, kind: 9999, u: Union { raw: [0; 3] } };
            if call!(d.events, 4, (i32, *mut Event) -> R, i, &mut e) != OK { continue; }
            let (m, on) = match e.kind { 0 => (e.u.on.pitch as i32, e.u.on.vel as f64), 1 => (e.u.off.pitch as i32, 0.0), _ => continue };
            if (21..=108).contains(&m) { ev.push((e.offset, if e.kind == 0 && on > 0.0 { Ev::On(m, on.min(1.0)) } else { Ev::Off(m) })); }
        }
    }
    let npu = p.npu(); if npu.is_some() != s.npu { fresh_swap(p, s); }     // another engine was chosen while playing
    ev.sort_by_key(|e| e.0); for (at, e) in ev { s.synth.event(at, e); }
    s.synth.resonance = p.get(STRINGS) >= 0.5; s.synth.depth = plain(DEPTH, p.get(DEPTH));
    if n == 0 { return; }
    let g1 = gain(p); let (mut g, step) = (s.gain, (g1 - s.gain) / n as f32); s.gain = g1; let mut to = [std::ptr::null_mut::<f32>(); 2];
    if d.outputs > 0 && !d.output.is_null() {
        let o = &mut *d.output; o.silence = 0; if !o.data.is_null() { for c in 0..o.channels.max(0) as usize { let q = *o.data.add(c); if c < 2 { to[c] = q; } else if !q.is_null() { std::ptr::write_bytes(q, 0, n); } } }
    }
    s.synth.process(n, npu, |i, x| { g += step; for c in 0..2 { if !to[c].is_null() { *to[c].add(i) = x[c] * g; } } });
}
/// Blocks still at the NPU must come back before its tiles are cleared, also when it has just been switched off.
unsafe fn fresh_swap(p: &Plug, s: &mut State) { if s.npu { if let Some(n) = p.npu.load(Acquire).as_ref() { s.synth.reset(p.rate(), Some(n)); } } fresh(p, s); }
unsafe extern "system" fn context_needs(_: P) -> u32 { 0 }

// ---------------------------------------------------------------- controller
unsafe extern "system" fn par_count(_: P) -> i32 { PARS.len() as i32 }
unsafe extern "system" fn par_info(_: P, i: i32, o: *mut ParamInfo) -> R {
    let Some(q) = PARS.get(i as usize) else { return INVALID };
    *o = ParamInfo { id: i as u32, title: s16(q.name), short: s16(q.name), units: s16(q.units), steps: q.steps, default: q.default, unit: 0, flags: q.flags }; OK
}
unsafe extern "system" fn par_text(this: P, id: u32, v: f64, o: *mut [u16; 128]) -> R {
    let i = id as usize; if i >= PARS.len() { return INVALID; }
    let p = me::<2>(this); let x = plain(i, v);
    let s = match i {
        ENGINE if x > 0.5 => "CPU".into(),
        ENGINE if *p.opening.lock().unwrap_or_else(|e| e.into_inner()) && p.npu.load(Acquire).is_null() => "NPU (not found: CPU)".into(),
        ENGINE if !Synth::npu_can(p.rate()) => "NPU (up to 48 kHz: CPU)".into(),
        ENGINE => "NPU".into(), DEPTH => format!("{x:.2}"), VOLUME => format!("{x:.1}"), _ => if x > 0.5 { "On" } else { "Off" }.to_string(),
    };
    *o = s16(&s); OK
}
unsafe extern "system" fn par_parse(_: P, id: u32, t: *const u16, o: *mut f64) -> R {
    let i = id as usize; if i >= PARS.len() || t.is_null() { return INVALID; }
    let n = (0..128).take_while(|&k| *t.add(k) != 0).count(); let s = String::from_utf16_lossy(std::slice::from_raw_parts(t, n)).trim().to_lowercase();
    let v = match s.as_str() { "on" | "cpu" => 1.0, "off" => 0.0, x if x.starts_with("npu") => 0.0, x => match x.trim_end_matches("db").trim_end_matches('x').trim().parse::<f64>() { Ok(v) if v.is_finite() => v, _ => return FALSE } };
    *o = normal(i, v); OK
}
unsafe extern "system" fn to_plain(_: P, id: u32, v: f64) -> f64 { if (id as usize) < PARS.len() { plain(id as usize, v) } else { v } }
unsafe extern "system" fn to_normal(_: P, id: u32, v: f64) -> f64 { if (id as usize) < PARS.len() { normal(id as usize, v) } else { v } }
unsafe extern "system" fn par_get(this: P, id: u32) -> f64 { if (id as usize) < PARS.len() { me::<2>(this).get(id as usize) } else { 0.0 } }
unsafe extern "system" fn par_set(this: P, id: u32, v: f64) -> R {
    let i = id as usize; if i >= PARS.len() { return INVALID; }
    if i == PEDAL { return OK; }                         // reaches the sound through process(), in its place in time
    let p = me::<2>(this); let old = p.delay(); p.set(i, v); if i == ENGINE { p.chosen(old); } OK
}
unsafe extern "system" fn set_handler(this: P, h: P) -> R {
    let p = me::<2>(this); if !h.is_null() { call!(h, 1, () -> u32,); }
    let old = std::mem::replace(&mut *p.handler.lock().unwrap_or_else(|e| e.into_inner()), h as usize); if old != 0 { call!(old as P, 2, () -> u32,); } OK
}
unsafe extern "system" fn view(_: P, _: P) -> P { std::ptr::null_mut() }
unsafe extern "system" fn midi(_: P, bus: i32, _: i16, cc: i16, id: *mut u32) -> R { if bus == 0 && cc == 64 { *id = PEDAL as u32; OK } else { FALSE } }

struct Table<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for Table<N> {}
macro_rules! table { ($i:literal: $($f:expr),* $(,)?) => { Table([query::<$i> as *const c_void, add::<$i> as *const c_void, release::<$i> as *const c_void, $($f as *const c_void),*]) } }
static V0: Table<14> = table!(0: yes_p, yes, controller_class, yes_i, bus_count, bus_info, routing, activate_bus, set_active, set_state::<0>, get_state);
static V1: Table<11> = table!(1: set_arrangements, arrangement, can_size, latency, setup, yes_b, process, tail);
static V2: Table<18> = table!(2: yes_p, yes, set_state::<2>, yes_p, yes_p, par_count, par_info, par_text, par_parse, to_plain, to_normal, par_get, par_set, set_handler, view);
static V3: Table<4> = table!(3: midi);
static V4: Table<4> = table!(4: context_needs);

// ---------------------------------------------------------------- factory
unsafe extern "system" fn f_query(this: P, id: *const Iid, out: *mut P) -> R { if [UNKNOWN, FACTORY, FACTORY2, FACTORY3].contains(&*id) { *out = this; OK } else { *out = std::ptr::null_mut(); NO_INTERFACE } }
unsafe extern "system" fn f_ref(_: P) -> u32 { 1 }
const VENDOR: &str = "ryugyosoft-max"; const NAME: &str = "NPU Piano"; const CLASS: &str = "Audio Module Class"; const SUB: &str = "Instrument|Piano"; const SDK: &str = "VST 3.8.1"; const VERSION: &str = env!("CARGO_PKG_VERSION");
unsafe extern "system" fn f_info(_: P, o: *mut FactoryInfo) -> R { *o = FactoryInfo { vendor: s8(VENDOR), url: s8("https://github.com/ryugyosoft-max/npu-fm-piano"), email: [0; 128], flags: 16 }; OK }
unsafe extern "system" fn f_count(_: P) -> i32 { 1 }
unsafe extern "system" fn f_class(_: P, i: i32, o: *mut ClassInfo) -> R { if i != 0 { return INVALID; } *o = ClassInfo { cid: CID, cardinality: i32::MAX, category: s8(CLASS), name: s8(NAME) }; OK }
unsafe extern "system" fn f_class2(_: P, i: i32, o: *mut ClassInfo2) -> R {
    if i != 0 { return INVALID; } *o = ClassInfo2 { cid: CID, cardinality: i32::MAX, category: s8(CLASS), name: s8(NAME), flags: 0, sub: s8(SUB), vendor: s8(VENDOR), version: s8(VERSION), sdk: s8(SDK) }; OK
}
unsafe extern "system" fn f_class_w(_: P, i: i32, o: *mut ClassInfoW) -> R {
    if i != 0 { return INVALID; } *o = ClassInfoW { cid: CID, cardinality: i32::MAX, category: s8(CLASS), name: s16(NAME), flags: 0, sub: s8(SUB), vendor: s16(VENDOR), version: s16(VERSION), sdk: s16(SDK) }; OK
}
unsafe extern "system" fn f_create(_: P, cid: *const Iid, id: *const Iid, out: *mut P) -> R {
    *out = std::ptr::null_mut(); if *cid != CID { return NO_INTERFACE; }
    let v = |t: *const c_void| t; let p = Box::into_raw(Box::new(Plug {
        vt: [v(V0.0.as_ptr() as _), v(V1.0.as_ptr() as _), v(V2.0.as_ptr() as _), v(V3.0.as_ptr() as _), v(V4.0.as_ptr() as _)], refs: AtomicU32::new(1),
        par: std::array::from_fn(|i| AtomicU64::new(PARS[i].default.to_bits())), rate: AtomicU64::new(48000f64.to_bits()), handler: Mutex::new(0),
        npu: AtomicPtr::new(std::ptr::null_mut()), opening: Mutex::new(false), st: UnsafeCell::new(State { synth: Synth::new(), npu: false, gain: 0.5 }) })) as P;
    let r = query::<0>(p, id, out); release::<0>(p); r
}
static VF: Table<10> = Table([f_query as *const c_void, f_ref as *const c_void, f_ref as *const c_void, f_info as *const c_void, f_count as *const c_void, f_class as *const c_void, f_create as *const c_void,
    f_class2 as *const c_void, f_class_w as *const c_void, yes_p as *const c_void]);
struct Factory(#[allow(dead_code)] *const c_void);
unsafe impl Sync for Factory {}
static THE_FACTORY: Factory = Factory(&VF as *const _ as *const c_void);

#[no_mangle] pub extern "system" fn GetPluginFactory() -> P { &THE_FACTORY as *const Factory as P }
#[no_mangle] pub extern "system" fn InitDll() -> bool { true }
#[no_mangle] pub extern "system" fn ExitDll() -> bool { true }
