//! Modal piano core. Every mode is one rotating, shrinking complex number:
//!     z[n+1] = p z[n],   left += Re(l z),   right += Re(r z)
//! i.e. one operator with an exponential envelope costs a single complex multiplication per sample.
//! This feedback is what an NPU graph cannot do and a CPU does best: 32 modes run side by side in
//! AVX2 registers. Every 64 samples the state is restarted from f64, so nothing drifts.
pub mod tiles;
use std::arch::x86_64::*;
use std::f64::consts::PI;

const SR: f64 = 48000.0;
const W: usize = 32; // modes per group (4 AVX registers)
const SUB: usize = 64; // samples between exact restarts
const SILENT: f64 = 3e-7; // -130 dB

#[repr(C, align(32))]
#[derive(Clone)]
struct Group {
    pr: [f32; W], pi: [f32; W],
    lr: [f32; W], li: [f32; W], rr: [f32; W], ri: [f32; W],
    zr: [f64; W], zi: [f64; W],   // exact state
    qr: [f64; W], qi: [f64; W],   // p^SUB
    f: [f64; W], d: [f64; W], amp: [f64; W],
}

/// FM: all carriers of a bank are phase-modulated by one sine: |A| exp(-d t) sin(w t + phi + index sin(m t)).
/// exp(i(a+b)) = exp(ia) exp(ib): a modulator shared by carriers can be applied once, to their complex sum.
struct Bank { groups: Vec<Group>, inc: f64, phase: f64, index: f64, fc: f64 }

struct Voice { id: i32, groups: Vec<Group>, banks: Vec<Bank>, f0: f64 }

/// Strings with raised dampers, set ringing by everything that is played (pedal / held keys).
struct Reson { note: Vec<i32>, pr: Vec<f32>, pi: Vec<f32>, qr: Vec<f32>, qi: Vec<f32>, zr: Vec<f32>, zi: Vec<f32>,
               g: Vec<f32>, l: Vec<f32>, r: Vec<f32>, open: bool, energy: f32 }

pub struct Core { voices: Vec<Voice>, res: Reson, res_gain: f32, depth: f32, bl: Vec<f32>, br: Vec<f32>, ok: bool }

impl Group {
    fn set_poles(&mut self) {
        for i in 0..W {
            let (s, c) = (2.0 * PI * self.f[i] / SR).sin_cos(); let m = (-self.d[i] / SR).exp();
            self.pr[i] = (m * c) as f32; self.pi[i] = (m * s) as f32;
            let (s, c) = ((2.0 * PI * self.f[i] / SR * SUB as f64) % (2.0 * PI)).sin_cos(); let m = (-self.d[i] / SR * SUB as f64).exp();
            self.qr[i] = m * c; self.qi[i] = m * s;
        }
    }
    fn loud(&self) -> bool {
        (0..W).any(|i| self.amp[i] * self.amp[i] * (self.zr[i] * self.zr[i] + self.zi[i] * self.zi[i]) > SILENT * SILENT)
    }
    fn advance(&mut self) {
        for i in 0..W {
            let (a, b) = (self.zr[i], self.zi[i]);
            self.zr[i] = a * self.qr[i] - b * self.qi[i]; self.zi[i] = a * self.qi[i] + b * self.qr[i];
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_group(g: &Group, l: &mut [f32; SUB], r: &mut [f32; SUB]) {
    let mut zr = [_mm256_setzero_ps(); 4]; let mut zi = zr;
    for k in 0..4 {
        let c = |a: &[f64; W]| _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(a.as_ptr().add(k * 8 + 4))), _mm256_cvtpd_ps(_mm256_loadu_pd(a.as_ptr().add(k * 8))));
        zr[k] = c(&g.zr); zi[k] = c(&g.zi);
    }
    let at = |a: &[f32; W], k: usize| _mm256_loadu_ps(a.as_ptr().add(k * 8));
    let hsum = |v: __m256| { let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); let q = _mm_add_ps(q, _mm_movehl_ps(q, q)); _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1))) };
    for n in 0..SUB {
        let mut a = _mm256_setzero_ps(); let mut b = a;
        for k in 0..4 {
            let (x, y) = (zr[k], zi[k]);
            a = _mm256_fnmadd_ps(at(&g.li, k), y, _mm256_fmadd_ps(at(&g.lr, k), x, a));
            b = _mm256_fnmadd_ps(at(&g.ri, k), y, _mm256_fmadd_ps(at(&g.rr, k), x, b));
            zr[k] = _mm256_fmsub_ps(x, at(&g.pr, k), _mm256_mul_ps(y, at(&g.pi, k)));
            zi[k] = _mm256_fmadd_ps(x, at(&g.pi, k), _mm256_mul_ps(y, at(&g.pr, k)));
        }
        l[n] += hsum(a); r[n] += hsum(b);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_bank(q: &mut Bank, depth: f32, l: &mut [f32; SUB], r: &mut [f32; SUB]) {
    let mut s = [[0f32; SUB]; 4]; // left re, im, right re, im
    for g in q.groups.iter() {
        let c = |a: &[f64; W], k: usize| _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(a.as_ptr().add(k * 8 + 4))), _mm256_cvtpd_ps(_mm256_loadu_pd(a.as_ptr().add(k * 8))));
        let at = |a: &[f32; W], k: usize| _mm256_loadu_ps(a.as_ptr().add(k * 8));
        let mut zr = [_mm256_setzero_ps(); 4]; let mut zi = zr;
        for k in 0..4 { zr[k] = c(&g.zr, k); zi[k] = c(&g.zi, k); }
        for n in 0..SUB {
            let mut a = [_mm256_setzero_ps(); 4];
            for k in 0..4 {
                let (x, y) = (zr[k], zi[k]); let (lr, li, rr, ri) = (at(&g.lr, k), at(&g.li, k), at(&g.rr, k), at(&g.ri, k));
                a[0] = _mm256_fnmadd_ps(li, y, _mm256_fmadd_ps(lr, x, a[0])); a[1] = _mm256_fmadd_ps(li, x, _mm256_fmadd_ps(lr, y, a[1]));
                a[2] = _mm256_fnmadd_ps(ri, y, _mm256_fmadd_ps(rr, x, a[2])); a[3] = _mm256_fmadd_ps(ri, x, _mm256_fmadd_ps(rr, y, a[3]));
                zr[k] = _mm256_fmsub_ps(x, at(&g.pr, k), _mm256_mul_ps(y, at(&g.pi, k)));
                zi[k] = _mm256_fmadd_ps(x, at(&g.pi, k), _mm256_mul_ps(y, at(&g.pr, k)));
            }
            let h = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3]));
            let h = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)); let mut o = [0f32; 4]; _mm_storeu_ps(o.as_mut_ptr(), h);
            for j in 0..4 { s[j][n] += o[j]; }
        }
    }
    // modulator, then the phase shift index * sin(m t) of every carrier
    let (mut a, mut b) = q.phase.sin_cos(); let (si, co) = q.inc.sin_cos(); let mut x = [0f32; SUB]; let k = q.index as f32 * depth;
    for n in 0..SUB { x[n] = a as f32 * k; let t = a * co + b * si; b = b * co - a * si; a = t; }
    q.phase = (q.phase + q.inc * SUB as f64) % (2.0 * PI);
    for n in 0..SUB {
        let v = x[n]; let u = v * v;                          // series, good to 1e-6 for |v| < 2.2
        let sn = v * (1.0 + u * (-1.0 / 6.0 + u * (1.0 / 120.0 + u * (-1.0 / 5040.0 + u * (1.0 / 362880.0 + u * (-1.0 / 39916800.0 + u / 6227020800.0))))));
        let cs = 1.0 + u * (-0.5 + u * (1.0 / 24.0 + u * (-1.0 / 720.0 + u * (1.0 / 40320.0 + u * (-1.0 / 3628800.0 + u * (1.0 / 479001600.0 - u / 87178291200.0))))));
        l[n] += s[0][n] * cs - s[1][n] * sn; r[n] += s[2][n] * cs - s[3][n] * sn;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_reson(q: &mut Reson, l: &mut [f32; SUB], r: &mut [f32; SUB], gain: f32) {
    let mut e = 0f32; let mut x = [0f32; SUB];
    for n in 0..SUB { x[n] = (l[n] + r[n]) * 0.5 * gain; }
    let (open, len) = (q.open, q.pr.len());
    for k in (0..len).step_by(8) {
        let at = |v: &Vec<f32>| _mm256_loadu_ps(v.as_ptr().add(k));
        let (pr, pi) = if open { (at(&q.pr), at(&q.pi)) } else { (at(&q.qr), at(&q.qi)) };
        let g = if open { at(&q.g) } else { _mm256_setzero_ps() };
        let (gl, gr) = (at(&q.l), at(&q.r)); let (mut zr, mut zi) = (at(&q.zr), at(&q.zi));
        for n in 0..SUB {
            let t = _mm256_fmadd_ps(g, _mm256_set1_ps(x[n]), _mm256_fmsub_ps(zr, pr, _mm256_mul_ps(zi, pi)));
            zi = _mm256_fmadd_ps(zr, pi, _mm256_mul_ps(zi, pr)); zr = t;
            let s = |g: __m256| { let v = _mm256_mul_ps(g, zr); let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); let q = _mm_add_ps(q, _mm_movehl_ps(q, q)); _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1))) };
            l[n] += s(gl); r[n] += s(gr);
        }
        _mm256_storeu_ps(q.zr.as_mut_ptr().add(k), zr); _mm256_storeu_ps(q.zi.as_mut_ptr().add(k), zi);
        for i in k..k + 8 { e += q.zr[i] * q.zr[i] + q.zi[i] * q.zi[i]; }
    }
    q.energy = e;
}

#[no_mangle]
pub extern "C" fn core_new() -> *mut Core {
    let ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let v = || Vec::new();
    Box::into_raw(Box::new(Core { voices: Vec::with_capacity(256), res: Reson { note: Vec::new(), pr: v(), pi: v(), qr: v(), qi: v(), zr: v(), zi: v(), g: v(), l: v(), r: v(), open: false, energy: 0.0 },
        res_gain: 0.0, depth: 1.0, bl: Vec::new(), br: Vec::new(), ok }))
}
#[no_mangle]
pub extern "C" fn core_ok(c: *const Core) -> i32 { unsafe { (*c).ok as i32 } }
#[no_mangle]
pub extern "C" fn core_free(c: *mut Core) { unsafe { drop(Box::from_raw(c)) } }

/// p: 6 rows of n floats (f Hz, d 1/s, l.re, l.im, r.re, r.im); takes columns a..b, sorted by decay.
fn pack(p: &[f32], n: usize, a: usize, b: usize) -> Vec<Group> {
    let mut groups = Vec::with_capacity((b - a) / W + 1);
    for s in (a..b).step_by(W) {
        let mut g = Group { pr: [0.0; W], pi: [0.0; W], lr: [0.0; W], li: [0.0; W], rr: [0.0; W], ri: [0.0; W], zr: [0.0; W], zi: [0.0; W], qr: [0.0; W], qi: [0.0; W], f: [100.0; W], d: [1000.0; W], amp: [0.0; W] };
        for i in 0..W.min(b - s) {
            let v = |r: usize| p[r * n + s + i];
            g.f[i] = v(0) as f64; g.d[i] = v(1) as f64; g.lr[i] = v(2); g.li[i] = v(3); g.rr[i] = v(4); g.ri[i] = v(5);
            g.amp[i] = (v(2).hypot(v(3)).max(v(4).hypot(v(5)))) as f64; g.zr[i] = 1.0;
        }
        g.set_poles(); groups.push(g);
    }
    groups
}

#[no_mangle]
pub unsafe extern "C" fn core_note_on(c: *mut Core, id: i32, f0: f64, par: *const f32, n: usize) {
    let p = std::slice::from_raw_parts(par, n * 6);
    (*c).voices.push(Voice { id, groups: pack(p, n, 0, n), banks: Vec::new(), f0 });
}

/// An FM note. bank: nb rows of 4 floats (modulator Hz, index, centre Hz, number of carriers), carriers in that order.
#[no_mangle]
pub unsafe extern "C" fn core_note_on_fm(c: *mut Core, id: i32, f0: f64, par: *const f32, n: usize, bank: *const f32, nb: usize) {
    let p = std::slice::from_raw_parts(par, n * 6); let q = std::slice::from_raw_parts(bank, nb * 4); let mut a = 0; let mut banks = Vec::with_capacity(nb);
    for g in q.chunks(4) {
        let b = (a + g[3] as usize).min(n);
        banks.push(Bank { groups: pack(p, n, a, b), inc: 2.0 * PI * g[0] as f64 / SR, phase: 0.0, index: g[1] as f64, fc: g[2] as f64 }); a = b;
    }
    (*c).voices.push(Voice { id, groups: Vec::new(), banks, f0 });
}
/// Scales every modulation index (1 = the piano, 0 = carriers alone).
#[no_mangle]
pub unsafe extern "C" fn core_mod_depth(c: *mut Core, depth: f32) { (*c).depth = depth.clamp(0.0, 2.0); }

/// Let the damper fall on voice `id`: rate (1/s) is added to every mode, more for the high partials.
#[no_mangle]
pub unsafe extern "C" fn core_release(c: *mut Core, id: i32, rate: f64) {
    for v in (*c).voices.iter_mut().filter(|v| v.id == id) {
        let f0 = v.f0;
        for g in v.groups.iter_mut() {
            for i in 0..W { g.d[i] += rate * (0.6 + 0.4 * (g.f[i] / f0).max(0.0).sqrt()).min(3.0); }
            g.set_poles();
        }
        for b in v.banks.iter_mut() {                         // one rate per bank: its carriers belong together
            let k = rate * (0.6 + 0.4 * (b.fc / f0).max(0.0).sqrt()).min(3.0);
            for g in b.groups.iter_mut() { for i in 0..W { g.d[i] += k; } g.set_poles(); }
        }
    }
}

/// Resonator bank: rows note, f, d (open), g, l, r ; closed dampers add `damp` 1/s.
#[no_mangle]
pub unsafe extern "C" fn core_set_resonance(c: *mut Core, par: *const f32, n: usize, damp: f64) {
    let p = std::slice::from_raw_parts(par, n * 6); let q = &mut (*c).res; let m = (n + 7) / 8 * 8;
    let z = || vec![0f32; m];
    q.note = vec![-1; m]; q.pr = z(); q.pi = z(); q.qr = z(); q.qi = z(); q.zr = z(); q.zi = z(); q.g = z(); q.l = z(); q.r = z();
    for i in 0..n {
        let (s, k) = (2.0 * PI * p[n + i] as f64 / SR).sin_cos(); let d = p[2 * n + i] as f64;
        let (a, b) = ((-d / SR).exp(), (-(d + damp) / SR).exp());
        q.note[i] = p[i] as i32; q.pr[i] = (a * k) as f32; q.pi[i] = (a * s) as f32; q.qr[i] = (b * k) as f32; q.qi[i] = (b * s) as f32;
        q.g[i] = p[3 * n + i]; q.l[i] = p[4 * n + i]; q.r[i] = p[5 * n + i];
    }
}
#[no_mangle]
pub unsafe extern "C" fn core_pedal(c: *mut Core, open: i32, gain: f32) { (*c).res.open = open != 0; (*c).res_gain = gain; }

/// Render n samples (any n) into interleaved stereo.
#[no_mangle]
pub unsafe extern "C" fn core_render(c: *mut Core, out: *mut f32, n: usize) {
    let c = &mut *c; let o = std::slice::from_raw_parts_mut(out, 2 * n);
    if !c.ok { o.fill(0.0); return; }
    while c.bl.len() < n {
        let mut l = [0f32; SUB]; let mut r = [0f32; SUB];
        for v in c.voices.iter_mut() {
            for g in v.groups.iter_mut() { run_group(g, &mut l, &mut r); g.advance(); }
            v.groups.retain(|g| g.loud());
            for b in v.banks.iter_mut() { run_bank(b, c.depth, &mut l, &mut r); for g in b.groups.iter_mut() { g.advance(); } b.groups.retain(|g| g.loud()); }
            v.banks.retain(|b| !b.groups.is_empty());
        }
        c.voices.retain(|v| !v.groups.is_empty() || !v.banks.is_empty());
        if c.res_gain > 0.0 && !c.res.pr.is_empty() && (c.res.open || c.res.energy > 1e-13) { let g = c.res_gain; run_reson(&mut c.res, &mut l, &mut r, g); }
        c.bl.extend_from_slice(&l); c.br.extend_from_slice(&r);
    }
    for i in 0..n { o[2 * i] = c.bl[i]; o[2 * i + 1] = c.br[i]; }
    c.bl.drain(..n); c.br.drain(..n);
}
/// Number of sounding modes; ids[..max] receives the sounding voice ids.
#[no_mangle]
pub unsafe extern "C" fn core_active(c: *const Core, ids: *mut i32, max: usize, nv: *mut i32) -> i32 {
    let v = &(*c).voices; *nv = v.len().min(max) as i32;
    for (i, x) in v.iter().take(max).enumerate() { *ids.add(i) = x.id; }
    v.iter().map(|x| (x.groups.len() + x.banks.iter().map(|b| b.groups.len()).sum::<usize>()) * W).sum::<usize>() as i32
}
#[no_mangle]
pub unsafe extern "C" fn core_reset(c: *mut Core) {
    let c = &mut *c; c.voices.clear(); c.bl.clear(); c.br.clear(); c.res.zr.fill(0.0); c.res.zi.fill(0.0); c.res.energy = 0.0;
}
/// Sympathetic strings for sound made elsewhere (NPU): adds them to interleaved stereo buf; n = multiple of 64.
#[no_mangle]
pub unsafe extern "C" fn core_resonate(c: *mut Core, buf: *mut f32, n: usize) {
    let c = &mut *c; let g = c.res_gain;
    if !c.ok || g <= 0.0 || c.res.pr.is_empty() { return; }
    let b = std::slice::from_raw_parts_mut(buf, 2 * n);
    for q in b.chunks_exact_mut(2 * SUB) {
        let (mut l, mut r) = ([0f32; SUB], [0f32; SUB]); let mut e = 0f32;
        for i in 0..SUB { l[i] = q[2 * i]; r[i] = q[2 * i + 1]; e = e.max(l[i].abs()); }
        if c.res.open && e > 0.0 || c.res.energy > 1e-13 { run_reson(&mut c.res, &mut l, &mut r, g); }
        for i in 0..SUB { q[2 * i] = l[i]; q[2 * i + 1] = r[i]; }
    }
}
