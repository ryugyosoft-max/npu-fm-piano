//! CPU side of the NPU FM piano: keeps the carriers in tiles of K and fills the NPU's input tensors (fp16).
//! Per tile:  Q [N, 2K] = cos | sin table of every carrier over one block (written once, at the strike or release)
//!            P [4, 2K] = state of every carrier times its left / right level (every block, 8 numbers per carrier)
//!            Cc, Cs [N] = cos, sin table of the modulator (once),  Sa, Sb = index * its state (every block),  G = tile level
//! The NPU does the rest: Q x P = carriers, Cc Sa + Cs Sb = modulator, FM, levels, sum.
use std::arch::x86_64::*;
use std::f64::consts::PI;
const SR: f64 = 48000.0;

struct Tile { id: i32, n: usize, f: Vec<f64>, d: Vec<f64>, fc: Vec<f64>, z: Vec<(f64, f64)>, a: Vec<[f32; 4]>, m: f64, ph: f64, index: f64, f0: f64, lev: f64, dirty: u32 }
pub struct Tiles { t: Vec<Tile>, k: usize, n: usize, stolen: i32 }

impl Tile {
    fn empty() -> Tile { Tile { id: -1, n: 0, f: vec![], d: vec![], fc: vec![], z: vec![], a: vec![], m: 0.0, ph: 0.0, index: 0.0, f0: 1.0, lev: 0.0, dirty: 0 } }
    fn level(&mut self) { self.lev = (0..self.n).map(|i| { let a = self.a[i]; (self.z[i].0.powi(2) + self.z[i].1.powi(2)).sqrt() * (a[0].hypot(a[1]).max(a[2].hypot(a[3])) as f64) }).fold(0.0, f64::max); }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn half(dst: *mut u16, src: &[f32]) {
    let mut i = 0;
    while i + 8 <= src.len() { _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm256_cvtps_ph(_mm256_loadu_ps(src.as_ptr().add(i)), 0)); i += 8; }
    if i < src.len() { let mut b = [0f32; 8]; b[..src.len() - i].copy_from_slice(&src[i..]); let mut o = [0u16; 8]; _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, _mm256_cvtps_ph(_mm256_loadu_ps(b.as_ptr()), 0)); std::ptr::copy_nonoverlapping(o.as_ptr(), dst.add(i), src.len() - i); }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn table(t: &Tile, k: usize, n: usize, q: *mut u16) {
    // row by row, so that memory is written in order
    let (mut pr, mut pi, mut zr, mut zi) = (vec![0f32; k], vec![0f32; k], vec![0f32; k], vec![0f32; k]);
    for i in 0..t.n { let (y, x) = (2.0 * PI * t.f[i] / SR).sin_cos(); let m = (-t.d[i] / SR).exp(); pr[i] = (m * x) as f32; pi[i] = (m * y) as f32; zr[i] = 1.0; }
    for j in 0..n {
        let row = q.add(j * 2 * k);
        for s in (0..k).step_by(8) {
            let at = |v: &Vec<f32>| _mm256_loadu_ps(v.as_ptr().add(s)); let (a, b, c, d) = (at(&zr), at(&zi), at(&pr), at(&pi));
            _mm_storeu_si128(row.add(s) as *mut __m128i, _mm256_cvtps_ph(a, 0)); _mm_storeu_si128(row.add(k + s) as *mut __m128i, _mm256_cvtps_ph(b, 0));
            _mm256_storeu_ps(zr.as_mut_ptr().add(s), _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, d))); _mm256_storeu_ps(zi.as_mut_ptr().add(s), _mm256_fmadd_ps(a, d, _mm256_mul_ps(b, c)));
        }
    }
}

#[no_mangle]
pub extern "C" fn tiles_new(t: usize, k: usize, n: usize) -> *mut Tiles { Box::into_raw(Box::new(Tiles { t: (0..t).map(|_| Tile::empty()).collect(), k, n, stolen: 0 })) }
#[no_mangle]
pub unsafe extern "C" fn tiles_reset(p: *mut Tiles) { for t in (*p).t.iter_mut() { *t = Tile::empty(); } (*p).stolen = 0; }

/// par: 7 rows of n floats (f, d, l.re, l.im, r.re, r.im, centre Hz of its group), sorted by decay: the last tiles free up first.
#[no_mangle]
pub unsafe extern "C" fn tiles_note_on(p: *mut Tiles, id: i32, f0: f64, m: f64, index: f64, par: *const f32, n: usize) {
    let q = &mut *p; let v = std::slice::from_raw_parts(par, 7 * n); let at = |r: usize, i: usize| v[r * n + i];
    for s in (0..n).step_by(q.k) {
        let e = (s + q.k).min(n);
        let mut t = Tile { id, n: e - s, f: (s..e).map(|i| at(0, i) as f64).collect(), d: (s..e).map(|i| at(1, i) as f64).collect(), fc: (s..e).map(|i| at(6, i) as f64).collect(),
            z: vec![(1.0, 0.0); e - s], a: (s..e).map(|i| [at(2, i), at(3, i), at(4, i), at(5, i)]).collect(), m, ph: 0.0, index, f0, lev: 0.0, dirty: !0 };
        t.level();
        let i = match q.t.iter().position(|t| t.id < 0) { Some(i) => i, None => { // full: the quietest tile gives way
            let i = (0..q.t.len()).min_by(|&a, &b| q.t[a].lev.partial_cmp(&q.t[b].lev).unwrap()).unwrap(); q.stolen += 1; if q.t[i].lev > t.lev { continue; } i } };
        q.t[i] = t;
    }
}
#[no_mangle]
pub unsafe extern "C" fn tiles_release(p: *mut Tiles, id: i32, rate: f64) {
    for t in (*p).t.iter_mut().filter(|t| t.id == id) {
        for i in 0..t.n { t.d[i] += rate * (0.6 + 0.4 * (t.fc[i] / t.f0).max(0.0).sqrt()).min(3.0); }
        t.dirty = !0;
    }
}
/// Fill the tensors of request `r` for the next block and move all states on by one block. Returns the common output gain.
#[no_mangle]
pub unsafe extern "C" fn tiles_fill(p: *mut Tiles, r: u32, depth: f64, pp: *mut u16, qq: *mut u16, cc: *mut u16, cs_: *mut u16, sa: *mut u16, sb: *mut u16, gg: *mut u16) -> f64 {
    let q = &mut *p; let (k, n) = (q.k, q.n); let dt = n as f64 / SR; let top = q.t.iter().map(|t| if t.id >= 0 { t.lev } else { 0.0 }).fold(1e-9, f64::max);
    let mut row = vec![0f32; 8 * k]; let (mut c, mut e) = (vec![0f32; n], vec![0f32; n]);
    for (j, t) in q.t.iter_mut().enumerate() {
        half(gg.add(j), &[if t.id >= 0 { (t.lev / top) as f32 } else { 0.0 }]);
        if t.id < 0 { continue; }
        if t.dirty >> r & 1 == 1 {
            table(t, k, n, qq.add(j * n * 2 * k)); t.dirty &= !(1 << r);
            for i in 0..n { let (y, x) = (2.0 * PI * t.m * i as f64 / SR).sin_cos(); c[i] = x as f32; e[i] = y as f32; }
            half(cc.add(j * n), &c); half(cs_.add(j * n), &e);
        }
        let g = 1.0 / t.lev.max(1e-12); row.fill(0.0);
        for i in 0..t.n {
            let (x, y) = t.z[i]; let (x32, y32) = ((x * g) as f32, (y * g) as f32); let a = t.a[i];
            for (s, (u, w)) in [(a[0], a[1]), (a[2], a[3])].into_iter().enumerate() {
                let (re, im) = (u * x32 - w * y32, u * y32 + w * x32); let o = 4 * s * k;
                row[o + i] = re; row[o + k + i] = -im; row[o + 2 * k + i] = im; row[o + 3 * k + i] = re;
            }
            let (sn, cs) = ((2.0 * PI * t.f[i] * dt) % (2.0 * PI)).sin_cos(); let m = (-t.d[i] * dt).exp(); let (sn, cs) = (sn * m, cs * m);
            t.z[i] = (x * cs - y * sn, x * sn + y * cs);
        }
        half(pp.add(j * 8 * k), &row);
        // sin(ph + b) = sin(ph) cos b + cos(ph) sin b
        let (sn, cs) = t.ph.sin_cos(); half(sa.add(j), &[(t.index * depth * sn) as f32]); half(sb.add(j), &[(t.index * depth * cs) as f32]);
        t.ph = (t.ph + 2.0 * PI * t.m * dt) % (2.0 * PI); t.level(); if t.lev < 3e-7 { t.id = -1; }
    }
    top
}
#[no_mangle]
pub unsafe extern "C" fn tiles_active(p: *const Tiles, ids: *mut i32, carriers: *mut i32, stolen: *mut i32) -> i32 {
    let mut n = 0; *carriers = 0; *stolen = (*p).stolen;
    for t in (*p).t.iter().filter(|t| t.id >= 0) { *ids.add(n) = t.id; n += 1; *carriers += t.n as i32; }
    n as i32
}
