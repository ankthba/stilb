//! Arithmetic the camera itself applied before writing the file. Both effects are found by the encoder, described in a few
//! kilobytes, and undone exactly by the decoder.
//! 1. Gain tiles: red and blue were multiplied by a slowly varying whole-number gain m/2048 and rounded down, so that close to
//!    any point only about one value in four can occur. Which one depends on m, which changes from tile to tile.
//! 2. Filled pixels: green autofocus sites were overwritten with a fixed integer average of their neighbours, along a direction
//!    picked by the camera. Only the choice has to be stored.
use crate::{ac::Coder, fmath::*};
pub const BLACK: i32 = 1020; const SH: u32 = 11; const RND: i32 = 256; const NM: usize = 256;
/// Value of raw step `k` under gain `m`.
#[inline(always)] pub fn lat(k: i32, m: i32) -> i32 { BLACK + (((4 * k - BLACK) * m + RND) >> SH) }
/// Smallest `k` with lat(k, m) >= v.
#[inline(always)] pub fn inv(v: i32, m: i32) -> i32 { let t = ((v - BLACK) << SH) - RND; let a = t.div_euclid(m) + (t.rem_euclid(m) != 0) as i32 + BLACK; (a + 3) >> 2 }
#[inline(always)] pub fn on(v: i32, m: i32) -> bool { let k = inv(v, m); k >= 0 && lat(k, m) == v } // values near 0 can ask for a negative step: not on the lattice
/// Upper edge of step k-1 / lower edge of step k on the value axis.
#[inline(always)] pub fn edge(k: i32, m: i32) -> f32 { BLACK as f32 - 0.5 + ((4 * k - 2 - BLACK) * m + RND) as f32 / 2048.0 }

// ------------------------------------------------------------------ gain tiles
pub struct Gain { pub xs: Vec<usize>, pub ys: Vec<usize>, pub m: [Vec<i32>; 2], pub cx: Vec<u32>, pub cy: Vec<u32> }
pub struct Num { p: [u16; 256] }
impl Num {
    pub fn new() -> Self { Num { p: [32768; 256] } }
    pub fn bit<C: Coder>(&mut self, c: &mut C, k: usize, b: bool) -> bool { let p = self.p[k]; let r = c.code(b, (p as u32).max(32).min(65503)); if r { self.p[k] += (65535 - p) >> 4 } else { self.p[k] -= p >> 4 } r }
    /// non-negative number, Elias-gamma style with adaptive bits
    pub fn num<C: Coder>(&mut self, c: &mut C, k: usize, v: usize) -> usize { let v = v + 1; let n = if C::DEC { 0 } else { usize::BITS as usize - 1 - v.leading_zeros() as usize }; let mut l = 0; while self.bit(c, k + l, l < n) { l += 1 } let mut r = 1; for i in (0..l).rev() { r = r * 2 + self.bit(c, k + 32 + (l * 4).min(60) + (l - 1 - i).min(3), v >> i & 1 == 1) as usize } r - 1 }
}
impl Gain {
    pub fn index(c: &[usize], n: usize) -> Vec<u32> { let mut r = vec![0u32; n]; let mut k = 0; for i in 0..n { while k + 1 < c.len() && c[k + 1] <= i { k += 1 } r[i] = k as u32 } r }
    #[inline(always)] pub fn at(&self, y: usize, x: usize, c: usize) -> i32 { self.m[c][self.cy[y] as usize * self.xs.len() + self.cx[x] as usize] }
    pub fn code<C: Coder>(c: &mut C, g: Option<&Gain>, w: usize, h: usize) -> Gain {
        let mut b = Num::new(); let mut cut = [vec![], vec![]];
        for a in 0..2 { let src: &[usize] = g.map_or(&[], |g| if a == 0 { &g.xs } else { &g.ys }); let n = b.num(c, 0, src.len()); let mut last = 0; let mut d0 = 0usize;
            for i in 0..n { let d = if C::DEC { 0 } else { src[i] - last }; let near = i > 1 && b.bit(c, 200, (d as i64 - d0 as i64).abs() <= 3); let d = if near { let mut e = 0i64; let t = d as i64 - d0 as i64 + 3; for q in (0..3).rev() { e = e * 2 + b.bit(c, 201 + (1 << (2 - q)) as usize + e as usize, t >> q & 1 == 1) as i64 } (e - 3 + d0 as i64) as usize } else { b.num(c, 100, d) }; last += d; d0 = d; cut[a].push(last) } }
        let [xs, ys] = cut; let nx = xs.len(); let mut m = [vec![0i32; nx * ys.len()], vec![0i32; nx * ys.len()]];
        for ch in 0..2 { let mut b = Num::new(); for j in 0..ys.len() { for i in 0..nx { let q = j * nx + i; let (p, k) = pred(&m[ch], q, i, j, nx); let d = if C::DEC { 0 } else { g.unwrap().m[ch][q] - p };
            let v = if b.bit(c, k * 8, d == 0) { 0 } else { let s = b.bit(c, k * 8 + 1, d > 0); let a = b.num(c, 64, (d.unsigned_abs() as usize).max(1) - 1) as i32 + 1; if s { a } else { -a } }; m[ch][q] = p + v } } }
        let (cx, cy) = (Gain::index(&xs, w), Gain::index(&ys, h)); Gain { xs, ys, m, cx, cy }
    }
}
fn pred(m: &[i32], q: usize, i: usize, j: usize, nx: usize) -> (i32, usize) {
    if i > 0 && j > 0 { let (l, a, b) = (m[q - 1], m[q - nx], m[q - nx - 1]); (l + a - b, 1 + (l == b) as usize + 2 * (a == b) as usize) } else if i > 0 { (m[q - 1], 5) } else if j > 0 { (m[q - nx], 6) } else { (2048, 7) }
}
type Mask = [u64; NM / 64];
/// Best sequence of gains along one strip: every sample off the lattice costs 1, every change of gain costs `lam`.
fn viterbi(n: usize, nm: usize, lam: f32, mut cost: impl FnMut(usize, &mut [f32])) -> Vec<(usize, usize)> {
    let mut best = vec![0.0f32; nm]; let mut cur = vec![0.0f32; nm]; let mut from = vec![0u8; n]; let mut jump: Vec<Mask> = vec![[0; NM / 64]; n];
    for x in 0..n {
        cur.fill(0.0); cost(x, &mut cur);
        if x > 0 { let (mut a, mut t) = (0, f32::MAX); for (i, b) in best.iter().enumerate() { if *b < t { t = *b; a = i } } from[x] = a as u8; let lim = t + lam;
            for i in 0..nm { if best[i] > lim { best[i] = lim; jump[x][i >> 6] |= 1 << (i & 63) } } }
        for (b, c) in best.iter_mut().zip(&cur) { *b += *c }
    }
    let mut s = (0..nm).min_by(|a, b| best[*a].partial_cmp(&best[*b]).unwrap()).unwrap(); let mut seg = vec![]; // (start, gain index), last first
    for x in (0..n).rev() { if x == 0 { seg.push((0, s)) } else if jump[x][s >> 6] >> (s & 63) & 1 == 1 { seg.push((x, s)); s = from[x] as usize } }
    seg.reverse(); seg
}
struct Ch<'a> { on: Vec<Mask>, base: i32, nm: usize, cols: &'a [u8], c: u8 }
impl<'a> Ch<'a> { #[inline(always)] fn is(&self, y: usize, x: usize) -> bool { self.cols[y % 6 * 6 + x % 6] == self.c } #[inline(always)] fn ok(&self, v: u16, m: usize) -> bool { self.on[v as usize][m >> 6] >> (m & 63) & 1 == 1 } }
/// Border votes of all strips along one axis -> list of common borders.
fn borders(px: &[u16], w: usize, h: usize, ch: &[Ch], vertical: bool) -> Vec<usize> {
    const T: usize = 12; let (n, ns) = if vertical { (h, w / T) } else { (w, h / T) }; let mut iv: Vec<(usize, usize)> = vec![];
    for c in ch { for s in 0..ns {
        let at = |i: usize, t: usize| if vertical { (i, s * T + t) } else { (s * T + t, i) };
        let seg = viterbi(n, c.nm, 3.0, |i, cost| for t in 0..T { let (y, x) = at(i, t); if c.is(y, x) { let o = &c.on[px[y * w + x] as usize]; for (k, q) in cost.iter_mut().enumerate() { *q += 1.0 - (o[k >> 6] >> (k & 63) & 1) as f32 } } });
        for j in 1..seg.len() { let (a, b) = (seg[j - 1].0, if j + 1 < seg.len() { seg[j + 1].0 } else { n }); let x0 = seg[j].0; if x0 - a < 12 || b - x0 < 12 { continue } let (lo, hi) = (a.max(x0.saturating_sub(40)), b.min(x0 + 40)); let (m1, m2) = (seg[j - 1].1, seg[j].1);
            let bad = |i: usize, m: usize| (0..T).filter(|t| { let (y, x) = at(i, *t); c.is(y, x) && !c.ok(px[y * w + x], m) }).count() as i32;
            let mut cur: i32 = (lo..hi).map(|i| bad(i, m2)).sum(); let (mut mn, mut p, mut q) = (cur, lo, lo); for i in lo..hi { cur += bad(i, m1) - bad(i, m2); if cur < mn { mn = cur; p = i + 1; q = i + 1 } else if cur == mn && q == i { q = i + 1 } }
            if mn <= 1 && q - p <= 9 { iv.push((p, q)) } }
    } }
    let mut vote = vec![0.0f32; n + 1]; for (a, b) in &iv { let k = 1.0 / (b - a + 1) as f32; for v in &mut vote[*a..=*b] { *v += k } }
    let mut cut: Vec<usize> = vec![]; let mut live = vec![true; iv.len()];
    loop { let x = (0..=n).max_by(|a, b| vote[*a].partial_cmp(&vote[*b]).unwrap()).unwrap(); if vote[x] < 1.5 { break }
        for (t, (a, b)) in iv.iter().enumerate() { if live[t] && *a <= x + 2 && x <= *b + 2 { live[t] = false; let k = 1.0 / (b - a + 1) as f32; for v in &mut vote[*a..=*b] { *v -= k } } }
        if !cut.iter().any(|c| c.abs_diff(x) < 6) && x > 0 && x < n { cut.push(x) } vote[x] = 0.0 }
    cut.push(0); cut.sort(); cut
}
pub fn find_gain(px: &[u16], w: usize, h: usize, cols: &[u8]) -> Option<Gain> {
    if cols.len() != 36 || w < 96 || h < 96 { return None }
    let mut ch = vec![]; let mut rng = 1u32;
    for c in [0u8, 2] {
        let mut est = vec![]; let mut tried = 0; for _ in 0..4000 { if tried >= 400 { break } rng = rng.wrapping_mul(1664525).wrapping_add(1013904223); let y = (rng >> 8) as usize % (h - 24); rng = rng.wrapping_mul(1664525).wrapping_add(1013904223); let x = (rng >> 8) as usize % (w - 24);
            let mut v: Vec<i32> = vec![]; for i in y..y + 18 { for j in x..x + 18 { if cols[i % 6 * 6 + j % 6] == c { v.push(px[i * w + j] as i32) } } } v.sort(); v.dedup(); if v[0] < 1200 || v[v.len() - 1] > 15500 || v[v.len() - 1] - v[0] < 40 { continue } tried += 1;
            let ok: Vec<i32> = (1500..2900).filter(|m| v.iter().all(|t| on(*t, *m))).collect(); if !ok.is_empty() && ok[ok.len() - 1] - ok[0] < 40 { est.push((ok[0] + ok[ok.len() - 1]) / 2) } }
        if crate::knob("X_CAM").is_some() { eprintln!("gain colour {c}: {} of {tried} probes on a lattice", est.len()) }
        if tried < 20 || est.len() * 5 < tried { return None } est.sort(); let (lo, hi) = (est[est.len() / 50] - 24, est[est.len() - 1 - est.len() / 50] + 24); let nm = ((hi - lo + 1) as usize).min(NM); let base = if hi - lo + 1 > NM as i32 { (lo + hi) / 2 - NM as i32 / 2 } else { lo };
        ch.push(Ch { on: (0..65536).map(|v| { let mut q = [0u64; NM / 64]; if v < 16384 { for k in 0..nm { if on(v, base + k as i32) { q[k >> 6] |= 1 << (k & 63) } } } q }).collect(), base, nm, cols, c });
    }
    let (mut xs, mut ys) = (borders(px, w, h, &ch, false), borders(px, w, h, &ch, true)); if crate::knob("X_CAM").is_some() { eprintln!("gain window {:?}, {} x {} tiles", ch.iter().map(|c| (c.base, c.nm)).collect::<Vec<_>>(), xs.len(), ys.len()) }
    let mut m = [vec![], vec![]];
    for round in 0..3 {
        let (nx, ny) = (xs.len(), ys.len()); let (cx, cy) = (Gain::index(&xs, w), Gain::index(&ys, h));
        for (k, c) in ch.iter().enumerate() { // misfits of every gain in every tile, then the cheapest map including the cost of writing it down
            let mut n = vec![0u32; nx * ny * c.nm]; for y in 0..h { for x in 0..w { if c.is(y, x) { let q = (cy[y] as usize * nx + cx[x] as usize) * c.nm; let o = &c.on[px[y * w + x] as usize]; for (i, t) in n[q..q + c.nm].iter_mut().enumerate() { *t += 1 - (o[i >> 6] >> (i & 63) & 1) as u32 } } } }
            let mut s: Vec<i32> = (0..nx * ny).map(|q| (0..c.nm).min_by_key(|i| n[q * c.nm + i]).unwrap() as i32).collect(); // start: best fit, ties filled from the left / above
            for j in 0..ny { for i in 0..nx { let q = j * nx + i; let r = &n[q * c.nm..(q + 1) * c.nm]; let mn = *r.iter().min().unwrap(); for t in [if i > 0 { s[q - 1] } else { -1 }, if j > 0 { s[q - nx] } else { -1 }] { if t >= 0 && r[t as usize] == mn { s[q] = t; break } } } }
            let bits = |d: i32| if d == 0 { 0.4f32 } else { 2.5 + 1.5 * d.abs() as f32 };
            for _ in 0..8 { let mut ch_ = 0; for j in 0..ny { for i in 0..nx { let q = j * nx + i; let g = |a: usize, b: usize, s: &[i32]| -> f32 { bits(s[b * nx + a] - pred(s, b * nx + a, a, b, nx).0) };
                let old = s[q]; let (mut bt, mut bc) = (old, f32::MAX); let mut cand = [old, old - 1, old + 1, 0, 0, 0, 0, 0]; if i > 0 { cand[3] = s[q - 1] } if j > 0 { cand[4] = s[q - nx] } if i + 1 < nx { cand[5] = s[q + 1] } if j + 1 < ny { cand[6] = s[q + nx] } cand[7] = pred(&s, q, i, j, nx).0;
                for t in cand { if t < 0 || t >= c.nm as i32 { continue } s[q] = t; let mut z = 9.0 * n[q * c.nm + t as usize] as f32; if q > 0 { z += g(i, j, &s) } if i + 1 < nx { z += g(i + 1, j, &s) } if j + 1 < ny { z += g(i, j + 1, &s); if i + 1 < nx { z += g(i + 1, j + 1, &s) } } if z < bc { bc = z; bt = t } }
                s[q] = bt; if bt != old { ch_ += 1 } } } if ch_ == 0 { break } }
            m[k] = s.iter().map(|t| t + c.base).collect();
        }
        if round == 2 { break } if crate::knob("X_CAMXY").is_some() { eprintln!("xs {:?}\nys {:?}", xs, ys) }
        // drop borders nothing changes across, then nudge the others by a few pixels to the place with the fewest misfits
        let mut kx: Vec<usize> = (0..nx).filter(|i| *i == 0 || (0..ny).any(|j| m.iter().any(|m| m[j * nx + i] != m[j * nx + i - 1]))).map(|i| xs[i]).collect(); let mut ky: Vec<usize> = (0..ny).filter(|j| *j == 0 || (0..nx).any(|i| m.iter().any(|m| m[j * nx + i] != m[(j - 1) * nx + i]))).map(|j| ys[j]).collect();
        let g = Gain { xs: xs.clone(), ys: ys.clone(), cx, cy, m: [m[0].clone(), m[1].clone()] };
        for (v, cuts, n, o) in [(false, &mut kx, w, h), (true, &mut ky, h, w)] { for b in cuts.iter_mut() { if *b < 8 || *b + 8 > n { continue } let mut e = [0i32; 9]; // shift -4..4
            for d in 0..8usize { let i = *b - 4 + d; let (mut l, mut r) = (0i32, 0i32); for t in 0..o { let (y, x) = if v { (i, t) } else { (t, i) }; for (k, c) in ch.iter().enumerate() { if c.is(y, x) { let (ml, mr) = if v { (g.at(*b - 5, x, k), g.at(*b + 4, x, k)) } else { (g.at(y, *b - 5, k), g.at(y, *b + 4, k)) }; let p = px[y * w + x]; l += !c.ok(p, (ml - c.base) as usize) as i32; r += !c.ok(p, (mr - c.base) as usize) as i32 } } }
                for s in 0..9 { e[s] += if s > d { l } else { r } } }
            let z = (0..9).min_by_key(|s| (e[*s], s.abs_diff(4))).unwrap(); *b = *b + z - 4 } }
        kx.dedup(); ky.dedup(); xs = kx; ys = ky;
    }
    let (cx, cy) = (Gain::index(&xs, w), Gain::index(&ys, h)); let [a, b] = m; let g = Gain { xs, ys, m: [a, b], cx, cy };
    let (mut bad, mut n) = ([0usize; 2], [0usize; 2]); for y in 0..h { for x in 0..w { for (k, c) in ch.iter().enumerate() { if c.is(y, x) { n[k] += 1; bad[k] += !on(px[y * w + x] as i32, g.at(y, x, k)) as usize } } } }
    if crate::knob("X_CAM").is_some() { eprintln!("gain map {} x {} tiles, off the lattice: red {:.4}%, blue {:.4}%", g.xs.len(), g.ys.len(), 100.0 * bad[0] as f64 / n[0] as f64, 100.0 * bad[1] as f64 / n[1] as f64) }
    if (bad[0] + bad[1]) * 6 < n[0] + n[1] { Some(g) } else { None }
}

// ------------------------------------------------------------------ filled pixels
pub type Rule = &'static [(i8, i8, u8)]; // (dy, dx, weight / 256)
pub const RA: [Rule; 9] = [&[(0, -1, 88), (1, 0, 88), (-1, 1, 80)], &[(1, 0, 172), (-2, 0, 84)], &[(0, -1, 172), (0, 2, 84)], &[(-1, 1, 128), (1, -1, 128)], &[(-2, -1, 128), (2, 1, 128)], &[(-1, -2, 128), (1, 2, 128)], &[(0, -1, 64), (1, 0, 64), (-2, -1, 64), (1, 2, 64)], &[(3, 3, 128), (3, 3, 128)], &[(-3, -3, 128), (-3, -3, 128)]];
pub const RB: [Rule; 7] = [&[(-1, 1, 128), (1, -1, 128)], &[(-1, 0, 172), (2, 0, 84)], &[(-2, -1, 128), (2, 1, 128)], &[(-1, -2, 128), (1, 2, 128)], &[(-1, 0, 64), (-1, -2, 64), (1, 2, 128)], &[(3, 3, 128), (3, 3, 128)], &[(-3, -3, 128), (-3, -3, 128)]];
/// The camera's own test: sums of absolute differences along one direction, taken after dropping the low four bits.
/// Vertical, horizontal, two diagonals, two slants, the two sides to copy from; second table also four red / blue pairs.
type Pairs = &'static [(i8, i8, i8, i8)];
const DA: [Pairs; 8] = [
    &[(-2, 0, 1, 0), (1, 2, 3, 2), (1, -1, 3, -1), (-3, -1, -2, -1), (-1, 1, 2, 1), (-2, -3, 1, -3), (1, -3, 3, -3), (1, 0, 3, 0), (0, 2, 1, 2), (-2, 3, 1, 3), (-1, -2, 2, -2), (-3, 3, -2, 3), (-3, 0, -2, 0), (-3, 2, -2, 2), (0, -1, 1, -1), (-2, -1, 0, -1), (-2, 2, 0, 2)],
    &[(-2, 2, -2, 3), (1, 2, 1, 3), (1, 0, 1, 2), (-2, -1, -2, 0), (0, -1, 0, 2), (1, -1, 1, 0), (3, -1, 3, 0), (3, -3, 3, -1), (-3, -1, -3, 2), (1, -3, 1, -1), (-3, -1, -3, 0), (-2, 0, -2, 2), (-1, -2, -1, 1), (-2, -3, -2, -1), (-3, 2, -3, 3), (3, -1, 3, 2), (2, -2, 2, 1)],
    &[(2, 1, 3, 0), (-2, -1, -1, -2), (1, -1, 2, -2), (-2, 0, 1, -3), (2, -2, 3, -3), (1, 2, 2, 1), (-3, 3, -2, 2), (-2, 2, -1, 1), (-3, 0, -2, -1), (-3, 2, 0, -1), (-2, 3, 1, 0), (0, 2, 3, -1), (-1, 1, 1, -1)],
    &[(-2, -3, 1, 0), (0, -1, 1, 0), (-3, -1, -1, 1), (0, 2, 1, 3), (1, 0, 2, 1), (-1, 1, 0, 2), (-2, 0, -1, 1), (-2, -1, 1, 2), (-3, -1, -2, 0), (-1, 1, 1, 3), (1, -3, 2, -2), (2, -2, 3, -1), (-3, 2, -2, 3), (-2, -3, -1, -2), (2, 1, 3, 2), (-1, -2, 0, -1), (0, -1, 3, 2)],
    &[(-2, -1, 2, 1), (-2, -4, 2, -2), (-3, 0, -1, 1), (-2, 2, 2, 4), (1, -1, 3, 0), (-3, -3, -1, -2), (-1, -2, 1, -1), (1, 2, 3, 3), (-1, 1, 1, 2)],
    &[(-3, 0, -2, 2), (2, -2, 3, 0), (1, 2, 2, 4), (-2, -4, -1, -2), (-3, -3, -2, -1), (-1, -2, 1, 2), (2, 1, 3, 3), (1, -1, 2, 1), (-2, -1, -1, 1)],
    &[(0, -1, 3, 2), (-1, 1, 2, 4)],
    &[(-2, -4, 1, -1), (-4, -2, -1, 1)],
];
const DB: [Pairs; 9] = [
    &[(-3, -3, -1, -3), (-3, -2, -1, -2), (-3, 0, -1, 0), (-3, 1, -1, 1), (-3, 3, -1, 3), (-1, -3, 2, -3), (-1, -2, 2, -2), (-1, 0, 2, 0), (-1, 1, 2, 1), (-1, 3, 2, 3), (2, -3, 3, -3), (2, -2, 3, -2), (2, 0, 3, 0), (2, 1, 3, 1), (2, 3, 3, 3)],
    &[(-3, -3, -3, -2), (-3, -2, -3, 0), (-3, 0, -3, 1), (-3, 1, -3, 3), (-1, -3, -1, -2), (-1, -2, -1, 0), (-1, 0, -1, 1), (-1, 1, -1, 3), (2, -3, 2, -2), (2, -2, 2, 0), (2, 0, 2, 1), (2, 1, 2, 3), (3, -3, 3, -2), (3, -2, 3, 0), (3, 0, 3, 1), (3, 1, 3, 3)],
    &[(-3, 0, -2, -1), (-3, 3, -2, 2), (-2, -1, -1, -2), (-2, 2, -1, 1), (-1, -2, 1, -4), (-1, 0, 2, -3), (-1, 1, 1, -1), (-1, 3, 2, 0), (-1, 4, 1, 2), (1, -1, 2, -2), (1, 2, 2, 1), (2, -2, 3, -3), (2, 1, 3, 0)],
    &[(-3, -2, -2, -1), (-3, 1, -2, 2), (-2, -4, -1, -3), (-2, -1, -1, 0), (-2, 2, -1, 3), (-1, -3, 1, -1), (-1, -2, 2, 1), (-1, 0, 1, 2), (-1, 1, 2, 4), (1, -4, 2, -3), (1, -1, 2, 0), (1, 2, 2, 3), (2, -3, 3, -2), (2, 0, 3, 1), (2, 3, 3, 4)],
    &[(-2, -1, 2, 1), (-1, 4, 1, 5), (-1, -2, 1, -1), (-3, 0, -1, 1), (1, -4, 3, -3), (-1, 1, 1, 2), (1, -1, 3, 0), (-3, 3, -1, 4), (-3, -3, -1, -2), (-1, -5, 1, -4), (1, 2, 3, 3)],
    &[(2, 1, 3, 3), (2, -2, 3, 0), (1, -4, 2, -2), (-3, 0, -2, 2), (1, -1, 2, 1), (1, 2, 2, 4), (-2, -1, -1, 1), (-3, -3, -2, -1), (-2, -4, -1, -2), (-1, -2, 1, 2), (-2, 2, -1, 4)],
    &[(-1, 1, 2, 4), (1, -1, 4, 2)],
    &[(-4, -3, -1, 0), (-2, -4, 1, -1)],
    &[(0, -1, 2, -1), (-3, 2, -1, 2), (0, 2, 2, 2), (-3, -1, -1, -1)],
];

/// kind: 0 = a real sample; otherwise 1 + rule set (0, 1) + 2 * mirrored. `off`: what the camera adds before dropping the bits.
#[derive(Clone, PartialEq, Debug)] pub struct Sites { pub kind: [[u8; 3]; 12], pub off: u8 }
impl Sites {
    #[inline(always)] pub fn is(&self, y: usize, x: usize) -> bool { self.kind[y % 12][x % 3] != 0 }
    fn rules(kind: u8, st: isize) -> Vec<Vec<(isize, i32)>> { let k = kind - 1; let f: isize = if k & 2 != 0 { -1 } else { 1 }; let r: &[Rule] = if k & 1 == 0 { &RA } else { &RB }; r.iter().map(|r| r.iter().map(|t| (t.0 as isize * st + f * t.1 as isize, t.2 as i32)).collect()).collect() }
    fn pairs(kind: u8, st: isize) -> Vec<Vec<(isize, isize)>> { let k = kind - 1; let f: isize = if k & 2 != 0 { -1 } else { 1 }; let r: &[Pairs] = if k & 1 == 0 { &DA } else { &DB }; r.iter().map(|r| r.iter().map(|t| (t.0 as isize * st + f * t.1 as isize, t.2 as isize * st + f * t.3 as isize)).collect()).collect() }
}
/// Which green positions of the 12 x 3 grid were filled in, and by which rule set. The same position six rows further on is a
/// measured pixel with the same surroundings and serves as control. Second result: most hits are near misses, so the pixels
/// were probably scaled after the filling (see under.rs).
pub fn find_sites(px: &[u16], w: usize, h: usize, cols: &[u8]) -> Option<(Sites, bool)> {
    if cols.len() != 36 || w < 96 || h < 96 { return None } let mut s = Sites { kind: [[0; 3]; 12], off: 0 }; let dbg = crate::knob("X_CAM").is_some(); let mut hit = [[[[0.0f32; 2]; 5]; 3]; 12];
    for r in 0..12 { for c in 0..3 { if cols[r % 6 * 6 + c] != 1 || cols[r % 6 * 6 + c + 3] != 1 { continue } for kind in 1..=4u8 { let k = kind - 1; let f = if k & 2 != 0 { -1i32 } else { 1 }; let rs: &[Rule] = if k & 1 == 0 { &RA } else { &RB };
        if rs.iter().any(|q| q.iter().any(|t| [0, 3].iter().any(|z| cols[(r as i32 + 12 + t.0 as i32) as usize % 6 * 6 + (c as i32 + z + 12 + f * t.1 as i32) as usize % 6] != 1))) { continue }
        let (mut n, mut a) = (0u32, [0u32; 2]); let step = (h / 12 * w / 3 / 30000).max(1); let mut q = 0; let mut y = r + 12; while y + 12 < h { let mut x = c + 12; while x + 12 < w { q += 1; if q % step == 0 { let i = y * w + x; let v = px[i] as i32;
            let (mut lo, mut hi, mut d) = (i32::MAX, 0, i32::MAX); for t in rs { let e = t.iter().map(|t| px[(i as isize + t.0 as isize * w as isize + (f * t.1 as i32) as isize) as usize] as i32 * t.2 as i32).sum::<i32>() >> 8; lo = lo.min(e); hi = hi.max(e); d = d.min((e - v).abs()) } if hi - lo >= 24 { n += 1; a[0] += (d == 0) as u32; a[1] += (d <= 2) as u32 } } x += 3 } y += 12 }
        if n > 100 { hit[r][c][kind as usize] = [a[0] as f32 / n as f32, a[1] as f32 / n as f32] } } } }
    // the layout is always the same: one site in row r, and four rows below it one in the same column and perhaps one to its left
    let gain = |r: usize, c: usize, k: usize| { let (a, b) = (hit[r % 12][c % 3][k], hit[(r + 6) % 12][c % 3][k]); (a[0] - b[0], a[1] - b[1]) }; let mut top = (0.08f32, 99, 0);
    for r in 0..12 { for c in 0..3 { let v: f32 = [(r, c, 1), (r + 4, c + 2, 2), (r + 4, c, 4)].iter().map(|t| { let g = gain(t.0, t.1, t.2); g.0.max(g.1).max(0.0) }).sum(); let g = gain(r, c, 1); if g.0.max(g.1) > 0.04 && v > top.0 { top = (v, r, c) } } }
    if top.1 == 99 { return None } let mut near = false;
    for (r, c, k) in [(top.1, top.2, 1), (top.1 + 4, top.2 + 2, 2), (top.1 + 4, top.2, 4)] { let g = gain(r, c, k); if dbg { eprintln!("row {} column {}: filled in, exact {:.3}, roughly {:.3} (rule set {k})", r % 12, c % 3, g.0, g.1) } if g.0.max(g.1) > 0.03 { s.kind[r % 12][c % 3] = k as u8; near |= g.1 > g.0 + 0.03 } }
    Some((s, near))
}
/// The right offset makes the camera's choice an almost exact function of its direction sums.
pub fn find_offset(px: &[u16], w: usize, h: usize, s: &mut Sites, u: Option<&crate::under::Under>) {
    let own = u.map(|u| u.plane16(px, w, h)); let pl: &[u16] = own.as_deref().unwrap_or(px);
    let mut at: Vec<(usize, usize, u8)> = vec![]; for y in 12..h.saturating_sub(12) { for c in 0..3 { let kd = s.kind[y % 12][c]; if kd == 0 { continue } let mut x = 12 + c; while x + 12 < w { at.push((y * w + x, c, kd)); x += 3 } } }
    let step = (at.len() / 60000).max(1); let ks: Vec<u8> = (1..=4).filter(|k| s.kind.iter().flatten().any(|q| q == k)).collect(); let mut n: Vec<(usize, usize, usize)> = vec![]; // sample, geometry, rule
    let ru: Vec<_> = ks.iter().map(|k| Sites::rules(*k, w as isize)).collect(); let pr: Vec<_> = ks.iter().map(|k| Sites::pairs(*k, w as isize)).collect();
    for (i, _, kd) in at.iter().step_by(step) { let g = ks.iter().position(|k| k == kd).unwrap(); let gt = u.map_or(0, |u| u.at(*i / w, *i % w)); let e: Vec<i32> = ru[g].iter().map(|r| { let e = r.iter().map(|t| pl[(*i as isize + t.0) as usize] as i32 * t.1).sum::<i32>() >> 8; if gt > 0 { crate::under::put(e, gt) } else { e } }).collect(); let v = px[*i] as i32; if e.iter().max().unwrap() - e.iter().min().unwrap() < 12 || e.iter().filter(|e| **e == v).count() != 1 { continue } n.push((*i, g, e.iter().position(|e| *e == v).unwrap())) }
    let mut best = (f64::MAX, 0u8);
    for off in 0..16i32 { let mut t = vec![0u32; 2 * 6561 * 9]; for (i, g, r) in &n { let q = |o: isize| (pl[(*i as isize + o) as usize] as i32 + off) >> 4; let mut k = 0usize; for p in &pr[*g][..4] { let l = p.iter().map(|p| (q(p.0) - q(p.1)).abs()).sum::<i32>() >> 4; k = k * 9 + l.min(8) as usize } t[((ks[*g] as usize - 1 & 1) * 6561 + k) * 9 + r] += 1 }
        let mut c = 0.0f64; for t in t.chunks(9) { let m: u32 = t.iter().sum(); if m > 0 { c += m as f64 * (m as f64).log2(); for v in t { if *v > 0 { c -= *v as f64 * (*v as f64).log2() } } } } if c < best.0 - 1e-9 { best = (c, off as u8) } }
    s.off = best.1;
}
/// Which rule did the camera pick, or did it keep the measured value? A small network on the camera's own direction sums,
/// trained on the fly by encoder and decoder alike.
pub struct Chooser { pub k: usize, rb: bool, at: u8, seen: Vec<(u8, Vec<Vec<(isize, i32)>>, Vec<Vec<(isize, isize)>>)>, rules: Vec<Vec<(isize, i32)>>, pairs: Vec<Vec<(isize, isize)>>, n: usize, m: usize, w1: Vec<f32>, g1: Vec<f32>, w2: Vec<f32>, g2: Vec<f32>, f: Vec<f32>, h: Vec<f32>, lr: f32, t: f32, pub e: Vec<i32>, pub p: Vec<f32> }
const HN: usize = 64;
impl Chooser {
    pub fn new(kind: u8, st: isize, rb: bool) -> Self {
        let rules = Sites::rules(kind, st); let k = rules.len(); let pairs = Sites::pairs(kind, st); let m = 54 + 45 + 10 + k * (k - 1) / 2 + 1 + 3 * (k + 1) + 2; let n = (m + 7) / 8 * 8;
        let mut s = 7u32; let mut rnd = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / 16777216.0 - 0.5 };
        let w1 = (0..n * HN).map(|_| rnd() * 0.3).collect(); let w2 = (0..(HN + 1) * (k + 1)).map(|_| rnd() * 0.1).collect();
        Chooser { k, rb, at: kind, seen: vec![], rules, pairs, n, m, w1, g1: vec![1e-3; n * HN], w2, g2: vec![1e-3; (HN + 1) * (k + 1)], f: vec![0.0; n], h: vec![0.0; HN + 1], lr: 0.006, t: 0.0, e: vec![0; k], p: vec![0.0; k + 1] }
    }
    /// use the geometry of another kind of site (mirrored or not)
    pub fn aim(&mut self, kind: u8, st: isize) { if self.at == kind { return }
        if let Some(q) = self.seen.iter().position(|q| q.0 == kind) { std::mem::swap(&mut self.rules, &mut self.seen[q].1); std::mem::swap(&mut self.pairs, &mut self.seen[q].2); self.seen[q].0 = self.at } else { let (a, b) = (std::mem::replace(&mut self.rules, Sites::rules(kind, st)), std::mem::replace(&mut self.pairs, Sites::pairs(kind, st))); self.seen.push((self.at, a, b)) } self.at = kind }
    /// values of all rules at sample `i` of the mosaic buffer
    pub fn eval(&mut self, d: &[f32], i: usize) -> f32 { let mut m = 0.0; for (e, r) in self.e.iter_mut().zip(&self.rules) { *e = r.iter().map(|t| d[(i as isize + t.0) as usize] as i32 * t.1).sum::<i32>() >> 8; m += *e as f32 } m / self.k as f32 }
    /// which outcomes fit the value `v`; bit k = none of the rules
    pub fn mask(&self, v: i32) -> u16 { let mut b = 0u16; for (a, e) in self.e.iter().enumerate() { b |= ((*e == v) as u16) << a } if b == 0 { 1 << self.k } else { b } }
    /// probabilities of the rules (and of "none of them", last); `q` = 1 / noise, `near`: outcomes to the left, above, and next door
    pub fn predict(&mut self, d: &[f32], i: usize, q: f32, off: i32, near: [u16; 3]) {
        let at = |o: isize| (d[(i as isize + o) as usize] as i32 + off) >> 4; let mut s = [0i32; 9]; for (s, p) in s.iter_mut().take(if self.rb { 9 } else { 8 }).zip(&self.pairs) { for p in p { *s += (at(p.0) - at(p.1)).abs() } }
        let f = &mut self.f; for v in f.iter_mut() { *v = 0.0 } let mut j = 0;
        for k in 0..6 { let l = s[k] >> 4; f[j] = l.min(8) as f32 * 0.25; f[j + 1] = s[k].min(160) as f32 * 0.025; if l < 7 { f[j + 2 + l as usize] = 1.0 } j += 9 }
        for a in 0..6 { for b in 0..a { let t = (s[a] >> 4) - (s[b] >> 4); f[j] = t.max(-3).min(3) as f32 * 0.5; if t == 0 { f[j + 1] = 1.0 } if t > 0 { f[j + 2] = 1.0 } j += 3 } }
        for k in 6..if self.rb { self.pairs.len() } else { 8 } { f[j] = s[k].min(24) as f32 * 0.125; f[j + 1] = s[k].min(6) as f32 / 3.0; if s[k] < 2 { f[j + 2] = 1.0 } j += 3 } j = 108; f[j] = (s[6] - s[7]).max(-4).min(4) as f32 * 0.5; j += 1;
        for a in 0..self.k { for b in 0..a { f[j] = ((self.e[a] - self.e[b]).abs() as f32 * q * 0.5).min(4.0); j += 1 } } f[j] = ln(q) * -0.33; j += 1;
        for b in near { for a in 0..=self.k { if b >> a & 1 == 1 { f[j] = 1.0 } j += 1 } } if near[2] != 0 { f[j] = 1.0 } j += 1; f[j] = 1.0; debug_assert!(j + 1 == self.m);
        for (h, w) in self.h[..HN].iter_mut().zip(self.w1.chunks_exact(self.n)) { let mut t = [0.0f32; 8]; for (x, y) in self.f.chunks_exact(8).zip(w.chunks_exact(8)) { for z in 0..8 { t[z] += x[z] * y[z] } } let mut s = 0.0; for z in t { s += z } *h = if s > 0.0 { s } else { 0.0 } } self.h[HN] = 1.0;
        let mut mx = f32::MIN; for (p, w) in self.p.iter_mut().zip(self.w2.chunks_exact(HN + 1)) { let mut s = 0.0; for (a, b) in self.h.iter().zip(w) { s += a * b } *p = s; if s > mx { mx = s } }
        let mut t = 0.0; for p in self.p.iter_mut() { *p = exp(*p - mx) + 1e-5; t += *p } for p in self.p.iter_mut() { *p /= t }
    }
    /// learn from what was really there
    pub fn learn(&mut self, mask: u16) { let l: [f32; 16] = std::array::from_fn(|a| (mask >> a & 1) as f32); self.learn_from(&l) }
    /// the same with a likelihood for every outcome
    pub fn learn_from(&mut self, like: &[f32; 16]) {
        const DE: f32 = 0.999; let lr = self.lr * (0.15 + 0.85 * 30000.0 / (30000.0 + self.t)); self.t += 1.0; let mut s = 0.0; for a in 0..=self.k { s += self.p[a] * like[a] }
        let mut back = [0.0f32; HN + 1];
        for a in 0..=self.k { let g = self.p[a] - self.p[a] * like[a] / s; if g.abs() < 1e-3 { continue } let r = a * (HN + 1)..(a + 1) * (HN + 1);
            for ((w, q), (h, b)) in self.w2[r.clone()].iter_mut().zip(&mut self.g2[r]).zip(self.h.iter().zip(&mut back)) { *b += g * *w; let t = g * h; *q = *q * DE + t * t * (1.0 - DE); *w -= lr * t / (q.sqrt() + 1e-4) } }
        for a in 0..HN { if self.h[a] <= 0.0 || back[a].abs() < 1e-4 { continue } let g = back[a]; let r = a * self.n..(a + 1) * self.n; for ((w, q), f) in self.w1[r.clone()].iter_mut().zip(&mut self.g1[r]).zip(&self.f) { let t = g * f; *q = *q * DE + t * t * (1.0 - DE); *w -= lr * 0.5 * t / (q.sqrt() + 1e-4) } }
    }
}
