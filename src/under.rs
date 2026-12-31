//! Bodies of the X-T3 generation filled the autofocus sites first and only then scaled every green position of the 6 x 6
//! pattern down by g / 2048 with g = 0..8, each position with its own map that changes from tile to tile. The encoder finds
//! the 20 maps and stores them; both sides undo the scaling before they repeat the camera's averages.
use crate::{ac::Coder, cam::{Gain, Num, Rule, Sites, RA, RB}};
const BL: i32 = 1022; pub const NG: usize = 20; const TOP: i32 = 8; const MID: i32 = 192; // the camera adds 0, 128, 256 or 384 before rounding down
/// value before scaling by (2048 - g) / 2048
fn undo(v: i32, g: i32) -> i32 { if g == 0 { return v } let m = 2048 - g; let t = (v - BL) * 2048 - MID; (BL + t.div_euclid(m) + (t.rem_euclid(m) != 0) as i32).max(0).min(65535) }
#[inline(always)] pub fn put(e: i32, g: i32) -> i32 { BL + (((e - BL) * (2048 - g) + MID) >> 11) }
pub struct Under { pub xs: Vec<usize>, pub ys: Vec<usize>, pub g: Vec<[u8; NG]>, cx: Vec<u32>, cy: Vec<u32>, id: [u8; 36], lut: Vec<u16> }
fn classes(cols: &[u8]) -> [u8; 36] { let mut id = [255u8; 36]; let mut k = 0; for q in 0..36 { if cols[q] == 1 && k < NG as u8 { id[q] = k; k += 1 } } id }
impl Under {
    fn new(xs: Vec<usize>, ys: Vec<usize>, g: Vec<[u8; NG]>, w: usize, h: usize, cols: &[u8]) -> Self {
        let (cx, cy) = (Gain::index(&xs, w), Gain::index(&ys, h)); let mut lut = vec![0u16; (TOP as usize + 1) * 65536]; for k in 0..=TOP { for v in 0..65536 { lut[k as usize * 65536 + v] = undo(v as i32, k) as u16 } }
        Under { xs, ys, g, cx, cy, id: classes(cols), lut }
    }
    /// scaling of this sample; 0 for red and blue
    #[inline(always)] pub fn at(&self, y: usize, x: usize) -> i32 { let q = self.id[y % 6 * 6 + x % 6]; if q == 255 { 0 } else { self.g[self.cy[y] as usize * self.xs.len() + self.cx[x] as usize][q as usize] as i32 } }
    #[inline(always)] pub fn raw(&self, v: i32, g: i32) -> i32 { self.lut[g as usize * 65536 + v as usize] as i32 }
    /// `d` with the scaling undone; same layout: rows of `st`, border `pad` (positions beyond the edge use the nearest tile)
    pub fn plane(&self, d: &[f32], w: usize, h: usize, st: usize, pad: usize) -> Vec<f32> {
        let mut r = d.to_vec(); let nx = self.xs.len(); for y in 0..h + 2 * pad { let t = self.cy[y.saturating_sub(pad).min(h - 1)] as usize * nx; for x in 0..st { let q = self.id[(y + 6 * pad - pad) % 6 * 6 + (x + 6 * pad - pad) % 6]; if q == 255 { continue }
            let g = self.g[t + self.cx[x.saturating_sub(pad).min(w - 1)] as usize][q as usize]; if g > 0 { let v = &mut r[y * st + x]; *v = self.raw(*v as i32, g as i32) as f32 } } } r
    }
    pub fn plane16(&self, px: &[u16], w: usize, h: usize) -> Vec<u16> { let mut r = px.to_vec(); for y in 0..h { for x in 0..w { let g = self.at(y, x); if g > 0 { let v = &mut r[y * w + x]; *v = self.raw(*v as i32, g) as u16 } } } r }
    pub fn code<C: Coder>(c: &mut C, u: Option<&Under>, w: usize, h: usize, cols: &[u8]) -> Under {
        let mut b = Num::new(); let mut cut = [vec![], vec![]];
        for a in 0..2 { let src: &[usize] = u.map_or(&[], |u| if a == 0 { &u.xs } else { &u.ys }); let n = b.num(c, 0, src.len()); let (mut last, mut d0) = (0usize, 0i64);
            for i in 0..n { let d = if C::DEC { 0 } else { (src[i] - last) as i64 - d0 }; let z = b.bit(c, 200, d == 0); let d = if z { 0 } else { let s = b.bit(c, 201, d > 0); let k = b.num(c, 100, (d.unsigned_abs() as usize).max(1) - 1) as i64 + 1; if s { k } else { -k } }; let t = d0 + d; last += t as usize; d0 = t; cut[a].push(last) } }
        let [xs, ys] = cut; let nx = xs.len(); let mut g = vec![[0u8; NG]; nx * ys.len()];
        for q in 0..NG { let mut b = Num::new(); for j in 0..ys.len() { for i in 0..nx { let t = j * nx + i; let (p, k) = pred(&g, q, t, i, j, nx); let v = if C::DEC { 0 } else { u.unwrap().g[t][q] as i32 }; // equal to the prediction? else up or down, then how far
            let v = if b.bit(c, k * 4, v == p) { p } else { let up = if p == 0 { true } else if p == TOP { false } else { b.bit(c, k * 4 + 1, v > p) }; let e = b.num(c, 64, ((v - p).unsigned_abs() as usize).max(1) - 1) as i32 + 1; if up { p + e } else { p - e } }; g[t][q] = v.max(0).min(TOP) as u8 } } }
        Under::new(xs, ys, g, w, h, cols)
    }
}
/// Planar guess from the tiles to the left and above, and a context.
#[inline] fn pred(g: &[[u8; NG]], q: usize, t: usize, i: usize, j: usize, nx: usize) -> (i32, usize) {
    if i > 0 && j > 0 { let (l, a, b) = (g[t - 1][q] as i32, g[t - nx][q] as i32, g[t - nx - 1][q] as i32); let p = (l + a - b).max(0).min(TOP); (p, 3 + (l == b) as usize + 2 * (a == b) as usize + 4 * (p == 0 || p == TOP) as usize) } else if i > 0 { (g[t - 1][q] as i32, 1) } else if j > 0 { (g[t - nx][q] as i32, 2) } else { (0, 0) }
}
/// Everything needed to evaluate one kind of filled site: neighbours (offset, class), rules as (neighbour, weight), own class.
struct Geo { row: usize, col: usize, own: usize, nb: Vec<(isize, usize)>, rules: Vec<Vec<(usize, i32)>>, uses: u32 }
fn geos(s: &Sites, id: &[u8; 36], w: usize) -> Vec<Geo> {
    let mut out = vec![]; for row in 0..12 { for col in 0..6 { let kind = s.kind[row][col % 3]; if kind == 0 { continue } let f = if kind - 1 & 2 != 0 { -1i32 } else { 1 }; let rs: &[Rule] = if kind - 1 & 1 == 0 { &RA } else { &RB };
        let mut nb: Vec<(isize, usize)> = vec![]; let mut uses = 0u32; let own = id[row % 6 * 6 + col] as usize; uses |= 1 << own;
        let rules = rs.iter().map(|r| r.iter().map(|t| { let (dy, dx) = (t.0 as i32, f * t.1 as i32); let o = dy as isize * w as isize + dx as isize; let k = id[(row as i32 + 12 + dy) as usize % 6 * 6 + (col as i32 + 12 + dx) as usize % 6] as usize; uses |= 1 << k; (nb.iter().position(|n| n.0 == o).unwrap_or_else(|| { nb.push((o, k)); nb.len() - 1 }), t.2 as i32) }).collect()).collect();
        out.push(Geo { row, col, own, nb, rules, uses }) } } out
}
struct Fit<'a> { px: &'a [u16], w: usize, h: usize, geo: Vec<Geo>, u: Under }
impl<'a> Fit<'a> {
    /// how well tile `t` is explained, in bits saved; `only`: count just the kinds of sites that involve this class
    fn tile(&self, i: usize, j: usize, only: Option<usize>) -> f32 {
        let (x0, x1) = (self.u.xs[i], *self.u.xs.get(i + 1).unwrap_or(&self.w)); let (y0, y1) = (self.u.ys[j], *self.u.ys.get(j + 1).unwrap_or(&self.h)); self.area(x0, x1, y0, y1, only).0
    }
    fn area(&self, x0: usize, x1: usize, y0: usize, y1: usize, only: Option<usize>) -> (f32, [u32; 3]) {
        let (x0, x1, y0, y1) = (x0.max(6), x1.min(self.w - 6), y0.max(6), y1.min(self.h - 6)); let mut s = 0.0; let mut n = [0u32; 3]; let u = &self.u; let nx = u.xs.len();
        for g in &self.geo { if let Some(q) = only { if g.uses >> q & 1 == 0 { continue } } let mut y = (y0 + 11 - g.row) / 12 * 12 + g.row; if y < y0 { y += 12 }
            while y < y1 { let mut x = (x0 + 5 - g.col) / 6 * 6 + g.col; if x < x0 { x += 6 } while x < x1 { let i = y * self.w + x; let v = self.px[i] as i32; if v > BL + 60 && v < 15900 {
                let mut r = [0i32; 12]; for (r, (o, k)) in r.iter_mut().zip(&g.nb) { let p = (i as isize + o) as usize; let (py, px) = (p / self.w, p % self.w); let gg = u.g[u.cy[py] as usize * nx + u.cx[px] as usize][*k]; *r = u.lut[gg as usize * 65536 + self.px[p] as usize] as i32 }
                let gt = u.g[u.cy[y] as usize * nx + u.cx[x] as usize][g.own] as i32; let mut best = 9; for rl in &g.rules { let mut e = 0; for (k, w) in rl { e += r[*k] * w } let d = (put(e >> 8, gt) - v).abs(); if d < best { best = d } }
                n[2] += 1; if best == 0 { s += 5.0; n[0] += 1 } else if best == 1 { s += 2.5; n[1] += 1 } } x += 6 } y += 12 } } (s, n)
    }
    fn prior(&self, i: usize, j: usize, q: usize) -> f32 { let nx = self.u.xs.len(); let ny = self.u.ys.len(); let one = |a: usize, b: usize| { let t = b * nx + a; let d = self.u.g[t][q] as i32 - pred(&self.u.g, q, t, a, b, nx).0; if d == 0 { 0.3f32 } else { 3.0 + d.abs() as f32 } };
        let mut z = one(i, j); if i + 1 < nx { z += one(i + 1, j) } if j + 1 < ny { z += one(i, j + 1); if i + 1 < nx { z += one(i + 1, j + 1) } } z }
    /// coordinate descent over all tiles and classes; `dirty` marks what is worth another look
    fn sweep(&mut self, dirty: &mut Vec<u32>) -> usize {
        let (nx, ny) = (self.u.xs.len(), self.u.ys.len()); let mut ch = 0; let look = std::mem::replace(dirty, vec![0; nx * ny]);
        for j in 0..ny { for i in 0..nx { let t = j * nx + i; for q in 0..NG { if look[t] >> q & 1 == 0 && dirty[t] >> q & 1 == 0 { continue }
            let old = self.u.g[t][q] as i32; let mut cand = [old, old - 1, old + 1, 0, TOP, old, old, old, old]; if i > 0 { cand[5] = self.u.g[t - 1][q] as i32 } if j > 0 { cand[6] = self.u.g[t - nx][q] as i32 } if i + 1 < nx { cand[7] = self.u.g[t + 1][q] as i32 } if j + 1 < ny { cand[8] = self.u.g[t + nx][q] as i32 }
            let (mut bv, mut bs) = (old, f32::MIN); for (k, v) in cand.iter().enumerate() { if *v < 0 || *v > TOP || cand[..k].contains(v) { continue } self.u.g[t][q] = *v as u8; let s = self.tile(i, j, Some(q)) - self.prior(i, j, q); if s > bs + if k == 1 { 0.01 } else { 0.0 } { bs = s; bv = *v } }
            self.u.g[t][q] = bv as u8; if bv != old { ch += 1; dirty[t] |= !0; if i > 0 { dirty[t - 1] |= 1 << q } if j > 0 { dirty[t - nx] |= 1 << q } if i + 1 < nx { dirty[t + 1] |= 1 << q } if j + 1 < ny { dirty[t + nx] |= 1 << q } } } } }
        ch
    }
    /// move every border to the place that explains most
    fn nudge(&mut self, reach: usize) { let (w, h) = (self.w, self.h);
        for k in 1..self.u.xs.len() { let b = self.u.xs[k]; if b < 24 || b + 24 > w { continue } let mut top = (f32::MIN, b); for s in 0..=2 * reach { let z = b + s - reach; for x in b - reach..b + reach { self.u.cx[x] = if x < z { k as u32 - 1 } else { k as u32 } } let v = self.area(b - reach - 3, b + reach + 3, 0, h, None).0 - 0.01 * z.abs_diff(b) as f32; if v > top.0 { top = (v, z) } } let z = top.1; for x in b - reach..b + reach { self.u.cx[x] = if x < z { k as u32 - 1 } else { k as u32 } } self.u.xs[k] = z }
        for k in 1..self.u.ys.len() { let b = self.u.ys[k]; if b < 24 || b + 24 > h { continue } let mut top = (f32::MIN, b); for s in 0..=2 * reach { let z = b + s - reach; for y in b - reach..b + reach { self.u.cy[y] = if y < z { k as u32 - 1 } else { k as u32 } } let v = self.area(0, w, b - reach - 3, b + reach + 3, None).0 - 0.01 * z.abs_diff(b) as f32; if v > top.0 { top = (v, z) } } let z = top.1; for y in b - reach..b + reach { self.u.cy[y] = if y < z { k as u32 - 1 } else { k as u32 } } self.u.ys[k] = z }
    }
    /// first guess: least squares on "relative deviation from the nearest rule", repeated while the assignment improves
    fn start(&mut self) {
        let (nx, ny) = (self.u.xs.len(), self.u.ys.len()); let nt = nx * ny; let mut g = vec![[0.0f32; NG]; nt]; const TRI: usize = NG * (NG + 1) / 2; const L: usize = TRI + NG;
        for it in 0..12 { let tau = [8.0f32, 8.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 2.0, 2.0, 1.5, 1.5][it]; let mut a = vec![0.0f32; nt * L];
            for ge in &self.geo { let mut y = ge.row + 12; while y + 12 < self.h { let tj = self.u.cy[y] as usize * nx; let mut x = ge.col + 12; while x + 12 < self.w { let i = y * self.w + x; let v = self.px[i] as i32; if v > BL + 150 && v < 15800 { let t = tj + self.u.cx[x] as usize; let gt = &g[t];
                let (mut d1, mut d2, mut k, mut e1) = (1e9f32, 1e9f32, 0, 0.0f32); for (r, rl) in ge.rules.iter().enumerate() { let mut e = 0i32; let mut c = gt[ge.own]; for (n, w) in rl { let nb = ge.nb[*n]; e += self.px[(i as isize + nb.0) as usize] as i32 * w; c -= gt[nb.1] * *w as f32 / 256.0 } let e = e as f32 / 256.0; let d = (v as f32 + 0.3 - e - (e - BL as f32) * c / 2048.0).abs(); if d < d1 { d2 = d1; d1 = d; k = r; e1 = e } else if d < d2 { d2 = d } }
                let lev = e1 - BL as f32; if d1 < (tau * lev / 2048.0).max(1.2) && d2 > 3.0 * d1 + 2.0 { let z = (v as f32 - e1) / lev * 2048.0; let wt = (lev / 2048.0 * lev / 2048.0).min(4.0); let mut row = [0.0f32; NG]; row[ge.own] += 1.0; for (n, w) in &ge.rules[k] { row[ge.nb[*n].1] -= *w as f32 / 256.0 }
                    let a = &mut a[t * L..(t + 1) * L]; let mut o = 0; for p in 0..NG { let q = row[p] * wt; if q != 0.0 { for c in 0..=p { a[o + c] += q * row[c] } a[TRI + p] += q * z } o += p + 1 } } } x += 6 } y += 12 } }
            let r = if it < 5 { 2i32 } else if it < 9 { 1 } else { 0 };
            for j in 0..ny { for i in 0..nx { let mut s = [0.0f64; L]; for dj in -r - 1..=r + 1 { for di in -r - 1..=r + 1 { let (y, x) = (j as i32 + dj, i as i32 + di); if y < 0 || x < 0 || y >= ny as i32 || x >= nx as i32 { continue } let k = if dj.abs() > r || di.abs() > r { 0.15f64 } else { 1.0 }; let t = y as usize * nx + x as usize; for (s, a) in s.iter_mut().zip(&a[t * L..(t + 1) * L]) { *s += k * *a as f64 } } } g[j * nx + i] = solve(&s) } }
        }
        // the largest value of every tile is 0 and all are whole numbers down to -8
        for (t, g) in g.iter().enumerate() { let mut top = (f32::MAX, 0.0f32); for c in -120..=120 { let c = c as f32 * 0.1; let mut z = 0.0; let mut mx = f32::MIN; for v in g { let q = v + c; let n = q.round().max(-TOP as f32).min(0.0); z += ((q - n) * (q - n) * 4.0).min(1.5); mx = mx.max(n) } z += 0.1 * mx.abs(); if z < top.0 { top = (z, c) } } for (q, v) in g.iter().enumerate() { self.u.g[t][q] = (-(v + top.1).round()).max(0.0).min(TOP as f32) as u8 } }
    }
}
fn solve(s: &[f64]) -> [f32; NG] {
    const TRI: usize = NG * (NG + 1) / 2; let mut l = [[0.0f64; NG]; NG]; let mut o = 0; for i in 0..NG { for j in 0..=i { l[i][j] = s[o + j] } l[i][i] += 0.5; o += i + 1 }
    for i in 0..NG { for j in 0..=i { let mut t = l[i][j]; for k in 0..j { t -= l[i][k] * l[j][k] } l[i][j] = if i == j { t.max(1e-9).sqrt() } else { t / l[j][j] } } }
    let mut y = [0.0f64; NG]; for i in 0..NG { let mut t = s[TRI + i]; for k in 0..i { t -= l[i][k] * y[k] } y[i] = t / l[i][i] } for i in (0..NG).rev() { let mut t = y[i]; for k in i + 1..NG { t -= l[k][i] * y[k] } y[i] = t / l[i][i] } std::array::from_fn(|i| y[i] as f32)
}
pub fn find(px: &[u16], w: usize, h: usize, cols: &[u8], s: &Sites) -> Option<Under> {
    let dbg = crate::knob("X_CAM").is_some(); let t0 = std::time::Instant::now(); let ev = crate::knobf; #[allow(non_snake_case)] let (PX, PY) = (ev("X_PX", 97.75), ev("X_PY", 65.25)); let cuts = |n: usize, p: f32, o: f32| { let mut v = vec![0usize]; let mut z = o; while (z as usize) < n - 8 { if z as usize >= 8 { v.push((z + 0.5) as usize) } z += p } v };
    let id = classes(cols); let mut top: Option<(f32, Under)> = None; let whole = w >= 3000; // a cut-out can start anywhere inside a tile
    for oy in (0..if whole { 1 } else { 4 }).map(|k| k as f32 * PY / 4.0) { for ox in (0..if whole { 1 } else { 6 }).map(|k| k as f32 * PX / 6.0) {
        let (xs, ys) = (cuts(w, PX, ox), cuts(h, PY, oy)); let n = xs.len() * ys.len(); let mut f = Fit { px, w, h, geo: geos(s, &id, w), u: Under::new(xs, ys, vec![[0; NG]; n], w, h, cols) }; f.start(); if dbg && whole { let (_, n) = f.area(0, w, 0, h, None); eprintln!("first guess {:.1}s: exact {:.3}, off by one {:.3}", t0.elapsed().as_secs_f32(), n[0] as f32 / n[2] as f32, n[1] as f32 / n[2] as f32) }
        let mut dirty = vec![!0u32; n]; f.sweep(&mut dirty); let v = f.area(0, w, 0, h, None).0; if top.as_ref().map_or(true, |t| v > t.0) { if dbg && !whole { eprintln!("tile start {ox:.0},{oy:.0}: {v:.0}") } top = Some((v, f.u)) } } }
    let mut f = Fit { px, w, h, geo: geos(s, &id, w), u: top?.1 }; let nt = f.u.g.len();
    for round in 0..4 { f.nudge(if round < 2 { 8 } else { 4 }); let mut dirty = vec![!0u32; nt]; let mut c = 0; for _ in 0..3 { c = f.sweep(&mut dirty); if c == 0 { break } } if dbg { let (_, n) = f.area(0, w, 0, h, None); eprintln!("round {round} {:.1}s: exact {:.3}, off by one {:.3}, last changes {c}", t0.elapsed().as_secs_f32(), n[0] as f32 / n[2] as f32, n[1] as f32 / n[2] as f32) } }
    let (_, n) = f.area(0, w, 0, h, None); if crate::knob("X_CAMXY").is_some() { eprintln!("xs {:?}\nys {:?}", f.u.xs, f.u.ys); for q in 0..NG { eprintln!("class {q}"); for j in 0..f.u.ys.len() { eprintln!("{}", (0..f.u.xs.len()).map(|i| f.u.g[j * f.u.xs.len() + i][q].to_string()).collect::<String>()) } } }
    let v = f.area(0, w, 0, h, None).0; let u = std::mem::replace(&mut f.u, Under::new(vec![0], vec![0], vec![[0; NG]], w, h, cols)); let v0 = f.area(0, w, 0, h, None).0; if dbg { eprintln!("bits saved per filled pixel: {:.3} with maps, {:.3} without", v / n[2] as f32, v0 / n[2] as f32) }
    if v > v0 { Some(u) } else { None }
}
