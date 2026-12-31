//! Wide-area context: exact integer box sums of already-coded samples, prediction errors and signed residuals.
//! Every box is described by a row window relative to the current row and a column range relative to the current column.
use crate::model::{Cfa, PAD};
pub const NW: usize = 67; pub const NONE: f32 = -1.0;
/// Column sums over a sliding window of rows [y+lo, y+hi), restricted to some phases, plus their running totals along x.
struct Band { lo: isize, hi: isize, a: isize, b: isize, s: Vec<u32>, c: Vec<u32>, ps: Vec<u32>, pc: Vec<u32>, cols: std::rc::Rc<Vec<Vec<usize>>> }
impl Band {
    fn new(lo: isize, hi: isize, w: usize, cols: &std::rc::Rc<Vec<Vec<usize>>>) -> Self { Band { lo, hi, a: 0, b: 0, s: vec![0; w], c: vec![0; w], ps: vec![0; w + 1], pc: vec![0; w + 1], cols: cols.clone() } }
    fn row<F: Fn(usize) -> u32>(&mut self, r: usize, add: bool, st: usize, get: &F) {
        let p = self.cols.len(); let w = self.s.len(); let o = (r + PAD) * st + PAD;
        for &c0 in &self.cols[r % p] { let mut x = c0; while x < w {
            let v = get(o + x);
            if add { self.s[x] = self.s[x].wrapping_add(v); self.c[x] += 1 } else { self.s[x] = self.s[x].wrapping_sub(v); self.c[x] -= 1 }
            x += p } }
    }
    fn go<F: Fn(usize) -> u32>(&mut self, y: usize, h: usize, st: usize, get: &F) {
        let cl = |v: isize| v.max(0).min(h as isize); let (a, b) = (cl(y as isize + self.lo), cl(y as isize + self.hi));
        while self.b < b { let r = self.b as usize; self.row(r, true, st, get); self.b += 1 }
        while self.a < a { let r = self.a as usize; self.row(r, false, st, get); self.a += 1 }
        let (mut t, mut n) = (0u32, 0u32);
        for x in 0..self.s.len() { t = t.wrapping_add(self.s[x]); n += self.c[x]; self.ps[x + 1] = t; self.pc[x + 1] = n }
    }
    /// (sum, count) over columns [x+l, x+r)
    #[inline(always)] fn get(&self, x: usize, l: isize, r: isize) -> (u32, u32) {
        let w = self.s.len() as isize; let a = (x as isize + l).max(0).min(w) as usize; let b = (x as isize + r).max(0).min(w) as usize;
        (self.ps[b].wrapping_sub(self.ps[a]), self.pc[b] - self.pc[a])
    }
}
const BO: [isize; 4] = [6, 12, 24, 48];
/// Wide context of one own-colour group.
pub struct Wide {
    ow: Vec<Band>, gr: Vec<Band>, ot: Vec<Band>, no: Vec<Band>, ng: Vec<Band>, nt: Vec<Band>, ru: Vec<Band>, rc: Vec<Band>,
    /// running totals of the current row: own values, own count, own residuals; other colours' residuals and count
    cv: Vec<u32>, cc: Vec<u32>, cr: Vec<u32>, last: usize, or: Vec<u32>, oc: Vec<u32>, before: std::rc::Rc<Vec<Vec<usize>>>,
}
impl Wide {
    pub fn new(cfa: &Cfa, g: usize, pass: usize, w: usize) -> Self {
        let p = cfa.p; let pick = |f: &dyn Fn(usize) -> bool| std::rc::Rc::new((0..p).map(|r| (0..p).filter(|c| f(r * p + c)).collect::<Vec<usize>>()).collect::<Vec<_>>());
        let own = pick(&|q| cfa.grp[q] == g); let gre = pick(&|q| cfa.grp[q] != g && cfa.pass[q] < pass && cfa.col[q] == 1);
        let oth = pick(&|q| cfa.grp[q] != g && cfa.pass[q] < pass && cfa.col[q] != 1); let bef = pick(&|q| cfa.pass[q] < pass);
        let any = |c: &std::rc::Rc<Vec<Vec<usize>>>| c.iter().any(|r| !r.is_empty());
        let mk = |v: &[(isize, isize)], c: &std::rc::Rc<Vec<Vec<usize>>>| if any(c) { v.iter().map(|t| Band::new(t.0, t.1, w, c)).collect() } else { vec![] };
        let cen = |bs: &[isize]| bs.iter().flat_map(|b| [(-b / 2, b / 2), (-3 * b / 2, -b / 2), (b / 2, 3 * b / 2)]).collect::<Vec<_>>();
        Wide { ow: mk(&BO.iter().flat_map(|b| [(-b, 0), (-2 * b, -b)]).collect::<Vec<_>>(), &own), gr: mk(&cen(&BO), &gre), ot: mk(&cen(&BO[..2]), &oth),
            no: mk(&[(-6, 0), (-12, 0), (-24, 0)], &own), ng: mk(&[(-3, 3), (-6, 6), (-12, 12)], &gre), nt: mk(&[(-3, 3)], &oth), ru: mk(&[(-24, 0), (-96, 0)], &own), rc: mk(&[(-12, 12), (-48, 48)], &bef),
            cv: vec![0; w + 1], cc: vec![0; w + 1], cr: vec![0; w + 1], last: 0, or: vec![0; w + 1], oc: vec![0; w + 1], before: bef }
    }
    pub fn row_start(&mut self, y: usize, h: usize, st: usize, d: &[f32], ne: &[u16], rs: &[i16]) {
        let (fv, fn_, fr) = (|i: usize| d[i] as u32, |i: usize| ne[i] as u32, |i: usize| rs[i] as i32 as u32);
        for b in self.ow.iter_mut().chain(&mut self.gr).chain(&mut self.ot) { b.go(y, h, st, &fv) }
        for b in self.no.iter_mut().chain(&mut self.ng).chain(&mut self.nt) { b.go(y, h, st, &fn_) }
        for b in self.ru.iter_mut().chain(&mut self.rc) { b.go(y, h, st, &fr) }
        self.last = 0; let p = self.before.len(); let o = (y + PAD) * st + PAD; let w = self.cv.len() - 1;
        self.or.fill(0); self.oc.fill(0);
        for &c in &self.before[y % p] { let mut x = c; while x < w { self.or[x + 1] = fr(o + x); self.oc[x + 1] = 1; x += p } }
        for x in 0..w { self.or[x + 1] = self.or[x + 1].wrapping_add(self.or[x]); self.oc[x + 1] += self.oc[x] }
    }
    /// record a coded own sample at column x
    #[inline] pub fn push(&mut self, x: usize, v: u32, r: i16) {
        self.fill(x); self.cv[x + 1] = self.cv[x].wrapping_add(v); self.cc[x + 1] = self.cc[x] + 1; self.cr[x + 1] = self.cr[x].wrapping_add(r as i32 as u32); self.last = x + 1;
    }
    #[inline] fn fill(&mut self, x: usize) { let l = self.last; for k in l + 1..=x { self.cv[k] = self.cv[l]; self.cc[k] = self.cc[l]; self.cr[k] = self.cr[l] } if x > l { self.last = x } }
    /// Fill `o` (NW values): 0..48 box means (own, green, other; NONE where a box holds no coded sample), 48..59 log error energy, 59..67 mean residuals.
    pub fn raw(&mut self, x: usize, o: &mut [f32]) {
        self.fill(x); o[..48].fill(NONE); o[48..].fill(0.0); let (m0, mg, mt) = ((), (), ());
        let mean = |t: (u32, u32), _: ()| if t.1 == 0 { NONE } else { t.0 as f32 / t.1 as f32 };
        let en = |t: (u32, u32)| if t.1 == 0 { 0.0 } else { crate::fmath::ln(t.0 as f32 / (t.1 as f32 * 256.0) + 0.05) };
        let rs = |t: (u32, u32)| if t.1 == 0 { 0.0 } else { t.0 as i32 as f32 / (t.1 as f32 * 4.0) };
        for (s, b) in BO.iter().enumerate() { let h = b / 2; let (a, f) = (&self.ow[2 * s], &self.ow[2 * s + 1]);
            o[4 * s] = mean(a.get(x, -3 * h, -h), m0); o[4 * s + 1] = mean(a.get(x, -h, h), m0); o[4 * s + 2] = mean(a.get(x, h, 3 * h), m0); o[4 * s + 3] = mean(f.get(x, -h, h), m0) }
        let l = |b: usize, v: &[u32]| { let a = x.saturating_sub(b); (v[x].wrapping_sub(v[a]), self.cc[x] - self.cc[a]) };
        o[16] = mean(l(12, &self.cv), m0); o[17] = mean(l(48, &self.cv), m0);
        for (k, bands, bs, m) in [(18, &self.gr, &BO[..], mg), (38, &self.ot, &BO[..2], mt)] { if !bands.is_empty() { for (s, b) in bs.iter().enumerate() { let h = b / 2; let c = &bands[3 * s];
            o[k + 5 * s] = mean(c.get(x, -h, h), m); o[k + 5 * s + 1] = mean(c.get(x, -3 * h, -h), m); o[k + 5 * s + 2] = mean(c.get(x, h, 3 * h), m);
            o[k + 5 * s + 3] = mean(bands[3 * s + 1].get(x, -h, h), m); o[k + 5 * s + 4] = mean(bands[3 * s + 2].get(x, -h, h), m) } } }
        for s in 0..2 { let h = BO[s] / 2; let b = &self.no[s]; o[48 + 3 * s] = en(b.get(x, -3 * h, -h)); o[49 + 3 * s] = en(b.get(x, -h, h)); o[50 + 3 * s] = en(b.get(x, h, 3 * h)) }
        o[54] = en(self.no[2].get(x, -12, 12));
        for (s, b) in self.ng.iter().enumerate() { let h = BO[s] / 2; o[55 + s] = en(b.get(x, -h, h)) }
        if let Some(b) = self.nt.first() { o[58] = en(b.get(x, -3, 3)) }
        o[59] = rs(l(24, &self.cr)); o[60] = rs(l(96, &self.cr)); o[61] = rs(self.ru[0].get(x, 0, 1)); o[62] = rs(self.ru[1].get(x, 0, 1));
        let w = self.or.len() - 1; let r = |b: usize| { let (a, e) = (x.saturating_sub(b), (x + b).min(w)); (self.or[e].wrapping_sub(self.or[a]), self.oc[e] - self.oc[a]) };
        o[63] = rs(r(12)); o[64] = rs(r(48));
        if !self.rc.is_empty() { o[65] = rs(self.rc[0].get(x, 0, 1)); o[66] = rs(self.rc[1].get(x, 0, 1)) }
    }
}
