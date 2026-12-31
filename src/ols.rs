//! Covariance field: a 2-D recursive (up / left / right) weighted covariance estimate, kept per
//! segment, so a fresh least-squares predictor costs one small solve per segment.
//!
//! Every element of the Cholesky factor is a plain chain of fused multiply-adds taken in index order,
//! so the result does not depend on vector width, tile shape, compiler or machine.
use crate::{fmath::fma, simd::V};
/// The lower triangle is stored in blocks of 4 columns. Block b holds columns 4b..4b+4 and rows 4b..r, each column contiguous.
/// Row n is the target; rows are padded with zeros to a multiple of 4.
pub struct Field {
    pub n: usize, r: usize, nb: usize, sz: usize, lh: f32, lv: f32, ridge: f32,
    v: Vec<f32>, cell: Vec<f32>, left: Vec<f32>, w: Vec<f32>, chol: Vec<f32>, done: usize,
}
impl Field {
    pub fn new(n: usize, segs: usize, lh: f32, lv: f32, ridge: f32) -> Self {
        let r = (n + 4) / 4 * 4; let nb = (n + 3) / 4; let sz = (0..nb).map(|b| 4 * (r - 4 * b)).sum();
        Field { n, r, nb, sz, lh, lv, ridge, v: vec![0.0; sz * segs], cell: vec![0.0; sz * segs], left: vec![0.0; sz], w: vec![0.0; r], chol: vec![0.0; r * nb * 4], done: 0 }
    }
    pub fn row_start(&mut self) { self.left.fill(0.0); self.cell.fill(0.0); self.done = 0 }
    /// Fold finished segment `s` into its own accumulator (with what lies to its left) and into the running left state.
    pub fn seg_end(&mut self, s: usize) {
        debug_assert_eq!(s, self.done); self.done = s + 1; let r = s * self.sz..(s + 1) * self.sz; let (lh, lv) = (self.lh, self.lv);
        for ((v, c), l) in self.v[r.clone()].iter_mut().zip(&self.cell[r]).zip(&mut self.left) { *v = *v * lv + *c + *l; *l = (*l + *c) * lh }
    }
    /// Ridge-regularised normal equations by a blocked left-looking Cholesky factorisation in single precision.
    pub fn solve(&mut self, s: usize) {
        let (n, r, nb) = (self.n, self.r, self.nb); let v = &self.v[s * self.sz..(s + 1) * self.sz]; let left = &self.left[..self.sz];
        let l = &mut self.chol[..r * nb * 4]; let mut inv = [0.0f32; 4]; let mut iv = [0.0f32; MAXN];
        let mut tr = 0.0f32; { let mut o = 0; for b in 0..nb { let len = r - 4 * b; for c in 0..4 { if 4 * b + c < n { tr += v[o + c * len + c] + left[o + c * len + c] } } o += 4 * len } }
        let rg = tr / n as f32 * self.ridge + 1e-3; let floor = rg * 0.25; let mut o = 0;
        for b in 0..nb {
            let j = 4 * b; let len = r - j;
            // SAFETY: every row index stays below r, every column index below 4 * nb, and block offsets stay below sz (checked by the slices above).
            unsafe {
                let (a, q, lp) = (v.as_ptr().add(o), left.as_ptr().add(o), l.as_mut_ptr());
                let mut d = [[0.0f32; 4]; 4]; // the 4 x 4 block on the diagonal, d[column][row]
                { let t = update::<1>(a, q, lp, r, len, j, j); for c in 0..4 { t[c][0].store(d[c].as_mut_ptr()) } }
                for c in 0..4 {
                    for p in 0..c { let k = -d[p][c]; for i in c..4 { d[c][i] = fma(d[p][i], k, d[c][i]) } }
                    let t = d[c][c] + rg; let g = (if t > floor { t } else { floor }).sqrt(); inv[c] = if j + c < n { 1.0 / g } else { 0.0 }; d[c][c] = g; iv[j + c] = inv[c];
                    for i in c + 1..4 { d[c][i] *= inv[c] }
                }
                for c in 0..4 { for i in 0..4 { *lp.add((j + c) * r + j + i) = d[c][i] } }
                let mut i = j + 4;
                while i + 16 <= r { panel::<4>(a, q, lp, r, len, j, i, &d, &inv); i += 16 }
                if i + 8 <= r { panel::<2>(a, q, lp, r, len, j, i, &d, &inv); i += 8 }
                if i + 4 <= r { panel::<1>(a, q, lp, r, len, j, i, &d, &inv) }
            }
            o += 4 * len;
        }
        // back substitution, four columns at a time
        let w = &mut self.w[..]; w.fill(0.0);
        for b in (0..nb).rev() {
            let j = 4 * b; let mut t = [V::zero(); 4];
            for i in (j + 4..r).step_by(4) { let x = V::load(&w[i..i + 4]); for c in 0..4 { t[c] = t[c].fma(V::load(&l[(j + c) * r + i..(j + c) * r + i + 4]), x) } }
            for c in (0..4).rev() { if j + c >= n { continue } let mut y = l[(j + c) * r + n] - t[c].sum(); for i in c + 1..4 { y = fma(-l[(j + c) * r + j + i], w[j + i], y) } w[j + c] = y * iv[j + c] }
        }
        if n < r { w[n..].fill(0.0) }
    }
    /// `f` holds the n features then the target.
    #[inline]
    pub fn add(&mut self, s: usize, f: &[f32], wt: f32) {
        let mut x = [0.0f32; MAXN]; let r = self.r; x[..=self.n].copy_from_slice(&f[..=self.n]); let x = &x[..r];
        let mut c = &mut self.cell[s * self.sz..(s + 1) * self.sz];
        for b in 0..self.nb {
            let j = 4 * b; let len = r - j; let (h, t) = c.split_at_mut(4 * len); c = t; let x = &x[j..]; let k = [x[0] * wt, x[1] * wt, x[2] * wt, x[3] * wt];
            let (h0, h) = h.split_at_mut(len); let (h1, h) = h.split_at_mut(len); let (h2, h3) = h.split_at_mut(len);
            for ((((x, a), b), c), d) in x.chunks_exact(4).zip(h0.chunks_exact_mut(4)).zip(h1.chunks_exact_mut(4)).zip(h2.chunks_exact_mut(4)).zip(h3.chunks_exact_mut(4)) {
                let x = V::load(x); V::load(a).fma_s(x, k[0]).put(a); V::load(b).fma_s(x, k[1]).put(b); V::load(c).fma_s(x, k[2]).put(c); V::load(d).fma_s(x, k[3]).put(d);
            }
        }
    }
    /// Finish the row: remaining segments, then what lies to the right of each segment.
    pub fn row_end(&mut self) {
        let t = self.sz; for s in self.done..self.v.len() / t { self.seg_end(s) }
        let run = &mut self.left[..]; run.fill(0.0); let lh = self.lh;
        for (v, c) in self.v.chunks_exact_mut(t).zip(self.cell.chunks_exact(t)).rev() { for ((v, c), r) in v.iter_mut().zip(c).zip(run.iter_mut()) { *v += *r; *r = (*r + *c) * lh } }
    }
    #[inline] pub fn predict(&self, f: &[f32]) -> f32 {
        let n = self.n; let (w, f) = (&self.w[..n], &f[..n]); let mut t = [V::zero(); 4]; let (a, b) = (w.chunks_exact(16), f.chunks_exact(16)); let (ra, rb) = (a.remainder(), b.remainder());
        for (a, b) in a.zip(b) { for k in 0..4 { t[k] = t[k].fma(V::load(&a[4 * k..4 * k + 4]), V::load(&b[4 * k..4 * k + 4])) } }
        let mut s = t[0].add(t[2]).add(t[1].add(t[3])).sum(); for (a, b) in ra.iter().zip(rb) { s = fma(*a, *b, s) } s
    }
}
pub const MAXN: usize = 192;
/// Rows i..i+4K of columns j..j+4: covariance minus the part explained by the columns before j.
#[inline(always)]
unsafe fn update<const K: usize>(a: *const f32, q: *const f32, l: *const f32, r: usize, len: usize, j: usize, i: usize) -> [[V; K]; 4] {
    let mut t = [[V::zero(); K]; 4];
    for c in 0..4 { for k in 0..K { let o = c * len + i - j + 4 * k; t[c][k] = V::from(a.add(o)).add(V::from(q.add(o))) } }
    for p in 0..j { let x: [V; K] = std::array::from_fn(|k| V::from(l.add(p * r + i + 4 * k))); let y = V::from(l.add(p * r + j));
        for k in 0..K { t[0][k] = t[0][k].fms_l::<0>(x[k], y) } for k in 0..K { t[1][k] = t[1][k].fms_l::<1>(x[k], y) } for k in 0..K { t[2][k] = t[2][k].fms_l::<2>(x[k], y) } for k in 0..K { t[3][k] = t[3][k].fms_l::<3>(x[k], y) } }
    t
}
/// The same, then divided by the triangle on the diagonal and stored in the factor.
#[inline(always)]
unsafe fn panel<const K: usize>(a: *const f32, q: *const f32, l: *mut f32, r: usize, len: usize, j: usize, i: usize, d: &[[f32; 4]; 4], inv: &[f32; 4]) {
    let mut t = update::<K>(a, q, l, r, len, j, i);
    for c in 0..4 { for p in 0..c { for k in 0..K { t[c][k] = t[c][k].fma_s(t[p][k], -d[p][c]) } } for k in 0..K { t[c][k] = t[c][k].mul_s(inv[c]); t[c][k].store(l.add((j + c) * r + i + 4 * k)) } }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// textbook scalar solver with the same order of operations
    fn plain(a: &[Vec<f32>], n: usize, ridge: f32) -> Vec<f32> {
        let mut tr = 0.0f32; for i in 0..n { tr += a[i][i] } let rg = tr / n as f32 * ridge + 1e-3; let floor = rg * 0.25; let mut l = vec![vec![0.0f32; n + 1]; n + 1]; let mut iv = vec![0.0f32; n];
        for j in 0..n { for i in j..=n { let mut t = a[i][j]; for p in 0..j { t = fma(l[i][p], -l[j][p], t) } if i == j { let t = t + rg; l[j][j] = (if t > floor { t } else { floor }).sqrt(); iv[j] = 1.0 / l[j][j] } else { l[i][j] = t * iv[j] } } }
        let r = (n + 4) / 4 * 4; let nb = (n + 3) / 4; let mut w = vec![0.0f32; r];
        for b in (0..nb).rev() { let j = 4 * b; for c in (0..4).rev() { if j + c >= n { continue } let mut t = [0.0f32; 4]; for i in j + 4..n { t[i % 4] = fma(l[i][j + c], w[i], t[i % 4]) } let s = (t[0] + t[2]) + (t[1] + t[3]); let mut y = l[n][j + c] - s; for i in j + c + 1..(j + 4).min(n) { y = fma((-l[i][j + c]), w[i], y) } w[j + c] = y * iv[j + c] } }
        w.truncate(n); w
    }
    #[test]
    fn matches_plain_order_and_solves() {
        let mut g = 1u32; let mut rnd = || { g = g.wrapping_mul(1664525).wrapping_add(1013904223); ((g >> 8) as f32 / 8388608.0) - 1.0 };
        for n in (1..=40).chain([47, 63, 64, 65, 100, 112, 127, 131]) {
            let mut f = Field::new(n, 3, 0.9, 0.95, 1e-4); f.row_start(); let truth: Vec<f32> = (0..n).map(|_| rnd()).collect(); let mut rows = vec![];
            for _ in 0..4 * n + 8 { let mut x: Vec<f32> = (0..n).map(|_| 50.0 * rnd()).collect(); let y = x.iter().zip(&truth).map(|(a, b)| a * b).sum::<f32>() + 0.5 * rnd(); x.push(y); f.add(1, &x, 0.25); rows.push(x) }
            f.row_end(); f.row_start();
            let mut a = vec![vec![0.0f32; n + 1]; n + 1]; for x in &rows { for j in 0..n { let k = x[j] * 0.25; for i in j..=n { a[i][j] = fma(x[i], k, a[i][j]) } } }
            f.solve(1); let w = plain(&a, n, 1e-4);
            for k in 0..n { assert_eq!(f.w[k].to_bits(), w[k].to_bits(), "n {n} weight {k}: {} {}", f.w[k], w[k]); assert!((f.w[k] - truth[k]).abs() < 0.02, "n {n}: {} vs {}", f.w[k], truth[k]) }
        }
    }
}
