//! Small network that keeps learning while it codes. Every output is a chain of fused multiply-adds taken input by input and
//! every weight update is a fixed chain over the samples of a batch, so results do not depend on vector width, compiler,
//! number of threads or machine. Inputs that are exactly zero are left out of the chains, which does not change them.
use crate::fmath::{exp, fma, squash};
use crate::model::{NF, NK};
use std::{sync::{Arc, mpsc::{channel, Receiver, Sender}}, thread::JoinHandle};
type W = Arc<Vec<f32>>;
/// all weights of one moment; cheap to copy
#[derive(Clone)] struct Weights { w1: Vec<W>, b1: Vec<W>, sk: Vec<W>, w2: W, b2: W, w3: W, b3: W, wo: W, bo: W, t2: W, t3: W }
/// running mean and square of a gradient (Adam)
struct Mom { m: Vec<f32>, v: Vec<f32> }
impl Mom { fn of(w: &W) -> Self { Mom { m: vec![0.0; w.len()], v: vec![0.0; w.len()] } } }
/// what the samples of a batch leave behind for the update, one row per sample
struct Batch { cls: Vec<usize>, x: Vec<f32>, a: Vec<f32>, b: Vec<f32>, r: Vec<f32>, c: Vec<f32>, d: Vec<f32>, e3: Vec<f32>, e2: Vec<f32>, e1: Vec<f32>, ds: Vec<f32>, n: usize }
impl Batch { fn new(every: usize, h1: usize, h2: usize) -> Self { let z = |n: usize| vec![0.0f32; n * every]; Batch { cls: vec![0; every], x: z(NF), a: z(h1), b: z(h2), r: z(h2), c: z(h2), d: z(NK * 3), e3: z(h2), e2: z(h2), e1: z(h1), ds: z(1), n: 0 } } }
/// The learner runs beside the coder and is always exactly one batch behind, so its speed never changes the result.
struct Learner { h1: usize, h2: usize, m: Vec<Mom>, n: Vec<i32>, nall: i32, lr: f32, t0: f32, low: f32, ix: Tmp, spare: Vec<Vec<f32>>, aid: Option<Sender<Half>>, back: Receiver<Half>, hand: Option<JoinHandle<()>> }
/// work on the second layer: batch, step number, weights, transposed weights, biases, and old buffers to use again
struct Half { q: Arc<Batch>, pace: (f32, f32), w2: W, t2: W, b2: W, spare: Vec<Vec<f32>> }
pub struct Net { h1: usize, h2: usize, w: Weights, q: Batch, idle: Option<Batch>, lr: f32, every: usize, ix: Tmp, busy: bool, job: Option<Sender<(Batch, Weights)>>, done: Receiver<(Batch, Weights)>, hand: Option<JoinHandle<()>> }
/// y += sum over k of v[k] * rows[k], in order; `rows` holds where each row starts in `w`. Works on 32 outputs at a time so that they stay in registers.
#[inline(always)]
fn add_rows(v: &[f32], rows: &[u32], w: &[f32], y: &mut [f32]) {
    #[inline(always)] fn block<const L: usize>(v: &[f32], rows: &[u32], w: &[f32], j: usize, y: &mut [f32]) { let mut t: [f32; L] = y[j..j + L].try_into().unwrap(); for (v, r) in v.iter().zip(rows) { let r: &[f32; L] = w[*r as usize + j..*r as usize + j + L].try_into().unwrap(); for k in 0..L { t[k] = fma(*v, r[k], t[k]) } } y[j..j + L].copy_from_slice(&t) }
    let n = y.len(); let mut j = 0; while j + 32 <= n { block::<32>(v, rows, w, j, y); j += 32 } while j + 4 <= n { block::<4>(v, rows, w, j, y); j += 4 } while j < n { block::<1>(v, rows, w, j, y); j += 1 }
}
/// y += sum over the nonzero x[i] of x[i] * w[i*n .. (i+1)*n], in order
#[inline(always)]
fn acc(x: &[f32], w: &[f32], y: &mut [f32], t: &mut Tmp) { let n = y.len(); let mut k = 0; for (i, v) in x.iter().enumerate() { t.v[k] = *v; t.i[k] = (i * n) as u32; k += (*v != 0.0) as usize } add_rows(&t.v[..k], &t.i[..k], w, y) }
struct Tmp { v: Vec<f32>, i: Vec<u32> }
/// transposed copy, in 8 x 8 tiles
fn flip(w: &[f32], n: usize, o: &mut [f32]) {
    let m = w.len() / n; let (n8, m8) = (n / 8 * 8, m / 8 * 8);
    for i in (0..m8).step_by(8) { for j in (0..n8).step_by(8) { let mut t = [[0.0f32; 8]; 8]; for a in 0..8 { let r: &[f32; 8] = w[(i + a) * n + j..(i + a) * n + j + 8].try_into().unwrap(); for b in 0..8 { t[b][a] = r[b] } } for b in 0..8 { o[(j + b) * m + i..(j + b) * m + i + 8].copy_from_slice(&t[b]) } } }
    for i in 0..m { for j in if i < m8 { n8 } else { 0 }..n { o[j * m + i] = w[i * n + j] } }
}
#[inline(always)] fn relu(v: &mut [f32]) { for x in v { *x = if *x > 0.0 { *x } else { 0.0 } } }
/// gradient of `w` = sum over the batch of x (ni inputs per row) times d (n outputs per row), then one Adam step; the rows of `w` are independent
fn learn(w: &mut W, mo: &mut Mom, xs: &[f32], ds: &[f32], n: usize, (step, c2): (f32, f32), scale: f32, spare: &mut Vec<Vec<f32>>) {
    let ni = w.len() / n; let nb = ds.len() / n; let mut g = vec![0.0f32; n]; let mut tv = [0.0f32; 1024]; let mut ti = [0u32; 1024];
    let mut o = match spare.iter().position(|s| s.len() == w.len()) { Some(k) => spare.swap_remove(k), None => vec![0.0; w.len()] };
    for i in 0..ni { g.fill(0.0); let mut k = 0; for q in 0..nb { let v = xs[q * ni + i]; tv[k] = v; ti[k] = (q * n) as u32; k += (v != 0.0) as usize } add_rows(&tv[..k], &ti[..k], ds, &mut g);
        let r = i * n..(i + 1) * n; for ((((o, w), m), v), g) in o[r.clone()].iter_mut().zip(&w[r.clone()]).zip(&mut mo.m[r.clone()]).zip(&mut mo.v[r]).zip(&g) { let g = *g * scale; *m = 0.9 * *m + 0.1 * g; *v = 0.999 * *v + 0.001 * g * g; *o = *w - step * *m / ((*v * c2).sqrt() + 1e-8) } }
    if let Ok(old) = Arc::try_unwrap(std::mem::replace(w, Arc::new(o))) { spare.push(old) }
}
/// step size and scale of the second moment after `t` steps (Adam's bias correction)
fn pace(lr: f32, t: i32) -> (f32, f32) { let pw = |b: f32, end: i32| { let mut r = 1.0f32; if t > end { return 0.0 } for _ in 0..t { r *= b } r }; (lr / (1.0 - pw(0.9, 180)), 1.0 / (1.0 - pw(0.999, 18000))) }
impl Learner {
    /// buffers of weights nobody reads any more
    fn reclaim(&mut self, o: Weights) { let Weights { w1, b1, sk, w2, b2, w3, b3, wo, bo, t2, t3 } = o; for a in w1.into_iter().chain(b1).chain(sk).chain([w2, b2, w3, b3, wo, bo, t2, t3]) { if let Ok(v) = Arc::try_unwrap(a) { if self.spare.len() < 40 { self.spare.push(v) } } } }
    /// one step on the samples of `q`, whose activations were computed with slightly older weights
    fn update(&mut self, mut q: Batch, w: &mut Weights) -> Batch {
        let (h1, h2, nb) = (self.h1, self.h2, q.n); let scale = 1.0 / nb as f32; self.nall += 1; let lr = self.lr * (1.0 / (1.0 + self.nall as f32 / self.t0).sqrt()).max(self.low); let all = pace(lr, self.nall); let ix = &mut self.ix; let sp = &mut self.spare;
        { let q = &mut q; for k in 0..nb { let (r, b, a, d) = (&q.r[k * h2..(k + 1) * h2], &q.b[k * h2..(k + 1) * h2], &q.a[k * h1..(k + 1) * h1], &q.d[k * NK * 3..(k + 1) * NK * 3]); let (e3, e2, e1) = (&mut q.e3[k * h2..(k + 1) * h2], &mut q.e2[k * h2..(k + 1) * h2], &mut q.e1[k * h1..(k + 1) * h1]); let mut dc = [0.0f32; 1024]; let dc = &mut dc[..h2];
            for (i, v) in dc.iter_mut().enumerate() { let w = &w.wo[i * NK * 3..(i + 1) * NK * 3]; let mut t = 0.0; for j in 0..NK * 3 { t = fma(w[j], d[j], t) } *v = t } for j in 0..h2 { e3[j] = if r[j] > 0.0 { dc[j] } else { 0.0 } } e2.fill(0.0); acc(e3, &w.t3, e2, ix); for j in 0..h2 { e2[j] = if b[j] > 0.0 { e2[j] + dc[j] } else { 0.0 } } e1.fill(0.0); acc(e2, &w.t2, e1, ix); for j in 0..h1 { if !(a[j] > 0.0) { e1[j] = 0.0 } } q.ds[k] = (d[NK] + d[NK + 1]) + (d[NK + 2] + d[NK + 3]) } }
        let q = Arc::new(q); let gone = |w: &mut W| std::mem::replace(w, Arc::new(vec![])); let mut old = vec![]; for n in [h1 * h2, h1 * h2, h2] { if let Some(k) = sp.iter().position(|s| s.len() == n) { old.push(sp.swap_remove(k)) } }
        self.aid.as_ref().unwrap().send(Half { q: q.clone(), pace: all, w2: gone(&mut w.w2), t2: gone(&mut w.t2), b2: gone(&mut w.b2), spare: old }).unwrap();
        let one = vec![1.0f32; nb]; const O: usize = NK * 3; let nc = self.n.len(); let (mc, ms) = self.m.split_at_mut(3 * nc); let [mwo, mbo, mw3, mb3] = ms else { unreachable!() };
        learn(&mut w.wo, mwo, &q.c[..nb * h2], &q.d[..nb * O], O, all, scale, sp); learn(&mut w.bo, mbo, &one, &q.d[..nb * O], O, all, scale, sp); learn(&mut w.w3, mw3, &q.b[..nb * h2], &q.e3[..nb * h2], h2, all, scale, sp); learn(&mut w.b3, mb3, &one, &q.e3[..nb * h2], h2, all, scale, sp); turn(&w.w3, h2, &mut w.t3, sp);
        for c in 0..nc { let ks: Vec<usize> = (0..nb).filter(|k| q.cls[*k] == c).collect(); if ks.is_empty() { continue } self.n[c] += 1; let own = pace(lr, self.n[c]); let pick = |v: &[f32], n: usize| -> Vec<f32> { ks.iter().flat_map(|k| v[k * n..(k + 1) * n].iter().copied()).collect() }; let (x, e, s) = (pick(&q.x, NF), pick(&q.e1, h1), pick(&q.ds, 1)); let [m1, m2, m3] = &mut mc[3 * c..3 * c + 3] else { unreachable!() };
            learn(&mut w.w1[c], m1, &x, &e, h1, own, scale, sp); learn(&mut w.b1[c], m2, &one[..ks.len()], &e, h1, own, scale, sp); learn(&mut w.sk[c], m3, &x, &s, 1, own, scale, sp) }
        let h = self.back.recv().unwrap(); w.w2 = h.w2; w.t2 = h.t2; w.b2 = h.b2; sp.extend(h.spare); drop(h.q); let mut q = Arc::try_unwrap(q).ok().unwrap();
        q.n = 0; q
    }
}
fn turn(w: &W, n: usize, o: &mut W, sp: &mut Vec<Vec<f32>>) { let mut b = match sp.iter().position(|s| s.len() == w.len()) { Some(k) => sp.swap_remove(k), None => vec![0.0; w.len()] }; flip(w, n, &mut b); if let Ok(old) = Arc::try_unwrap(std::mem::replace(o, Arc::new(b))) { sp.push(old) } }
impl Drop for Learner { fn drop(&mut self) { self.aid = None; if let Some(h) = self.hand.take() { let _ = h.join(); } } }
impl Drop for Net { fn drop(&mut self) { self.job = None; if let Some(h) = self.hand.take() { while self.done.recv().is_ok() {} let _ = h.join(); } } }
impl Net {
    /// header: 5 little-endian u32 (features, classes, h1, h2, components), then f32 arrays
    pub fn load(d: &[u8]) -> Self {
        let u = |i: usize| u32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap()) as usize; let (nf, nc, h1, h2, nk) = (u(0), u(1), u(2), u(3), u(4)); assert_eq!((nf, nk), (NF, NK));
        let mut o = 20; let mut t = |n: usize| -> Vec<f32> { let r = d[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(); o += 4 * n; r }; let per = |v: Vec<f32>| -> Vec<W> { v.chunks(v.len() / nc).map(|c| Arc::new(c.to_vec())).collect() };
        let (w1, b1, sk) = (per(t(nc * nf * h1)), per(t(nc * h1)), per(t(nc * nf))); let (w2, b2, w3, b3, wo, bo) = (t(h1 * h2), t(h2), t(h2 * h2), t(h2), t(h2 * 3 * nk), t(3 * nk));
        let (mut t2, mut t3) = (vec![0.0f32; h1 * h2], vec![0.0f32; h2 * h2]); flip(&w2, h2, &mut t2); flip(&w3, h2, &mut t3);
        let ev = crate::knobf; let (every, lr) = (ev("X_NB", 32.0) as usize, ev("X_NLR", 2e-4)); let one = |v: Vec<f32>| -> W { Arc::new(v) };
        let w = Weights { w1, b1, sk, w2: one(w2), b2: one(b2), w3: one(w3), b3: one(b3), wo: one(wo), bo: one(bo), t2: one(t2), t3: one(t3) };
        let mut m = vec![]; for c in 0..nc { for v in [&w.w1[c], &w.b1[c], &w.sk[c]] { m.push(Mom::of(v)) } } for v in [&w.wo, &w.bo, &w.w3, &w.b3] { m.push(Mom::of(v)) } let (mut mw2, mut mb2) = (Mom::of(&w.w2), Mom::of(&w.b2));
        let (aid, work) = channel::<Half>(); let (ret2, back) = channel(); let hand2 = std::thread::spawn(move || { for mut h in work { let nb = h.q.n; let scale = 1.0 / nb as f32; let one = vec![1.0f32; nb]; let sp = &mut h.spare; learn(&mut h.w2, &mut mw2, &h.q.a[..nb * h1], &h.q.e2[..nb * h2], h2, h.pace, scale, sp); learn(&mut h.b2, &mut mb2, &one, &h.q.e2[..nb * h2], h2, h.pace, scale, sp); turn(&h.w2, h2, &mut h.t2, sp); if ret2.send(h).is_err() { break } } });
        let tmp = || Tmp { v: vec![0.0; 1025], i: vec![0; 1025] }; let mut l = Learner { h1, h2, m, n: vec![0; nc], nall: 0, lr, t0: ev("X_NT0", 1000.0), low: ev("X_NLOW", 0.1), ix: tmp(), spare: vec![], aid: Some(aid), back, hand: Some(hand2) };
        let (job, todo) = channel::<(Batch, Weights)>(); let (ret, done) = channel(); let hand = std::thread::spawn(move || { let mut old: Option<Weights> = None; for (q, mut w) in todo { let keep = w.clone(); if let Some(o) = old.take() { l.reclaim(o) } let q = l.update(q, &mut w); old = Some(keep); if ret.send((q, w)).is_err() { break } } });
        Net { h1, h2, w, q: Batch::new(every, h1, h2), idle: Some(Batch::new(every, h1, h2)), lr, every, ix: tmp(), busy: false, job: Some(job), done, hand: Some(hand) }
    }
    /// features (already divided by the spread) -> weights, means, inverse scales of the mixture
    pub fn eval(&mut self, cls: usize, f: &[f32; NF], out: &mut [f32; NK * 3]) {
        let (h1, h2) = (self.h1, self.h2); let q = &mut self.q; let k = q.n; let ix = &mut self.ix; let (x, a, b, r, c) = (&mut q.x[k * NF..(k + 1) * NF], &mut q.a[k * h1..(k + 1) * h1], &mut q.b[k * h2..(k + 1) * h2], &mut q.r[k * h2..(k + 1) * h2], &mut q.c[k * h2..(k + 1) * h2]);
        for (x, f) in x.iter_mut().zip(f) { let v = (*f * 1024.0) as i16 as f32 * (1.0 / 1024.0); *x = (if v > 6.0 { 6.0 } else if v < -6.0 { -6.0 } else { v }) * 0.5 }
        let w = &self.w; a.copy_from_slice(&w.b1[cls]); acc(x, &w.w1[cls], a, ix); relu(a); b.copy_from_slice(&w.b2); acc(a, &w.w2, b, ix); relu(b); r.copy_from_slice(&w.b3); acc(b, &w.w3, r, ix); relu(r);
        for ((c, b), r) in c.iter_mut().zip(&*b).zip(&*r) { *c = *b + *r }
        let mut o = [0.0f32; NK * 3]; o.copy_from_slice(&w.bo); acc(c, &w.wo, &mut o, ix);
        let sk = &w.sk[cls][..]; let mut s = [0.0f32; 4]; for i in (0..NF / 4 * 4).step_by(4) { for j in 0..4 { s[j] = fma(x[i + j], sk[i + j], s[j]) } } let mut sh = s[0] + s[1] + s[2] + s[3]; for i in NF / 4 * 4..NF { sh = fma(x[i], sk[i], sh) }
        let mut mx = o[0]; for k in 1..NK { if o[k] > mx { mx = o[k] } } let mut t = 0.0; for k in 0..NK { out[k] = exp(o[k] - mx); t += out[k] }
        for k in 0..NK { out[k] /= t; out[NK + k] = o[NK + k] + sh; let l = o[2 * NK + k]; out[2 * NK + k] = exp(if l < -4.0 { -4.0 } else if l > 6.0 { 6.0 } else { l }) }
    }
    /// tell the network where the last sample fell: between `lo` and `hi`, in the units it speaks
    pub fn told(&mut self, cls: usize, out: &[f32; NK * 3], lo: f32, hi: f32) {
        if self.lr == 0.0 { return } let (lo, hi) = (lo.max(-60.0).min(60.0), hi.max(-60.0).min(60.0));
        let (mut pk, mut da, mut db) = ([0.0f32; NK], [0.0f32; NK], [0.0f32; NK]); let mut p = 1e-7f32;
        for k in 0..NK { let s = out[2 * NK + k]; let (a, b) = ((lo - out[NK + k]) * s, (hi - out[NK + k]) * s); let (sa, sb, ta, tb) = (squash(a), squash(b), squash(-a), squash(-b)); pk[k] = if a > 0.0 { ta - tb } else { sb - sa }.max(1e-9); da[k] = sa * ta; db[k] = sb * tb; p += out[k] * pk[k] }
        let n = self.q.n; let d = &mut self.q.d[n * NK * 3..(n + 1) * NK * 3]; let ip = 1.0 / p; for k in 0..NK { let (w, s) = (out[k], out[2 * NK + k]); let (a, b) = ((lo - out[NK + k]) * s, (hi - out[NK + k]) * s); d[k] = w - w * pk[k] * ip; d[NK + k] = (w * s * ip * (db[k] - da[k])).max(-20.0).min(20.0); d[2 * NK + k] = (w * ip * (da[k] * a - db[k] * b)).max(-20.0).min(20.0) }
        self.q.cls[n] = cls; self.q.n += 1; if self.q.n == self.every { self.swap() }
    }
    /// take over the weights learned from the batch before this one and hand this one to the learner
    fn swap(&mut self) {
        if self.busy { let (q, w) = self.done.recv().unwrap(); self.idle = Some(q); self.w = w }
        let q = std::mem::replace(&mut self.q, self.idle.take().unwrap()); self.job.as_ref().unwrap().send((q, self.w.clone())).unwrap(); self.busy = true;
    }
}
