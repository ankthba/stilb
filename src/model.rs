use crate::{ac::Coder, cam, fmath::*, ols::*};
/// Camera arithmetic found in this photo (see cam.rs).
#[derive(Default)] pub struct Cam { pub sites: Option<cam::Sites>, pub gain: Option<cam::Gain>, pub under: Option<crate::under::Under> }
pub const PAD: usize = 12;
use std::io::{Read, Write};
pub const NF: usize = 112 + crate::wide::NW; const FO: usize = 36; const FG: usize = 40; const FC: usize = 16; pub const NK: usize = 4;
pub static DUMP: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>> = std::sync::Mutex::new(None);
pub static PARM: std::sync::Mutex<Option<std::io::BufReader<std::fs::File>>> = std::sync::Mutex::new(None);
/// Geometry class. Bayer: the 4 groups. X-Trans: the greens repeat every 3x3 samples and red/blue swap places between
/// neighbouring 3x3 blocks, so 5 green and 4 red/blue neighbourhoods cover all 36 phases. Monochrome: one.
fn geom(cfa: &Cfa, ph: usize) -> usize {
    let p = cfa.p; if p == 1 { return 13 } if p == 2 { return cfa.grp[ph] }
    assert_eq!(p, 6); let green = |y: usize, x: usize| cfa.col[y % 6 * 6 + x % 6] == 1; const ID: [usize; 9] = [0, 5, 1, 6, 2, 7, 3, 8, 4];
    let o = (0..9).find(|o| (0..36).all(|i| green(i / 6 + o / 3, i % 6 + o % 3) == (ID[i / 6 % 3 * 3 + i % 6 % 3] < 5))).expect("unknown 6x6 pattern");
    4 + ID[(ph / 6 + 3 - o / 3) % 3 * 3 + (ph % 6 + 3 - o % 3) % 3]
}
/// Repeating sensor pattern: `p` x `p` colour digits. `grp` = statistics group of each phase,
/// `pass` = coding order. 2x2 sensors: every site is its own group and pass. Larger patterns
/// (X-Trans): one group per colour, greens first. Monochrome: one group.
pub struct Cfa { pub p: usize, pub col: Vec<u8>, pub grp: Vec<usize>, pub pass: Vec<usize>, pub ng: usize, pub np: usize }
impl Cfa {
    pub fn new(p: usize, col: Vec<u8>) -> Self {
        assert!(p >= 1 && p <= PAD && col.len() == p * p);
        let (mut grp, mut pass) = (vec![0; p * p], vec![0; p * p]);
        if p == 2 {
            let mut o: Vec<usize> = (0..4).collect(); o.sort_by_key(|i| (if col[*i] == 1 { 0 } else { 1 + col[*i] }, *i));
            for (k, i) in o.into_iter().enumerate() { grp[i] = k; pass[i] = k }
        } else if p > 2 { for i in 0..p * p { grp[i] = match col[i] { 1 => 0, 0 => 1, _ => 2 }; pass[i] = grp[i].min(1) } }
        let ng = grp.iter().max().unwrap() + 1; let np = pass.iter().max().unwrap() + 1;
        Cfa { p, col, grp, pass, ng, np }
    }
    #[inline] pub fn ph(&self, y: usize, x: usize) -> usize { y % self.p * self.p + x % self.p }
}
/// Mosaic buffer with a border that always repeats a sample of the same phase.
pub struct Mosaic { pub w: usize, pub h: usize, pub st: usize, pub d: Vec<f32>, nerr: Vec<f32>, neq: Vec<u16>, rsq: Vec<i16>, noise: Vec<f32> }
impl Mosaic {
    pub fn new(w: usize, h: usize, cfa: &Cfa, fill: &[f32]) -> Self {
        let st = w + 2 * PAD; let mut d = vec![0.0; st * (h + 2 * PAD)]; let o = PAD * cfa.p - PAD;
        for y in 0..h + 2 * PAD { for x in 0..st { d[y * st + x] = fill[cfa.grp[cfa.ph(y + o, x + o)]] } }
        { let n = d.len(); Mosaic { w, h, st, d, nerr: vec![1.0; n], neq: vec![256; n], rsq: vec![0; n], noise: vec![] } }
    }
    #[inline] pub fn at(&self, y: usize, x: usize) -> usize { (y + PAD) * self.st + x + PAD }
    fn in_pass(&self, c: &Cfa, y: usize, col: usize, pass: usize) -> bool { let o = PAD * c.p - PAD; c.pass[c.ph(y, col + o)] == pass }
    fn pad_left_from_above(&mut self, c: &Cfa, y: usize, pass: usize) { for k in 0..PAD { if self.in_pass(c, y, k, pass) { let i = (y + PAD) * self.st + k; self.d[i] = self.d[i - c.p * self.st] } } }
    fn pad_right(&mut self, c: &Cfa, y: usize, pass: usize) { for k in self.w + PAD..self.st { if self.in_pass(c, y, k, pass) { let i = (y + PAD) * self.st + k; self.d[i] = self.d[i - c.p] } } }
    fn finish_pass(&mut self, c: &Cfa, pass: usize) {
        for y in 0..self.h { for k in (0..PAD).rev() { if self.in_pass(c, y, k, pass) { let i = (y + PAD) * self.st + k; self.d[i] = self.d[i + c.p] } } }
        for y in self.h..self.h + PAD { for k in 0..self.st { if self.in_pass(c, y, k, pass) { let i = (y + PAD) * self.st + k; self.d[i] = self.d[i - c.p * self.st] } } }
    }
}
/// Levels of one colour site. Digital gain in the camera makes some values never occur and others occur far more often than
/// their neighbours. `w[v]` is how often level v occurs relative to what the noise alone would give (0 = never). Each level
/// owns a slice of the value axis proportional to its weight, so a smooth predicted distribution turns into the comb the sensor produced.
pub struct Levels { pub val: Vec<u16>, pub rank: Vec<u32>, pub edge: Vec<f32> }
pub fn local_mean(w: &[f32]) -> Vec<f32> { // triangular window, half width 12
    let n = w.len(); (0..n).map(|v| { let (mut t, mut q) = (0.0f32, 0.0f32); for d in -12i32..=12 { let u = v as i32 + d; if u >= 0 && (u as usize) < n { let k = (13 - d.abs()) as f32; t += k * w[u as usize]; q += k } } t / q }).collect()
}
impl Levels {
    pub fn new(w: &[f32]) -> Self {
        let n = w.len(); let val: Vec<u16> = (0..n).filter(|v| w[*v] > 0.0).map(|v| v as u16).collect();
        let mut rank = vec![0u32; 65538]; let mut r = 0;
        for v in 0..65538usize { while r < val.len() && (val[r] as usize) < v { r += 1 } rank[v] = r as u32 }
        // warped axis: every level advances by its share of the local mean weight, gently steered back to the true value
        let m = local_mean(w); let mut e = Vec::with_capacity(n + 1); let (mut x, mut d) = (-0.5f32, 0.0f32); e.push(x);
        for v in 0..n { let u = if m[v] > 1e-4 { w[v] / m[v] } else { 1.0 }; d += (x - (v as f32 - 0.5) - d) * 0.03125; let c = if d > 1.0 { 1.0 } else if d < -1.0 { -1.0 } else { d }; x += u * (1.0 - c * 0.0625); e.push(x) }
        let mut edge = vec![-1e9f32]; for k in 1..val.len() { edge.push(0.5 * (e[val[k - 1] as usize + 1] + e[val[k] as usize])) } edge.push(1e9);
        if let Some(q) = crate::knob("X_LVD") { let q: usize = q.parse().unwrap(); let k = rank[q] as usize; eprintln!("levels {:?}\nweights {:?}\nslice lower edge - level {:?}\nwidth {:?}", &val[k..k + 24], (k..k + 24).map(|i| (w[val[i] as usize] * 100.0).round() / 100.0).collect::<Vec<_>>(), (k..k + 24).map(|i| ((edge[i] - val[i] as f32) * 100.0).round() / 100.0).collect::<Vec<_>>(), (k..k + 24).map(|i| ((edge[i + 1] - edge[i]) * 100.0).round() / 100.0).collect::<Vec<_>>()) }
        Levels { val, rank, edge }
    }
}
const ZN: usize = 2048; const ZR: f32 = 16.0;
/// CDF tables (unit variance): 0 = Gaussian, 1 = logistic, 2 = heavy tail.
struct Shapes { t: Vec<[f32; 3]> }
impl Shapes {
    fn new() -> Self {
        let mut t = vec![[0.0f32; 3]; ZN + 2]; let mut acc = 0.0f64; let h = 2.0 * ZR as f64 / ZN as f64;
        let g = |z: f64| exp((-0.5 * z * z) as f32) as f64 * 0.398_942_280_401;
        for i in 0..ZN + 2 {
            let z = -(ZR as f64) + i as f64 * h;
            if i > 0 { acc += (g(z - h) + 4.0 * g(z - h * 0.5) + g(z)) * h / 6.0 }
            let lg = squash((z * 1.813_799_36) as f32);
            let u = z / 1.0; let c = 0.5 + 0.5 * u / (2.0 + u * u).sqrt(); // Student t, 2 d.o.f.
            t[i] = [acc.min(1.0) as f32, lg, c as f32];
        }
        Shapes { t }
    }
    #[inline(always)] fn get(&self, z: f32) -> [f32; 3] {
        let q = (z + ZR) * (ZN as f32 / (2.0 * ZR));
        let q = if q > 0.0 { if q < ZN as f32 { q } else { ZN as f32 } } else { 0.0 };
        let i = q as usize; let f = q - i as f32; let (a, b) = (&self.t[i], &self.t[i + 1]);
        [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
    }
}
/// One adaptive predictor: own-group taps, taps from each other group, horizontal / vertical memory.
#[derive(Clone, Copy)]
pub struct Set { pub own: usize, pub oth: usize, pub lh: f32, pub lv: f32, pub wide: bool }
#[derive(Clone)]
pub struct Cfg { pub sets: Vec<Set>, pub lr: f32, pub seg: usize }
impl Cfg {
    /// settings for the filled pixels: no wide view, all neighbours known
    pub fn for_fill(rb: bool) -> Self { let o = |n: usize| if rb { n } else { 0 }; Cfg { sets: vec![Set { own: 24, oth: o(8), lh: 0.95, lv: 0.95, wide: false }, Set { own: 14, oth: o(5), lh: 0.85, lv: 0.85, wide: false }, Set { own: 8, oth: o(2), lh: 0.7, lv: 0.7, wide: false }], lr: 0.004, seg: 4 } }
    pub fn for_pattern(p: usize) -> Self {
        let mk = |v: &[(usize, usize, f32, f32, bool)]| v.iter().map(|s| Set { own: s.0, oth: s.1, lh: s.2, lv: s.3, wide: s.4 }).collect();
        let mut c = match p {
            1 => Cfg { sets: mk(&[(24, 0, 0.9, 0.95, true), (18, 0, 0.7, 0.85, false), (8, 0, 0.5, 0.6, false), (12, 0, 0.7, 0.85, true)]), lr: 0.004, seg: 4 },
            _ => Cfg { sets: mk(&[(20, 12, 0.95, 0.97, true), (18, 14, 0.8, 0.9, false), (6, 4, 0.6, 0.75, false), (8, 4, 0.8, 0.9, true)]), lr: 0.004, seg: 4 },
        };
        // tuning only: SETS="own,oth,lh,lv;..." LR=..
        if let Some(v) = crate::knob("RN_SETS") { c.sets = v.split(';').map(|s| { let f: Vec<f32> = s.split(',').map(|t| t.parse().unwrap()).collect(); Set { own: f[0] as usize, oth: f[1] as usize, lh: f[2], lv: f[3], wide: f.len() > 4 } }).collect() }
        if let Some(v) = crate::knob("RN_LR") { c.lr = v.parse().unwrap() }
        if let Some(v) = crate::knob("RN_SEG") { c.seg = v.parse().unwrap() }
        c
    }
}
/// Already-coded samples around phase `ph`, as (distance^2, dy, dx) per group, own group first.
fn available(cfa: &Cfa, ph: usize) -> Vec<Vec<(i32, i32, i32)>> {
    let r = PAD as i32 - 2; let p = cfa.p as i32; let (py, px) = (ph as i32 / p, ph as i32 % p); let g0 = cfa.grp[ph];
    let mut out = vec![vec![]; cfa.ng];
    for dy in -r..=r { for dx in -r..=r {
        let q = ((py + dy).rem_euclid(p) * p + (px + dx).rem_euclid(p)) as usize;
        if cfa.pass[q] < cfa.pass[ph] || (cfa.pass[q] == cfa.pass[ph] && (dy < 0 || (dy == 0 && dx < 0))) { out[(cfa.grp[q] + cfa.ng - g0) % cfa.ng].push((dy * dy + dx * dx, dy, dx)) }
    } }
    for l in out.iter_mut() { l.sort() }
    out.retain(|l| !l.is_empty()); out
}
/// Neighbours of a filled site: every real green around it and the sites already coded; second list: only those sites.
fn around_site(cfa: &Cfa, s: &cam::Sites, ph: usize) -> Vec<Vec<(i32, i32, i32)>> {
    let r = PAD as i32 - 2; let (mut py, px) = (ph as i32 / 6, ph as i32 % 6); if s.kind[py as usize][px as usize % 3] == 0 { py += 6 } let mut out = vec![vec![], vec![], vec![], vec![]];
    for dy in -r..=r { for dx in -r..=r { let (y, x) = ((py + dy + 24) as usize, (px + dx + 24) as usize); let t = (dy * dy + dx * dx, dy, dx); if (dy, dx) == (0, 0) { continue } let q = cfa.col[y % 6 * 6 + x % 6]; if q != 1 { out[2 + (q == 2) as usize].push(t); continue }
        if !s.is(y, x) { out[0].push(t) } else if dy < 0 || (dy == 0 && dx < 0) { out[0].push(t); out[1].push(t) } } }
    for l in out.iter_mut() { l.sort() } out
}
const NODES: usize = 32; const DEPTH0: usize = 4;
/// Sony's compressed raws store the largest of 16 alternate samples exactly and the others on a lattice of 2^m levels.
/// Per block: bits 0-2 = m, bit 3 = the largest sample is off the lattice, bits 4-7 = its place (known to the encoder only).
pub const BLK: usize = 32;
pub fn lattice(img: &Mosaic, cfa: &Cfa, lvs: &[Levels]) -> Option<Vec<u8>> {
    if cfa.p != 2 { return None }
    // bits by which each level is favoured over the 16 legal levels around it
    let known: Vec<Vec<f32>> = lvs.iter().map(|l| { let n = l.val.len(); let u: Vec<f32> = (0..n).map(|k| if k == 0 || k + 1 == n { 1.0 } else { l.edge[k + 1] - l.edge[k] }).collect();
        (0..n).map(|k| { let v = &u[k.saturating_sub(8)..(k + 9).min(n)]; let q = u[k] * v.len() as f32 / v.iter().sum::<f32>(); if q > 1.0 { ln(q) * 1.442_695 } else { 0.0 } }).collect() }).collect();
    let nb = img.w / BLK + 1; let mut out = vec![0u8; img.h * nb * 2]; let (mut gain, mut n) = (0f64, 0i64);
    for y in 0..img.h { for x0 in 0..img.w.min(BLK * nb) { if x0 % BLK > 1 { continue }
        let rk = &lvs[cfa.grp[cfa.ph(y, x0)]].rank; let mut r = [0u32; 16]; let mut c = 0; for x in (x0..(x0 / BLK * BLK + BLK).min(img.w)).step_by(2) { r[c] = rk[img.d[img.at(y, x)] as usize]; c += 1 }
        let tz = |skip: usize| { let f = r[if skip == 0 { 1.min(c - 1) } else { 0 }]; let mut g = 0u32; for k in 0..c { if k != skip { g |= r[k] ^ f } } if g == 0 { 0 } else { g.trailing_zeros().min(4) } };
        let mut im = 0; for k in 1..c { if r[k] > r[im] { im = k } }
        let (m0, m1) = (tz(99), if c > 3 { tz(im) } else { 0 }); let (l, w) = if (m1 as i64 - m0 as i64) * (c as i64 - 2) > 5 { (m1 as u8 | 8 | (im as u8) << 4, m1 as i64 * (c as i64 - 2) - 4) } else { (m0 as u8, m0 as i64 * (c as i64 - 1)) };
        out[(y * nb + x0 / BLK) * 2 + (x0 & 1)] = l; n += 1; if w == 0 { continue }
        // the level weights may already know that the levels between are rare: count only what the grid adds
        gain += w as f64 - (0..c).map(|k| known[cfa.grp[cfa.ph(y, x0)]][r[k] as usize] as f64).sum::<f64>();
    } }
    if gain > n as f64 { Some(out) } else { None }
}
#[derive(Clone, Copy, Default)] struct Block { m: u32, off: usize, have: bool, pend: bool, rem: usize, max: f32 }
/// Statistics shared by all phases of one group.
struct Stat { nv: Vec<f32>, nvn: Vec<f32>, gain: Vec<[f32; RB * RO]>, gn: Vec<[f32; RB * RO]>, mw: [Vec<f32>; 3], apm: Vec<f32>, mn: [Vec<f32>; 3] }
/// Geometry and predictors of one phase.
struct Phase { stk: Option<Field>, nb: Vec<Vec<isize>>, groups: Vec<Vec<(usize, usize)>>, fld: Vec<Field>, near: Vec<(isize, f32)>, ring: Vec<(isize, f32)>, nl: Vec<Vec<isize>>, cls: usize }
const LB: usize = 64; const RB: usize = 24; const RO: usize = 12; const AB: usize = 24;
/// `px`: the true samples (encoder only). `fill`: code only the pixels the camera filled in, after the real greens.
pub fn code_pass<C: Coder>(c: &mut C, mut net: Option<&mut crate::net::Net>, img: &mut Mosaic, cfa: &Cfa, pass: usize, lvs: &[Levels], cfg: &Cfg, mut lat: Option<&mut Vec<u8>>, cam: &Cam, fill: bool, px: &[u16]) {
    let only = if fill { cam.sites.as_ref() } else { None }; let skip = if !fill && pass == 0 { cam.sites.as_ref() } else { None }; let gain_map = if !fill && pass == 1 { cam.gain.as_ref() } else { None };
    let mut choose: Vec<Option<cam::Chooser>> = (0..2).map(|_| None).collect(); let mut marks = vec![0u16; if fill { img.w * 12 } else { 0 }]; let mut offl = [vec![0u8; img.w], vec![0u8; img.w]]; let mut offp = [0.01f32; 32]; let noise0 = if fill { std::mem::take(&mut img.noise) } else { vec![] };
    // values before the camera scaled them, and how far the averages of the scaled bodies miss: -2..2, by context
    let under = if fill { cam.under.as_ref() } else { None }; let mut rd = under.map_or(vec![], |u| u.plane(&img.d, img.w, img.h, img.st, PAD)); let mut spread = [[0.02f32, 0.08, 0.8, 0.08, 0.02]; 8]; let mut spn = [0.0f32; 8];
    let nblk = img.w / BLK + 1; let mut lp = vec![0.5f32; 5 * 5 * 4]; let mut lx = vec![0.5f32; 4 * 5]; let mut xp: Vec<f32> = (0..17 * 4).map(|i| 1.0 / (i / 4).max(2) as f32).collect(); let mut bk = [Block::default(); 2];
    let (w, h, st) = (img.w, img.h, img.st); let pp = cfa.p;
    let wide_mask: u128 = crate::knob("X_MASK").map(|v| u128::from_str_radix(&v, 16).unwrap()).unwrap_or(u128::MAX);
    let segs = w / (pp * cfg.seg) + 1; let sh = Shapes::new();
    let evf = crate::knobf; let fw = evf("X_FW", 0.1); let (stk_r, stk_h, stk_v, bexp) = (evf("X_STK", 0.1), evf("X_STKH", 0.9), evf("X_STKV", 0.9), evf("X_BEXP", 2.0));
    let np = cfg.sets.len(); let ne = np + 1; // experts: each predictor + the blend
    let anyc = |f: &dyn Fn(usize) -> bool| (0..pp * pp).any(|q| cfa.pass[q] < pass && f(q)); let own_c: Vec<usize> = (0..pp * pp).filter(|q| cfa.pass[*q] == pass).map(|q| cfa.col[q] as usize).collect();
    let lsw: Vec<usize> = (0..18).chain(if anyc(&|q| cfa.col[q] == 1) { 18..38 } else { 0..0 }).chain(if anyc(&|q| cfa.col[q] != 1 && !own_c.contains(&(cfa.col[q] as usize))) { 38..48 } else { 0..0 }).chain(59..if pass > 0 { 67 } else { 63 }).filter(|k| wide_mask >> k & 1 == 1).collect(); let has_wide = cfg.sets.iter().any(|s| s.wide);
    let mut phases: Vec<Option<Phase>> = (0..pp * pp).map(|ph| if cfa.pass[ph] != pass || only.map_or(false, |s| s.kind[ph / pp][ph % 3] | s.kind[ph / pp + 6][ph % 3] == 0) { None } else {
        let av = match only { None => available(cfa, ph), Some(s) => around_site(cfa, s, ph) }; let (mut nb, mut groups, mut fld) = (vec![], vec![], vec![]);
        for s in &cfg.sets {
            let (mut l, mut g) = (vec![], vec![]);
            for (k, a) in av.iter().enumerate() { if fill && k == 1 { continue } let n = l.len(); l.extend(a.iter().take(if k == 0 { s.own } else { s.oth }).map(|t| t.1 as isize * st as isize + t.2 as isize)); if l.len() > n { g.push((n, l.len())) } }
            fld.push(Field::new(l.len() + if s.wide { lsw.len() } else { 0 }, segs, s.lh, s.lv, 1e-4)); nb.push(l); groups.push(g);
        }
        let mut nl = vec![vec![], vec![], vec![]];
        { let r = PAD as i32 - 2; let pi = pp as i32; let (py, px) = (ph as i32 / pi, ph as i32 % pi);
          for dy in -r..=r { for dx in -r..=r { let q = ((py + dy).rem_euclid(pi) * pi + (px + dx).rem_euclid(pi)) as usize;
            if cfa.pass[q] < pass || (cfa.pass[q] == pass && (dy < 0 || (dy == 0 && dx < 0))) { nl[if cfa.grp[q] == cfa.grp[ph] { 0 } else if cfa.col[q] == 1 { 1 } else { 2 }].push((dy * dy + dx * dx, dy, dx)) } } }
          for (l, n) in nl.iter_mut().zip([FO, FG, FC]) { l.sort(); l.truncate(n) } }
        let nl: Vec<Vec<isize>> = nl.iter().map(|l| l.iter().map(|t| t.1 as isize * st as isize + t.2 as isize).collect()).collect(); let cls = geom(cfa, ph);
        let av = if fill { vec![av[1].clone()] } else { av };
        let mut near: Vec<(isize, f32)> = av[0].iter().take(8).map(|t| (t.1 as isize * st as isize + t.2 as isize, 1.0 / t.0 as f32)).collect();
        let t: f32 = near.iter().map(|n| n.1).sum(); for n in near.iter_mut() { n.1 /= t }
        // wider view of recent surprise: the other colour sites around us, or a larger own-colour ring
        let far: Vec<_> = if av.len() > 1 { av[1..].iter().flat_map(|a| a.iter().take(8)).collect() } else { av[0].iter().take(24).collect() };
        let mut ring: Vec<(isize, f32)> = far.iter().map(|t| (t.1 as isize * st as isize + t.2 as isize, 1.0 / (t.0 as f32 + 1.0))).collect();
        let t: f32 = ring.iter().map(|n| n.1).sum(); for n in ring.iter_mut() { n.1 /= t }
        let stk = if stk_r > 0.0 { Some(Field::new(np, segs, stk_h, stk_v, stk_r)) } else { None };
        Some(Phase { stk, nb, groups, fld, near, ring, nl, cls })
    }).collect();
    let nmax = phases.iter().flatten().flat_map(|p| p.fld.iter().map(|f| f.n)).max().unwrap();
    // squared error maps, one per expert, laid out like the mosaic
    let mut err: Vec<Vec<f32>> = vec![vec![100.0; img.d.len()]; ne];
    let lb = |v: f32| -> usize { let t = ln(v.max(0.0) + 16.0) * 1.442_695 - 4.0; ((t * 5.0) as usize).min(LB - 1) };
    let mut nerr = std::mem::take(&mut img.nerr); // squared error of the blend in noise units
    let mut dump = DUMP.lock().unwrap(); let mut parm = PARM.lock().unwrap(); let use_nn = parm.is_some() || net.is_some(); let feats = (dump.is_some() && !fill) || net.is_some() || has_wide;
    let mut rsd = vec![0.0f32; img.d.len()]; let mut wide: Vec<Option<crate::wide::Wide>> = (0..cfa.ng).map(|g| if (0..pp * pp).any(|q| cfa.grp[q] == g && cfa.pass[q] == pass) { Some(crate::wide::Wide::new(cfa, g, pass, w)) } else { None }).collect(); let (mut neq, mut rsq) = (std::mem::take(&mut img.neq), std::mem::take(&mut img.rsq));
    let sub: u32 = crate::knob("RN_SUB").map(|v| v.parse().unwrap()).unwrap_or(256); let mut rng = 12345u32; let mut nf = [0.0f32; NF];
    let ni = ne * 3 + 1 + use_nn as usize;
    let ev = crate::knobf;
    // with the network the mixing starts from its opinion alone and settles down faster
    let by = |a: f32, b: f32| if use_nn { a } else { b }; let (wnn, wo) = (ev("X_WNN", 1.0), ev("X_WO", 0.0)); let (lr0, lr1, tau) = (ev("X_LR0", cfg.lr), ev("X_LR1", by(0.0004, cfg.lr)), ev("X_TAU", 1000.0)); let (apw, apr) = (ev("X_APW", by(0.2, 0.4)), ev("X_APR", 0.01)); let ctr = ev("X_CTR", 1.0) > 0.0; let nctx = NODES * 12;
    let mut stats: Vec<Stat> = (0..cfa.ng + 1).map(|_| {
        let mut m = vec![0.0f32; nctx * ni];
        for r in m.chunks_mut(ni) { for e in 0..ne { for k in 0..3 { r[e * 3 + k] = if use_nn { wo } else if e == np { 0.2 } else { 0.05 } * if k == 2 { 0.3 } else { 1.0 } } } if use_nn { r[ne * 3] = wnn } }
        let apm = (0..NODES * 16 * (AB + 1)).map(|i| squash(((i % (AB + 1)) as f32 - 12.0) * 0.5)).collect();
        Stat { nv: vec![0.0; LB], nvn: vec![0.0; LB], gain: vec![[1.0; RB * RO]; ne], gn: vec![[8.0; RB * RO]; ne], mw: [m.clone(), m.clone(), m], apm, mn: [vec![0.0; nctx], vec![0.0; nctx], vec![0.0; nctx]] }
    }).collect();
    let mut feat: Vec<Vec<f32>> = vec![vec![0.0; nmax + 1]; np];
    let mut inp = vec![0.0f32; ni];
    for y in 0..h {
        let ry = y % pp * pp;
        if !(ry..ry + pp).any(|k| cfa.pass[k] == pass) || only.map_or(false, |s| s.kind[y % 12] == [0; 3]) { continue }
        if !fill { img.pad_left_from_above(cfa, y, pass) }
        for p in phases[ry..ry + pp].iter_mut().flatten() { for f in p.fld.iter_mut().chain(p.stk.iter_mut()) { f.row_start() } }
        if feats { for (g, k) in wide.iter_mut().enumerate() { if (ry..ry + pp).any(|q| cfa.grp[q] == g) { if let Some(k) = k { k.row_start(y, h, st, &img.d, &neq, &rsq) } } } }
        for x in 0..w {
            if only.map_or(false, |s| !s.is(y, x)) { continue }
            let ph = ry + x % pp; let grp = if fill { cfa.ng } else { cfa.grp[ph] }; let Some(Phase { stk, nb, groups, fld, near, ring, nl, cls }) = &mut phases[ph] else { continue };
            let lv = &lvs[grp]; let Stat { nv, nvn, gain, gn, mw, apm, mn } = &mut stats[grp];
            let i = img.at(y, x); let sx = x / pp; let s = sx / cfg.seg;
            if sx % cfg.seg == 0 { for f in fld.iter_mut().chain(stk.iter_mut()) { if s > 0 { f.seg_end(s - 1) } f.solve(s) } }
            let mut mu = [0.0f32; 8]; let mut refv = [0.0f32; 8]; let mut wv = [0.0f32; crate::wide::NW]; let mut rf = [0.0f32; 3];
            if feats { wide[cfa.grp[ph]].as_mut().unwrap().raw(x, &mut wv); for (k, l) in nl.iter().enumerate() { if !l.is_empty() { let e = l.len().min(4); let mut t = 0.0; for d in &l[..e] { t += img.d[(i as isize + d) as usize] } rf[k] = t / e as f32 } } }
            for p in 0..np {
                let f = &mut feat[p];
                for (k, d) in nb[p].iter().enumerate() { f[k] = img.d[(i as isize + d) as usize] }
                for (gi, &(a, b)) in groups[p].iter().enumerate() {
                    let e = b.min(a + 4); let mut m = 0.0; for v in &f[a..e] { m += *v } m /= (e - a) as f32;
                    if gi == 0 { refv[p] = m }
                    for v in &mut f[a..b] { *v -= m }
                }
                if cfg.sets[p].wide { let b = nb[p].len(); for (j, &k) in lsw.iter().enumerate() { f[b + j] = if k >= 59 { wv[k] } else if wv[k] == crate::wide::NONE { 0.0 } else { wv[k] - rf[if k < 18 { 0 } else if k < 38 { 1 } else { 2 }] } } }
                let lo = lv.val[0] as f32; let hi = *lv.val.last().unwrap() as f32;
                mu[p] = (refv[p] + fld[p].predict(f)).max(lo).min(hi);
            }
            // local squared error per expert
            let mut le = [0.0f32; 8];
            for e in 0..ne { let mut t = 0.02; for &(d, q) in near.iter() { t += q * err[e][(i as isize + d) as usize] } le[e] = t }
            let mut sw = 0.0; let mut b = 0.0;
            for p in 0..np { let q = if bexp == 2.0 { 1.0 / (le[p] * le[p]) } else { exp(-bexp * ln(le[p])) }; sw += q; b += q * mu[p] }
            let b0 = b / sw; let mut sf = [0.0f32; 9]; mu[np] = b0;
            if let Some(f) = stk { for p in 0..np { sf[p] = mu[p] - b0 } mu[np] = (b0 + f.predict(&sf[..np])).max(lv.val[0] as f32).min(*lv.val.last().unwrap() as f32) }
            let lbin = lb(mu[np]); let base = if nvn[lbin] > 0.0 { nv[lbin] } else { le[np] };
            let mut ro = 0.05; for &(d, q) in ring.iter() { ro += q * nerr[(i as isize + d) as usize] }
            let ro_mean = ro; let ro = { let t = ln(ro) * 1.442_695 * 1.5 + 4.0; if t > 0.0 { (t as usize).min(RO - 1) } else { 0 } };
            let mut sg = [0.0f32; 8]; let mut rb = [0usize; 8];
            for e in 0..ne {
                let r = ln(le[e] / (base + 0.02)) * 1.442_695 * 2.0 + 10.0;
                rb[e] = if r > 0.0 { (r as usize).min(RB - 1) } else { 0 } * RO + ro;
                let v = (base + 0.02) * gain[e][rb[e]];
                sg[e] = v.max(0.004).sqrt();
            }
            if skip.map_or(false, |s| s.is(y, x)) { // filled in by the camera: use our own estimate for now
                let v = (mu[np].max(0.0) + 0.5) as u32 as f32; img.d[i] = v; for e in 0..ne { err[e][i] = le[e] } nerr[i] = ro_mean.min(50.0); neq[i] = (nerr[i] * 256.0) as u16; rsq[i] = 0; rsd[i] = 0.0; if feats { wide[grp].as_mut().unwrap().push(x, v as u32, 0) } continue }
            let truth = if C::DEC { 0 } else { px[y * w + x] as usize };
            let mut found: Option<f32> = None; let mut under_ctx = 0usize;
            if let Some(s) = only {
                let kind = s.kind[y % 12][x % 3]; let ch = choose[(kind - 1) as usize & 1].get_or_insert_with(|| cam::Chooser::new(kind, st as isize, cfg.sets[0].oth > 0)); ch.aim(kind, st as isize); let mr = y % 12 * w + x;
                let dd: &[f32] = if under.is_some() { &rd } else { &img.d }; let m = ch.eval(dd, i); let mut own = 0; if let Some(u) = under { own = u.at(y, x); if own > 0 { for e in ch.e.iter_mut() { *e = crate::under::put(*e, own) } } }
                let nz = noise0[lb(m)]; ch.predict(dd, i, 1.0 / nz.max(1.0).sqrt(), s.off as i32, [if x > 2 { marks[mr - 3] } else { 0 }, marks[mr], if x > 0 && kind - 1 & 1 == 1 && s.is(y, x - 1) { marks[mr - 1] } else { 0 }]);
                if under.is_some() { // every rule spreads over a few neighbouring values
                    let cx = (own > 0) as usize * 4 + (m > 2500.0) as usize + (m > 5000.0) as usize; let q = spread[cx]; let mut cand = [(0i32, 0.0f32); 48]; let mut n = 0;
                    for a in 0..ch.k { for t in 0..5 { let (v, p) = (ch.e[a] + t as i32 - 2, ch.p[a] * q[t]); match cand[..n].iter_mut().find(|c| c.0 == v) { Some(c) => c.1 += p, None => { cand[n] = (v, p); n += 1 } } } }
                    let mut left = 1.0f32; loop { let mut b = 0; for a in 1..n { if cand[a].1 > cand[b].1 { b = a } } let (v, p) = cand[b]; if p < 0.001 * left { break } cand[b].1 = 0.0;
                        if c.code(truth as i32 == v, ((p / left * 65536.0) as u32).max(24).min(65512)) { found = Some(v as f32); break } left = (left - p).max(1e-5) }
                    under_ctx = cx;
                } else {
                let mut left = 1.0f32; let mut used = 0u32;
                loop { let (mut bp, mut bv) = (0.0f32, -1); for a in 0..ch.k { if used >> a & 1 == 0 { let mut t = 0.0; for b in 0..ch.k { if ch.e[b] == ch.e[a] { t += ch.p[b] } } if t > bp { bp = t; bv = ch.e[a] } } } if bv < 0 { break }
                    let hit = c.code(truth as i32 == bv, ((bp / left * 65536.0) as u32).max(24).min(65512)); if hit { found = Some(bv as f32); break } left = (left - bp).max(1e-5); for a in 0..ch.k { if ch.e[a] == bv { used |= 1 << a } } }
                }
            }
            let mut nnp = [0.0f32; NK * 3];
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223); let keep = (rng >> 16) & 255 < sub && !fill;
            if net.is_some() || (dump.is_some() && keep) {
                nf.fill(0.0); let q = 1.0 / sg[np];
                for (l, b) in nl.iter().zip([0, FO, FO + FG]) { if l.is_empty() { continue }
                    let m = if b == 0 { mu[np] } else if b == FO { rf[1] } else { rf[2] };
                    for (k, d) in l.iter().enumerate() { nf[b + k] = (img.d[(i as isize + d) as usize] - m) * q } }
                for k in 0..crate::wide::NW { nf[112 + k] = if k < 48 { if wv[k] == crate::wide::NONE { 0.0 } else { (wv[k] - if k < 18 { mu[np] } else if k < 38 { rf[1] } else { rf[2] }) * q } } else if k < 59 { wv[k] } else { wv[k] * q } }
                let a = &mut nf[FO + FG + FC..112];
                for p in 0..np.min(4) { a[p] = (mu[p] - mu[np]) * q; a[4 + p] = ln(sg[p] * q) }
                a[8] = ln(sg[np]); a[9] = 0.5 * ln((base + 0.02) * q * q); a[18] = (b0 - mu[np]) * q;
                for k in 0..8 { a[10 + k] = rsd[(i as isize + near[k].0) as usize] * q }
                for v in nf.iter_mut() { *v = v.max(-31.0).min(31.0) }
            }
            if let Some(n) = net.as_deref_mut() { n.eval(*cls, &nf, &mut nnp) }
            if let Some(f) = parm.as_mut() { let mut b = [0u8; NK * 12]; f.read_exact(&mut b).unwrap(); for k in 0..NK * 3 { nnp[k] = f32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap()) } }
            // mixture CDF as log-odds pieces; components are logistic, in units of the blend
            let nnc = |z: f32| -> f32 { let mut t = 0.0; for k in 0..NK { t += nnp[k] * squash((z - nnp[NK + k]) * nnp[2 * NK + k]) } t };
            let (mut nfl, mut nfh) = (0.0f32, 1.0f32); let mut cost = 0.0f32;
            // ---- quantile tree ----
            let mut gm = 0i32; // gain of this tile when the sample sits on its lattice, else 0
            if let Some(g) = gain_map { let k = (cfa.col[ph] == 2) as usize; let m1 = g.at(y, x, k); let o = &mut offl[k]; let j = o[x] as usize | (if x > 0 { o[x - 1] as usize } else { 0 }) << 1 | (if x > 2 { (o[x - 2] | o[x - 3]) as usize } else { 0 }) << 2 | k << 3;
                let off = c.code(!C::DEC && !cam::on(truth as i32, m1), ((offp[j] * 65536.0) as u32).max(24).min(65512)); offp[j] += (off as u32 as f32 - offp[j]) * 0.01; for q in 0..3usize.min(w - x) { o[x + q] = off as u8 } if !off { gm = m1 } }
            let actual = if C::DEC { 0 } else if gm > 0 { cam::inv(truth as i32, gm) as usize } else { lv.rank[truth] as usize };
            // allowed ranks are o + (k << m); lo / hi count in k
            let (mut o, mut m) = (0usize, 0u32); let mut setoff = false; let b = &mut bk[x & 1];
            if let Some(l) = lat.as_deref_mut() {
                let j = (y * nblk + x / BLK) * 2 + (x & 1); let code = |c: &mut C, q: &mut f32, b: bool| { let r = c.code(b, ((*q * 65536.0) as u32).max(64).min(65472)); *q += (r as u32 as f32 - *q) * 0.02; r };
                if x % BLK < 2 {
                    let a = if x >= BLK { l[j - 2] } else { 0 } as usize; let u = if y >= 2 { l[j - 4 * nblk] } else { 0 } as usize; let mut k = 0u8;
                    while k < 4 { if !code(c, &mut lp[((a & 7) * 5 + (u & 7)) * 4 + k as usize], l[j] & 7 > k) { break } k += 1 }
                    let e = k > 0 && code(c, &mut lx[((a >> 3 & 1) * 2 + (u >> 3 & 1)) * 5 + k as usize], l[j] >> 3 & 1 == 1); if C::DEC { l[j] = k | (e as u8) << 3 }
                    *b = Block { m: k as u32, off: 0, have: false, pend: e, rem: ((w - x).min(BLK) + 1) / 2, max: -1.0 };
                }
                if b.m > 0 {
                    let mut free = false;
                    if b.pend { let k = if b.max < 0.0 { 0 } else if mu[np] > b.max + sg[np] { 1 } else if mu[np] > b.max - sg[np] { 2 } else { 3 };
                        free = b.rem == 1 || code(c, &mut xp[b.rem * 4 + k], (l[j] >> 4) as usize == x % BLK / 2); if free { b.pend = false } }
                    if !free { if b.have { m = b.m; o = b.off & ((1 << m) - 1) } else { setoff = true } }
                }
            }
            let actual = if C::DEC { 0 } else { actual >> m };
            let (mut lo, mut hi) = if gm > 0 { (cam::inv(0, gm).max(0) as usize, cam::inv(*lv.val.last().unwrap() as i32 + 1, gm) as usize) } else { (0usize, (lv.val.len() - o + (1 << m) - 1) >> m) };
            let (mb, sb0) = (mu[np], sg[np]); // the network speaks in units of the blend
            let (m0, s0) = if use_nn && ctr { let mut mm = 0.0; for k in 0..NK { mm += nnp[k] * nnp[NK + k] } let mut vv = 0.0; for k in 0..NK { let d = nnp[NK + k] - mm; let i = 1.0 / nnp[2 * NK + k]; vv += nnp[k] * (3.289_868 * i * i + d * d) } (mb + sb0 * mm, (sb0 * sb0 * vv).max(0.004).sqrt()) } else { (mb, sb0) };
            let inv: [f32; 8] = std::array::from_fn(|e| if e < ne { 1.0 / sg[e] } else { 0.0 });
            let mut fl = [[0.0f32; 3]; 8]; let mut fh = [[1.0f32; 3]; 8];
            let (mut u0, mut u1) = (0.0f32, 1.0f32); let mut node = 1usize; let mut depth = 0;
            let sb = { let t = ln(s0) * 1.442_695 + 3.0; if t > 0.0 { (t as usize).min(11) } else { 0 } };
            let rc = rb[np] / RO / 2;
            while hi - lo > 1 && found.is_none() {
                let mid; let um = 0.5 * (u0 + u1);
                if depth < 12 {
                    let z = ln(um / (1.0 - um)) * 0.551_328_9;
                    let v = m0 + s0 * z;
                    let v = if v < 0.0 { 0.0 } else if v > 65535.0 { 65535.0 } else { v };
                    // first rank whose value exceeds v
                    let t = if gm > 0 { cam::inv(v as i32 + 1, gm) as usize } else { (lv.rank[v as usize + 1] as usize + (1 << m) - 1).saturating_sub(o) >> m };
                    depth += 1;
                    if t <= lo { u0 = um; node = (node * 2 + 1).min(NODES * 64); continue }
                    if t >= hi { u1 = um; node = (node * 2).min(NODES * 64); continue }
                    mid = t;
                } else { mid = (lo + hi) / 2; depth += 1 }
                let nd = if depth <= DEPTH0 { node } else { (15 + depth - DEPTH0).min(NODES - 1) };
                let ed = if gm > 0 { cam::edge(mid as i32, gm) } else if m == 0 { lv.edge[mid] } else { let q = o + (mid << m); (lv.val[q] as f32 + lv.val[q - (1 << m)] as f32) * 0.5 };
                let mut fm = [[0.0f32; 3]; 8];
                for e in 0..ne {
                    fm[e] = sh.get((ed - mu[e]) * inv[e]);
                    for k in 0..3 {
                        let a = (fm[e][k] - fl[e][k]).max(0.0) + 1e-6; let b = (fh[e][k] - fm[e][k]).max(0.0) + 1e-6;
                        inp[e * 3 + k] = ln(b / a); // bit 1 = upper half
                    }
                }
                let nfm = if use_nn { nnc((ed - mb) / sb0) } else { 0.0 };
                if use_nn { inp[ne * 3] = ln(((nfh - nfm).max(0.0) + 1e-6) / ((nfm - nfl).max(0.0) + 1e-6)) }
                inp[ni - 1] = 0.3;
                let c0 = (nd * 12 + sb) * ni; let c1 = (nd * 12 + rc) * ni; let c2 = (nd * 12 + ro) * ni;
                let (mut d0, mut d1, mut d2) = (0.0, 0.0, 0.0);
                { let (a, b, g) = (&mw[0][c0..c0 + ni], &mw[1][c1..c1 + ni], &mw[2][c2..c2 + ni]); for k in 0..ni { d0 += a[k] * inp[k]; d1 += b[k] * inp[k]; d2 += g[k] * inp[k] } }
                let (p0, p1, p2) = (squash(d0), squash(d1), squash(d2));
                let dd = ((d0 + d1 + d2) * 0.333_333_34).max(-11.0).min(11.0); let pm = squash(dd);
                let q = (dd.max(-5.99).min(5.99) + 6.0) * 2.0; let qi = q as usize; let qf = q - qi as f32;
                let ab = (nd * 16 + sb) * (AB + 1) + qi;
                let pa = apm[ab] * (1.0 - qf) + apm[ab + 1] * qf;
                let pf = if dd.abs() < 5.9 { (1.0 - apw) * pm + apw * pa } else { pm };
                let p16 = ((pf * 65536.0) as u32).max(1).min(65535);
                let bit = c.code(actual >= mid, p16); if dump.is_some() { cost -= (if bit { p16 as f32 } else { 65536.0 - p16 as f32 } / 65536.0).log2() } let t = bit as u32 as f32;
                let mut rate = |k: usize, c: usize| { let n = &mut mn[k][c / ni]; *n += 1.0; lr1 + (lr0 - lr1) * tau / (tau + *n) };
                let (e0, e1, e2) = ((t - p0) * rate(0, c0), (t - p1) * rate(1, c1), (t - p2) * rate(2, c2));
                for k in 0..ni { mw[0][c0 + k] += e0 * inp[k]; mw[1][c1 + k] += e1 * inp[k]; mw[2][c2 + k] += e2 * inp[k] }
                apm[ab] += (t - apm[ab]) * apr * (1.0 - qf); apm[ab + 1] += (t - apm[ab + 1]) * apr * qf;
                if bit { nfl = nfm } else { nfh = nfm }
                if bit { lo = mid; fl = fm; u0 = um; node = node * 2 + 1 } else { hi = mid; fh = fm; u1 = um; node *= 2 }
                if node > NODES * 64 { node = NODES * 64 }
            }
            let cell = |k: usize| -> f32 { if gm > 0 { cam::edge(k as i32, gm) } else if m == 0 { lv.edge[k] } else { let q = o + (k << m); if k == 0 { lv.edge[0] } else if q >= lv.val.len() { lv.edge[lv.val.len()] } else { (lv.val[q] as f32 + lv.val[q - (1 << m)] as f32) * 0.5 } } };
            let rk = if gm > 0 { 0 } else { o + (lo << m) }; let v = if let Some(v) = found { v } else if gm > 0 { cam::lat(lo as i32, gm) as f32 } else { lv.val[rk] as f32 }; img.d[i] = v;
            if let Some(s) = only { let ch = choose[(s.kind[y % 12][x % 3] - 1) as usize & 1].as_mut().unwrap(); let mr = y % 12 * w + x;
                if let Some(u) = under { let vi = v as i32; let q = &mut spread[under_ctx]; let mut like = [0.0f32; 16]; let (mut t, mut near) = ([0.0f32; 5], 9); for a in 0..ch.k { let d = vi - ch.e[a]; if d.abs() <= 2 { like[a] = q[(d + 2) as usize]; t[(d + 2) as usize] += ch.p[a] * like[a]; near = near.min(d.abs()) } }
                    let any: f32 = t.iter().sum(); let z = (v - mu[np]) / sg[np]; like[ch.k] = if any > 0.0 { 0.4 / sg[np].max(1.0) * exp(-0.5 * (z * z).min(18.0)) } else { 1.0 }; let mut b = 0u16; for a in 0..ch.k { b |= (((vi - ch.e[a]).abs() == near) as u16) << a } if near > 2 { b = 1 << ch.k }
                    marks[mr] = b; if any > 0.0 { let r = any / (any + ch.p[ch.k] * like[ch.k]); let n = &mut spn[under_ctx]; *n += r; let k = r / n.min(3000.0).max(30.0); for (q, t) in q.iter_mut().zip(&t) { *q += (t / any - *q) * k; if *q < 2e-3 { *q = 2e-3 } } } ch.learn_from(&like); rd[i] = u.raw(vi, u.at(y, x)) as f32
                } else { let b = ch.mask(v as i32); marks[mr] = b; ch.learn(b) } }
            { let b = &mut bk[x & 1]; if setoff { b.off = rk; b.have = true } b.rem = b.rem.wrapping_sub(1); if v > b.max { b.max = v } }
            rsd[i] = v - mu[np];
            if feats { rsq[i] = ((v - mu[np]) * 4.0).max(-32000.0).min(32000.0) as i16; wide[grp].as_mut().unwrap().push(x, v as u32, rsq[i]) }
            if let (Some(f), true) = (dump.as_mut(), keep) {
                let mut b = [0u8; NF * 2 + 16]; for k in 0..NF { b[k * 2..k * 2 + 2].copy_from_slice(&((nf[k] * 1024.0) as i16).to_le_bytes()) }
                for (k, t) in [(cell(lo) - mb) / sb0, (cell(lo + 1) - mb) / sb0, cost, *cls as f32].iter().enumerate() { b[NF * 2 + k * 4..NF * 2 + k * 4 + 4].copy_from_slice(&t.to_le_bytes()) }
                f.write_all(&b).unwrap();
            }
            if let Some(n) = net.as_deref_mut() { n.told(*cls, &nnp, (cell(lo) - mb) / sb0, (cell(lo + 1) - mb) / sb0) }
            // ---- learn ----
            let mut eb = 0.0;
            for e in 0..ne {
                let d = v - mu[e]; let e2 = d * d; err[e][i] = e2; if fill && found.is_some() { continue } if e == np { eb = e2; if fill { continue } nerr[i] = (e2 / (base + 0.02)).min(50.0); neq[i] = (nerr[i] * 256.0) as u16 }
                let g = (e2 / (base + 0.02)).min(100.0); let n = &mut gn[e][rb[e]]; *n = (*n + 1.0).min(1000.0);
                gain[e][rb[e]] += (g - gain[e][rb[e]]) / *n;
            }
            if found.is_none() { nvn[lbin] = (nvn[lbin] + 1.0).min(2000.0); let cap = eb.min(if nvn[lbin] > 20.0 { 30.0 * (nv[lbin] + 1.0) } else { 1e9 });
            nv[lbin] += (cap - nv[lbin]) / nvn[lbin]; }
            if let Some(f) = stk { sf[np] = v - b0; let wt = 1.0 / (base + le[np] + 1.0); f.add(s, &sf[..np + 1], wt) }
            for p in 0..np {
                let n = fld[p].n; feat[p][n] = v - refv[p];
                let wt = if fill && found.is_some() { fw } else { 1.0 } / (base + le[p] + 1.0);
                fld[p].add(s, &feat[p][..n + 1], wt);
            }
        }
        if fill { let r = (y + PAD) * st; for k in (0..PAD).rev() { if cfa.pass[cfa.ph(y, k + PAD * pp - PAD)] == pass { img.d[r + k] = img.d[r + k + pp] } } } img.pad_right(cfa, y, pass);
        for m in err.iter_mut() {
            let r = (y + PAD) * st;
            for k in (0..PAD).rev() { m[r + k] = m[r + k + pp] } for k in w + PAD..st { m[r + k] = m[r + k - pp] }
        }
        for p in phases[ry..ry + pp].iter_mut().flatten() { for f in p.fld.iter_mut().chain(p.stk.iter_mut()) { f.row_end() } }
    }
    if pass == 0 && !fill { let s = &stats[0]; let mut l = 30.0f32; img.noise = (0..LB).map(|k| { if s.nvn[k] > 50.0 { l = s.nv[k] } l }).collect(); for k in (0..LB - 1).rev() { if s.nvn[k] <= 50.0 { img.noise[k] = img.noise[k + 1] } } }
    img.nerr = nerr; img.neq = neq; img.rsq = rsq; img.finish_pass(cfa, pass);
}
