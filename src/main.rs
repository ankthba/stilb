/// Experiment switches. They exist only in builds with the `tune` feature; a normal build never looks at the environment.
pub fn knob(k: &str) -> Option<String> { if cfg!(feature = "tune") { std::env::var(k).ok() } else { None } }
pub fn knobf(k: &str, d: f32) -> f32 { knob(k).map(|v| v.parse().unwrap()).unwrap_or(d) }
mod ac; mod cam; mod under; mod fmath; mod model; mod ols; mod simd; mod wide; mod net;
use ac::*; use model::*;
use std::time::Instant;
struct Pic { w: usize, h: usize, p: usize, col: Vec<u8>, px: Vec<u16> }
/// 16-bit PGM; an optional "# cfa <period> <colour digits>" comment gives the sensor pattern.
fn read_pgm(path: &str) -> Pic {
    let b = std::fs::read(path).expect("read"); let mut f = vec![]; let mut i = 0; let (mut p, mut col) = (1, vec![0u8]);
    while f.len() < 4 {
        if b[i] == b'#' { let s = i; while b[i] != b'\n' { i += 1 } let t: Vec<&str> = std::str::from_utf8(&b[s..i]).unwrap().split(' ').collect(); if t.len() == 4 && t[1] == "cfa" { p = t[2].parse().unwrap(); col = t[3].bytes().map(|c| c - b'0').collect() } i += 1; continue }
        let s = i; while !b[i].is_ascii_whitespace() { i += 1 } f.push(std::str::from_utf8(&b[s..i]).unwrap().to_string()); i += 1
    }
    assert_eq!(f[0], "P5"); assert_eq!(f[3], "65535");
    Pic { w: f[1].parse().unwrap(), h: f[2].parse().unwrap(), p, col, px: b[i..].chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect() }
}
fn write_pgm(path: &str, r: &Pic) {
    let mut b = b"P5\n".to_vec(); if r.p > 1 { b.extend(format!("# cfa {} {}\n", r.p, r.col.iter().map(|c| (c + b'0') as char).collect::<String>()).bytes()) }
    b.extend(format!("{} {}\n65535\n", r.w, r.h).bytes()); for v in &r.px { b.extend(v.to_be_bytes()) } std::fs::write(path, b).expect("write")
}
/// 64-bit checksum of the samples, so that a damaged file or a machine that computes differently cannot go unnoticed.
fn checksum(px: &[u16]) -> u64 { px.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| { let h = (h ^ *v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15); h ^ h >> 32 }) }
struct Bit { p: Vec<u16> }
impl Bit { fn code<C: Coder>(&mut self, c: &mut C, k: usize, b: bool) -> bool { let p = self.p[k]; let r = c.code(b, (p as u32).max(32).min(65503)); if r { self.p[k] += (65535 - p) >> 4 } else { self.p[k] -= p >> 4 } r } }
const NCL: usize = 32; const NORMAL: u8 = 21; // class 0 = never occurs, class c = weight near 1.25^(c - 21)
/// Class map of one colour site: "same as `per` levels ago?" first, then the class itself, bit by bit.
fn code_map<C: Coder>(c: &mut C, cl: &mut [u8], per: usize) {
    let mut s = Bit { p: vec![32768; 64] }; let mut t = Bit { p: vec![32768; 32 * 64 * 3] }; let mut h = 0usize;
    for v in 0..cl.len() {
        let r = if v >= per { cl[v - per] } else { NORMAL }; let same = s.code(c, h, cl[v] == r);
        if same { cl[v] = r } else { let q = if v > 0 { cl[v - 1] } else { NORMAL }; let k = if q == 0 { 0 } else if q == NORMAL { 1 } else { 2 }; let mut n = 1usize; for b in (0..5).rev() { let x = t.code(c, (k * 32 + r as usize % 32 * 0) * 64 + n, cl[v] >> b & 1 == 1); n = n * 2 + x as usize } cl[v] = (n - 32) as u8 }
        h = (h * 2 + same as usize) & 63;
    }
}
fn weights(cl: &[u8], cw: &[u16]) -> Vec<f32> { cl.iter().map(|c| if *c == 0 { 0.0 } else { cw[*c as usize] as f32 / 1024.0 }).collect() }
/// Estimate level weights for group `g`: observed counts divided by the counts a noise-smooth image would give.
/// The expected counts come from spreading each sample's non-causal prediction over the levels with the measured local noise.
fn estimate(m: &Mosaic, cfa: &Cfa, g: usize, hist: &[u32], sites: Option<&cam::Sites>) -> Option<(Vec<u8>, Vec<u16>, usize, Vec<u8>)> {
    let n = hist.len(); let (p, st) = (cfa.p, m.st as isize); let phs: Vec<usize> = (0..p * p).filter(|q| cfa.grp[*q] == g).collect(); let total: u64 = hist.iter().map(|h| *h as u64).sum();
    let nb: Vec<Vec<isize>> = phs.iter().map(|ph| { let mut l = vec![]; for dy in -6i32..=6 { for dx in -6i32..=6 { let q = (*ph as i32 / p as i32 + dy).rem_euclid(p as i32) * p as i32 + (*ph as i32 % p as i32 + dx).rem_euclid(p as i32); if (dy, dx) != (0, 0) && cfa.grp[q as usize] == g { l.push((dy * dy + dx * dx, dy, dx)) } } } l.sort(); l.truncate(4); l.iter().map(|t| t.1 as isize * st + t.2 as isize).collect() }).collect();
    let step = ((total / 1_500_000) as usize).max(1); let lb = |v: f32| ((fmath::ln(v.max(0.0) + 16.0) * 1.442_695 - 4.0) * 4.0) as usize;
    let each = |f: &mut dyn FnMut(usize, f32, usize)| { let mut k = 0usize; for y in (6..m.h.saturating_sub(6)).step_by(1) { if (y / p) % step != 0 { continue } for x in 6..m.w.saturating_sub(6) { let ph = cfa.ph(y, x); if cfa.grp[ph] != g || sites.map_or(false, |s| g == 0 && s.is(y, x)) { continue } let j = phs.iter().position(|q| *q == ph).unwrap(); let i = m.at(y, x); k += 1;
        let (mut s, mut lo, mut hi) = (0.0f32, 1e9f32, -1e9f32); for d in &nb[j] { let v = m.d[(i as isize + d) as usize]; s += v; lo = lo.min(v); hi = hi.max(v) } let mu = s / nb[j].len() as f32; let a = ((fmath::ln(hi - lo + 1.0) * 1.442_695) as usize).min(15); f(m.d[i] as usize, mu, lb(mu).min(63) * 16 + a) } } k };
    let (mut e2, mut c2) = (vec![0.0f64; 1024], vec![0.0f64; 1024]); each(&mut |v, mu, b| { let d = (v as f32 - mu) as f64; e2[b] += d * d; c2[b] += 1.0 });
    let sd: Vec<f32> = (0..1024).map(|b| ((e2[b] / c2[b].max(1.0)).max(0.08) as f32).sqrt()).collect();
    let (mut h, mut e) = (vec![0.0f32; n], vec![0.0f32; n]); let mut budget = 400_000_000i64;
    each(&mut |v, mu, b| { let s = sd[b]; if s > 200.0 || budget < 0 { return } let (a, z) = (((mu - 4.0 * s) as i32).max(0) as usize, ((mu + 4.0 * s) as i32 + 1).min(n as i32 - 1) as usize); if v < a || v > z || z <= a { return } budget -= (z - a) as i64; h[v] += 1.0; let k = 0.398_942_3 / s; for u in a..=z { let t = (u as f32 - mu) / s; e[u] += k * fmath::exp(-0.5 * t * t) } });
    // an unseen level is "absent" once at least `thr` samples were expected there; keep the threshold that pays best after the cost of the map
    let mut top: Option<(f64, Vec<u8>, Vec<u16>, usize, Vec<u8>, f32)> = None;
    for thr in [0.0f32, 0.7, 3.0] {
        let mut cl = vec![NORMAL; n];
        for v in 0..n { if hist[v] == 0 { if e[v] >= thr { cl[v] = 0 } continue } if e[v] < 12.0 { continue } let r = (h[v].max(0.3)) / e[v]; let l = fmath::ln(r); if l.abs() * e[v].sqrt() > 3.0 && l.abs() > 0.12 { cl[v] = ((l / 0.223_143_55 + if l > 0.0 { 0.5 } else { -0.5 }) as i32 + NORMAL as i32).max(1).min(31) as u8 } }
        let (mut a, mut b) = (vec![0.0f64; NCL], vec![0.0f64; NCL]); for v in 0..n { if cl[v] > 0 && e[v] > 0.0 { a[cl[v] as usize] += h[v] as f64; b[cl[v] as usize] += e[v] as f64 } }
        let cw: Vec<u16> = (0..NCL).map(|c| if c == 0 { 0 } else if b[c] > 0.0 && c != NORMAL as usize { (a[c] / b[c] * 1024.0 + 0.5).max(1.0).min(65535.0) as u16 } else { 1024 }).collect();
        let w = weights(&cl, &cw); let wm = model::local_mean(&w); let mut gain = 0.0f64; for v in 0..n { if hist[v] > 0 && wm[v] > 1e-4 { gain += hist[v] as f64 * ((w[v] / wm[v]) as f64).log2() } }
        for per in 1..=32 { let mut c = Enc::new(); let mut t = cl.clone(); code_map(&mut c, &mut t, per); let b = c.finish(); let net = gain - 1.1 * 8.0 * (b.len() + 2 * NCL) as f64; if top.as_ref().map_or(true, |x| net > x.0) { top = Some((net, cl.clone(), cw.clone(), per, b, thr)) } }
    }
    let (net, cl, cw, per, hd, thr) = top.unwrap(); if crate::knob("X_LV").is_some() { eprintln!("group {g}: net {:.4} bits/sample, map {} bytes, period {per} thr {thr}", net / total as f64, hd.len()) }
    if net > 0.0 { Some((cl, cw, per, hd)) } else { None }
}
/// The trained networks are part of the program: one for 2 x 2 patterns, one for X-Trans. Sensors without a pattern go without.
fn load_net(p: usize) -> Option<net::Net> { match crate::knob("RN_NET").as_deref() { Some("none") => None, Some(f) => Some(net::Net::load(&std::fs::read(f).unwrap())), None => match p { 2 => Some(net::Net::load(include_bytes!("../nets/bayer.net"))), 6 => Some(net::Net::load(include_bytes!("../nets/xtrans.net"))), _ => None } } }
fn order(np: usize, sites: bool, last: bool) -> Vec<(usize, bool)> { let mut o: Vec<_> = (0..np).map(|p| (p, false)).collect(); if sites { o.insert(if last { np } else { 1 }, (0, true)) } o }
/// How to treat pixels the camera filled in: like all others, as exact averages, or as averages scaled afterwards.
#[derive(Clone, Copy, PartialEq, Debug)] enum Fill { Plain, Exact, Scaled }
/// Three patches of the photo decide which treatment gives the smallest file.
fn encode(pic: &Pic) -> Vec<u8> {
    if crate::knob("X_NOCAM").is_some() { return encode_as(pic, Fill::Plain, false) } let Some((_, near)) = cam::find_sites(&pic.px, pic.w, pic.h, &pic.col) else { return encode_as(pic, Fill::Plain, false) };
    if DUMP.lock().unwrap().is_some() || PARM.lock().unwrap().is_some() { return encode_as(pic, if near { Fill::Scaled } else { Fill::Exact }, false) }
    const N: usize = 624; let patch = |k: usize| { let (h, w) = (pic.h.min(N), pic.w.min(N)); let (y0, x0) = ((pic.h - h) * (k + 1) / 4 / 12 * 12, (pic.w - w) * (k + 1) / 4 / 12 * 12); let mut px = Vec::with_capacity(w * h); for y in y0..y0 + h { px.extend_from_slice(&pic.px[y * pic.w + x0..y * pic.w + x0 + w]) } Pic { w, h, p: pic.p, col: pic.col.clone(), px } };
    let ps: Vec<Pic> = (0..if pic.h <= N && pic.w <= N { 1 } else { 3 }).map(patch).collect(); let all = [Fill::Plain, Fill::Exact, Fill::Scaled];
    let size: Vec<usize> = std::thread::scope(|t| { let hs: Vec<_> = all.iter().map(|m| ps.iter().map(|p| t.spawn(move || encode_as(p, *m, true).len())).collect::<Vec<_>>()).collect(); hs.into_iter().map(|v| v.into_iter().map(|h| h.join().unwrap()).sum()).collect() });
    let best = (0..3).min_by_key(|k| size[*k]).unwrap(); if crate::knob("X_CAM").is_some() { eprintln!("trial sizes: plain {}, exact {}, scaled {}", size[0], size[1], size[2]) } encode_as(pic, all[best], false)
}
fn encode_as(pic: &Pic, how: Fill, quick: bool) -> Vec<u8> {
    let (w, h, px) = (pic.w, pic.h, &pic.px); let cfa = Cfa::new(pic.p, pic.col.clone()); let cfg = Cfg::for_pattern(pic.p); assert_eq!(px.len(), w * h);
    let mut out = vec![b'R', b'N', 6, pic.p as u8]; out.extend(&pic.col); out.extend((w as u32).to_le_bytes()); out.extend((h as u32).to_le_bytes()); out.extend(checksum(px).to_le_bytes());
    let on = crate::knob("X_NOCAM").is_none(); let mut cam = Cam::default(); if on { cam.gain = cam::find_gain(px, w, h, &pic.col); if how != Fill::Plain { if let Some((mut s, _)) = cam::find_sites(px, w, h, &pic.col) { if how == Fill::Scaled { cam.under = under::find(px, w, h, &pic.col, &s) } cam::find_offset(px, w, h, &mut s, cam.under.as_ref()); if crate::knob("X_CAM").is_some() { eprintln!("offset before dropping bits: {}", s.off) } cam.sites = Some(s) } } }
    let ng = cfa.ng + cam.sites.is_some() as usize; let mut hist = vec![vec![0u32; 65536]; ng]; let mut fill = vec![None; ng];
    match &cam.sites { Some(s) => { out.push(1 + cam.under.is_some() as u8); for k in s.kind.iter().flatten() { out.push(*k) } out.push(s.off) } None => out.push(0) }
    if let Some(u) = &cam.under { let mut e = Enc::new(); under::Under::code(&mut e, Some(u), w, h, &pic.col); let b = e.finish(); out.extend((b.len() as u32).to_le_bytes()); if crate::knob("X_CAM").is_some() { eprintln!("scaling maps: {} bytes", b.len()) } out.extend(b) }
    match &cam.gain { Some(g) => { out.push(1); let mut e = Enc::new(); cam::Gain::code(&mut e, Some(g), w, h); let b = e.finish(); out.extend((b.len() as u32).to_le_bytes()); if crate::knob("X_CAM").is_some() { eprintln!("gain map: {} bytes", b.len()) } out.extend(b) } None => out.push(0) }
    for y in 0..h { for x in 0..w { let g = if cam.sites.as_ref().map_or(false, |s| s.is(y, x)) { cfa.ng } else { cfa.grp[cfa.ph(y, x)] }; let v = px[y * w + x]; hist[g][v as usize] += 1; fill[g].get_or_insert(v); } }
    let mut lvs = vec![]; let ff: Vec<f32> = fill.iter().map(|f| f.unwrap_or(0) as f32).collect(); let mut m = Mosaic::new(w, h, &cfa, &ff);
    for y in 0..h { for x in 0..w { let i = m.at(y, x); m.d[i] = px[y * w + x] as f32 } }
    for g in 0..ng {
        let mx = hist[g].iter().rposition(|c| *c > 0).unwrap_or(0); hist[g].truncate(mx + 1);
        for v in [fill[g].unwrap_or(0), mx as u16] { out.extend(v.to_le_bytes()) }
        match if g == cfa.ng || (g > 0 && cam.gain.is_some()) { None } else { estimate(&m, &cfa, g, &hist[g], cam.sites.as_ref()) } {
            Some((cl, cw, per, hd)) => { lvs.push(Levels::new(&weights(&cl, &cw))); out.push(per as u8); for c in 1..NCL { out.extend(cw[c].to_le_bytes()) } out.extend((hd.len() as u32).to_le_bytes()); out.extend(hd) }
            None => { lvs.push(Levels::new(&vec![1.0; mx + 1])); out.push(0) }
        }
    }
    let mut lat = if crate::knob("X_NOLAT").is_some() { None } else { lattice(&m, &cfa, &lvs) }; if crate::knob("X_CAM").is_some() { eprintln!("grid mode: {}", lat.is_some()) } out.push(lat.is_some() as u8); let mut net = if quick { None } else { load_net(pic.p) }; out.push(net.is_some() as u8);
    let last = crate::knob("X_LATE").is_some(); for (pass, fill) in order(cfa.np, cam.sites.is_some(), last) { {
        let mut e = Enc::new(); if fill { code_pass(&mut e, None, &mut m, &cfa, pass, &lvs, &Cfg::for_fill(last), None, &cam, true, px) } else { code_pass(&mut e, net.as_mut(), &mut m, &cfa, pass, &lvs, &cfg, lat.as_mut(), &cam, false, px) }
        let b = e.finish(); if crate::knob("X_CAM").is_some() { eprintln!("pass {pass}{}: {} bytes", if fill { " (filled pixels)" } else { "" }, b.len()) } out.extend((b.len() as u32).to_le_bytes()); out.extend(b) } }
    out
}
/// The picture, and whether it has the checksum the encoder stored.
fn decode(b: &[u8]) -> (Pic, bool) {
    assert_eq!(&b[..3], b"RN\x06", "not a file of this version"); let p = b[3] as usize; let mut o = 4;
    let mut take = |n: usize| { let r = &b[o..o + n]; o += n; r }; let u32v = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize; let u16v = |s: &[u8]| u16::from_le_bytes(s.try_into().unwrap());
    let col = take(p * p).to_vec(); let (w, h) = (u32v(take(4)), u32v(take(4))); let sum = u64::from_le_bytes(take(8).try_into().unwrap()); let cfa = Cfa::new(p, col.clone()); let cfg = Cfg::for_pattern(p);
    let mut cam = Cam::default(); let kind = take(1)[0]; if kind > 0 { let mut s = cam::Sites { kind: [[0; 3]; 12], off: 0 }; for (k, b) in s.kind.iter_mut().flatten().zip(take(36)) { *k = *b } s.off = take(1)[0]; cam.sites = Some(s) } if kind == 2 { let n = u32v(take(4)); cam.under = Some(under::Under::code(&mut Dec::new(take(n)), None, w, h, &col)) } if take(1)[0] == 1 { let n = u32v(take(4)); cam.gain = Some(cam::Gain::code(&mut Dec::new(take(n)), None, w, h)) }
    let (mut lvs, mut fill) = (vec![], vec![]);
    for _ in 0..cfa.ng + cam.sites.is_some() as usize { let f = u16v(take(2)); let mx = u16v(take(2)) as usize; let per = take(1)[0] as usize; fill.push(f as f32); if per == 0 { lvs.push(Levels::new(&vec![1.0; mx + 1])) } else { let mut cw = vec![0u16; NCL]; for c in 1..NCL { cw[c] = u16v(take(2)) } let hl = u32v(take(4)); let mut cl = vec![0u8; mx + 1]; code_map(&mut Dec::new(take(hl)), &mut cl, per); lvs.push(Levels::new(&weights(&cl, &cw))) } }
    let mut m = Mosaic::new(w, h, &cfa, &fill);
    let mut lat = if take(1)[0] == 1 { Some(vec![0u8; h * (w / BLK + 1) * 2]) } else { None };
    let mut net = if take(1)[0] == 1 { load_net(p) } else { None };
    let last = crate::knob("X_LATE").is_some(); for (pass, fill) in order(cfa.np, cam.sites.is_some(), last) { {
        let n = u32v(take(4)); let mut d = Dec::new(take(n)); if fill { code_pass(&mut d, None, &mut m, &cfa, pass, &lvs, &Cfg::for_fill(last), None, &cam, true, &[]) } else { code_pass(&mut d, net.as_mut(), &mut m, &cfa, pass, &lvs, &cfg, lat.as_mut(), &cam, false, &[]) } } }
    let mut px = Vec::with_capacity(w * h); for y in 0..h { for x in 0..w { px.push(m.d[m.at(y, x)] as u16) } }
    let good = checksum(&px) == sum; (Pic { w, h, p, col, px }, good)
}
fn differ(a: &Pic, b: &Pic, sites: Option<cam::Sites>) {
    let cfa = Cfa::new(a.p, a.col.clone()); let mut n = [[0usize; 3]; 2]; let mut first: Vec<Option<(usize, usize, u16, u16)>> = vec![None; 6];
    for y in 0..a.h { for x in 0..a.w { let (u, v) = (a.px[y * a.w + x], b.px[y * a.w + x]); if u != v { let f = sites.as_ref().map_or(false, |s| s.is(y, x)) as usize; let c = cfa.col[cfa.ph(y, x)] as usize; n[f][c.min(2)] += 1; let q = &mut first[f * 3 + c.min(2)]; if q.is_none() { *q = Some((y, x, u, v)) } } } }
    eprintln!("differences: measured R {} G {} B {}, filled G {}; first (row, column, true, decoded): {:?}", n[0][0], n[0][1], n[0][2], n[1][1], first);
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some(m @ ("size" | "test")) => for p in &a[2..] {
            let pic = read_pgm(p); let t = Instant::now(); if let Some(f) = crate::knob("RN_DUMP") { *DUMP.lock().unwrap() = Some(std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(f).unwrap())) }
            if let Some(f) = crate::knob("RN_PARM") { *PARM.lock().unwrap() = Some(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(f).unwrap())) }
            let b = encode(&pic); *DUMP.lock().unwrap() = None; let te = t.elapsed().as_secs_f32();
            let v = if m == "test" { let t = Instant::now(); let (r, good) = decode(&b); if r.px != pic.px { differ(&pic, &r, cam::find_sites(&pic.px, pic.w, pic.h, &pic.col).map(|s| s.0)) } format!("{} dec {:.1}s", if (r.w, r.h, r.p) == (pic.w, pic.h, pic.p) && r.col == pic.col && r.px == pic.px && good { "EXACT" } else { "MISMATCH" }, t.elapsed().as_secs_f32()) } else { String::new() };
            println!("{} {} bpp {:.4} enc {:.1}s {}", p.rsplit('/').next().unwrap(), b.len(), b.len() as f64 * 8.0 / (pic.w * pic.h) as f64, te, v);
        },
        Some("pack") if a.len() == 4 => std::fs::write(&a[3], encode(&read_pgm(&a[2]))).expect("write"),
        Some("unpack") if a.len() == 4 => { let (r, good) = decode(&std::fs::read(&a[2]).expect("read")); if !good { eprintln!("The decoded photo does not match the checksum in {}: the file is damaged, or this machine computes differently. Nothing was written.", a[2]); std::process::exit(2) } write_pgm(&a[3], &r) }
        Some("cam") => for p in &a[2..] { let pic = read_pgm(p); let s = cam::find_sites(&pic.px, pic.w, pic.h, &pic.col); let g = cam::find_gain(&pic.px, pic.w, pic.h, &pic.col);
            println!("{} sites {:?} gain {:?}", p.rsplit('/').next().unwrap(), s.map(|(s, _)| s.kind.iter().enumerate().flat_map(|(r, k)| k.iter().enumerate().filter(|t| *t.1 > 0).map(move |t| (r, t.0, *t.1))).collect::<Vec<_>>()), g.map(|g| (g.xs.len(), g.ys.len()))) },
        _ => eprintln!("usage: rawcodec pack in.pgm out.rn | unpack in.rn out.pgm | size files... | test files..."),
    }
}
