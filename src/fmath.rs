//! Deterministic math: only IEEE + - * /, square roots and fused multiply-adds, so encoder and decoder agree on any machine.
/// a * b + c with a single rounding. Where the processor has no such instruction the C library would have to do it, and some
/// libraries round more than once, so `one_rounding` takes over there.
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 { if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { one_rounding(a, b, c) } }
/// The product is exact in double precision; the sum is then rounded to odd, which leaves the last rounding, to single precision, correct.
#[inline(always)]
pub fn one_rounding(a: f32, b: f32, c: f32) -> f32 {
    let (p, c) = (a as f64 * b as f64, c as f64); let s = p + c; let t = s - p; let e = (p - (s - t)) + (c - t); let q = s.to_bits();
    if e.abs() > 0.0 && q & 1 == 0 { f64::from_bits(if (e > 0.0) == (s > 0.0) { q + 1 } else { q - 1 }) as f32 } else { s as f32 }
}
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    let b = x.to_bits();
    let mut e = ((b >> 23) as i32) - 127;
    let mut m = f32::from_bits((b & 0x7f_ffff) | 0x3f80_0000);
    if m > 1.414_213_5 { m *= 0.5; e += 1; }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    e as f32 * 0.693_147_18 + t * (2.0 + t2 * (0.666_666_7 + t2 * (0.4 + t2 * 0.285_714_3)))
}
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = if x < -80.0 { -80.0 } else if x > 80.0 { 80.0 } else { x };
    let k = x * 1.442_695_04;
    let i = if k >= 0.0 { (k + 0.5) as i32 } else { (k - 0.5) as i32 };
    let r = x - i as f32 * 0.693_147_18;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    p * f32::from_bits(((i + 127) as u32) << 23)
}
#[inline(always)]
pub fn squash(x: f32) -> f32 { 1.0 / (1.0 + exp(-x)) }

#[cfg(test)]
mod tests {
    use super::*;
    /// compares with the processor's own instruction on ordinary values, near-cancellations, halfway cases and subnormal results
    #[test]
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    fn one_rounding_is_exact() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64; let mut r = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        for k in 0..20_000_000u32 {
            let f = |x: u64, lo: u32, n: u32| f32::from_bits(((x >> 41) as u32 & 0x7f_ffff) | (lo + (x as u32 >> 8) % n) << 23 | (x as u32 & 1) << 31);
            let (a, b) = match k % 4 { 0 => (f(r(), 100, 50), f(r(), 100, 50)), 1 => (f(r(), 60, 10), f(r(), 1, 10)), _ => (f(r(), 120, 14), f(r(), 120, 14)) };
            let c = match k % 4 { 0 => f(r(), 90, 80), 1 => f(r(), 0, 8), 2 => { let p = -(a * b); f32::from_bits(p.to_bits().wrapping_add((r() % 5) as u32).wrapping_sub(2)) } _ => { let p = a * b; f32::from_bits(p.to_bits() & !0xfff ^ (r() as u32 & 1) << 31) * f32::from_bits((127 + (r() % 48) as u32 - 24) << 23) } };
            let (u, v) = (one_rounding(a, b, c), a.mul_add(b, c)); assert!(u.to_bits() == v.to_bits() || (u == 0.0 && v == 0.0) || (u.is_nan() && v.is_nan()), "{a:e} * {b:e} + {c:e}: {u:e} {v:e}");
        }
    }
}
