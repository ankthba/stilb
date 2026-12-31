//! Four single-precision lanes. Every operation is an exact IEEE operation per lane, so the portable version below and the
//! NEON version return the same bits.
#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::*;
    #[derive(Clone, Copy)] pub struct V(float32x4_t);
    impl V {
        #[inline(always)] pub fn zero() -> V { unsafe { V(vdupq_n_f32(0.0)) } }
        #[inline(always)] pub fn load(s: &[f32]) -> V { assert!(s.len() >= 4); unsafe { V(vld1q_f32(s.as_ptr())) } }
        #[inline(always)] pub fn put(self, s: &mut [f32]) { assert!(s.len() >= 4); unsafe { vst1q_f32(s.as_mut_ptr(), self.0) } }
        #[inline(always)] pub unsafe fn from(p: *const f32) -> V { V(vld1q_f32(p)) }
        #[inline(always)] pub unsafe fn store(self, p: *mut f32) { vst1q_f32(p, self.0) }
        #[inline(always)] pub fn add(self, b: V) -> V { unsafe { V(vaddq_f32(self.0, b.0)) } }
        /// self + a * b
        #[inline(always)] pub fn fma(self, a: V, b: V) -> V { unsafe { V(vfmaq_f32(self.0, a.0, b.0)) } }
        #[inline(always)] pub fn fma_s(self, a: V, b: f32) -> V { unsafe { V(vfmaq_n_f32(self.0, a.0, b)) } }
        /// self - a * b[L]
        #[inline(always)] pub fn fms_l<const L: i32>(self, a: V, b: V) -> V { unsafe { V(vfmsq_laneq_f32::<L>(self.0, a.0, b.0)) } }
        #[inline(always)] pub fn mul_s(self, b: f32) -> V { unsafe { V(vmulq_n_f32(self.0, b)) } }
        /// (l0 + l2) + (l1 + l3)
        #[inline(always)] pub fn sum(self) -> f32 { let mut t = [0.0f32; 4]; self.put(&mut t); (t[0] + t[2]) + (t[1] + t[3]) }
    }
}
#[cfg(not(target_arch = "aarch64"))]
mod imp {
    use crate::fmath::fma;
    #[derive(Clone, Copy)] pub struct V([f32; 4]);
    impl V {
        #[inline(always)] pub fn zero() -> V { V([0.0; 4]) }
        #[inline(always)] pub fn load(s: &[f32]) -> V { V([s[0], s[1], s[2], s[3]]) }
        #[inline(always)] pub fn put(self, s: &mut [f32]) { s[..4].copy_from_slice(&self.0) }
        #[inline(always)] pub unsafe fn from(p: *const f32) -> V { V([*p, *p.add(1), *p.add(2), *p.add(3)]) }
        #[inline(always)] pub unsafe fn store(self, p: *mut f32) { for k in 0..4 { *p.add(k) = self.0[k] } }
        #[inline(always)] pub fn add(self, b: V) -> V { V(std::array::from_fn(|k| self.0[k] + b.0[k])) }
        #[inline(always)] pub fn fma(self, a: V, b: V) -> V { V(std::array::from_fn(|k| fma(a.0[k], b.0[k], self.0[k]))) }
        #[inline(always)] pub fn fma_s(self, a: V, b: f32) -> V { V(std::array::from_fn(|k| fma(a.0[k], b, self.0[k]))) }
        #[inline(always)] pub fn fms_l<const L: i32>(self, a: V, b: V) -> V { let b = -b.0[L as usize]; V(std::array::from_fn(|k| fma(a.0[k], b, self.0[k]))) }
        #[inline(always)] pub fn mul_s(self, b: f32) -> V { V(std::array::from_fn(|k| self.0[k] * b)) }
        #[inline(always)] pub fn sum(self) -> f32 { (self.0[0] + self.0[2]) + (self.0[1] + self.0[3]) }
    }
}
pub use imp::V;
