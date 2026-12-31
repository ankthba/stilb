//! Binary arithmetic coder. `p` is P(bit=1) in 1..65535 (16-bit scale).
pub trait Coder { fn code(&mut self, bit: bool, p: u32) -> bool; const DEC: bool; }
pub struct Enc { x1: u32, x2: u32, pub out: Vec<u8> }
impl Enc {
    pub fn new() -> Self { Enc { x1: 0, x2: u32::MAX, out: Vec::new() } }
    pub fn finish(mut self) -> Vec<u8> { self.out.extend_from_slice(&self.x2.to_be_bytes()); self.out }
}
impl Coder for Enc {
    const DEC: bool = false;
    #[inline(always)]
    fn code(&mut self, bit: bool, p: u32) -> bool {
        let m = self.x1 + (((self.x2 - self.x1) as u64 * p as u64) >> 16) as u32;
        if bit { self.x2 = m } else { self.x1 = m + 1 }
        while (self.x1 ^ self.x2) >> 24 == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8; self.x2 = (self.x2 << 8) | 255;
        }
        bit
    }
}
pub struct Dec<'a> { x1: u32, x2: u32, x: u32, buf: &'a [u8], pos: usize }
impl<'a> Dec<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut d = Dec { x1: 0, x2: u32::MAX, x: 0, buf, pos: 0 };
        for _ in 0..4 { d.x = (d.x << 8) | d.next() } d
    }
    #[inline(always)] fn next(&mut self) -> u32 { let b = self.buf.get(self.pos).copied().unwrap_or(0); self.pos += 1; b as u32 }
}
impl<'a> Coder for Dec<'a> {
    const DEC: bool = true;
    #[inline(always)]
    fn code(&mut self, _: bool, p: u32) -> bool {
        let m = self.x1 + (((self.x2 - self.x1) as u64 * p as u64) >> 16) as u32;
        let bit = self.x <= m;
        if bit { self.x2 = m } else { self.x1 = m + 1 }
        while (self.x1 ^ self.x2) >> 24 == 0 {
            self.x1 <<= 8; self.x2 = (self.x2 << 8) | 255; self.x = (self.x << 8) | self.next();
        }
        bit
    }
}
