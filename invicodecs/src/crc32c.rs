//! CRC-32C (Castagnoli: polynomial 0x1EDC6F41, reflected, initial value and
//! final XOR 0xFFFFFFFF), the checksum of a chunk.

use crate::kernel::{Isa, dispatched};

/// The polynomial, reflected.
const POLY: u32 = 0x82F6_3B78;

/// `TABLES[k][b]`: the register after byte `b` followed by `k` zero bytes.
static TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut b = 0;
    while b < 256 {
        let mut c = b as u32;
        let mut i = 0;
        while i < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            i += 1;
        }
        t[0][b] = c;
        b += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut b = 0;
        while b < 256 {
            let c = t[k - 1][b];
            t[k][b] = (c >> 8) ^ t[0][(c & 0xFF) as usize];
            b += 1;
        }
        k += 1;
    }
    t
};

/// Product of two polynomials modulo the CRC polynomial, reflected (bit 31
/// is the coefficient of x^0).
#[cfg(any(target_arch = "x86_64", test))]
const fn multiply(mut a: u32, mut b: u32) -> u32 {
    let mut r = 0;
    while a != 0 {
        if a & (1 << 31) != 0 {
            r ^= b;
        }
        a <<= 1;
        b = if b & 1 != 0 { (b >> 1) ^ POLY } else { b >> 1 };
    }
    r
}

/// Bytes of each of the three streams the hardware path runs side by side.
#[cfg(target_arch = "x86_64")]
const LANE: usize = 256;

/// `SKIP[k][b]`: byte `k` of a register, of value `b`, carried over `LANE`
/// zero bytes. The XOR over the four bytes moves a whole register.
#[cfg(target_arch = "x86_64")]
static SKIP: [[u32; 256]; 4] = {
    // x^(8 * LANE) by repeated squaring of x (LANE is a power of two)
    let mut p = 1u32 << 30;
    let mut n = 1;
    while n < 8 * LANE {
        p = multiply(p, p);
        n *= 2;
    }
    let mut t = [[0u32; 256]; 4];
    let mut k = 0;
    while k < 4 {
        let mut b = 0;
        while b < 256 {
            t[k][b] = multiply((b as u32) << (8 * k), p);
            b += 1;
        }
        k += 1;
    }
    t
};

/// A CRC-32C being computed.
#[derive(Clone, Copy)]
pub(crate) struct Crc32c(u32);

impl Crc32c {
    pub(crate) fn new() -> Self {
        Crc32c(!0)
    }

    /// Adds `data`. Inlined into the caller's kernel.
    #[inline(always)]
    pub(crate) fn update<K: Isa>(&mut self, data: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        if K::AVX2 {
            // SAFETY: `K::AVX2` implies SSE4.2.
            self.0 = unsafe { hardware(self.0, data) };
            return;
        }
        self.0 = software(self.0, data);
    }

    pub(crate) fn finish(self) -> u32 {
        !self.0
    }
}

fn software(mut c: u32, data: &[u8]) -> u32 {
    let mut words = data.chunks_exact(8);
    for w in &mut words {
        let v = u64::from_le_bytes(w.try_into().unwrap()) ^ c as u64;
        c = 0;
        let mut k = 0;
        while k < 8 {
            c ^= TABLES[7 - k][(v >> (8 * k)) as usize & 0xFF];
            k += 1;
        }
    }
    for &b in words.remainder() {
        c = (c >> 8) ^ TABLES[0][((c ^ b as u32) & 0xFF) as usize];
    }
    c
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
fn hardware(c: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let word = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap());
    let skip = |c: u32| {
        let b = c.to_le_bytes();
        SKIP[0][b[0] as usize] ^ SKIP[1][b[1] as usize] ^ SKIP[2][b[2] as usize] ^ SKIP[3][b[3] as usize]
    };
    // The instruction has a latency of 3 cycles and a throughput of 1:
    // three independent streams, merged every 3 * LANE bytes.
    let mut c = c;
    let mut blocks = data.chunks_exact(3 * LANE);
    for block in &mut blocks {
        let (s0, rest) = block.split_at(LANE);
        let (s1, s2) = rest.split_at(LANE);
        let (mut c0, mut c1, mut c2) = (c as u64, 0u64, 0u64);
        for ((w0, w1), w2) in s0.as_chunks::<8>().0.iter().zip(s1.chunks_exact(8)).zip(s2.chunks_exact(8)) {
            c0 = _mm_crc32_u64(c0, word(w0));
            c1 = _mm_crc32_u64(c1, word(w1));
            c2 = _mm_crc32_u64(c2, word(w2));
        }
        c = skip(skip(c0 as u32) ^ c1 as u32) ^ c2 as u32;
    }
    let mut words = blocks.remainder().chunks_exact(8);
    let mut c8 = c as u64;
    for w in &mut words {
        c8 = _mm_crc32_u64(c8, word(w));
    }
    let mut c = c8 as u32;
    for &b in words.remainder() {
        c = _mm_crc32_u8(c, b);
    }
    c
}

dispatched! {
    /// Adds `data` to `crc`.
    pub(crate) fn update(crc: &mut Crc32c, data: &[u8]) = update_with
}

#[inline(always)]
fn update_with<K: Isa>(crc: &mut Crc32c, data: &[u8]) {
    crc.update::<K>(data);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Kernel;

    fn crc(kernel: Kernel, data: &[u8]) -> u32 {
        let mut c = Crc32c::new();
        update(kernel, &mut c, data);
        c.finish()
    }

    #[test]
    fn published_check_values() {
        for &k in Kernel::available() {
            assert_eq!(crc(k, b"123456789"), 0xE306_9283);
            // RFC 3720, appendix B.4
            assert_eq!(crc(k, &[0u8; 32]), 0x8A91_36AA);
            assert_eq!(crc(k, &[0xFFu8; 32]), 0x62A8_AB43);
            let up: Vec<u8> = (0..32).collect();
            assert_eq!(crc(k, &up), 0x46DD_794E);
        }
    }

    #[test]
    fn every_kernel_and_every_split_agree_with_the_bitwise_definition() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        for len in (0..64).chain([767, 768, 769, 1535, 1536, 4096, 5000]) {
            let mut want = !0u32;
            for &b in &data[..len] {
                want ^= b as u32;
                for _ in 0..8 {
                    want = if want & 1 != 0 { (want >> 1) ^ POLY } else { want >> 1 };
                }
            }
            for &k in Kernel::available() {
                assert_eq!(crc(k, &data[..len]), !want, "{k:?}, {len} bytes");
                let mut c = Crc32c::new();
                update(k, &mut c, &data[..len / 3]);
                update(k, &mut c, &data[len / 3..len]);
                assert_eq!(c.finish(), !want, "{k:?}, {len} bytes in two parts");
            }
        }
    }
}
