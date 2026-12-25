//! Entropy coding of the phase residuals: one static Huffman code per
//! context, and one bit stream per strip.
//!
//! The symbol of a zig-zagged residual u is its bit length s (0 to 32). Its
//! context is the sum of the bit lengths of the residuals next to it, one
//! line up and one column left. The code of s is followed, in the same
//! stream, by the s - 1 bits under the leading one of u.

use super::Strips;
use crate::Error;
use crate::bits::{BitReader, BitWriter, Bytes};
use crate::huffman::{self, Bits, MAX_CODE, SLOTS};
use crate::kernel::Isa;

/// Bit lengths 0 to 32.
pub(crate) const SYMBOLS: usize = 33;
/// Sums of two bit lengths.
pub(crate) const CONTEXTS: usize = 65;
const KEYS: usize = CONTEXTS * SYMBOLS;

const STREAMS: Error = Error::Corrupt("bit streams");

/// Counts of the symbols of one context.
type Counts = [u32; SYMBOLS];

/// Buffers of the encoder.
#[derive(Default)]
pub(crate) struct Writer {
    /// Bit lengths of the current and the previous line.
    cur: Vec<u8>,
    up: Vec<u8>,
    /// Context x SYMBOLS + symbol of every sample.
    keys: Vec<u16>,
    counts: Vec<u32>,
    /// Per key: code, and its length from bit 16 up.
    codes: Vec<u32>,
    stream: Vec<u8>,
}

impl Writer {
    /// Starts a chunk of `rows` lines of `n` columns.
    pub(crate) fn begin(&mut self, rows: usize, n: usize) {
        self.cur.resize(n, 0);
        self.up.clear();
        self.up.resize(n, 0);
        self.keys.resize(rows * n, 0);
        self.counts.clear();
        self.counts.resize(4 * KEYS, 0);
    }

    /// Counts the symbols of line `t`.
    #[inline(always)]
    pub(crate) fn count<K: Isa>(&mut self, t: usize, u: &[u32], strips: &Strips) {
        let n = u.len();
        let (cur, up) = (&mut self.cur[..n], &self.up[..n]);
        let keys = &mut self.keys[t * n..(t + 1) * n];
        assert!(cur.len() == n && up.len() == n && keys.len() == n);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `K::AVX2`, and the four slices have n values.
        let first = if K::AVX2 { unsafe { avx2::keys(u, up, cur, keys) } } else { 0 };
        #[cfg(not(target_arch = "x86_64"))]
        let first = 0;
        for d in first..n {
            cur[d] = (32 - u[d].leading_zeros()) as u8;
            let left = if d == 0 { 0 } else { cur[d - 1] };
            keys[d] = (up[d] + left) as u16 * SYMBOLS as u16 + cur[d] as u16;
        }
        // The left neighbour of a strip's first column is the one above it.
        for (d, _) in strips.iter() {
            keys[d] = 2 * up[d] as u16 * SYMBOLS as u16 + cur[d] as u16;
        }
        // four counters in turn: equal neighbours do not wait for each other
        let (c0, rest) = self.counts.split_at_mut(KEYS);
        let (c1, rest) = rest.split_at_mut(KEYS);
        let (c2, c3) = rest.split_at_mut(KEYS);
        let mut quads = keys.chunks_exact(4);
        for q in &mut quads {
            c0[q[0] as usize] += 1;
            c1[q[1] as usize] += 1;
            c2[q[2] as usize] += 1;
            c3[q[3] as usize] += 1;
        }
        for &k in quads.remainder() {
            c0[k as usize] += 1;
        }
        std::mem::swap(&mut self.cur, &mut self.up);
    }

    /// Writes the codes and the streams of the residuals `u`, whose lines
    /// were all counted.
    #[inline(always)]
    pub(crate) fn finish<K: Isa>(&mut self, u: &[u32], rows: usize, n: usize, strips: &Strips, out: &mut Vec<u8>) {
        assert!(u.len() == rows * n && self.keys.len() == u.len());
        self.codes.clear();
        self.codes.resize(KEYS, 0);
        let at = out.len();
        out.extend_from_slice(&[0; 4]);
        let mut w = BitWriter::new(out);
        for (context, codes) in self.codes.as_chunks_mut::<SYMBOLS>().0.iter_mut().enumerate() {
            let counts: Counts =
                std::array::from_fn(|s| (0..4).map(|i| self.counts[i * KEYS + context * SYMBOLS + s]).sum());
            let lengths = huffman::code_lengths(&counts);
            huffman::write_lengths(&lengths, &mut w);
            let canonical = huffman::canonical_codes(&lengths);
            for (code, (&bits, l)) in codes.iter_mut().zip(canonical.iter().zip(&lengths)) {
                *code = bits as u32 | (l.unwrap_or(0) as u32) << 16;
            }
        }
        w.finish();
        let len = (out.len() - at - 4) as u32;
        out[at..at + 4].copy_from_slice(&len.to_le_bytes());

        for (a, b) in strips.iter() {
            // a code and its raw bits take at most 11 + 31 bits
            let most = (b - a) * rows * 6 + 16;
            if self.stream.len() < most {
                self.stream.resize(most, 0);
            }
            let mut bits = Bits::default();
            for t in 0..rows {
                let (u, keys) = (&u[t * n + a..t * n + b], &self.keys[t * n + a..t * n + b]);
                #[cfg(target_arch = "x86_64")]
                let first = if K::AVX2 {
                    // SAFETY: `K::AVX2`; the keys are below KEYS, the length
                    // of `codes`.
                    unsafe { avx2::write(u, keys, &self.codes, &mut bits, &mut self.stream) }
                } else {
                    0
                };
                #[cfg(not(target_arch = "x86_64"))]
                let first = 0;
                for (&u, &key) in u[first..].iter().zip(&keys[first..]) {
                    let (word, len) = code_and_raw(u, self.codes[key as usize]);
                    bits.put(word, len, &mut self.stream);
                }
            }
            let len = bits.len();
            out.extend_from_slice(&(len as u32).to_le_bytes());
            out.extend_from_slice(&self.stream[..len]);
        }
    }
}

/// The code of a residual followed by its raw bits, and their number.
#[inline(always)]
fn code_and_raw(u: u32, code: u32) -> (u64, u32) {
    let len = code >> 16;
    let raw = (32 - u.leading_zeros()).saturating_sub(1);
    let low = u as u64 & ((1u64 << raw) - 1);
    ((code & 0xFFFF) as u64 | low << len, len + raw)
}

/// Buffers of the decoder.
#[derive(Default)]
pub(crate) struct Reader {
    /// Per context and next 11 bits: symbol (6 bits), code length (4 bits),
    /// and bits of the whole sample (6 bits).
    slots: Vec<u16>,
    up: Vec<u8>,
    /// The streams, then the bytes that a line may read past their end.
    bytes: Vec<u8>,
    /// Next bit of every strip in `bytes`, and end of its stream.
    at: [usize; super::MAX_STRIPS],
    end: [usize; super::MAX_STRIPS],
}

/// Most bits of a sample: a code and 31 raw bits.
const MAX_SAMPLE: usize = MAX_CODE as usize + 31;

impl Reader {
    /// Reads the codes, and finds the streams of a chunk of `n` columns.
    pub(crate) fn begin(&mut self, r: &mut Bytes, n: usize, strips: &Strips) -> Result<(), Error> {
        let len = r.u32()? as usize;
        self.build(&mut BitReader::new(r.take(len)?))?;
        self.up.clear();
        self.up.resize(n, 0);
        self.bytes.clear();
        for i in 0..strips.count() {
            let len = r.u32()? as usize;
            self.at[i] = 8 * self.bytes.len();
            self.bytes.extend_from_slice(r.take(len)?);
            self.end[i] = self.bytes.len();
        }
        self.bytes.resize(self.bytes.len() + n * MAX_SAMPLE / 8 + 16, 0);
        Ok(())
    }

    /// Decodes the residuals of the next line.
    #[inline(always)]
    pub(crate) fn line<K: Isa>(&mut self, strips: &Strips, u: &mut [u32]) -> Result<(), Error> {
        // Several strips side by side: the processor decodes one while it
        // waits for the tables of the others.
        let mut first = 0;
        while first < strips.count() {
            first += match strips.count() - first {
                8.. => self.strips::<8>(first, strips, u),
                4.. => self.strips::<4>(first, strips, u),
                2.. => self.strips::<2>(first, strips, u),
                _ => self.strips::<1>(first, strips, u),
            };
        }
        // Checked after every line: `strips` relies on it.
        if (0..strips.count()).all(|i| self.at[i] <= 8 * self.end[i]) { Ok(()) } else { Err(STREAMS) }
    }

    /// Checks that every stream was read to its end, but for the zero bits
    /// that fill its last byte.
    pub(crate) fn finish(&self, strips: &Strips) -> Result<(), Error> {
        let finished = |i: usize| huffman::finished(&self.bytes, self.at[i], self.end[i]);
        if (0..strips.count()).all(finished) { Ok(()) } else { Err(STREAMS) }
    }

    /// Decodes one line of `S` strips from number `first`; returns `S`.
    #[inline(always)]
    fn strips<const S: usize>(&mut self, first: usize, strips: &Strips, u: &mut [u32]) -> usize {
        let bounds = &strips.bounds()[first..=first + S];
        let n = u.len();
        let common = bounds.windows(2).map(|b| b[1] - b[0]).min().unwrap_or(0);
        let mut at: [usize; S] = std::array::from_fn(|i| self.at[first + i]);
        let (slots, bytes, up) = (&self.slots[..], &self.bytes[..], &mut self.up[..]);
        assert!(slots.len() == CONTEXTS * SLOTS && up.len() == n);
        assert!(bounds.iter().all(|&b| b <= n) && bounds.is_sorted());
        assert!(at.iter().all(|at| at / 8 + n * MAX_SAMPLE / 8 + 9 <= bytes.len()));
        let mut left = [0u32; S];
        for (left, &a) in left.iter_mut().zip(bounds) {
            *left = up[a] as u32;
        }
        let mut one = |i: usize, d: usize| {
            debug_assert!(d < n);
            // SAFETY: d is a column, below the length n of `u` and `up`. The
            // bit lengths are at most 32, so the context is below CONTEXTS.
            // A sample takes at most MAX_SAMPLE bits and a strip has at most
            // n columns, so the 8 bytes read are inside `bytes`, as checked
            // above.
            unsafe {
                let word = bytes.as_ptr().add(at[i] / 8).cast::<u64>().read_unaligned() >> (at[i] % 8);
                let up = up.get_unchecked_mut(d);
                let context = (*up as u32 + left[i]) as usize;
                let slot = *slots.get_unchecked(context * SLOTS + (word as usize & (SLOTS - 1))) as u32;
                let (s, len, all) = (slot & 63, slot >> 6 & 15, slot >> 10);
                let raw = (word & ((1u64 << all) - 1)) >> len;
                *u.get_unchecked_mut(d) = (raw | (1u64 << s) >> 1) as u32;
                *up = s as u8;
                left[i] = s;
                at[i] += all as usize;
            }
        };
        for j in 0..common {
            for i in 0..S {
                one(i, bounds[i] + j);
            }
        }
        for i in 0..S {
            for d in bounds[i] + common..bounds[i + 1] {
                one(i, d);
            }
        }
        self.at[first..first + S].copy_from_slice(&at);
        S
    }

    fn build(&mut self, bits: &mut BitReader) -> Result<(), Error> {
        // A context without a code reads symbol 0: no valid chunk uses it.
        self.slots.clear();
        self.slots.resize(CONTEXTS * SLOTS, 0);
        for slots in self.slots.as_chunks_mut::<SLOTS>().0 {
            let Some(lengths) = huffman::read_lengths::<SYMBOLS>(bits)? else { continue };
            huffman::fill(slots, &lengths, |s, l| {
                let all = l as u16 + (s as u16).saturating_sub(1);
                s as u16 | (l as u16) << 6 | all << 10
            });
        }
        if bits.is_finished() { Ok(()) } else { Err(Error::Corrupt("code lengths")) }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    /// Bit lengths of 8 values, from the exponent of their conversion to f32.
    /// Clearing the bit under the leading one keeps the conversion from
    /// rounding up to the next power of two.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn bit_lengths(u: __m256i) -> __m256i {
        let v = _mm256_andnot_si256(_mm256_srli_epi32(u, 1), u);
        let exponent = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(v)), 23);
        // 0 converts to 0, whose exponent field is 0; from 2^31 on, the sign
        // comes above the exponent
        let length = _mm256_max_epi32(_mm256_sub_epi32(exponent, _mm256_set1_epi32(126)), _mm256_setzero_si256());
        _mm256_min_epi32(length, _mm256_set1_epi32(32))
    }

    /// Keys and bit lengths by 8 columns; returns the first column left.
    ///
    /// # Safety
    /// The four slices have the same length.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn keys(u: &[u32], up: &[u8], cur: &mut [u8], keys: &mut [u16]) -> usize {
        let rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        let mut before = _mm256_setzero_si256();
        let mut d = 0;
        while d + 8 <= u.len() {
            // SAFETY: 8 values at d in every slice.
            let (v, above) = unsafe {
                (
                    _mm256_loadu_si256(u.as_ptr().add(d).cast()),
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(up.as_ptr().add(d).cast())),
                )
            };
            let s = bit_lengths(v);
            let rotated = _mm256_permutevar8x32_epi32(s, rotate);
            let left = _mm256_blend_epi32(rotated, before, 1);
            before = rotated;
            let context = _mm256_add_epi32(above, left);
            let key = _mm256_add_epi32(_mm256_madd_epi16(context, _mm256_set1_epi32(SYMBOLS as i32)), s);
            let key = _mm_packus_epi32(_mm256_castsi256_si128(key), _mm256_extracti128_si256(key, 1));
            let s = _mm_packus_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            // SAFETY: as above.
            unsafe {
                _mm_storeu_si128(keys.as_mut_ptr().add(d).cast(), key);
                _mm_storel_epi64(cur.as_mut_ptr().add(d).cast(), _mm_packus_epi16(s, s));
            }
            d += 8;
        }
        d
    }

    /// Writes the samples by 8, two samples at a time; returns the first one
    /// left.
    ///
    /// # Safety
    /// `u` and `keys` have the same length and the keys are below the length
    /// of `codes`.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline]
    pub(super) unsafe fn write(u: &[u32], keys: &[u16], codes: &[u32], bits: &mut Bits, out: &mut [u8]) -> usize {
        let one = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();
        let mut d = 0;
        while d + 8 <= u.len() {
            // SAFETY: 8 values at d in both slices, and keys inside `codes`.
            let (v, code) = unsafe {
                let v = _mm256_loadu_si256(u.as_ptr().add(d).cast());
                let key = _mm256_cvtepu16_epi32(_mm_loadu_si128(keys.as_ptr().add(d).cast()));
                (v, _mm256_i32gather_epi32::<4>(codes.as_ptr().cast(), key))
            };
            let raw = _mm256_max_epi32(_mm256_sub_epi32(bit_lengths(v), one), zero);
            let len = _mm256_srli_epi32(code, 16);
            let total = _mm256_add_epi32(len, raw);
            // Two samples of at most 28 bits make a word of at most 56.
            let long = _mm256_cmpgt_epi32(total, _mm256_set1_epi32(28));
            if _mm256_testz_si256(long, long) == 0 {
                for i in d..d + 8 {
                    let (word, len) = code_and_raw(u[i], codes[keys[i] as usize]);
                    bits.put(word, len, out);
                }
                d += 8;
                continue;
            }
            // the raw bits: the value without its leading one
            let low = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), raw), v);
            let word = _mm256_or_si256(_mm256_and_si256(code, _mm256_set1_epi32(0xFFFF)), _mm256_sllv_epi32(low, len));
            let even = _mm256_blend_epi32(word, zero, 0b1010_1010);
            let odd = _mm256_srli_epi64(word, 32);
            let first = _mm256_blend_epi32(total, zero, 0b1010_1010);
            let pairs = _mm256_or_si256(even, _mm256_sllv_epi64(odd, first));
            let lens = _mm256_add_epi64(first, _mm256_srli_epi64(total, 32));
            let (mut p, mut l) = ([0u64; 4], [0u64; 4]);
            // SAFETY: both arrays are 32 bytes long.
            unsafe {
                _mm256_storeu_si256(p.as_mut_ptr().cast(), pairs);
                _mm256_storeu_si256(l.as_mut_ptr().cast(), lens);
            }
            for (&p, &l) in p.iter().zip(&l) {
                bits.put(p, l as u32, out);
            }
            d += 8;
        }
        d
    }
}
