//! Prediction: the residuals and symbols of a line (encoder), and the
//! samples of 16 bands of lines side by side (decoder).
//!
//! The arithmetic is in wrapping i32, where the order of the additions does
//! not matter: the vector kernels sum pairs of products, the scalar twins sum
//! one after the other, and both give the same bits.

use super::entropy::{KEY_SHIFT, STEADY_KEYS};
use super::model::{CLASSES, STEADY_CLASSES, bit_length, level};
use super::{Predictor, SampleRange};
use crate::kernel::Isa;
use crate::strips::{STRIPS, Strips};

/// Zeros the encoder keeps on each side of a line: the taps reach 32 columns
/// back and 8 ahead, and the vector kernel one more on each side.
pub(crate) const PAD: usize = 34;

/// Bands of lines the decoder rebuilds side by side.
pub(crate) const BANDS: usize = 16;

/// One column of the 16 bands.
pub(crate) type Lanes = [i16; BANDS];

/// Pairs of taps on the current line: (d - 1, d - 2), (d - 3, d - 4)...
#[cfg(target_arch = "x86_64")]
const MAX_PAIRS: usize = 16;
/// Pairs of taps on the previous line: (d - J, d - J + 1)...
#[cfg(target_arch = "x86_64")]
const MAX_TIME_PAIRS: usize = 9;

#[inline(always)]
pub(crate) fn zigzag(r: i16) -> u16 {
    (r << 1 ^ r >> 15) as u16
}

/// Columns whose two low bits hardly change from one to the next: `first`, and
/// one in `period` after it. None if the period is 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Steady {
    period: usize,
    first: usize,
}

impl Steady {
    /// `None` for a period or a first column that a chunk cannot have.
    pub(crate) fn new(period: usize, first: usize) -> Option<Self> {
        let valid = if period == 0 { first == 0 } else { [1, 2, 4].contains(&period) && first < period };
        valid.then_some(Steady { period, first })
    }

    /// As a chunk has it: 0, or the period plus the first column.
    pub(crate) fn from_byte(byte: u8) -> Option<Self> {
        let period = if byte == 0 { 0 } else { 1 << byte.ilog2() };
        Steady::new(period, byte as usize - period)
    }

    pub(crate) fn byte(self) -> u8 {
        (self.period + self.first) as u8
    }

    pub(crate) fn period(self) -> usize {
        self.period
    }

    pub(crate) fn is_none(self) -> bool {
        self.period == 0
    }

    #[inline(always)]
    pub(crate) fn has(self, column: usize) -> bool {
        self.period != 0 && column & (self.period - 1) == self.first
    }

    /// Whether the columns at this step of the strips are steady.
    #[inline(always)]
    pub(crate) fn has_step(self, step: usize) -> bool {
        self.period != 0 && step & (self.period - 1) == 0
    }

    /// The strips of a line of `n` columns. `None` if they are too few for
    /// each strip to have a steady one.
    pub(crate) fn strips(self, n: usize) -> Option<Strips> {
        if self.period == 0 {
            return Some(Strips::new(n));
        }
        // columns there would be with one more period before the first
        let whole = n + (self.period - self.first) % self.period;
        (whole / self.period >= STRIPS).then(|| Strips::aligned(n, self.period, self.first))
    }
}

/// The two low bits expected in a steady column: the lowest as in the steady
/// column before it, the other as on the line before.
#[inline(always)]
pub(crate) fn expected(left: i16, above: i16) -> i16 {
    (left & 1) | (above & 2)
}

/// The number the nearest to `predicted` with these two low bits.
#[inline(always)]
fn snap(predicted: i16, low: i16) -> i16 {
    let t = predicted.wrapping_add(2);
    t.wrapping_sub(t.wrapping_sub(low) & 3)
}

/// Residual of a steady column: 4 times the zig-zagged number of steps of 4
/// from the prediction, plus how the two low bits differ from the expected.
#[inline(always)]
pub(crate) fn steady_residual(v: i16, predicted: i16, left: i16, above: i16) -> u16 {
    let steps = v.wrapping_sub(snap(predicted, v & 3)) >> 2;
    zigzag(steps) << 2 | ((v ^ expected(left, above)) & 3) as u16
}

/// The sample of a steady column. `r` is the residual as the entropy coder
/// gives it: 4 times the steps, plus the difference of the low bits.
#[inline(always)]
pub(crate) fn steady_sample(r: i16, predicted: i16, left: i16, above: i16) -> i16 {
    snap(predicted, (r ^ expected(left, above)) & 3).wrapping_add(r & !3)
}

/// Zig-zagged residuals of the columns a..b of one line into `out[a..b]`. They
/// are taken modulo 2^16, like the samples. `above` is false on the first line
/// of a band, where the line before does not count.
/// Column d is at `PAD + d` in `cur` and `prev`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn residuals<K: Isa>(
    cur: &[i16],
    prev: &[i16],
    a: usize,
    b: usize,
    p: &Predictor,
    range: SampleRange,
    steady: Steady,
    above: bool,
    out: &mut [u16],
) {
    assert!(p.order <= 32 && p.time.len() <= 17 && a <= b && b <= out.len());
    assert!(cur.len() >= out.len() + 2 * PAD && prev.len() == cur.len());
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `K::AVX2`, and the lengths were checked above.
    let a = if K::AVX2 { unsafe { avx2::residuals(cur, prev, a, b, p, range, steady, above, out) } } else { a };
    for d in a..b {
        let mut acc = p.bias;
        let before = &cur[PAD + d - p.order..PAD + d];
        for (&c, &v) in p.distance().iter().zip(before.iter().rev()) {
            acc = acc.wrapping_add(c as i32 * v as i32);
        }
        for (&c, &v) in p.time.iter().zip(&prev[PAD + d - p.time.len() / 2..]) {
            acc = acc.wrapping_add(c as i32 * v as i32);
        }
        let predicted = range.clamp(acc >> p.shift);
        out[d] = if steady.has(d) {
            let above = if above { prev[PAD + d] } else { 0 };
            steady_residual(cur[PAD + d], predicted as i16, cur[PAD + d - steady.period], above)
        } else {
            zigzag(cur[PAD + d].wrapping_sub(predicted as i16))
        };
    }
}

/// The symbol of a residual: raw bits, key.
#[inline(always)]
pub(crate) fn symbol(u: u32, context: u8, steady: bool) -> u32 {
    if steady {
        let (raw, class) = class_of(u >> 2);
        return raw | (STEADY_KEYS as u32 + context as u32 * STEADY_CLASSES as u32 + (class << 2 | u & 3)) << KEY_SHIFT;
    }
    let (raw, class) = class_of(u);
    raw | (context as u32 * CLASSES as u32 + class) << KEY_SHIFT
}

/// Raw bits and class of a residual.
#[inline(always)]
fn class_of(u: u32) -> (u32, u32) {
    let (class, k) = if u < 16 {
        (u, 0)
    } else {
        let s = bit_length(u);
        (16 + 4 * (s - 5) + (u >> (s - 3) & 3), s - 3)
    };
    (u & ((1 << k) - 1), class)
}

/// Symbols and levels of a line.
#[inline(always)]
pub(crate) fn symbols<K: Isa>(u: &[u16], contexts: &[u8], steady: Steady, levels: &mut [u8], out: &mut [u32]) {
    let n = u.len();
    assert!(contexts.len() == n && levels.len() == n && out.len() >= n);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `K::AVX2`, and the lengths were checked above.
    let first = if K::AVX2 { unsafe { avx2::symbols(u, contexts, steady, levels, out) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let first = 0;
    for d in first..n {
        levels[d] = level(u[d] as u32) as u8;
        out[d] = symbol(u[d] as u32, contexts[d], steady.has(d));
    }
}

/// Residuals of one line of each band, column by column, after the steps that
/// the first strip skips. `rows[b]` is the line of band b in `residuals`, stored
/// step after step.
#[inline(always)]
pub(crate) fn gather_bands<K: Isa>(residuals: &[i16], rows: &[usize; BANDS], strips: &Strips, out: &mut [Lanes]) {
    let line = strips.width * STRIPS;
    assert!(
        rows.iter().all(|&r| (r + 1) * line <= residuals.len()) && out.len() == strips.skipped + strips.start[STRIPS]
    );
    // Backwards, so that what a strip writes past its last column, in the
    // first ones of the next strip, is written over.
    for j in (0..strips.width).rev() {
        #[cfg(target_arch = "x86_64")]
        if K::AVX2 {
            // SAFETY: `K::AVX2`, step j of every line is inside `residuals`,
            // and `position + j` is inside `out`: the last strip is as wide as
            // the widest.
            unsafe { avx2::gather_step(residuals, rows, strips, j, out) };
            continue;
        }
        for i in 0..STRIPS {
            if strips.steps(i).contains(&j) {
                for (o, r) in out[strips.position(i) + j].iter_mut().zip(rows) {
                    *o = residuals[r * line + j * STRIPS + i];
                }
            }
        }
    }
}

/// Rebuilds the columns a..b of one line of each band. `prev` holds the lines
/// before, with PAD columns of zeros on each side, as `cur` does.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn rebuild<K: Isa>(
    cur: &mut [Lanes],
    prev: &[Lanes],
    residuals: &[Lanes],
    a: usize,
    b: usize,
    p: &Predictor,
    range: SampleRange,
    steady: Steady,
) {
    assert!(p.order <= 32 && p.time.len() <= 17 && a <= b && b <= residuals.len() && steady.period <= 4);
    assert!(cur.len() >= residuals.len() + 2 * PAD && prev.len() == cur.len());
    #[cfg(target_arch = "x86_64")]
    if K::AVX2 {
        // SAFETY: `K::AVX2`, and the lengths were checked above.
        unsafe { avx2::rebuild(cur, prev, residuals, a, b, p, range, steady) };
        return;
    }
    for d in a..b {
        let mut acc = [p.bias; BANDS];
        for (k, &c) in p.distance().iter().enumerate() {
            for (acc, &v) in acc.iter_mut().zip(&cur[PAD + d - 1 - k]) {
                *acc = acc.wrapping_add(c as i32 * v as i32);
            }
        }
        for (&c, v) in p.time.iter().zip(&prev[PAD + d - p.time.len() / 2..]) {
            for (acc, &v) in acc.iter_mut().zip(v) {
                *acc = acc.wrapping_add(c as i32 * v as i32);
            }
        }
        let predicted = acc.map(|acc| range.clamp(acc >> p.shift) as i16);
        cur[PAD + d] = samples(&residuals[d], &predicted, cur, prev, d, steady);
    }
}

/// The samples of column d of the bands, from their residuals and predictions.
#[inline(always)]
pub(crate) fn samples(r: &Lanes, predicted: &Lanes, cur: &[Lanes], prev: &[Lanes], d: usize, steady: Steady) -> Lanes {
    if steady.has(d) {
        let (left, above) = (&cur[PAD + d - steady.period], &prev[PAD + d]);
        std::array::from_fn(|b| steady_sample(r[b], predicted[b], left[b], above[b]))
    } else {
        std::array::from_fn(|b| predicted[b].wrapping_add(r[b]))
    }
}

/// Writes one line of each band, each sample shifted left by `shift`:
/// lane b of column d goes to `out[rows[b] * n + d]`, for the first `bands`
/// lanes.
#[inline(always)]
pub(crate) fn scatter_bands<K: Isa>(line: &[Lanes], rows: &[usize; BANDS], bands: usize, shift: u32, out: &mut [i16]) {
    let n = line.len();
    assert!(rows[..bands].iter().all(|&r| (r + 1) * n <= out.len()));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `K::AVX2`, and every line is inside `out`.
    let first = if K::AVX2 { unsafe { avx2::scatter(line, rows, bands, shift, out) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let first = 0;
    for (d, v) in line.iter().enumerate().skip(first) {
        for (&r, &v) in rows[..bands].iter().zip(v) {
            out[r * n + d] = v << shift;
        }
    }
}

/// Two taps side by side in 32 bits, for a sum of two products.
pub(crate) fn pair(low: i16, high: i16) -> i32 {
    (low as u16 as u32 | (high as u16 as u32) << 16) as i32
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    /// Residuals by 16 columns; returns the first column left to do.
    ///
    /// # Safety
    /// As checked by `super::residuals`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn residuals(
        cur: &[i16],
        prev: &[i16],
        a: usize,
        b: usize,
        p: &Predictor,
        range: SampleRange,
        steady: Steady,
        above: bool,
        out: &mut [u16],
    ) -> usize {
        // Unrolled for the shapes of the two sets of parameters the library
        // proposes; any other goes as if it had all the taps.
        // SAFETY: the caller's.
        unsafe {
            match (p.order, p.time.len()) {
                (7..=8, 5) => residuals_with::<4, 3>(cur, prev, a, b, p, range, steady, above, out),
                (7..=8, 0) => residuals_with::<4, 0>(cur, prev, a, b, p, range, steady, above, out),
                (23..=24, 0) => residuals_with::<12, 0>(cur, prev, a, b, p, range, steady, above, out),
                _ => residuals_with::<MAX_PAIRS, MAX_TIME_PAIRS>(cur, prev, a, b, p, range, steady, above, out),
            }
        }
    }

    /// The steady ones among 16 columns that start at a multiple of 4, by byte.
    static STEADY_LANES: [[i16; 16]; 8] = {
        let mut lanes = [[0; 16]; 8];
        let mut i = 16;
        while i < 16 * 8 {
            let (byte, l): (usize, usize) = (i / 16, i % 16);
            let period = 1 << byte.ilog2();
            lanes[byte][l] = -((l % period == byte - period) as i16);
            i += 1;
        }
        lanes
    };

    /// # Safety
    /// As `residuals`, for at most this many pairs of taps.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn residuals_with<const PAIRS: usize, const TIME_PAIRS: usize>(
        cur: &[i16],
        prev: &[i16],
        a: usize,
        b: usize,
        p: &Predictor,
        range: SampleRange,
        steady: Steady,
        above: bool,
        out: &mut [u16],
    ) -> usize {
        let (pairs, time_pairs) = p.pairs.split_at(p.order.div_ceil(2));
        let distance: [__m256i; PAIRS] = std::array::from_fn(|i| _mm256_set1_epi32(pairs.get(i).copied().unwrap_or(0)));
        let time: [__m256i; TIME_PAIRS] =
            std::array::from_fn(|i| _mm256_set1_epi32(time_pairs.get(i).copied().unwrap_or(0)));
        let radius = p.time.len() / 2;
        let bias = _mm256_set1_epi32(p.bias);
        let shift = _mm_cvtsi32_si128(p.shift as i32);
        let (low, high) = (_mm256_set1_epi32(range.low), _mm256_set1_epi32(range.high));
        let (cur, prev) = (cur.as_ptr(), prev.as_ptr());
        let above = _mm256_set1_epi16(if above { 2 } else { 0 });
        let (one, two, three) = (_mm256_set1_epi16(1), _mm256_set1_epi16(2), _mm256_set1_epi16(3));
        assert!(a.is_multiple_of(4) && steady.period <= 4);
        // SAFETY: 16 values.
        let lanes = unsafe { _mm256_loadu_si256(STEADY_LANES[steady.byte() as usize].as_ptr().cast()) };
        let mut d = a;
        while d + 16 <= b {
            // `even` predicts columns d, d + 2..., `odd` the ones between
            let (mut even, mut odd) = (bias, bias);
            // SAFETY: the pairs reach at most 33 columns before d, and 10
            // after d + 15; there are PAD = 34 on each side.
            unsafe {
                let at = cur.add(PAD + d);
                for (i, &c) in distance.iter().enumerate() {
                    let v = _mm256_loadu_si256(at.sub(2 * i + 2).cast());
                    even = _mm256_add_epi32(even, _mm256_madd_epi16(v, c));
                    let v = _mm256_loadu_si256(at.sub(2 * i + 1).cast());
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(v, c));
                }
                let at = prev.add(PAD + d - radius);
                for (i, &c) in time.iter().enumerate() {
                    let v = _mm256_loadu_si256(at.add(2 * i).cast());
                    even = _mm256_add_epi32(even, _mm256_madd_epi16(v, c));
                    let v = _mm256_loadu_si256(at.add(2 * i + 1).cast());
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(v, c));
                }
            }
            let clamp = |acc: __m256i| _mm256_min_epi32(_mm256_max_epi32(_mm256_sra_epi32(acc, shift), low), high);
            // the 16 columns, in order
            let predicted = _mm256_blend_epi16(clamp(even), _mm256_slli_epi32(clamp(odd), 16), 0b1010_1010);
            // SAFETY: columns below b, inside `cur`, `prev` and `out`.
            unsafe {
                let v = _mm256_loadu_si256(cur.add(PAD + d).cast());
                let zigzag = |r: __m256i| _mm256_xor_si256(_mm256_slli_epi16(r, 1), _mm256_srai_epi16(r, 15));
                let mut u = zigzag(_mm256_sub_epi16(v, predicted));
                if steady.period != 0 {
                    let left = _mm256_loadu_si256(cur.add(PAD + d - steady.period).cast());
                    let up = _mm256_loadu_si256(prev.add(PAD + d).cast());
                    let expected = _mm256_or_si256(_mm256_and_si256(left, one), _mm256_and_si256(up, above));
                    let t = _mm256_add_epi16(predicted, two);
                    let snapped = _mm256_sub_epi16(t, _mm256_and_si256(_mm256_sub_epi16(t, v), three));
                    let steps = _mm256_srai_epi16(_mm256_sub_epi16(v, snapped), 2);
                    let low = _mm256_and_si256(_mm256_xor_si256(v, expected), three);
                    u = _mm256_blendv_epi8(u, _mm256_or_si256(_mm256_slli_epi16(zigzag(steps), 2), low), lanes);
                }
                _mm256_storeu_si256(out.as_mut_ptr().add(d).cast(), u);
            }
            d += 16;
        }
        d
    }

    /// Symbols by 8 columns; returns the first column left to do.
    ///
    /// # Safety
    /// As checked by `super::symbols`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn symbols(
        u: &[u16],
        contexts: &[u8],
        steady: Steady,
        levels: &mut [u8],
        out: &mut [u32],
    ) -> usize {
        // For the steady columns: two low bits apart, and other keys. The
        // period divides 8: the same lanes in every vector.
        let lanes: [i32; 8] = std::array::from_fn(|l| if steady.has(l) { -1 } else { 0 });
        // SAFETY: 8 values.
        let lanes = unsafe { _mm256_loadu_si256(lanes.as_ptr().cast()) };
        let pick =
            |a: usize, b: usize| _mm256_blendv_epi8(_mm256_set1_epi32(a as i32), _mm256_set1_epi32(b as i32), lanes);
        let (apart, low) = (pick(0, 2), pick(0, 3));
        let (classes, first_key) = (pick(CLASSES, STEADY_CLASSES), pick(0, STEADY_KEYS));
        let (class_zero, raw_zero) = (pick(508, 516), pick(129, 131));
        let mut d = 0;
        while d + 8 <= u.len() {
            // SAFETY: 8 values at d in every slice.
            let (v, context) = unsafe {
                (
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(u.as_ptr().add(d).cast())),
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(contexts.as_ptr().add(d).cast())),
                )
            };
            // As f32 (exact below 2^24), a number has its bit length in the
            // bits 23 and up, plus 126, and under them the bits that follow
            // the leading one.
            let float = _mm256_castps_si256(_mm256_cvtepi32_ps(v));
            let level = _mm256_max_epi32(
                _mm256_sub_epi32(_mm256_srli_epi32(float, 22), _mm256_set1_epi32(254)),
                _mm256_min_epi32(v, _mm256_set1_epi32(1)),
            );
            let two_low = _mm256_and_si256(v, low);
            let v = _mm256_srlv_epi32(v, apart);
            let small = _mm256_cmpgt_epi32(_mm256_set1_epi32(16), v);
            let k = _mm256_andnot_si256(small, _mm256_sub_epi32(_mm256_srli_epi32(float, 23), raw_zero));
            let large = _mm256_sub_epi32(_mm256_srli_epi32(float, 21), class_zero);
            let class = _mm256_or_si256(_mm256_sllv_epi32(_mm256_blendv_epi8(large, v, small), apart), two_low);
            let raw = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), k), v);
            // small numbers: a 16-bit product is enough
            let key = _mm256_add_epi32(_mm256_madd_epi16(context, classes), _mm256_add_epi32(first_key, class));
            let symbol = _mm256_or_si256(raw, _mm256_slli_epi32(key, KEY_SHIFT as i32));
            let words = _mm_packus_epi32(_mm256_castsi256_si128(level), _mm256_extracti128_si256(level, 1));
            // SAFETY: as above.
            unsafe {
                _mm256_storeu_si256(out.as_mut_ptr().add(d).cast(), symbol);
                _mm_storel_epi64(levels.as_mut_ptr().add(d).cast(), _mm_packus_epi16(words, words));
            }
            d += 8;
        }
        d
    }

    /// Transposes a 16 x 16 matrix of 16-bit values.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn transpose16(r: [__m256i; 16]) -> [__m256i; 16] {
        let zero = _mm256_setzero_si256();
        // rows i and i + 8 interleaved, four times: the classic perfect
        // shuffle, inside each half
        let mut a = [zero; 16];
        for i in 0..8 {
            a[2 * i] = _mm256_unpacklo_epi16(r[i], r[i + 8]);
            a[2 * i + 1] = _mm256_unpackhi_epi16(r[i], r[i + 8]);
        }
        let mut b = [zero; 16];
        for i in 0..8 {
            b[2 * i] = _mm256_unpacklo_epi16(a[i], a[i + 8]);
            b[2 * i + 1] = _mm256_unpackhi_epi16(a[i], a[i + 8]);
        }
        for i in 0..8 {
            a[2 * i] = _mm256_unpacklo_epi16(b[i], b[i + 8]);
            a[2 * i + 1] = _mm256_unpackhi_epi16(b[i], b[i + 8]);
        }
        // a[c] and a[c + 8] hold, for columns 2c and 2c + 1 of each half, the
        // even and the odd rows
        for i in 0..8 {
            b[2 * i] = _mm256_unpacklo_epi16(a[i], a[i + 8]);
            b[2 * i + 1] = _mm256_unpackhi_epi16(a[i], a[i + 8]);
        }
        // b[2c], b[2c + 1]: column c (low halves) and c + 8 (high halves),
        // rows 0..8 then 8..16
        let mut out = [zero; 16];
        for c in 0..8 {
            out[c] = _mm256_permute2x128_si256(b[2 * c], b[2 * c + 1], 0x20);
            out[c + 8] = _mm256_permute2x128_si256(b[2 * c], b[2 * c + 1], 0x31);
        }
        out
    }

    /// # Safety
    /// As checked by `super::gather_bands`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn gather_step(
        residuals: &[i16],
        rows: &[usize; BANDS],
        strips: &Strips,
        j: usize,
        out: &mut [Lanes],
    ) {
        for half in 0..2 {
            let mut r = [_mm256_setzero_si256(); 16];
            for (r, row) in r.iter_mut().zip(rows) {
                let o = row * strips.width * STRIPS + j * STRIPS + 16 * half;
                // SAFETY: a step has 32 values.
                *r = unsafe { _mm256_loadu_si256(residuals.as_ptr().add(o).cast()) };
            }
            for (i, &v) in transpose16(r).iter().enumerate() {
                let d = strips.position(16 * half + i) + j;
                // SAFETY: d is a column of the line.
                unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(d).cast(), v) };
            }
        }
    }

    /// # Safety
    /// As checked by `super::rebuild`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn rebuild(
        cur: &mut [Lanes],
        prev: &[Lanes],
        residuals: &[Lanes],
        a: usize,
        b: usize,
        p: &Predictor,
        range: SampleRange,
        steady: Steady,
    ) {
        match (p.order, p.time.len()) {
            // the two shapes of the default parameters, unrolled
            // SAFETY: the caller's.
            (8, 5) => unsafe { rebuild_with(cur, prev, residuals, a, b, p, range, steady, 4, 3) },
            // SAFETY: the caller's.
            (8, 0) => unsafe { rebuild_with(cur, prev, residuals, a, b, p, range, steady, 4, 0) },
            // SAFETY: the caller's.
            (order, time) => unsafe {
                rebuild_with(cur, prev, residuals, a, b, p, range, steady, order.div_ceil(2), time.div_ceil(2))
            },
        }
    }

    /// # Safety
    /// As `rebuild`, for these numbers of pairs of taps.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn rebuild_with(
        cur: &mut [Lanes],
        prev: &[Lanes],
        residuals: &[Lanes],
        a: usize,
        b: usize,
        p: &Predictor,
        range: SampleRange,
        steady: Steady,
        pairs: usize,
        time_pairs: usize,
    ) {
        /// Columns of pairs kept, a power of two above the 32 taps.
        const RING: usize = 64;
        let zero = _mm256_setzero_si256();
        let mut distance = [zero; MAX_PAIRS];
        for (v, c) in distance.iter_mut().zip(p.distance().chunks(2)) {
            *v = _mm256_set1_epi32(pair(c[0], c.get(1).copied().unwrap_or(0)));
        }
        let mut time = [zero; MAX_TIME_PAIRS];
        for (v, c) in time.iter_mut().zip(p.time.chunks(2)) {
            *v = _mm256_set1_epi32(pair(c[0], c.get(1).copied().unwrap_or(0)));
        }
        let radius = p.time.len() / 2;
        let bias = _mm256_set1_epi32(p.bias);
        let shift = _mm_cvtsi32_si128(p.shift as i32);
        let (low, high) = (_mm256_set1_epi16(range.low as i16), _mm256_set1_epi16(range.high as i16));
        let (cur, prev) = (cur.as_mut_ptr(), prev.as_ptr());
        // Entry d holds columns d and d - 1 interleaved, in two halves: the
        // bands are out of order in both, and the final pack undoes it.
        let mut ring = [[zero; 2]; RING];
        // SAFETY: columns a - 33 to a - 1 are inside the padding or the line.
        let mut last = unsafe { _mm256_loadu_si256(cur.add(PAD + a - 1).cast()) };
        for k in 1..=2 * pairs {
            // SAFETY: as above.
            let (v, w) = unsafe {
                (_mm256_loadu_si256(cur.add(PAD + a - k).cast()), _mm256_loadu_si256(cur.add(PAD + a - k - 1).cast()))
            };
            ring[(PAD + a - k) % RING] = [_mm256_unpacklo_epi16(v, w), _mm256_unpackhi_epi16(v, w)];
        }
        let mut newest = ring[(PAD + a - 1) % RING];
        for d in a..b {
            let (mut lo, mut hi) = (bias, bias);
            for (i, &c) in time[..time_pairs].iter().enumerate() {
                // SAFETY: at most 8 columns before d and 9 after.
                let (v, w) = unsafe {
                    let at = prev.add(PAD + d - radius + 2 * i);
                    (_mm256_loadu_si256(at.cast()), _mm256_loadu_si256(at.add(1).cast()))
                };
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(v, w), c));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(v, w), c));
            }
            for i in 1..pairs {
                let [v, w] = ring[(PAD + d - 1 - 2 * i) % RING];
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(v, distance[i]));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(w, distance[i]));
            }
            // the newest pair last: every column waits for the one before
            if pairs > 0 {
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(newest[0], distance[0]));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(newest[1], distance[0]));
            }
            // the pack clamps to int16, which contains the range
            let packed = _mm256_packs_epi32(_mm256_sra_epi32(lo, shift), _mm256_sra_epi32(hi, shift));
            let predicted = _mm256_min_epi16(_mm256_max_epi16(packed, low), high);
            // SAFETY: d is a column of the line.
            let r = unsafe { _mm256_loadu_si256(residuals.as_ptr().add(d).cast()) };
            let v = if steady.has(d) {
                // SAFETY: the period is below PAD.
                let (left, above) = unsafe {
                    (
                        if steady.period == 1 {
                            last
                        } else {
                            _mm256_loadu_si256(cur.add(PAD + d - steady.period).cast())
                        },
                        _mm256_loadu_si256(prev.add(PAD + d).cast()),
                    )
                };
                let (two, three) = (_mm256_set1_epi16(2), _mm256_set1_epi16(3));
                let expected =
                    _mm256_or_si256(_mm256_and_si256(left, _mm256_set1_epi16(1)), _mm256_and_si256(above, two));
                let t = _mm256_add_epi16(predicted, two);
                // t less the low bits, modulo 4: `r` and `expected` differ in
                // no other bits that matter
                let over = _mm256_and_si256(_mm256_sub_epi16(t, _mm256_xor_si256(r, expected)), three);
                _mm256_add_epi16(_mm256_sub_epi16(t, over), _mm256_andnot_si256(three, r))
            } else {
                _mm256_add_epi16(predicted, r)
            };
            // SAFETY: as above.
            unsafe { _mm256_storeu_si256(cur.add(PAD + d).cast(), v) };
            newest = [_mm256_unpacklo_epi16(v, last), _mm256_unpackhi_epi16(v, last)];
            ring[(PAD + d) % RING] = newest;
            last = v;
        }
    }

    /// Writes blocks of 16 columns; returns the first column left to do.
    ///
    /// # Safety
    /// As checked by `super::scatter_bands`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn scatter(
        line: &[Lanes],
        rows: &[usize; BANDS],
        bands: usize,
        shift: u32,
        out: &mut [i16],
    ) -> usize {
        let n = line.len();
        let shift = _mm_cvtsi32_si128(shift as i32);
        let mut d = 0;
        while d + 16 <= n {
            let mut r = [_mm256_setzero_si256(); 16];
            for (i, r) in r.iter_mut().enumerate() {
                // SAFETY: column d + i of the line.
                *r = unsafe { _mm256_loadu_si256(line.as_ptr().add(d + i).cast()) };
            }
            for (&row, &v) in rows[..bands].iter().zip(&transpose16(r)) {
                // SAFETY: columns d..d + 16 of a line of `out`.
                unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(row * n + d).cast(), _mm256_sll_epi16(v, shift)) };
            }
            d += 16;
        }
        d
    }
}
