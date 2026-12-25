//! Prediction: the residuals and symbols of a line (encoder), and the
//! samples of 16 bands of lines side by side (decoder).
//!
//! The arithmetic is in wrapping i32, where the order of the additions does
//! not matter: the vector kernels sum pairs of products, the scalar twins sum
//! one after the other, and both give the same bits.

use super::entropy::{KEY_SHIFT, RAW_COUNT_SHIFT};
use super::model::{CLASSES, bit_length};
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
pub(crate) fn zigzag(r: i32) -> u32 {
    let r = r as i16 as i32;
    ((r << 1) ^ (r >> 31)) as u32
}

/// Zig-zagged residuals of the columns a..b of one line into `out[a..b]`. They
/// are taken modulo 2^16, like the samples.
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
    out: &mut [u32],
) {
    assert!(p.order <= 32 && p.time.len() <= 17 && a <= b && b <= out.len());
    assert!(cur.len() >= out.len() + 2 * PAD && prev.len() == cur.len());
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `K::AVX2`, and the lengths were checked above.
    let a = if K::AVX2 { unsafe { avx2::residuals(cur, prev, a, b, p, range, out) } } else { a };
    for d in a..b {
        let mut acc = p.bias;
        let before = &cur[PAD + d - p.order..PAD + d];
        for (&c, &v) in p.distance().iter().zip(before.iter().rev()) {
            acc = acc.wrapping_add(c as i32 * v as i32);
        }
        for (&c, &v) in p.time.iter().zip(&prev[PAD + d - p.time.len() / 2..]) {
            acc = acc.wrapping_add(c as i32 * v as i32);
        }
        out[d] = zigzag(cur[PAD + d] as i32 - range.clamp(acc >> p.shift));
    }
}

/// The symbol of a residual: raw bits, their number, key.
#[inline(always)]
pub(crate) fn symbol(u: u32, sum: u32) -> u32 {
    let (class, k) = if u < 16 {
        (u, 0)
    } else {
        let s = bit_length(u);
        (16 + 4 * (s - 5) + (u >> (s - 3) & 3), s - 3)
    };
    (u & ((1 << k) - 1)) | k << RAW_COUNT_SHIFT | (sum * CLASSES as u32 + class) << KEY_SHIFT
}

/// Symbols and bit lengths of a line. `up` holds the bit lengths of the line
/// before. The left neighbour of a strip's first column is the one above it.
#[inline(always)]
pub(crate) fn symbols<K: Isa>(u: &[u32], up: &[u8], strips: &Strips, lengths: &mut [u8], out: &mut [u32]) {
    let n = u.len();
    assert!(up.len() == n && lengths.len() == n && out.len() >= n);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `K::AVX2`, and the lengths were checked above.
    let first = if K::AVX2 { unsafe { avx2::symbols(u, up, lengths, out) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let first = 0;
    for d in first..n {
        lengths[d] = bit_length(u[d]) as u8;
        let left = if d == 0 { 0 } else { lengths[d - 1] };
        out[d] = symbol(u[d], (up[d] + left) as u32);
    }
    for i in 0..STRIPS {
        let d = strips.start[i];
        if strips.start[i + 1] > d {
            out[d] = symbol(u[d], 2 * up[d] as u32);
        }
    }
}

/// Residuals of one line of each band, column by column. `rows[b]` is the
/// line of band b in `residuals`, stored step after step.
#[inline(always)]
pub(crate) fn gather_bands<K: Isa>(residuals: &[i16], rows: &[usize; BANDS], strips: &Strips, out: &mut [Lanes]) {
    let line = strips.width * STRIPS;
    assert!(rows.iter().all(|&r| (r + 1) * line <= residuals.len()) && out.len() == strips.start[STRIPS]);
    // Backwards, so that what a strip one column too narrow writes in the
    // first column of the next strip is written over.
    for j in (0..strips.width).rev() {
        #[cfg(target_arch = "x86_64")]
        if K::AVX2 {
            // SAFETY: `K::AVX2`, step j of every line is inside `residuals`,
            // and column `start + j` is inside `out`: the last strips are as
            // wide as the widest.
            unsafe { avx2::gather_step(residuals, rows, strips, j, out) };
            continue;
        }
        for i in 0..STRIPS {
            let o = &mut out[strips.start[i] + j];
            for (o, r) in o.iter_mut().zip(rows) {
                *o = residuals[r * line + j * STRIPS + i];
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
) {
    assert!(p.order <= 32 && p.time.len() <= 17 && a <= b && b <= residuals.len());
    assert!(cur.len() >= residuals.len() + 2 * PAD && prev.len() == cur.len());
    #[cfg(target_arch = "x86_64")]
    if K::AVX2 {
        // SAFETY: `K::AVX2`, and the lengths were checked above.
        unsafe { avx2::rebuild(cur, prev, residuals, a, b, p, range) };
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
        for ((o, acc), &r) in cur[PAD + d].iter_mut().zip(acc).zip(&residuals[d]) {
            *o = (range.clamp(acc >> p.shift) as i16).wrapping_add(r);
        }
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
#[cfg(target_arch = "x86_64")]
fn pair(low: i16, high: i16) -> i32 {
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
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn residuals(
        cur: &[i16],
        prev: &[i16],
        a: usize,
        b: usize,
        p: &Predictor,
        range: SampleRange,
        out: &mut [u32],
    ) -> usize {
        let zero = _mm256_setzero_si256();
        // In memory order the older sample of a pair comes first.
        let mut distance = [zero; MAX_PAIRS];
        let pairs = p.order.div_ceil(2);
        for (v, c) in distance.iter_mut().zip(p.distance().chunks(2)) {
            *v = _mm256_set1_epi32(pair(c.get(1).copied().unwrap_or(0), c[0]));
        }
        let mut time = [zero; MAX_TIME_PAIRS];
        let time_pairs = p.time.len().div_ceil(2);
        for (v, c) in time.iter_mut().zip(p.time.chunks(2)) {
            *v = _mm256_set1_epi32(pair(c[0], c.get(1).copied().unwrap_or(0)));
        }
        let radius = p.time.len() / 2;
        let bias = _mm256_set1_epi32(p.bias);
        let shift = _mm_cvtsi32_si128(p.shift as i32);
        let (low, high) = (_mm256_set1_epi32(range.low), _mm256_set1_epi32(range.high));
        let (cur, prev) = (cur.as_ptr(), prev.as_ptr());
        let mut d = a;
        while d + 16 <= b {
            // `even` predicts columns d, d + 2..., `odd` the ones between
            let (mut even, mut odd) = (bias, bias);
            // SAFETY: the pairs reach at most 33 columns before d, and 10
            // after d + 15; there are PAD = 34 on each side.
            unsafe {
                let at = cur.add(PAD + d);
                for (i, &c) in distance[..pairs].iter().enumerate() {
                    let v = _mm256_loadu_si256(at.sub(2 * i + 2).cast());
                    even = _mm256_add_epi32(even, _mm256_madd_epi16(v, c));
                    let v = _mm256_loadu_si256(at.sub(2 * i + 1).cast());
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(v, c));
                }
                let at = prev.add(PAD + d - radius);
                for (i, &c) in time[..time_pairs].iter().enumerate() {
                    let v = _mm256_loadu_si256(at.add(2 * i).cast());
                    even = _mm256_add_epi32(even, _mm256_madd_epi16(v, c));
                    let v = _mm256_loadu_si256(at.add(2 * i + 1).cast());
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(v, c));
                }
            }
            let first = _mm256_unpacklo_epi32(even, odd);
            let second = _mm256_unpackhi_epi32(even, odd);
            let sums = [_mm256_permute2x128_si256(first, second, 0x20), _mm256_permute2x128_si256(first, second, 0x31)];
            for (h, &acc) in sums.iter().enumerate() {
                let predicted = _mm256_min_epi32(_mm256_max_epi32(_mm256_sra_epi32(acc, shift), low), high);
                // SAFETY: columns below b, inside `cur` and `out`.
                unsafe {
                    let v = _mm256_cvtepi16_epi32(_mm_loadu_si128(cur.add(PAD + d + 8 * h).cast()));
                    let r = _mm256_sub_epi32(v, predicted);
                    let r = _mm256_srai_epi32(_mm256_slli_epi32(r, 16), 16);
                    let u = _mm256_xor_si256(_mm256_slli_epi32(r, 1), _mm256_srai_epi32(r, 31));
                    _mm256_storeu_si256(out.as_mut_ptr().add(d + 8 * h).cast(), u);
                }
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
    pub(super) unsafe fn symbols(u: &[u32], up: &[u8], lengths: &mut [u8], out: &mut [u32]) -> usize {
        let zero = _mm256_setzero_si256();
        let (three, sixteen) = (_mm256_set1_epi32(3), _mm256_set1_epi32(16));
        let rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        let mut before = zero;
        let mut d = 0;
        while d + 8 <= u.len() {
            // SAFETY: 8 values at d in every slice.
            let (v, above) = unsafe {
                (
                    _mm256_loadu_si256(u.as_ptr().add(d).cast()),
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(up.as_ptr().add(d).cast())),
                )
            };
            // bit length: the exponent of the value as f32 (exact below 2^24)
            let exponent = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(v)), 23);
            let s =
                _mm256_andnot_si256(_mm256_cmpeq_epi32(v, zero), _mm256_sub_epi32(exponent, _mm256_set1_epi32(126)));
            let rotated = _mm256_permutevar8x32_epi32(s, rotate);
            let left = _mm256_blend_epi32(rotated, before, 1);
            before = rotated;
            let small = _mm256_cmpgt_epi32(sixteen, v);
            let k = _mm256_andnot_si256(small, _mm256_sub_epi32(s, three));
            // 16 + 4 (s - 5) + next two bits = 4 k + 4 + (4 + next two bits)
            let large = _mm256_add_epi32(
                _mm256_slli_epi32(k, 2),
                _mm256_add_epi32(_mm256_srlv_epi32(v, k), _mm256_set1_epi32(4)),
            );
            let class = _mm256_blendv_epi8(large, v, small);
            let raw = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), k), v);
            // sums below 33 and CLASSES below 2^15: a 16-bit product is enough
            let sum = _mm256_add_epi32(above, left);
            let key = _mm256_add_epi32(_mm256_madd_epi16(sum, _mm256_set1_epi32(CLASSES as i32)), class);
            let symbol = _mm256_or_si256(
                _mm256_or_si256(raw, _mm256_slli_epi32(k, RAW_COUNT_SHIFT as i32)),
                _mm256_slli_epi32(key, KEY_SHIFT as i32),
            );
            let words = _mm_packus_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            // SAFETY: as above.
            unsafe {
                _mm256_storeu_si256(out.as_mut_ptr().add(d).cast(), symbol);
                _mm_storel_epi64(lengths.as_mut_ptr().add(d).cast(), _mm_packus_epi16(words, words));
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
                let d = strips.start[16 * half + i] + j;
                // SAFETY: d is a column of the line.
                unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(d).cast(), v) };
            }
        }
    }

    /// # Safety
    /// As checked by `super::rebuild`.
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
    ) {
        match (p.order, p.time.len()) {
            // the two shapes of the default parameters, unrolled
            // SAFETY: the caller's.
            (8, 5) => unsafe { rebuild_with(cur, prev, residuals, a, b, p, range, 4, 3) },
            // SAFETY: the caller's.
            (8, 0) => unsafe { rebuild_with(cur, prev, residuals, a, b, p, range, 4, 0) },
            // SAFETY: the caller's.
            (order, time) => unsafe {
                rebuild_with(cur, prev, residuals, a, b, p, range, order.div_ceil(2), time.div_ceil(2))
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
            let v = unsafe { _mm256_add_epi16(predicted, _mm256_loadu_si256(residuals.as_ptr().add(d).cast())) };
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
