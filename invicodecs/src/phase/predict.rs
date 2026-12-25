//! Prediction of the phase integers.
//!
//! The prediction of k(t, d) starts from a base, the same for a whole chunk:
//! the line before, or zero. Eleven coefficients, applied to the errors the base made
//! around the sample, correct it:
//!
//! ```text
//! base(t, d) = k(t-1, d)  or  0
//! e(t, d) = k(t, d) - base(t, d), and 0 before the first line that has a base
//! part(t, d) = ((((c5 e(t-1,d) + c6 e(t-1,d-1)) + c7 e(t-1,d+1))
//!     + c8 e(t-1,d-2)) + c9 e(t-1,d+2)) + c10 e(t-2,d)
//! ((((part + c4 e(t,d-5)) + c3 e(t,d-4)) + c2 e(t,d-3)) + c1 e(t,d-2)) + c0 e(t,d-1)
//! ```
//!
//! The correction is computed in f32, in exactly this order and without fused
//! operations: the encoder and the decoder must find the same number.

use super::Strips;
use crate::chunk::Extrapolation;
use crate::kernel::Isa;

/// Coefficients of the correction.
pub(crate) const COEFFICIENTS: usize = 11;
/// The first ones: the columns before the sample, on its line.
const LEFT: usize = 5;
/// Columns of the line before, on each side of the sample.
const AROUND: usize = 2;
pub(crate) type Coefficients = [f32; COEFFICIENTS];

/// Largest magnitude of a coefficient.
pub(crate) const MAX_COEFFICIENT: f32 = 16.0;

/// Lines of the state both sides keep.
#[derive(Default)]
pub(crate) struct State {
    /// e(t, d) at index d + LEFT, with zeros on each side.
    e0: Vec<f32>,
    e1: Vec<f32>,
    e2: Vec<f32>,
    /// Part of the correction that comes from the lines before.
    part: Vec<f32>,
    base: Vec<i32>,
    extrapolation: Extrapolation,
}

impl State {
    pub(crate) fn begin(&mut self, n: usize, extrapolation: Extrapolation) {
        self.extrapolation = extrapolation;
        for e in [&mut self.e0, &mut self.e1, &mut self.e2] {
            e.clear();
            e.resize(LEFT + n + AROUND, 0.0);
        }
        self.part.resize(n, 0.0);
        self.base.resize(n, 0);
    }

    /// Makes the errors of the last line those of the line before.
    fn next_line(&mut self) {
        std::mem::swap(&mut self.e2, &mut self.e1);
        std::mem::swap(&mut self.e1, &mut self.e0);
    }

    /// Sets the errors of line `t`, given with the line before it, which is not
    /// looked at if it does not exist.
    #[inline(always)]
    fn errors(&mut self, t: usize, line: &[i32], k1: &[i32]) {
        let e = &mut self.e0[LEFT..][..line.len()];
        match self.extrapolation {
            Extrapolation::Hold if t == 0 => e.fill(0.0),
            Extrapolation::Hold => {
                for ((e, &k), &k1) in e.iter_mut().zip(line).zip(k1) {
                    *e = k.wrapping_sub(k1) as f32;
                }
            }
            Extrapolation::Zero => {
                for (e, &k) in e.iter_mut().zip(line) {
                    *e = k as f32;
                }
            }
        }
    }

    /// Computes `base` and `part` from the lines before, of which `k1` is the
    /// last.
    #[inline(always)]
    fn extrapolate(&mut self, k1: &[i32], c: &Coefficients) {
        let n = k1.len();
        match self.extrapolation {
            Extrapolation::Hold => self.base[..n].copy_from_slice(k1),
            Extrapolation::Zero => self.base[..n].fill(0),
        }
        // the errors of the line before from `right` columns after the sample
        let e1 = |right: isize| &self.e1[LEFT.strict_add_signed(right)..][..n];
        let near = e1(0).iter().zip(e1(-1)).zip(e1(1));
        let far = e1(-2).iter().zip(e1(2)).zip(&self.e2[LEFT..][..n]);
        for (p, (((&here, &left), &right), ((&left2, &right2), &before))) in
            self.part[..n].iter_mut().zip(near.zip(far))
        {
            let near = (c[5] * here + c[6] * left) + c[7] * right;
            *p = ((near + c[8] * left2) + c[9] * right2) + c[10] * before;
        }
    }
}

#[inline(always)]
fn zigzag(r: i32) -> u32 {
    ((r << 1) ^ (r >> 31)) as u32
}

#[inline(always)]
pub(crate) fn unzigzag(u: u32) -> i32 {
    (u >> 1) as i32 ^ -((u & 1) as i32)
}

/// Rounds to the nearest integer, ties to even; -2^31 for what does not fit 32
/// bits, as the x86 instruction does.
#[inline(always)]
fn round_to_i32<K: Isa>(x: f32) -> i32 {
    const TWO_23: f32 = 8_388_608.0;
    let r = if K::AVX2 || cfg!(target_arch = "aarch64") {
        // one instruction there, a call into the C library elsewhere
        x.round_ties_even()
    } else {
        // from 2^23 on, x is an integer
        let a = x.abs();
        if a < TWO_23 { ((a + TWO_23) - TWO_23).copysign(x) } else { x }
    };
    // the conversion of Rust stops at the largest integer
    if r < 2_147_483_648.0 { r as i32 } else { i32::MIN }
}

/// What is added to the base, from the errors of the columns d - 1, d - 2...
/// Everything is finite: the errors are integers of 32 bits, and the
/// coefficients are at most 16.
#[inline(always)]
fn correction<K: Isa>(part: f32, left: [f32; LEFT], c: &Coefficients) -> i32 {
    let mut sum = part;
    for i in (0..LEFT).rev() {
        sum += c[i] * left[i];
    }
    round_to_i32::<K>(sum)
}

/// Zig-zagged residuals of line `t` of `k` into `u`.
#[inline(always)]
pub(crate) fn residuals<K: Isa>(
    s: &mut State,
    k: &[i32],
    t: usize,
    n: usize,
    strips: &Strips,
    c: &Coefficients,
    u: &mut [u32],
) {
    let line = &k[t * n..(t + 1) * n];
    let u = &mut u[..n];
    s.next_line();
    if t == 0 {
        s.errors(t, line, &[]);
        for (a, b) in strips.iter() {
            u[a] = zigzag(line[a]);
            for d in a + 1..b {
                u[d] = zigzag(line[d].wrapping_sub(line[d - 1]));
            }
        }
        return;
    }
    let k1 = &k[(t - 1) * n..t * n];
    s.extrapolate(k1, c);
    let (part, base) = (&s.part[..n], &s.base[..n]);
    let e0 = &mut s.e0[..LEFT + n];
    for ((e, &k), &b) in e0[LEFT..].iter_mut().zip(line).zip(base) {
        *e = k.wrapping_sub(b) as f32;
    }
    // Every column at once, as if the line were a single strip...
    let e0 = &e0[..];
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `K::AVX2`; the slices have n values, and `e0` LEFT more.
    let done = if K::AVX2 { unsafe { avx2::residuals(line, base, part, e0, c, u) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let before = e0.array_windows::<LEFT>();
    for ((((u, &k), &p), &b), &[e5, e4, e3, e2, e1]) in
        u.iter_mut().zip(line).zip(part).zip(base).zip(before).skip(done)
    {
        *u = zigzag(k.wrapping_sub(b).wrapping_sub(correction::<K>(p, [e1, e2, e3, e4, e5], c)));
    }
    // ...then the first columns of each: they see nothing of the one before.
    for (a, b) in strips.iter() {
        #[cfg(target_arch = "x86_64")]
        if K::AVX2 && b - a >= 8 {
            let mut e = [0.0; LEFT + 8];
            e[LEFT..].copy_from_slice(&e0[LEFT + a..][..8]);
            let eight = a..a + 8;
            // SAFETY: `K::AVX2`; the slices have 8 values, and `e` LEFT more.
            unsafe {
                avx2::residuals(&line[eight.clone()], &base[eight.clone()], &part[eight.clone()], &e, c, &mut u[eight])
            };
            continue;
        }
        let mut left = [0.0; LEFT];
        for d in a..b.min(a + LEFT) {
            u[d] = zigzag(line[d].wrapping_sub(base[d]).wrapping_sub(correction::<K>(part[d], left, c)));
            left.rotate_right(1);
            left[0] = e0[LEFT + d];
        }
    }
}

/// Rebuilds line `t` from its residuals and the line before.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn rebuild<K: Isa>(
    s: &mut State,
    t: usize,
    k1: &[i32],
    strips: &Strips,
    c: &Coefficients,
    u: &[u32],
    line: &mut [i32],
) {
    s.next_line();
    if t == 0 {
        for (a, b) in strips.iter() {
            let mut v = 0i32;
            for (k, &u) in line[a..b].iter_mut().zip(&u[a..b]) {
                v = v.wrapping_add(unzigzag(u));
                *k = v;
            }
        }
        s.errors(t, line, k1);
        return;
    }
    s.extrapolate(k1, c);
    let bounds = strips.bounds();
    let mut first = 0;
    while first < strips.count() {
        let (b, e0) = (&bounds[first..], &mut s.e0);
        first += match strips.count() - first {
            8.. => rebuild_strips::<K, 8>(b, &s.part, &s.base, u, line, e0, c),
            4.. => rebuild_strips::<K, 4>(b, &s.part, &s.base, u, line, e0, c),
            2.. => rebuild_strips::<K, 2>(b, &s.part, &s.base, u, line, e0, c),
            _ => rebuild_strips::<K, 1>(b, &s.part, &s.base, u, line, e0, c),
        };
    }
}

/// Rebuilds one line of the first `S` strips side by side; returns `S`.
#[inline(always)]
fn rebuild_strips<K: Isa, const S: usize>(
    bounds: &[usize],
    part: &[f32],
    base: &[i32],
    u: &[u32],
    line: &mut [i32],
    e0: &mut [f32],
    c: &Coefficients,
) -> usize {
    let n = line.len();
    let bounds = &bounds[..=S];
    let common = bounds.windows(2).map(|b| b[1] - b[0]).min().unwrap_or(0);
    assert!(part.len() >= n && base.len() >= n && u.len() >= n && e0.len() >= LEFT + n);
    assert!(bounds.iter().all(|&b| b <= n) && bounds.is_sorted());
    // the errors of the columns before, from the nearest
    let mut left = [[0f32; LEFT]; S];
    #[cfg(target_arch = "x86_64")]
    let done = if K::AVX2 && S == 8 {
        // SAFETY: `K::AVX2`; there are 8 strips of `common` columns or more
        // inside the slices, as checked above.
        unsafe { avx2::rebuild(bounds, common, part, base, u, line, e0, c, &mut left) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let mut one = |i: usize, d: usize| {
        debug_assert!(d < n);
        // SAFETY: d is a column of strip i, below n, the length checked above.
        unsafe {
            let e = correction::<K>(*part.get_unchecked(d), left[i], c);
            let e = e.wrapping_add(unzigzag(*u.get_unchecked(d)));
            *line.get_unchecked_mut(d) = base.get_unchecked(d).wrapping_add(e);
            let e = e as f32;
            *e0.get_unchecked_mut(LEFT + d) = e;
            left[i].rotate_right(1);
            left[i][0] = e;
        }
    };
    for j in done..common {
        for (i, a) in bounds[..S].iter().enumerate() {
            one(i, a + j);
        }
    }
    for i in 0..S {
        for d in bounds[i] + common..bounds[i + 1] {
            one(i, d);
        }
    }
    S
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::kernel::transpose8;
    use core::arch::x86_64::*;

    /// Residuals of the columns by 8, as if they were in a single strip;
    /// returns the first column left.
    ///
    /// # Safety
    /// All slices have as many values, but `e0`, which has [`LEFT`] more.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn residuals(
        line: &[i32],
        base: &[i32],
        part: &[f32],
        e0: &[f32],
        c: &Coefficients,
        u: &mut [u32],
    ) -> usize {
        let c: [__m256; LEFT] = std::array::from_fn(|i| _mm256_set1_ps(c[i]));
        let mut d = 0;
        while d + 8 <= u.len() {
            // SAFETY: 8 columns from d on, and the LEFT ones before them.
            unsafe {
                let e = e0.as_ptr().add(LEFT + d);
                let mut sum = _mm256_loadu_ps(part.as_ptr().add(d));
                for i in (0..LEFT).rev() {
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(c[i], _mm256_loadu_ps(e.sub(i + 1))));
                }
                // as `correction`; the conversion rounds ties to even
                let k = _mm256_loadu_si256(line.as_ptr().add(d).cast());
                let error = _mm256_sub_epi32(k, _mm256_loadu_si256(base.as_ptr().add(d).cast()));
                let r = _mm256_sub_epi32(error, _mm256_cvtps_epi32(sum));
                let zigzag = _mm256_xor_si256(_mm256_slli_epi32(r, 1), _mm256_srai_epi32(r, 31));
                _mm256_storeu_si256(u.as_mut_ptr().add(d).cast(), zigzag);
            }
            d += 8;
        }
        d
    }

    /// The first columns of 8 strips side by side, by blocks of 8; returns
    /// the number of columns done.
    ///
    /// # Safety
    /// `bounds` starts 8 strips of at least `common` columns inside the
    /// slices, and `e0` has [`LEFT`] values more.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn rebuild(
        bounds: &[usize],
        common: usize,
        part: &[f32],
        base: &[i32],
        u: &[u32],
        line: &mut [i32],
        e0: &mut [f32],
        c: &Coefficients,
        left: &mut [[f32; LEFT]],
    ) -> usize {
        assert!(left.len() == 8);
        let zero = _mm256_setzero_si256();
        let c: [__m256; LEFT] = std::array::from_fn(|i| _mm256_set1_ps(c[i]));
        // the errors of the columns before, zero at the start of a line
        let mut m = [_mm256_setzero_ps(); LEFT];
        let mut j = 0;
        while j + 8 <= common {
            let (mut p, mut b, mut r) = ([zero; 8], [zero; 8], [zero; 8]);
            for i in 0..8 {
                let d = bounds[i] + j;
                // SAFETY: columns d..d + 8 are in strip i.
                unsafe {
                    p[i] = _mm256_loadu_si256(part.as_ptr().add(d).cast());
                    b[i] = _mm256_loadu_si256(base.as_ptr().add(d).cast());
                    r[i] = _mm256_loadu_si256(u.as_ptr().add(d).cast());
                }
            }
            let (p, b, r) = (transpose8(p), transpose8(b), transpose8(r));
            let (mut v, mut e) = ([zero; 8], [zero; 8]);
            for q in 0..8 {
                // as `correction`; the conversion rounds ties to even
                let mut sum = _mm256_castsi256_ps(p[q]);
                for i in (0..LEFT).rev() {
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(c[i], m[i]));
                }
                let correction = _mm256_cvtps_epi32(sum);
                let sign = _mm256_sub_epi32(zero, _mm256_and_si256(r[q], _mm256_set1_epi32(1)));
                let residual = _mm256_xor_si256(_mm256_srli_epi32(r[q], 1), sign);
                let error = _mm256_add_epi32(correction, residual);
                v[q] = _mm256_add_epi32(b[q], error);
                m = [_mm256_cvtepi32_ps(error), m[0], m[1], m[2], m[3]];
                e[q] = _mm256_castps_si256(m[0]);
            }
            let (v, e) = (transpose8(v), transpose8(e));
            for i in 0..8 {
                let d = bounds[i] + j;
                // SAFETY: as above.
                unsafe {
                    _mm256_storeu_si256(line.as_mut_ptr().add(d).cast(), v[i]);
                    _mm256_storeu_si256(e0.as_mut_ptr().add(LEFT + d).cast(), e[i]);
                }
            }
            j += 8;
        }
        for (i, m) in m.into_iter().enumerate() {
            let mut values = [0f32; 8];
            // SAFETY: 8 values.
            unsafe { _mm256_storeu_ps(values.as_mut_ptr(), m) };
            for (left, v) in left.iter_mut().zip(values) {
                left[i] = v;
            }
        }
        j
    }
}

/// The lines the encoder looks at to choose its predictor: one in 32, that
/// have three lines before them.
fn sampled(rows: usize) -> impl Iterator<Item = usize> {
    (3..rows).step_by(32)
}

/// Lines before and columns after the sample, for the error each coefficient
/// multiplies.
const TERMS: [(usize, isize); COEFFICIENTS] =
    [(0, -1), (0, -2), (0, -3), (0, -4), (0, -5), (1, 0), (1, -1), (1, 1), (1, -2), (1, 2), (2, 0)];

/// Neighbouring columns the fit takes together.
const BLOCK: usize = 32;
/// Samples of the chunk for each block that the fit looks at: about 1 in 64.
/// More blocks, or more than [`BLOCKS`], change little.
const PER_BLOCK: usize = 64 * BLOCK;
const BLOCKS: std::ops::RangeInclusive<usize> = 32..=96;

/// 8 columns: the terms of [`TERMS`], then the error to predict.
type Group = [[f32; 8]; COEFFICIENTS + 1];
/// What a fit adds up: products of two terms, or of a term and the error.
type Sums = [[[f32; 8]; COEFFICIENTS + 1]; COEFFICIENTS];

/// Buffers of [`choose`].
#[derive(Default)]
pub(crate) struct Fit {
    groups: Vec<Group>,
    weights: Vec<[f32; 8]>,
}

/// Chooses the extrapolation and its coefficients (encoder only).
#[inline(always)]
pub(crate) fn choose(k: &[i32], rows: usize, n: usize, fit: &mut Fit) -> (Extrapolation, Coefficients) {
    if n <= LEFT + AROUND || sampled(rows).next().is_none() {
        return (Extrapolation::Hold, [0.0; COEFFICIENTS]);
    }
    let samples = fit.gather(k, rows, n, Extrapolation::Hold) as f32;
    fit.first_weights(samples);
    let hold = fit.solve(samples, 8);
    // the same samples: their weights are already good
    fit.gather(k, rows, n, Extrapolation::Zero);
    let zero = fit.solve(samples, 4);
    // the estimate is not exact: a small gain may be a loss
    if zero.0 + 1.0 / 32.0 < hold.0 { (Extrapolation::Zero, zero.1) } else { (Extrapolation::Hold, hold.1) }
}

impl Fit {
    /// Collects the errors of blocks of columns spread over the sampled lines;
    /// returns the number of samples. A group that is not full ends with zeros.
    #[inline(always)]
    fn gather(&mut self, k: &[i32], rows: usize, n: usize, extrapolation: Extrapolation) -> usize {
        self.groups.clear();
        let columns = n - LEFT - AROUND;
        let per_line = columns.div_ceil(BLOCK);
        let blocks = (rows * n / PER_BLOCK).clamp(*BLOCKS.start(), *BLOCKS.end());
        let step = (sampled(rows).count() * per_line).div_ceil(blocks);
        let mut samples = 0;
        for (i, t) in sampled(rows).enumerate() {
            for block in (i % step..per_line).step_by(step) {
                let first = block * BLOCK;
                let len = BLOCK.min(columns - first);
                samples += len;
                // the errors of the lines t, t - 1 and t - 2, from `LEFT`
                // columns before the block to `AROUND` after it
                let mut e = [[0f32; LEFT + BLOCK + AROUND]; 3];
                for (i, e) in e.iter_mut().enumerate() {
                    let line = |t: usize| &k[t * n + first..][..LEFT + len + AROUND];
                    for ((e, &k0), &k1) in e.iter_mut().zip(line(t - i)).zip(line(t - i - 1)) {
                        let base = if extrapolation == Extrapolation::Hold { k1 } else { 0 };
                        *e = k0.wrapping_sub(base) as f32;
                    }
                }
                for at in (0..BLOCK).step_by(8) {
                    let mut group = [[0f32; 8]; COEFFICIENTS + 1];
                    let own = (0usize, 0isize);
                    for (x, (before, right)) in group.iter_mut().zip(TERMS.into_iter().chain([own])) {
                        let from = (LEFT + at).strict_add_signed(right);
                        let full = 8.min(len.saturating_sub(at));
                        x[..full].copy_from_slice(&e[before][from..from + full]);
                    }
                    self.groups.push(group);
                }
            }
        }
        samples
    }

    /// Weights before any fit, from the differences between columns.
    #[inline(always)]
    fn first_weights(&mut self, samples: f32) {
        self.weights.clear();
        self.weights.resize(self.groups.len(), [0.0; 8]);
        self.weigh(samples, |g| std::array::from_fn(|l| g[COEFFICIENTS][l] - g[0][l]));
    }

    /// Weights every sample by the inverse of the mean square of the residuals
    /// around it; returns about the size of a residual in bits.
    ///
    /// The size of the chunk is a sum of logarithms: a loud place must not
    /// decide for the quiet ones, whose bits count as much.
    #[inline(always)]
    fn weigh(&mut self, samples: f32, residual: impl Fn(&Group) -> [f32; 8]) -> f32 {
        const GROUPS: usize = BLOCK / 8;
        const NEAR: usize = 2;
        let mut logs = [0f32; 8];
        for (groups, weights) in
            self.groups.as_chunks::<GROUPS>().0.iter().zip(self.weights.as_chunks_mut::<GROUPS>().0)
        {
            // magnitudes, with those of the edges repeated on each side
            let mut r = [0f32; BLOCK + 2 * NEAR];
            for (g, r) in groups.iter().zip(r[NEAR..].as_chunks_mut::<8>().0) {
                *r = residual(g).map(f32::abs);
                for (sum, r) in logs.iter_mut().zip(r) {
                    *sum += log2(1.0 + *r);
                }
            }
            for i in 0..NEAR {
                r[i] = r[NEAR];
                r[NEAR + BLOCK + i] = r[NEAR + BLOCK - 1];
            }
            for (i, w) in weights.as_flattened_mut().iter_mut().enumerate() {
                let m = ((r[i] + r[i + 1]) + (r[i + 3] + r[i + 4])) + 2.0 * r[i + 2];
                *w = m * m;
            }
        }
        let bits = logs.iter().sum::<f32>() / samples;
        // a half of the typical magnitude, times the 6 terms of the sums above
        let floor = 3.0 * exp2(bits);
        for w in self.weights.as_flattened_mut() {
            // to the power 1.2, not 1: the passes converge sooner
            *w = exp2(-1.2 * log2(*w + floor * floor));
        }
        bits
    }

    /// Weighted least squares, weighted again after each pass. Returns the
    /// size of the residuals and the coefficients of the best pass.
    #[inline(always)]
    fn solve(&mut self, samples: f32, passes: usize) -> (f32, Coefficients) {
        let mut best = (f32::INFINITY, [0.0; COEFFICIENTS]);
        for _ in 0..passes {
            let c = solve(&self.sums());
            let bits = self.weigh(samples, |g| {
                let mut r = g[COEFFICIENTS];
                for (x, &c) in g.iter().zip(&c) {
                    for (r, &x) in r.iter_mut().zip(x) {
                        *r -= c * x;
                    }
                }
                r
            });
            let gain = best.0 - bits;
            if gain > 0.0 {
                best = (bits, c);
            }
            if gain < 1.0 / 64.0 {
                break;
            }
        }
        best
    }

    #[inline(always)]
    fn sums(&self) -> Sums {
        // as many groups as keep the weighted terms in the first cache
        const PART: usize = 32;
        let mut sums = [[[0f32; 8]; COEFFICIENTS + 1]; COEFFICIENTS];
        let mut weighted = [[0f32; 8]; PART];
        for (groups, weights) in self.groups.chunks(PART).zip(self.weights.chunks(PART)) {
            for (i, sums) in sums.iter_mut().enumerate() {
                for ((x, g), w) in weighted.iter_mut().zip(groups).zip(weights) {
                    *x = std::array::from_fn(|l| g[i][l] * w[l]);
                }
                for (j, total) in sums.iter_mut().enumerate().skip(i) {
                    let mut sum = *total;
                    for (x, g) in weighted.iter().zip(groups) {
                        for l in 0..8 {
                            sum[l] += x[l] * g[j][l];
                        }
                    }
                    *total = sum;
                }
            }
        }
        sums
    }
}

/// log2(x) for x at least 1, linear between two powers of two.
#[inline(always)]
fn log2(x: f32) -> f32 {
    (x.to_bits() as i32 - 1f32.to_bits() as i32) as f32 * (1.0 / (1 << 23) as f32)
}

/// 2^x for x from -126 to 127, linear between two whole numbers.
#[inline(always)]
fn exp2(x: f32) -> f32 {
    f32::from_bits(((x + 127.0) * (1 << 23) as f32) as u32)
}

/// Coefficients of a least-squares fit; zeros if there is nothing to fit.
fn solve(sums: &Sums) -> Coefficients {
    const N: usize = COEFFICIENTS;
    const NONE: Coefficients = [0.0; N];
    let total = |i: usize, j: usize| sums[i.min(j)][i.max(j)].iter().map(|&v| v as f64).sum::<f64>();
    let mut a: [[f64; N + 1]; N] = std::array::from_fn(|i| std::array::from_fn(|j| total(i, j)));
    let trace: f64 = (0..N).map(|i| a[i][i]).sum();
    // not greater: a sum may be infinite or not a number
    if !(trace > 0.0 && trace.is_finite()) {
        return NONE;
    }
    for (i, a) in a.iter_mut().enumerate() {
        a[i] += 1e-8 * trace;
    }
    // elimination with partial pivoting
    for col in 0..N {
        let pivot = (col..N).fold(col, |p, r| if a[r][col].abs() > a[p][col].abs() { r } else { p });
        a.swap(col, pivot);
        let (done, rest) = a.split_at_mut(col + 1);
        let row = &done[col];
        for r in rest {
            let f = r[col] / row[col];
            for (r, &v) in r[col..].iter_mut().zip(&row[col..]) {
                *r -= f * v;
            }
        }
    }
    let mut c = [0f64; N];
    for i in (0..N).rev() {
        let known: f64 = (i + 1..N).map(|j| a[i][j] * c[j]).sum();
        c[i] = (a[i][N] - known) / a[i][i];
    }
    let c = c.map(|c| c as f32);
    if c.iter().all(|c| c.abs() < MAX_COEFFICIENT) { c } else { NONE }
}
