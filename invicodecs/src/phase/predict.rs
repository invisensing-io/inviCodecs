//! Prediction of the phase integers.
//!
//! The prediction of k(t, d) starts from a base, the same for a whole chunk:
//! the straight line through the two lines before (most phase drifts), the line
//! before, or zero. Six coefficients, applied to the errors the base made
//! around the sample, correct it:
//!
//! ```text
//! base(t, d) = 2 k(t-1, d) - k(t-2, d)  or  k(t-1, d)  or  0
//! e(t, d) = k(t, d) - base(t, d), and 0 on the lines that have no base
//! ((((c2 e(t-1,d) + c3 e(t-1,d-1)) + c4 e(t-1,d+1)) + c5 e(t-2,d))
//!     + c1 e(t,d-2)) + c0 e(t,d-1)
//! ```
//!
//! The correction is computed in f32, in exactly this order and without fused
//! operations: the encoder and the decoder must find the same number.

use super::Strips;
use crate::chunk::Extrapolation;
use crate::kernel::Isa;

/// Coefficients of the correction.
pub(crate) const COEFFICIENTS: usize = 6;
pub(crate) type Coefficients = [f32; COEFFICIENTS];

/// Largest magnitude of a coefficient.
pub(crate) const MAX_COEFFICIENT: f32 = 16.0;

/// Bound of the correction, then of the prediction.
const MAX_CORRECTION: f32 = (1 << 30) as f32;
const MAX_PREDICTION: i32 = 1 << 29;

/// Lines of the state both sides keep.
#[derive(Default)]
pub(crate) struct State {
    /// e(t, d) at index d + 1, with a zero on each side.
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
            e.resize(n + 2, 0.0);
        }
        self.part.resize(n, 0.0);
        self.base.resize(n, 0);
    }

    /// Makes the errors of the last line those of the line before.
    fn next_line(&mut self) {
        std::mem::swap(&mut self.e2, &mut self.e1);
        std::mem::swap(&mut self.e1, &mut self.e0);
    }

    /// Sets the errors of line `t`, given with the two lines before it; those
    /// that do not exist are not looked at.
    #[inline(always)]
    fn errors(&mut self, t: usize, line: &[i32], k1: &[i32], k2: &[i32]) {
        let e = &mut self.e0[1..=line.len()];
        match self.extrapolation {
            Extrapolation::Linear if t >= 2 => {
                for (((e, &k), &k1), &k2) in e.iter_mut().zip(line).zip(k1).zip(k2) {
                    *e = k.wrapping_sub(k1.wrapping_mul(2).wrapping_sub(k2)) as f32;
                }
            }
            Extrapolation::Hold if t >= 1 => {
                for ((e, &k), &k1) in e.iter_mut().zip(line).zip(k1) {
                    *e = k.wrapping_sub(k1) as f32;
                }
            }
            Extrapolation::Zero => {
                for (e, &k) in e.iter_mut().zip(line) {
                    *e = k as f32;
                }
            }
            _ => e.fill(0.0),
        }
    }

    /// Computes `base` and `part` from the two lines before.
    #[inline(always)]
    fn extrapolate(&mut self, k1: &[i32], k2: &[i32], c: &Coefficients) {
        let n = k1.len();
        let (e1, e2) = (&self.e1[..n + 2], &self.e2[..n + 2]);
        let base = &mut self.base[..n];
        match self.extrapolation {
            Extrapolation::Linear => {
                for ((b, &k1), &k2) in base.iter_mut().zip(k1).zip(k2) {
                    *b = k1.wrapping_mul(2).wrapping_sub(k2);
                }
            }
            Extrapolation::Hold => base.copy_from_slice(k1),
            Extrapolation::Zero => base.fill(0),
        }
        let around = e1[1..n + 1].iter().zip(&e1[..n]).zip(&e1[2..n + 2]).zip(&e2[1..n + 1]);
        for (p, (((&here, &left), &right), &before)) in self.part[..n].iter_mut().zip(around) {
            *p = ((c[2] * here + c[3] * left) + c[4] * right) + c[5] * before;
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

/// Rounds a value of magnitude at most 2^30 to the nearest integer, ties to
/// even.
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
    // SAFETY: the caller's clamp keeps x finite and within +-2^30.
    unsafe { r.to_int_unchecked() }
}

/// The prediction. `part` is finite: the errors are integers below 2^31, and
/// the coefficients are at most 16.
#[inline(always)]
fn predict<K: Isa>(part: f32, base: i32, e_d1: f32, e_d2: f32, c: &Coefficients) -> i32 {
    let correction = (part + c[1] * e_d2) + c[0] * e_d1;
    let correction = round_to_i32::<K>(correction.clamp(-MAX_CORRECTION, MAX_CORRECTION));
    base.wrapping_add(correction).clamp(-MAX_PREDICTION, MAX_PREDICTION)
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
        s.errors(t, line, &[], &[]);
        for (a, b) in strips.iter() {
            u[a] = zigzag(line[a]);
            for d in a + 1..b {
                u[d] = zigzag(line[d].wrapping_sub(line[d - 1]));
            }
        }
        return;
    }
    let k1 = &k[(t - 1) * n..t * n];
    if t == 1 {
        s.errors(t, line, k1, &[]);
        for ((u, &k), &k1) in u.iter_mut().zip(line).zip(k1) {
            *u = zigzag(k.wrapping_sub(k1));
        }
        return;
    }
    s.extrapolate(k1, &k[(t - 2) * n..(t - 1) * n], c);
    let (part, base) = (&s.part[..n], &s.base[..n]);
    let e0 = &mut s.e0[..n + 2];
    for ((e, &k), &b) in e0[1..=n].iter_mut().zip(line).zip(base) {
        *e = k.wrapping_sub(b) as f32;
    }
    let residual =
        |d: usize, e_d1: f32, e_d2: f32| zigzag(line[d].wrapping_sub(predict::<K>(part[d], base[d], e_d1, e_d2, c)));
    // Every column at once, as if the line were a single strip...
    let before = e0[1..n].iter().zip(&e0[..n - 1]);
    for ((((u, &k), &p), &b), (&e_d1, &e_d2)) in
        u[1..].iter_mut().zip(&line[1..]).zip(&part[1..]).zip(&base[1..]).zip(before)
    {
        *u = zigzag(k.wrapping_sub(predict::<K>(p, b, e_d1, e_d2, c)));
    }
    // ...then the first two columns of each: they see nothing on their left.
    for (a, b) in strips.iter() {
        u[a] = residual(a, 0.0, 0.0);
        if a + 1 < b {
            u[a + 1] = residual(a + 1, e0[a + 1], 0.0);
        }
    }
}

/// Rebuilds line `t` from its residuals and the two lines before.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn rebuild<K: Isa>(
    s: &mut State,
    t: usize,
    k1: &[i32],
    k2: &[i32],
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
        s.errors(t, line, k1, k2);
        return;
    }
    if t == 1 {
        for ((k, &u), &k1) in line.iter_mut().zip(u).zip(k1) {
            *k = k1.wrapping_add(unzigzag(u));
        }
        s.errors(t, line, k1, k2);
        return;
    }
    s.extrapolate(k1, k2, c);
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
    assert!(part.len() >= n && base.len() >= n && u.len() >= n && e0.len() > n);
    assert!(bounds.iter().all(|&b| b <= n) && bounds.is_sorted());
    let (mut e_d1, mut e_d2) = ([0f32; S], [0f32; S]);
    #[cfg(target_arch = "x86_64")]
    let done = if K::AVX2 && S == 8 {
        // SAFETY: `K::AVX2`; there are 8 strips of `common` columns or more
        // inside the slices, as checked above.
        unsafe { avx2::rebuild(bounds, common, part, base, u, line, e0, c, &mut e_d1, &mut e_d2) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let mut one = |i: usize, d: usize| {
        debug_assert!(d < n);
        // SAFETY: d is a column of strip i, below n, the length checked above.
        unsafe {
            let b = *base.get_unchecked(d);
            let p = predict::<K>(*part.get_unchecked(d), b, e_d1[i], e_d2[i], c);
            let v = p.wrapping_add(unzigzag(*u.get_unchecked(d)));
            let e = v.wrapping_sub(b) as f32;
            *line.get_unchecked_mut(d) = v;
            *e0.get_unchecked_mut(d + 1) = e;
            e_d2[i] = e_d1[i];
            e_d1[i] = e;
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

    /// The first columns of 8 strips side by side, by blocks of 8; returns
    /// the number of columns done.
    ///
    /// # Safety
    /// `bounds` starts 8 strips of at least `common` columns inside the
    /// slices, and `e0` has one value more.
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
        e_d1: &mut [f32],
        e_d2: &mut [f32],
    ) -> usize {
        assert!(e_d1.len() == 8 && e_d2.len() == 8);
        let zero = _mm256_setzero_si256();
        let (c0, c1) = (_mm256_set1_ps(c[0]), _mm256_set1_ps(c[1]));
        let (low, high) = (_mm256_set1_ps(-MAX_CORRECTION), _mm256_set1_ps(MAX_CORRECTION));
        let (least, most) = (_mm256_set1_epi32(-MAX_PREDICTION), _mm256_set1_epi32(MAX_PREDICTION));
        // both are zero at the start of a line
        let (mut m1, mut m2) = (_mm256_setzero_ps(), _mm256_setzero_ps());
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
                // as `predict`; the conversion rounds ties to even
                let sum = _mm256_add_ps(_mm256_castsi256_ps(p[q]), _mm256_mul_ps(c1, m2));
                let sum = _mm256_add_ps(sum, _mm256_mul_ps(c0, m1));
                let correction = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(sum, low), high));
                let predicted = _mm256_add_epi32(b[q], correction);
                let predicted = _mm256_min_epi32(_mm256_max_epi32(predicted, least), most);
                let sign = _mm256_sub_epi32(zero, _mm256_and_si256(r[q], _mm256_set1_epi32(1)));
                let residual = _mm256_xor_si256(_mm256_srli_epi32(r[q], 1), sign);
                v[q] = _mm256_add_epi32(predicted, residual);
                m2 = m1;
                m1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(v[q], b[q]));
                e[q] = _mm256_castps_si256(m1);
            }
            let (v, e) = (transpose8(v), transpose8(e));
            for i in 0..8 {
                let d = bounds[i] + j;
                // SAFETY: as above.
                unsafe {
                    _mm256_storeu_si256(line.as_mut_ptr().add(d).cast(), v[i]);
                    _mm256_storeu_si256(e0.as_mut_ptr().add(d + 1).cast(), e[i]);
                }
            }
            j += 8;
        }
        // SAFETY: both slices have 8 values.
        unsafe {
            _mm256_storeu_ps(e_d1.as_mut_ptr(), m1);
            _mm256_storeu_ps(e_d2.as_mut_ptr(), m2);
        }
        j
    }
}

/// The lines the encoder looks at to choose its predictor: one in 32, that
/// have four lines before them.
fn sampled(rows: usize) -> impl Iterator<Item = usize> {
    (4..rows).step_by(32)
}

/// Lines before and columns after the sample, for the error each coefficient
/// multiplies.
const TERMS: [(usize, isize); COEFFICIENTS] = [(0, -1), (0, -2), (1, 0), (1, -1), (1, 1), (2, 0)];
/// Columns the terms take on the left and on the right of a sample.
const LEFT: usize = 2;
const RIGHT: usize = 1;

/// Neighbouring columns the fit takes together.
const BLOCK: usize = 32;
/// About the number of blocks the fit looks at: more changes nothing.
const BLOCKS: usize = 128;
/// Most passes of a fit, for the first extrapolation and for the others, which
/// start from the weights of the one before.
const PASSES: [usize; 3] = [8, 4, 4];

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
///
/// From `Linear` on, the next one is tried as long as the last one was better:
/// `Hold` lies between the two others.
#[inline(always)]
pub(crate) fn choose(k: &[i32], rows: usize, n: usize, fit: &mut Fit) -> (Extrapolation, Coefficients) {
    let mut best = (Extrapolation::Linear, [0.0; COEFFICIENTS]);
    if n <= LEFT + RIGHT || sampled(rows).next().is_none() {
        return best;
    }
    let mut least = f32::INFINITY;
    let all = [Extrapolation::Linear, Extrapolation::Hold, Extrapolation::Zero];
    for (extrapolation, passes) in all.into_iter().zip(PASSES) {
        let samples = fit.gather(k, rows, n, extrapolation) as f32;
        if extrapolation == Extrapolation::Linear {
            fit.first_weights(samples);
        }
        let (bits, c) = fit.solve(samples, passes);
        // the estimate is not exact: a gain below 1/32 bit per sample may be a loss
        if bits + 1.0 / 32.0 >= least {
            break;
        }
        least = bits;
        best = (extrapolation, c);
    }
    best
}

impl Fit {
    /// Collects the errors of blocks of columns spread over the sampled lines;
    /// returns the number of samples. A group that is not full ends with zeros.
    #[inline(always)]
    fn gather(&mut self, k: &[i32], rows: usize, n: usize, extrapolation: Extrapolation) -> usize {
        self.groups.clear();
        let columns = n - LEFT - RIGHT;
        let per_line = columns.div_ceil(BLOCK);
        let step = (sampled(rows).count() * per_line).div_ceil(BLOCKS);
        let mut samples = 0;
        for (i, t) in sampled(rows).enumerate() {
            for block in (i % step..per_line).step_by(step) {
                let first = block * BLOCK;
                let len = BLOCK.min(columns - first);
                samples += len;
                // the errors of the lines t, t - 1 and t - 2, from `LEFT`
                // columns before the block to `RIGHT` after it
                let mut e = [[0f32; LEFT + BLOCK + RIGHT]; 3];
                for (i, e) in e.iter_mut().enumerate() {
                    let line = |t: usize| &k[t * n + first..][..LEFT + len + RIGHT];
                    let (k0, k1, k2) = (line(t - i), line(t - i - 1), line(t - i - 2));
                    for (((e, &k0), &k1), &k2) in e.iter_mut().zip(k0).zip(k1).zip(k2) {
                        let base = match extrapolation {
                            Extrapolation::Linear => k1.wrapping_mul(2).wrapping_sub(k2),
                            Extrapolation::Hold => k1,
                            Extrapolation::Zero => 0,
                        };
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
        const PER_BLOCK: usize = BLOCK / 8;
        const AROUND: usize = 2;
        let mut logs = [0f32; 8];
        for (groups, weights) in
            self.groups.as_chunks::<PER_BLOCK>().0.iter().zip(self.weights.as_chunks_mut::<PER_BLOCK>().0)
        {
            // magnitudes, with those of the edges repeated on each side
            let mut r = [0f32; BLOCK + 2 * AROUND];
            for (g, r) in groups.iter().zip(r[AROUND..].as_chunks_mut::<8>().0) {
                *r = residual(g).map(f32::abs);
                for (sum, r) in logs.iter_mut().zip(r) {
                    *sum += log2(1.0 + *r);
                }
            }
            for i in 0..AROUND {
                r[i] = r[AROUND];
                r[AROUND + BLOCK + i] = r[AROUND + BLOCK - 1];
            }
            for (i, w) in weights.as_flattened_mut().iter_mut().enumerate() {
                let m = ((r[i] + r[i + 1]) + (r[i + 3] + r[i + 4])) + 2.0 * r[i + 2];
                *w = m * m;
            }
        }
        let bits = logs.iter().sum::<f32>() / samples;
        // a half of the typical magnitude, times the 6 terms of the sums above
        let floor = 3.0 * bits.exp2();
        for w in self.weights.as_flattened_mut() {
            *w = 1.0 / (*w + floor * floor);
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
            if gain < 1.0 / 512.0 {
                break;
            }
        }
        best
    }

    #[inline(always)]
    fn sums(&self) -> Sums {
        let mut sums = [[[0f32; 8]; COEFFICIENTS + 1]; COEFFICIENTS];
        for (g, w) in self.groups.iter().zip(&self.weights) {
            for (i, sums) in sums.iter_mut().enumerate() {
                let x: [f32; 8] = std::array::from_fn(|l| g[i][l] * w[l]);
                for (sum, y) in sums.iter_mut().zip(g).skip(i) {
                    for ((sum, &x), &y) in sum.iter_mut().zip(&x).zip(y) {
                        *sum += x * y;
                    }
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
        a[i] += 1e-7 * trace;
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
