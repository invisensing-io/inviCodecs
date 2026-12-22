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

/// Chooses the extrapolation and its coefficients (encoder only).
///
/// From `Linear` on, the next one is tried as long as the last one was better:
/// `Hold` lies between the two others.
#[inline(always)]
pub(crate) fn choose<K: Isa>(
    s: &mut State,
    k: &[i32],
    rows: usize,
    n: usize,
    strips: &Strips,
    u: &mut Vec<u32>,
    scratch: &mut [Vec<f64>; 3],
) -> (Extrapolation, Coefficients) {
    let mut attempt = |extrapolation| {
        let c = fit::<K>(k, rows, n, extrapolation, scratch);
        (size::<K>(s, k, rows, n, strips, extrapolation, &c, u), extrapolation, c)
    };
    let mut best = attempt(Extrapolation::Linear);
    // the estimate is not exact: a gain below 1/16 bit per sample may be a loss
    let margin = (sampled(rows).count() * n) as u64 * ONE_BIT / 16;
    for extrapolation in [Extrapolation::Hold, Extrapolation::Zero] {
        let other = attempt(extrapolation);
        if other.0 + margin >= best.0 {
            break;
        }
        best = other;
    }
    (best.1, best.2)
}

/// The unit of [`size`]: 11 fractional bits.
const ONE_BIT: u64 = 1 << 11;

/// About the size of the residuals of the sampled lines: the sum of
/// log2(1 + |r|), linear between two powers of two.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn size<K: Isa>(
    s: &mut State,
    k: &[i32],
    rows: usize,
    n: usize,
    strips: &Strips,
    extrapolation: Extrapolation,
    c: &Coefficients,
    u: &mut Vec<u32>,
) -> u64 {
    s.begin(n, extrapolation);
    u.resize(n.max(u.len()), 0);
    let line = |t: usize| &k[t * n..(t + 1) * n];
    let mut total = 0;
    for t in sampled(rows) {
        for t in [t - 2, t - 1] {
            s.next_line();
            s.errors(t, line(t), line(t - 1), line(t - 2));
        }
        residuals::<K>(s, k, t, n, strips, c, u);
        // the sum of 4096 of them fits 32 bits
        for u in u[..n].chunks(4096) {
            let log = |u: u32| (((u >> 1) as i32 as f32 + 1.0).to_bits() - 1f32.to_bits()) >> 12;
            total += u.iter().map(|&u| log(u)).sum::<u32>() as u64;
        }
    }
    total
}

/// Least-squares fit of the coefficients on the sampled lines (encoder only).
/// Zeros if there is nothing to fit.
#[inline(always)]
fn fit<K: Isa>(
    k: &[i32],
    rows: usize,
    n: usize,
    extrapolation: Extrapolation,
    scratch: &mut [Vec<f64>; 3],
) -> Coefficients {
    const NONE: Coefficients = [0.0; COEFFICIENTS];
    if n < 4 {
        return NONE;
    }
    let mut a = [[0f64; COEFFICIENTS]; COEFFICIENTS];
    let mut y = [0f64; COEFFICIENTS];
    let line = |t: usize| &k[t * n..(t + 1) * n];
    for t in sampled(rows) {
        for (i, e) in scratch.iter_mut().enumerate() {
            e.clear();
            let (k0, k1, k2) = (line(t - i), line(t - i - 1), line(t - i - 2));
            match extrapolation {
                Extrapolation::Linear => {
                    let lines = k0.iter().zip(k1).zip(k2);
                    e.extend(lines.map(|((&k0, &k1), &k2)| k0 as f64 - (2.0 * k1 as f64 - k2 as f64)));
                }
                Extrapolation::Hold => e.extend(k0.iter().zip(k1).map(|(&k0, &k1)| k0 as f64 - k1 as f64)),
                Extrapolation::Zero => e.extend(k0.iter().map(|&k0| k0 as f64)),
            }
        }
        let [e0, e1, e2] = &*scratch;
        // e(t,d-1), e(t,d-2), e(t-1,d), e(t-1,d-1), e(t-1,d+1), e(t-2,d) for
        // the columns that have them all
        let terms = [&e0[1..n - 2], &e0[..n - 3], &e1[2..n - 1], &e1[1..n - 2], &e1[3..], &e2[2..n - 1]];
        for i in 0..COEFFICIENTS {
            y[i] += dot(terms[i], &e0[2..n - 1]);
            for j in i..COEFFICIENTS {
                a[i][j] += dot(terms[i], terms[j]);
            }
        }
    }
    let trace: f64 = (0..COEFFICIENTS).map(|i| a[i][i]).sum();
    if trace <= 0.0 {
        return NONE;
    }
    for i in 0..COEFFICIENTS {
        a[i][i] += 1e-9 * trace;
        for j in 0..i {
            a[i][j] = a[j][i];
        }
    }
    let c = solve(a, y).map(|c| c as f32);
    if c.iter().all(|c| c.abs() < MAX_COEFFICIENT) { c } else { NONE }
}

/// Sum of the products, in eight sums so that it vectorises: the order of the
/// additions is part of the function, whatever the kernel.
#[inline(always)]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut sums = [0f64; 8];
    let (mut xs, mut ys) = (x.chunks_exact(8), y.chunks_exact(8));
    for (x, y) in (&mut xs).zip(&mut ys) {
        for ((s, &x), &y) in sums.iter_mut().zip(x).zip(y) {
            *s += x * y;
        }
    }
    let mut total = 0.0;
    for s in sums {
        total += s;
    }
    for (&x, &y) in xs.remainder().iter().zip(ys.remainder()) {
        total += x * y;
    }
    total
}

/// Gaussian elimination with partial pivoting. Not finite if singular.
fn solve(mut a: [[f64; COEFFICIENTS]; COEFFICIENTS], mut y: [f64; COEFFICIENTS]) -> [f64; COEFFICIENTS] {
    for col in 0..COEFFICIENTS {
        let mut pivot = col;
        for r in col + 1..COEFFICIENTS {
            if a[r][col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        a.swap(col, pivot);
        y.swap(col, pivot);
        for r in col + 1..COEFFICIENTS {
            let f = a[r][col] / a[col][col];
            for c in col..COEFFICIENTS {
                a[r][c] -= f * a[col][c];
            }
            y[r] -= f * y[col];
        }
    }
    for r in (0..COEFFICIENTS).rev() {
        for c in r + 1..COEFFICIENTS {
            y[r] -= a[r][c] * y[c];
        }
        y[r] /= a[r][r];
    }
    y
}
