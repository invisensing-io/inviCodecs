//! Prediction of the phase integers.
//!
//! The prediction of k(t, d) starts from a base, the same for a whole chunk:
//! the line before, or zero. Eleven coefficients, applied to the errors the
//! base made around the sample, correct it:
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
//!
//! Each prediction needs the sample before it, so the decoder cannot rebuild
//! the columns of a line side by side. It rebuilds several lines instead, each
//! a few columns behind the one before, whose errors it needs.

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

/// Lines the decoder rebuilds together, with AVX2 and without.
pub(crate) const GROUP: usize = 16;
const PORTABLE_GROUP: usize = 8;
/// Columns between two of them.
const LAG: usize = 4;
/// Columns before and after a line of [`Lines`], that the vector kernel reads
/// and writes: the lag of the last line, and a vector.
const MARGIN: usize = LAG * GROUP + 8;

/// Lines of `n` columns, with a margin on each side.
#[derive(Default)]
pub(crate) struct Lines<T> {
    values: Vec<T>,
    n: usize,
}

impl<T: Copy + Default> Lines<T> {
    pub(crate) fn resize(&mut self, lines: usize, n: usize) {
        self.n = n;
        self.values.resize(lines * self.stride(), T::default());
    }

    fn stride(&self) -> usize {
        self.n + 2 * MARGIN
    }

    pub(crate) fn line(&self, i: usize) -> &[T] {
        &self.values[i * self.stride() + MARGIN..][..self.n]
    }

    /// Line `i`, with the margin after it.
    pub(crate) fn line_mut(&mut self, i: usize) -> &mut [T] {
        let stride = self.stride();
        &mut self.values[i * stride + MARGIN..][..self.n + MARGIN]
    }

    /// Copies line `i` over line 0.
    pub(crate) fn last_to_first(&mut self, i: usize) {
        let from = i * self.stride() + MARGIN;
        self.values.copy_within(from..from + self.n, MARGIN);
    }

    /// Lines `i` and `i + 1`.
    fn two(&mut self, i: usize) -> (&[T], &mut [T]) {
        let (stride, n) = (self.stride(), self.n);
        let (a, b) = self.values[i * stride..].split_at_mut(stride);
        (&a[MARGIN..][..n], &mut b[MARGIN..][..n])
    }
}

/// The errors of the last lines.
#[derive(Default)]
pub(crate) struct State {
    /// e(t, d) at index d + MARGIN, with zeros on each side.
    e0: Vec<f32>,
    e1: Vec<f32>,
    e2: Vec<f32>,
    /// Part of the correction that comes from the lines before.
    part: Vec<f32>,
    zeros: Vec<i32>,
    extrapolation: Extrapolation,
}

impl State {
    pub(crate) fn begin(&mut self, n: usize, extrapolation: Extrapolation) {
        self.extrapolation = extrapolation;
        for e in [&mut self.e0, &mut self.e1, &mut self.e2] {
            e.clear();
            e.resize(n + 2 * MARGIN, 0.0);
        }
        self.part.resize(n, 0.0);
        self.zeros.resize(n, 0);
    }

    /// Makes the errors of the last line those of the line before.
    fn next_line(&mut self) {
        std::mem::swap(&mut self.e2, &mut self.e1);
        std::mem::swap(&mut self.e1, &mut self.e0);
    }

    /// Sets the errors of the first line.
    fn first_line(&mut self, line: &[i32]) {
        self.next_line();
        for (e, &k) in self.e0[MARGIN..].iter_mut().zip(line) {
            *e = if self.extrapolation == Extrapolation::Zero { k as f32 } else { 0.0 };
        }
    }

    /// Computes `part` from the lines before.
    #[inline(always)]
    fn extrapolate(&mut self, c: &Coefficients) {
        let n = self.part.len();
        // the errors of the line before from `right` columns after the sample
        let e1 = |right: isize| &self.e1[MARGIN.strict_add_signed(right)..][..n];
        let near = e1(0).iter().zip(e1(-1)).zip(e1(1));
        let far = e1(-2).iter().zip(e1(2)).zip(&self.e2[MARGIN..][..n]);
        for (p, (((&here, &left), &right), ((&left2, &right2), &before))) in self.part.iter_mut().zip(near.zip(far)) {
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
    let fits = (-2_147_483_648.0..2_147_483_648.0).contains(&r);
    // SAFETY: a 32-bit integer.
    let integer: i32 = unsafe { (if fits { r } else { 0.0 }).to_int_unchecked() };
    if fits { integer } else { i32::MIN }
}

/// What is added to the base, from the errors of the columns before, from the
/// farthest to the nearest. Everything is finite: the errors are integers of 32
/// bits, and the coefficients are at most 16.
#[inline(always)]
fn correction<K: Isa>(part: f32, left: &[f32; LEFT], c: &Coefficients) -> i32 {
    let mut sum = part;
    for (i, e) in left.iter().enumerate() {
        sum += c[LEFT - 1 - i] * e;
    }
    round_to_i32::<K>(sum)
}

/// Zig-zagged residuals of line `t` of `k` into `u`.
#[inline(always)]
pub(crate) fn residuals<K: Isa>(s: &mut State, k: &[i32], t: usize, n: usize, c: &Coefficients, u: &mut [u32]) {
    let line = &k[t * n..(t + 1) * n];
    let u = &mut u[..n];
    if t == 0 {
        s.first_line(line);
        u[0] = zigzag(line[0]);
        for (u, k) in u[1..].iter_mut().zip(line.array_windows::<2>()) {
            *u = zigzag(k[1].wrapping_sub(k[0]));
        }
        return;
    }
    s.next_line();
    let vector = K::AVX2 && n >= 8;
    if !vector {
        s.extrapolate(c);
    }
    let base = if s.extrapolation == Extrapolation::Hold { &k[(t - 1) * n..t * n] } else { &s.zeros[..n] };
    for ((e, &k), &b) in s.e0[MARGIN..].iter_mut().zip(line).zip(base) {
        *e = k.wrapping_sub(b) as f32;
    }
    #[cfg(target_arch = "x86_64")]
    if vector {
        // SAFETY: `K::AVX2`; `line`, `base` and `u` have n values, the errors
        // MARGIN more on each side.
        unsafe { avx2::residuals(line, base, [&s.e0, &s.e1, &s.e2], c, u) };
        return;
    }
    let left = s.e0[MARGIN - LEFT..].array_windows::<LEFT>();
    for ((((u, &k), &b), &p), left) in u.iter_mut().zip(line).zip(base).zip(&s.part).zip(left) {
        *u = zigzag(k.wrapping_sub(b).wrapping_sub(correction::<K>(p, left, c)));
    }
}

/// Rebuilds the first line of a chunk.
pub(crate) fn rebuild_first(s: &mut State, u: &[u32], line: &mut [i32]) {
    let mut v = 0i32;
    for (k, &u) in line.iter_mut().zip(u) {
        v = v.wrapping_add(unzigzag(u));
        *k = v;
    }
    s.first_line(line);
}

/// How many lines [`rebuild`] takes at once, in a chunk of `rows` lines. Its
/// buffers are of that many lines: not many more than the chunk has.
pub(crate) const fn group<K: Isa>(rows: usize) -> usize {
    let lines = if K::AVX2 { GROUP } else { PORTABLE_GROUP };
    if rows > lines / 2 { lines } else { 1 }
}

/// Rebuilds `lines` lines from their residuals `u`, after line 0 of `k`. Both
/// buffers have room for [`group`] lines.
#[inline(always)]
pub(crate) fn rebuild<K: Isa>(s: &mut State, u: &Lines<u32>, k: &mut Lines<i32>, lines: usize, c: &Coefficients) {
    if u.values.len() > u.stride() {
        let errors = [&s.e0[..], &s.e1[..]];
        #[cfg(target_arch = "x86_64")]
        if K::AVX2 {
            assert!(u.values.len() == GROUP * u.stride() && lines <= GROUP);
            assert!(k.stride() == u.stride() && k.values.len() == (GROUP + 1) * k.stride());
            assert!(errors.iter().all(|e| e.len() == u.stride()));
            // SAFETY: `K::AVX2`, and the size of every buffer was just checked.
            unsafe {
                match s.extrapolation {
                    Extrapolation::Hold => avx2::rebuild::<true>(u, k, errors, c),
                    Extrapolation::Zero => avx2::rebuild::<false>(u, k, errors, c),
                }
            }
        }
        if !K::AVX2 {
            rebuild_group::<K>(u, k, errors, s.extrapolation == Extrapolation::Hold, c);
        }
        // the errors of the last two lines, for the next group
        for i in lines.saturating_sub(2)..lines {
            s.next_line();
            let (k1, k0) = k.two(i);
            let base = if s.extrapolation == Extrapolation::Hold { k1 } else { &s.zeros[..] };
            for ((e, &k), &b) in s.e0[MARGIN..].iter_mut().zip(&*k0).zip(base) {
                *e = k.wrapping_sub(b) as f32;
            }
        }
        return;
    }
    for i in 0..lines {
        s.next_line();
        s.extrapolate(c);
        let (k1, k0) = k.two(i);
        let base = if s.extrapolation == Extrapolation::Hold { k1 } else { &s.zeros[..] };
        let mut left = [0f32; LEFT];
        let samples = k0.iter_mut().zip(base).zip(u.line(i)).zip(&s.part);
        for ((((k, &b), &u), &p), e0) in samples.zip(&mut s.e0[MARGIN..]) {
            let e = correction::<K>(p, &left, c).wrapping_add(unzigzag(u));
            *k = b.wrapping_add(e);
            *e0 = e as f32;
            left.rotate_left(1);
            left[LEFT - 1] = *e0;
        }
    }
}

/// One value per line of the group.
type PerLine<T> = [T; PORTABLE_GROUP];

/// `values` of the line before each line: `first` for the first one.
#[inline(always)]
fn line_before<T: Copy>(values: &PerLine<T>, first: T) -> PerLine<T> {
    std::array::from_fn(|l| if l == 0 { first } else { values[l - 1] })
}

#[inline(always)]
fn add_term(sum: &mut PerLine<f32>, c: f32, e: &PerLine<f32>) {
    for (sum, e) in sum.iter_mut().zip(e) {
        *sum += c * e;
    }
}

/// Rebuilds the lines 1 to PORTABLE_GROUP of `k`, all together: at step j, line
/// l (from 0) is at column j - LAG l, so that what it needs of the lines before
/// is there. `errors` are those of line 0 of `k`, and of the line before it.
#[inline(always)]
fn rebuild_group<K: Isa>(u: &Lines<u32>, k: &mut Lines<i32>, errors: [&[f32]; 2], hold: bool, c: &Coefficients) {
    const LAST: usize = LAG * (PORTABLE_GROUP - 1);
    let (n, stride) = (u.n, u.stride());
    let steps = n + LAST;
    // the margins have the columns before 0 and after n
    let u: PerLine<&[u32]> = std::array::from_fn(|l| &u.values[l * stride + MARGIN - LAG * l..][..steps]);
    let (first, others) = k.values.split_at_mut(stride);
    let first = &first[MARGIN..][..steps + LAG];
    let mut others = others.chunks_exact_mut(stride);
    let k: PerLine<&mut [i32]> =
        std::array::from_fn(|l| &mut others.next().expect("a line of k")[MARGIN - LAG * l..][..steps]);
    let [before1, before2] = errors.map(|e| &e[MARGIN..][..steps + LAG]);
    // Of the last 16 steps: the errors, and the errors and the integers of the
    // line before.
    let mut own = [[0f32; PORTABLE_GROUP]; 16];
    let mut above = [[0f32; PORTABLE_GROUP]; 16];
    let mut bases = [[0i32; PORTABLE_GROUP]; 16];
    for d in 0..LAG {
        above[(16 + d - LAG) % 16][0] = before1[d];
        bases[(16 + d - LAG) % 16][0] = first[d];
    }
    for j in 0..steps {
        let step = |back: usize| (16 + j - back) % 16;
        let mut sum = above[step(4)].map(|here| c[5] * here);
        for (c, back) in [(c[6], 5), (c[7], 3), (c[8], 6), (c[9], 2)] {
            add_term(&mut sum, c, &above[step(back)]);
        }
        add_term(&mut sum, c[10], &line_before(&above[step(2 * LAG)], before2[j]));
        for i in (0..LEFT).rev() {
            add_term(&mut sum, c[i], &own[step(i + 1)]);
        }
        let mut error = [0i32; PORTABLE_GROUP];
        for l in 0..PORTABLE_GROUP {
            error[l] = unzigzag(u[l][j]);
        }
        for l in 0..PORTABLE_GROUP {
            error[l] = error[l].wrapping_add(round_to_i32::<K>(sum[l]));
        }
        if j < LAST || j >= n {
            // the errors are 0 outside the columns
            for (l, error) in error.iter_mut().enumerate() {
                if j < LAG * l || j >= n + LAG * l {
                    *error = 0;
                }
            }
        }
        let mut v = if hold { bases[step(LAG)] } else { [0; PORTABLE_GROUP] };
        for l in 0..PORTABLE_GROUP {
            v[l] = v[l].wrapping_add(error[l]);
        }
        for l in 0..PORTABLE_GROUP {
            k[l][j] = v[l];
        }
        own[step(0)] = error.map(|e| e as f32);
        above[step(0)] = line_before(&own[step(0)], before1[j + LAG]);
        bases[step(0)] = line_before(&v, first[j + LAG]);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::kernel::transpose8;
    use core::arch::x86_64::*;

    /// Residuals of a line, whose errors are known, as are those of the two
    /// lines before.
    ///
    /// # Safety
    /// `line`, `base` and `u` have as many values, 8 or more, and the errors
    /// MARGIN more on each side.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn residuals(line: &[i32], base: &[i32], errors: [&[f32]; 3], c: &Coefficients, u: &mut [u32]) {
        let c = c.map(|c| _mm256_set1_ps(c));
        // SAFETY: called for d + 8 <= n; the terms are at most LEFT columns away.
        let eight = |d: usize| unsafe {
            let [e0, e1, e2] = errors.map(|e| e.as_ptr().add(MARGIN + d));
            let term = |c: __m256, e: *const f32| _mm256_mul_ps(c, _mm256_loadu_ps(e));
            let mut sum = _mm256_add_ps(term(c[5], e1), term(c[6], e1.sub(1)));
            sum = _mm256_add_ps(sum, term(c[7], e1.add(1)));
            sum = _mm256_add_ps(sum, term(c[8], e1.sub(2)));
            sum = _mm256_add_ps(sum, term(c[9], e1.add(2)));
            sum = _mm256_add_ps(sum, term(c[10], e2));
            for i in (0..LEFT).rev() {
                sum = _mm256_add_ps(sum, term(c[i], e0.sub(i + 1)));
            }
            let k = _mm256_loadu_si256(line.as_ptr().add(d).cast());
            let error = _mm256_sub_epi32(k, _mm256_loadu_si256(base.as_ptr().add(d).cast()));
            // rounds ties to even
            let r = _mm256_sub_epi32(error, _mm256_cvtps_epi32(sum));
            _mm256_xor_si256(_mm256_slli_epi32(r, 1), _mm256_srai_epi32(r, 31))
        };
        let n = u.len();
        let mut d = 0;
        while d + 8 <= n {
            // SAFETY: 8 values at d.
            unsafe { _mm256_storeu_si256(u.as_mut_ptr().add(d).cast(), eight(d)) };
            d += 8;
        }
        if d < n {
            // the last 8, some of them for the second time
            // SAFETY: as above.
            unsafe { _mm256_storeu_si256(u.as_mut_ptr().add(n - 8).cast(), eight(n - 8)) };
        }
    }

    /// Two vectors: lines 0 to 7 of a group, and 8 to 15.
    type Two<T> = [T; 2];

    /// The lanes moved to the next line; `first` is the line before the group.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn next_line(lines: Two<__m256>, first: __m128) -> Two<__m256> {
        let up = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        let [a, b] = lines.map(|v| _mm256_permutevar8x32_ps(v, up));
        [_mm256_blend_ps(a, _mm256_castps128_ps256(first), 1), _mm256_blend_ps(b, a, 1)]
    }

    /// Rebuilds the lines 1 to GROUP of `k`, all together: at step j, line l
    /// (from 0) is at column j - LAG l. `errors` are those of line 0 of `k`,
    /// and of the line before it.
    ///
    /// # Safety
    /// `u` has GROUP lines, `k` has one more of the same length, and each of
    /// `errors` is as long as a line with its margins.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn rebuild<const HOLD: bool>(
        u: &Lines<u32>,
        k: &mut Lines<i32>,
        errors: [&[f32]; 2],
        c: &Coefficients,
    ) {
        const LAST: usize = LAG * (GROUP - 1);
        let (n, stride) = (u.n, u.stride());
        let (u, k) = (u.values.as_ptr(), k.values.as_mut_ptr());
        let [before1, before2] = errors.map(|e| e.as_ptr());
        let c = c.map(|c| _mm256_set1_ps(c));
        let zero = _mm256_setzero_si256();
        // Of the last 16 steps: the errors; the errors of the line before, that
        // is `next_line` of the errors; and the integers of the line before.
        // A line needs at step j what the line before it made at step j - LAG.
        let mut own = [[_mm256_setzero_ps(); 2]; 16];
        let mut above = [[_mm256_setzero_ps(); 2]; 16];
        let mut bases = [[_mm256_setzero_ps(); 2]; 16];
        let mut last = [_mm256_setzero_ps(); 2];
        // the first columns of line 0 of `k`, before the first step
        for d in 0..LAG {
            // SAFETY: inside the lines.
            let (e, b) = unsafe { (_mm_load_ss(before1.add(MARGIN + d)), _mm_load_ss(k.add(MARGIN + d).cast())) };
            above[(16 + d - LAG) % 16] = next_line(last, e);
            bases[(16 + d - LAG) % 16] = next_line(last, b);
        }
        let lags: Two<__m256i> = std::array::from_fn(|g| {
            let l = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(8 * g as i32));
            _mm256_mullo_epi32(l, _mm256_set1_epi32(LAG as i32))
        });

        // For the 8 steps from `j0`; `$edge` if a line may be outside its
        // columns, where the errors are 0.
        macro_rules! block {
            ($j0:expr, $edge:literal) => {
                let mut r = [[zero; 8]; 2];
                for (g, r) in r.iter_mut().enumerate() {
                    *r = transpose8(std::array::from_fn(|l| {
                        let l = 8 * g + l;
                        // SAFETY: the columns -LAST to n + LAST + 7 are inside
                        // the margins.
                        unsafe { _mm256_loadu_si256(u.add(l * stride + MARGIN + $j0 - LAG * l).cast()) }
                    }));
                }
                let mut v = [[zero; 8]; 2];
                for q in 0..8 {
                    let j = $j0 + q;
                    let step = |back: usize| (16 + j - back) % 16;
                    let (older, rows) = (above[step(2 * LAG)], [2, 3, 4, 5, 6].map(|back| above[step(back)]));
                    // SAFETY: column j <= n + LAST + 7.
                    let older = next_line(older, unsafe { _mm_load_ss(before2.add(MARGIN + j)) });
                    for g in 0..2 {
                        let [right2, right, here, left, left2] = rows.map(|row| row[g]);
                        let mut sum = _mm256_add_ps(_mm256_mul_ps(c[5], here), _mm256_mul_ps(c[6], left));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(c[7], right));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(c[8], left2));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(c[9], right2));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(c[10], older[g]));
                        for i in (1..LEFT).rev() {
                            sum = _mm256_add_ps(sum, _mm256_mul_ps(c[i], own[step(i + 1)][g]));
                        }
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(c[0], last[g]));
                        let u = r[g][q];
                        let sign = _mm256_sub_epi32(zero, _mm256_and_si256(u, _mm256_set1_epi32(1)));
                        let residual = _mm256_xor_si256(_mm256_srli_epi32(u, 1), sign);
                        // rounds ties to even
                        let mut error = _mm256_add_epi32(_mm256_cvtps_epi32(sum), residual);
                        if $edge {
                            let column = _mm256_sub_epi32(_mm256_set1_epi32(j as i32), lags[g]);
                            let before_end = _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), column);
                            error =
                                _mm256_and_si256(error, _mm256_andnot_si256(_mm256_srai_epi32(column, 31), before_end));
                        }
                        let base = if HOLD { _mm256_castps_si256(bases[step(LAG)][g]) } else { zero };
                        v[g][q] = _mm256_add_epi32(base, error);
                        last[g] = _mm256_cvtepi32_ps(error);
                    }
                    own[step(0)] = last;
                    // SAFETY: column j + LAG <= n + LAST + LAG + 7 < n + MARGIN.
                    unsafe {
                        above[step(0)] = next_line(last, _mm_load_ss(before1.add(MARGIN + j + LAG)));
                        if HOLD {
                            let v = [v[0][q], v[1][q]].map(|v| _mm256_castsi256_ps(v));
                            bases[step(0)] = next_line(v, _mm_load_ss(k.add(MARGIN + j + LAG).cast()));
                        }
                    }
                }
                for (g, v) in v.into_iter().enumerate() {
                    for (l, v) in transpose8(v).into_iter().enumerate() {
                        let l = 8 * g + l;
                        // SAFETY: as for the residuals, one line below.
                        unsafe { _mm256_storeu_si256(k.add((l + 1) * stride + MARGIN + $j0 - LAG * l).cast(), v) };
                    }
                }
            };
        }
        for j0 in (0..n + LAST).step_by(8) {
            if j0 >= LAST && j0 + 8 <= n {
                block!(j0, false);
            } else {
                block!(j0, true);
            }
        }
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
/// Blocks of the first passes of the fit.
const FEW: usize = 32;

/// 8 columns: the terms of [`TERMS`], then the error to predict.
type Group = [[f32; 8]; COEFFICIENTS + 1];
/// What a fit adds up: products of two terms, or of a term and the error.
type Sums = [[[f32; 8]; COEFFICIENTS + 1]; COEFFICIENTS];

/// Buffers of [`choose`].
#[derive(Default)]
pub(crate) struct Fit {
    hold: Sample,
    zero: Sample,
}

/// Chooses the extrapolation and its coefficients (encoder only).
#[inline(always)]
pub(crate) fn choose(k: &[i32], rows: usize, n: usize, fit: &mut Fit) -> (Extrapolation, Coefficients) {
    if n <= LEFT + AROUND || sampled(rows).next().is_none() {
        return (Extrapolation::Hold, [0.0; COEFFICIENTS]);
    }
    let Fit { hold, zero } = fit;
    // on a few blocks, until the weights settle
    hold.gather(k, rows, n, Extrapolation::Hold);
    hold.first_weights();
    let with_hold = hold.solve(6);
    // the same samples: their weights are already good
    zero.gather(k, rows, n, Extrapolation::Zero);
    zero.weights.clone_from(&hold.weights);
    let with_zero = zero.solve(4);
    // the estimate is not exact: a small gain may be a loss
    let (extrapolation, sample, few) = if with_zero.0 + 1.0 / 32.0 < with_hold.0 {
        (Extrapolation::Zero, zero, with_zero.1)
    } else {
        (Extrapolation::Hold, hold, with_hold.1)
    };
    // then on all of them
    if !sample.gather_others(k, rows, n, extrapolation) {
        return (extrapolation, few);
    }
    sample.weigh(&few);
    // often two passes: the few blocks may have missed a loud place
    (extrapolation, sample.solve(8).1)
}

/// Errors of some samples of a chunk, and what the fit makes of them.
#[derive(Default)]
struct Sample {
    groups: Vec<Group>,
    weights: Vec<[f32; 8]>,
    samples: usize,
}

impl Sample {
    /// Collects the errors of [`FEW`] blocks of columns, or a few more, spread
    /// over the sampled lines.
    #[inline(always)]
    fn gather(&mut self, k: &[i32], rows: usize, n: usize, extrapolation: Extrapolation) {
        self.groups.clear();
        self.samples = 0;
        self.gather_blocks(k, rows, n, extrapolation, |i, few| i % few == 0);
    }

    /// Adds the other blocks; false if there are none.
    #[inline(always)]
    fn gather_others(&mut self, k: &[i32], rows: usize, n: usize, extrapolation: Extrapolation) -> bool {
        let before = self.groups.len();
        self.gather_blocks(k, rows, n, extrapolation, |i, few| i % few != 0);
        self.weights.resize(self.groups.len(), [0.0; 8]);
        self.groups.len() > before
    }

    /// Collects the blocks that `take` chooses, from their number and how many
    /// there are for each one of the first passes. A group that is not full
    /// ends with zeros.
    #[inline(always)]
    fn gather_blocks(
        &mut self,
        k: &[i32],
        rows: usize,
        n: usize,
        extrapolation: Extrapolation,
        take: impl Fn(usize, usize) -> bool,
    ) {
        let columns = n - LEFT - AROUND;
        let per_line = columns.div_ceil(BLOCK);
        let blocks = (rows * n / PER_BLOCK).clamp(*BLOCKS.start(), *BLOCKS.end());
        let step = (sampled(rows).count() * per_line).div_ceil(blocks);
        let mut number = 0;
        for (i, t) in sampled(rows).enumerate() {
            for block in (i % step..per_line).step_by(step) {
                number += 1;
                if !take(number - 1, blocks / FEW) {
                    continue;
                }
                let first = block * BLOCK;
                let len = BLOCK.min(columns - first);
                self.samples += len;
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
    }

    /// Weights before any fit, from the differences between columns.
    #[inline(always)]
    fn first_weights(&mut self) {
        self.weights.clear();
        self.weights.resize(self.groups.len(), [0.0; 8]);
        self.weigh_by(|g| std::array::from_fn(|l| g[COEFFICIENTS][l] - g[0][l]));
    }

    /// Weights from the residuals that these coefficients leave; returns about
    /// their size in bits.
    #[inline(always)]
    fn weigh(&mut self, c: &Coefficients) -> f32 {
        self.weigh_by(|g| {
            let mut r = g[COEFFICIENTS];
            for (x, &c) in g.iter().zip(c) {
                for (r, &x) in r.iter_mut().zip(x) {
                    *r -= c * x;
                }
            }
            r
        })
    }

    /// Weights every sample by the inverse of the mean square of the residuals
    /// around it; returns about the size of a residual in bits.
    ///
    /// The size of the chunk is a sum of logarithms: a loud place must not
    /// decide for the quiet ones, whose bits count as much.
    #[inline(always)]
    fn weigh_by(&mut self, residual: impl Fn(&Group) -> [f32; 8]) -> f32 {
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
        let bits = logs.iter().sum::<f32>() / self.samples as f32;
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
    fn solve(&mut self, passes: usize) -> (f32, Coefficients) {
        let mut best = (f32::INFINITY, [0.0; COEFFICIENTS]);
        for _ in 0..passes {
            let c = solve(&self.sums());
            let bits = self.weigh(&c);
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
