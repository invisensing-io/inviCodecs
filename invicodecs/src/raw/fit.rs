//! Least-squares fit of the predictors (encoder only).
//!
//! Model of the sample v(t, d) in one segment of columns:
//!
//! ```text
//! v(t,d) = sum(k = 1..P) a_k v(t,d-k) + sum(j = -J..J) b_j v(t-1,d+j) + c
//! ```
//!
//! with zeros outside the chunk. The normal equations of every segment come
//! from products of columns at each lag, summed over a few lines of the chunk
//! and then over the columns of the segment through prefix sums: about
//! 2P + 4J + 5 products per sample read, instead of one per pair of taps.
//!
//! Every sum runs in a fixed order, column by column and line after line, and
//! so does what follows (Cholesky): the same chunk gives the same bytes on
//! every machine. The coefficients travel in the chunk, so
//! nothing here can affect the decoded samples.

use super::Coefficients;
use crate::kernel::Isa;
use std::ops::{Add, AddAssign, Mul};

#[derive(Default)]
pub(crate) struct Scratch {
    single: Lines<f32>,
    double: Lines<f64>,
    acc: Vec<f64>,
}

/// The lines of the fit, the ones before them, and the products by column.
#[derive(Default)]
struct Lines<T> {
    cur: Vec<T>,
    prev: Vec<T>,
    by_column: Vec<T>,
}

/// The sums by column, one array of n + 1 values each, one after the other
/// in the scratch.
struct Sums {
    order: usize,
    /// J, if there are taps on the previous line.
    radius: Option<usize>,
    n: usize,
}

impl Sums {
    fn time_lags(&self) -> usize {
        self.radius.map_or(0, |j| 2 * j + 1)
    }
    /// v(t,d) v(t,d-lag), lag 0..=P.
    fn cur_cur(&self, lag: usize) -> usize {
        lag * (self.n + 1)
    }
    /// v(t-1,d) v(t-1,d-lag), lag 0..=2J.
    fn prev_prev(&self, lag: usize) -> usize {
        (self.order + 1 + lag) * (self.n + 1)
    }
    /// v(t,d) v(t-1,d+lag), lag -J..=J+P.
    fn cur_prev(&self, lag: isize) -> usize {
        let j = self.radius.unwrap_or(0) as isize;
        (self.order + 1 + self.time_lags() + (lag + j) as usize) * (self.n + 1)
    }
    fn cur(&self) -> usize {
        let cross = if self.radius.is_some() { self.order + self.time_lags() } else { 0 };
        (self.order + 1 + self.time_lags() + cross) * (self.n + 1)
    }
    fn prev(&self) -> usize {
        self.cur() + self.n + 1
    }
    fn arrays(&self) -> usize {
        self.cur() / (self.n + 1) + 1 + usize::from(self.radius.is_some())
    }
}

/// Number in which the products are summed.
trait Real: Copy + Default + From<i16> + Into<f64> + AddAssign + Add<Output = Self> + Mul<Output = Self> {}
impl Real for f32 {}
impl Real for f64 {}

/// Lines whose products are added together.
const TOGETHER: usize = 4;

/// Adds to `acc` the products of `x` and `y` over some lines, at most
/// TOGETHER: each starts `n` values after the one before.
#[inline(always)]
fn add_products<T: Real>(acc: &mut [T], x: &[T], y: &[T], n: usize, lines: usize) {
    let len = acc.len();
    if lines == TOGETHER {
        let x: [&[T]; TOGETHER] = std::array::from_fn(|l| &x[l * n..][..len]);
        let y: [&[T]; TOGETHER] = std::array::from_fn(|l| &y[l * n..][..len]);
        for (d, a) in acc.iter_mut().enumerate() {
            let two = |l: usize| x[l][d] * y[l][d] + x[l + 1][d] * y[l + 1][d];
            *a += two(0) + two(2);
        }
        return;
    }
    for l in 0..lines {
        for ((a, &x), &y) in acc.iter_mut().zip(&x[l * n..]).zip(&y[l * n..]) {
            *a += x * y;
        }
    }
}

/// Adds the lines themselves.
#[inline(always)]
fn add<T: Real>(acc: &mut [T], x: &[T], n: usize, lines: usize) {
    for l in 0..lines {
        for (a, &x) in acc.iter_mut().zip(&x[l * n..]) {
            *a += x;
        }
    }
}

/// Puts in `acc` the sums of products of [`Sums`] over about `most` lines of
/// `x`, each value being the sum of the columns before it. Returns the number
/// of lines.
#[inline(always)]
fn sum_products<T: Real>(
    x: &[i16],
    rows: usize,
    shift: u32,
    sums: &Sums,
    most: usize,
    scratch: &mut Lines<T>,
    acc: &mut Vec<f64>,
) -> usize {
    let &Sums { order, radius, n } = sums;
    let Lines { cur, prev, by_column } = scratch;
    by_column.clear();
    by_column.resize(sums.arrays() * (n + 1), T::default());
    // The columns are taken by blocks, so that the sums of a block stay in
    // the L1 cache while the lines go by.
    const BLOCK: usize = 128;
    let first = usize::from(radius.is_some());
    let lines = (first..rows).step_by((rows / most).max(1));
    let count = lines.len();
    let load = |t: usize, dst: &mut Vec<T>| {
        dst.extend(x[t * n..(t + 1) * n].iter().map(|&v| T::from(v >> shift)));
    };
    cur.clear();
    prev.clear();
    for t in lines {
        load(t, cur);
        if radius.is_some() {
            load(t - 1, prev);
        }
    }
    for e0 in (0..n).step_by(BLOCK) {
        let e1 = (e0 + BLOCK).min(n);
        for l in (0..count).step_by(TOGETHER) {
            let lines = TOGETHER.min(count - l);
            let c = &cur[l * n..];
            for lag in 0..=order.min(n - 1) {
                let lo = e0.max(lag);
                if lo < e1 {
                    let o = sums.cur_cur(lag);
                    add_products(&mut by_column[o + lo..o + e1], &c[lo..], &c[lo - lag..], n, lines);
                }
            }
            let o = sums.cur();
            add(&mut by_column[o + e0..o + e1], &c[e0..], n, lines);
            let Some(j) = radius else { continue };
            let p = &prev[l * n..];
            for lag in 0..=(2 * j).min(n - 1) {
                let lo = e0.max(lag);
                if lo < e1 {
                    let o = sums.prev_prev(lag);
                    add_products(&mut by_column[o + lo..o + e1], &p[lo..], &p[lo - lag..], n, lines);
                }
            }
            for lag in -(j as isize)..=(j + order) as isize {
                let lo = (e0 as isize).max(-lag);
                let hi = (e1 as isize).min(n as isize - lag.max(0));
                if lo < hi {
                    let o = sums.cur_prev(lag);
                    let (lo_p, lo, hi) = ((lo + lag) as usize, lo as usize, hi as usize);
                    add_products(&mut by_column[o + lo..o + hi], &c[lo..], &p[lo_p..], n, lines);
                }
            }
            let o = sums.prev();
            add(&mut by_column[o + e0..o + e1], &p[e0..], n, lines);
        }
    }
    // each value becomes the sum of the columns before it
    acc.clear();
    for column in by_column.chunks_exact(n + 1) {
        let mut before = 0.0;
        for &v in column {
            acc.push(before);
            before += v.into();
        }
    }
    count
}

/// Fits the predictors of every segment on 16 to 64 lines of `x`, whose
/// samples are read as `x >> shift`. `starts` gets the predictors without
/// taps on the previous line, `fulls` the ones with them (left empty if
/// `radius` is `None`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn fit<K: Isa>(
    x: &[i16],
    rows: usize,
    n: usize,
    shift: u32,
    order: usize,
    radius: Option<usize>,
    segment: usize,
    scratch: &mut Scratch,
    starts: &mut Coefficients,
    fulls: &mut Coefficients,
) {
    debug_assert!(radius.is_none() || rows >= 2);
    let sums = Sums { order, radius, n };
    // The products in f32 take half the time, and more lines make a better fit.
    // With many taps, the samples are far under the rate: the equations are
    // nearly singular, and need f64.
    let count = if order <= 8 {
        sum_products(x, rows, shift, &sums, 32, &mut scratch.single, &mut scratch.acc)
    } else {
        sum_products(x, rows, shift, &sums, 16, &mut scratch.double, &mut scratch.acc)
    };
    let acc = &scratch.acc;
    let over = |base: usize, lo: isize, hi: isize| -> f64 {
        let lo = lo.clamp(0, n as isize) as usize;
        let hi = hi.clamp(0, n as isize) as usize;
        if hi <= lo { 0.0 } else { acc[base + hi] - acc[base + lo] }
    };

    let taps = sums.time_lags();
    starts.reset(order, 0);
    fulls.reset(order, taps);
    let m = order + taps + 1;
    let mut mat = vec![0.0f64; m * m];
    let mut rhs = vec![0.0f64; m];
    let mut solver = Solver::default();
    let without_time: Vec<usize> = (0..order).chain([m - 1]).collect();
    let all: Vec<usize> = (0..m).collect();
    let mut a0 = 0;
    while a0 < n {
        let b0 = (a0 + segment).min(n);
        // the first columns are predicted by the edge rule: not fitted
        let (a, b) = (a0.max(order).min(b0) as isize, b0 as isize);
        a0 = b0;
        let bias = m - 1;
        let set = |mat: &mut [f64], i: usize, j: usize, v: f64| {
            mat[i * m + j] = v;
            mat[j * m + i] = v;
        };
        for k in 1..=order {
            let (lo, hi) = (a - k as isize, b - k as isize);
            for l in k..=order {
                set(&mut mat, k - 1, l - 1, over(sums.cur_cur(l - k), lo, hi));
            }
            set(&mut mat, k - 1, bias, over(sums.cur(), lo, hi));
            rhs[k - 1] = over(sums.cur_cur(k), a, b);
        }
        set(&mut mat, bias, bias, count as f64 * (b - a) as f64);
        rhs[bias] = over(sums.cur(), a, b);
        let solution = solver.solve(&mat, &rhs, m, &without_time);
        starts.push(&quantise(solution, &mat, &rhs, m, &without_time), order);
        let Some(j) = radius else { continue };
        let j = j as isize;
        for u in -j..=j {
            let iu = order + (u + j) as usize;
            for k in 1..=order {
                let ki = k as isize;
                set(&mut mat, k - 1, iu, over(sums.cur_prev(u + ki), a - ki, b - ki));
            }
            for v in u..=j {
                let iv = order + (v + j) as usize;
                set(&mut mat, iu, iv, over(sums.prev_prev((v - u) as usize), a + v, b + v));
            }
            set(&mut mat, iu, bias, over(sums.prev(), a + u, b + u));
            rhs[iu] = over(sums.cur_prev(u), a, b);
        }
        let solution = solver.solve(&mat, &rhs, m, &all);
        fulls.push(&quantise(solution, &mat, &rhs, m, &all), order);
    }
}

#[derive(Default)]
struct Solver {
    a: Vec<f64>,
    y: Vec<f64>,
    scale: Vec<f64>,
}

impl Solver {
    /// Solves the normal equations restricted to the unknowns `idx`: unit
    /// diagonal, small ridge, Cholesky. Zeros if they are degenerate.
    fn solve(&mut self, mat: &[f64], rhs: &[f64], m: usize, idx: &[usize]) -> &[f64] {
        let k = idx.len();
        let Solver { a, y, scale } = self;
        scale.clear();
        scale.extend(idx.iter().map(|&i| mat[i * m + i]).map(|d| if d > 0.0 { d.sqrt() } else { 1.0 }));
        a.clear();
        y.clear();
        for (i, &ii) in idx.iter().enumerate() {
            a.extend(idx.iter().zip(&*scale).map(|(&jj, &s)| mat[ii * m + jj] / (scale[i] * s)));
            a[i * k + i] += 1e-7;
            y.push(rhs[ii] / scale[i]);
        }
        for j in 0..k {
            let mut s = a[j * k + j];
            for l in 0..j {
                s -= a[j * k + l] * a[j * k + l];
            }
            if !(s > 0.0 && s.is_finite()) {
                y.fill(0.0);
                return y;
            }
            let s = s.sqrt();
            a[j * k + j] = s;
            for i in j + 1..k {
                let mut t = a[i * k + j];
                for l in 0..j {
                    t -= a[i * k + l] * a[j * k + l];
                }
                a[i * k + j] = t / s;
            }
        }
        for i in 0..k {
            let mut t = y[i];
            for l in 0..i {
                t -= a[i * k + l] * y[l];
            }
            y[i] = t / a[i * k + i];
        }
        for i in (0..k).rev() {
            let mut t = y[i];
            for l in i + 1..k {
                t -= a[l * k + i] * y[l];
            }
            y[i] = t / a[i * k + i];
        }
        for (y, s) in y.iter_mut().zip(&*scale) {
            *y /= s;
        }
        if !y.iter().all(|v| v.is_finite()) {
            y.fill(0.0);
        }
        y
    }
}

/// Rounds a solution (taps, then constant) to 16-bit taps with the largest
/// shift, at most 14, that holds them. The constant is computed again for the
/// rounded taps, so that the mean residual stays near zero, and carries the
/// half that makes the final shift round to nearest.
fn quantise(solution: &[f64], mat: &[f64], rhs: &[f64], m: usize, idx: &[usize]) -> (u8, i32, Vec<i16>) {
    let (taps, bias) = solution.split_at(solution.len() - 1);
    let largest = taps.iter().fold(0.0f64, |a, &c| a.max(c.abs()));
    let shift = (0..=14).rev().find(|&s| largest * (1u32 << s) as f64 <= 32767.0).unwrap_or(0);
    let scale = (1u32 << shift) as f64;
    let q: Vec<i16> = taps.iter().map(|&c| (c * scale).round() as i16).collect();
    let ib = *idx.last().unwrap();
    let count = mat[ib * m + ib];
    let mean = if count > 0.0 {
        let mut s = rhs[ib];
        for (&q, &i) in q.iter().zip(idx) {
            s -= q as f64 / scale * mat[i * m + ib];
        }
        s / count
    } else {
        bias[0]
    };
    let half = if shift > 0 { (1u32 << (shift - 1)) as f64 } else { 0.0 };
    let limit = (1u32 << 30) as f64;
    (shift, (mean * scale + half).round().clamp(-limit, limit) as i32, q)
}
