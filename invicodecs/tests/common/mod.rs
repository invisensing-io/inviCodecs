//! Synthetic signals. Integer arithmetic and exact float conversions only, so
//! that every machine makes the same samples.
#![allow(dead_code)]

pub mod crafted;
pub mod vectors;

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() >> 32) * n) >> 32
    }

    /// Bell-shaped, about -4 s to 4 s, standard deviation about s.
    pub fn noise(&mut self, s: i64) -> i64 {
        let r = self.next();
        let sum: i64 = (0..12).map(|i| (r >> (5 * i) & 31) as i64).sum();
        // twelve uniform values 0..=31: mean 186, standard deviation 32
        ((sum - 186) * s) >> 5
    }
}

/// Raw samples: a carrier along the fibre whose speckle changes slowly in
/// time, and noise.
pub fn raw(rows: usize, cols: usize, amplitude: i64, seed: u64) -> Vec<i16> {
    let mut r = Random::new(seed);
    // two quadratures of the backscatter, smooth along the fibre
    let (mut i, mut q) = (0i64, 0i64);
    let mut speckle: Vec<(i64, i64)> = (0..cols)
        .map(|_| {
            i += (r.noise(1000) - i) >> 3;
            q += (r.noise(1000) - q) >> 3;
            (i, q)
        })
        .collect();
    // a carrier of period 5 columns, times 1024
    const COS: [i64; 5] = [1024, 316, -828, -828, 316];
    const SIN: [i64; 5] = [0, 974, 602, -602, -974];
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        for (d, s) in speckle.iter_mut().enumerate() {
            let v = (s.0 * COS[d % 5] - s.1 * SIN[d % 5]) >> 10;
            let v = v * amplitude / 600 + r.noise(amplitude / 16);
            out.push(v.clamp(-32768, 32767) as i16);
            s.0 += r.noise(12);
            s.1 += r.noise(12);
        }
    }
    out
}

/// [`raw`], where the two low bits of the columns `first`, `first + period`... seldom
/// change: the lowest along the line, the other from line to line.
pub fn steady(rows: usize, cols: usize, amplitude: i64, (period, first): (usize, usize), seed: u64) -> Vec<i16> {
    let mut r = Random::new(seed + 1000);
    let mut x = raw(rows, cols, amplitude, seed);
    let mut second: Vec<i16> = (0..cols).map(|d| if d / 24 % 5 == 3 { 2 } else { 0 }).collect();
    for line in x.chunks_mut(cols) {
        let mut lowest = r.below(2) as i16;
        for (v, second) in line.iter_mut().zip(&mut second).skip(first).step_by(period) {
            lowest ^= i16::from(r.below(8) == 0);
            *second ^= 2 * i16::from(r.below(100) == 0);
            *v = *v & !3 | *second | lowest;
        }
    }
    x
}

/// Phase in units of 2^-20 rad: a drift common to the fibre, a slow walk of
/// each column, and noise.
pub fn phase_units(rows: usize, cols: usize, seed: u64) -> Vec<i64> {
    let mut r = Random::new(seed);
    let mut walk: Vec<i64> = (0..cols).map(|_| r.noise(1 << 22)).collect();
    let mut speed = vec![0i64; cols];
    let mut drift = 0i64;
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        drift += r.noise(1 << 14);
        for (w, v) in walk.iter_mut().zip(&mut speed) {
            *v += r.noise(1 << 11) - (*v >> 5);
            *w += *v;
            out.push(drift + *w + r.noise(1 << 13));
        }
    }
    out
}

/// [`phase_units`] in radians, `offset` further.
pub fn phase(rows: usize, cols: usize, offset: f64, seed: u64) -> Vec<f32> {
    phase_units(rows, cols, seed).iter().map(|&v| (v as f64 / 1_048_576.0 + offset) as f32).collect()
}

/// Shapes around every boundary of the layouts.
pub const SHAPES: [(usize, usize); 24] = [
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 33),
    (3, 7),
    (5, 8),
    (15, 31),
    (16, 32),
    (17, 33),
    (31, 63),
    (33, 64),
    (40, 1),
    (300, 3),
    (64, 95),
    (65, 191),
    (20, 192),
    (47, 193),
    (100, 500),
    (256, 767),
    (18, 768),
    (256, 1024),
    (64, 2048),
    (7, 5001),
    (130, 1331),
];

/// Phase whose lines are drawn one by one (`memory` 0), or each from the one
/// before (`memory` 1), smooth along the fibre: the first are predicted from
/// zero, the others from the line before.
pub fn restless_phase(rows: usize, cols: usize, memory: i64, seed: u64) -> Vec<f32> {
    let mut r = Random::new(seed);
    let mut step = || r.below(2001) as i64 - 1000;
    let mut line = vec![0i64; cols];
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        // a second-order walk along the fibre, pulled back to zero
        let (mut slope, mut level) = (0i64, 0i64);
        for k in &mut line {
            slope += step() - slope / 8;
            level += slope - level / 16;
            *k = *k * memory + level;
        }
        out.extend(line.iter().map(|&k| k as f32 / 8192.0));
    }
    out
}
