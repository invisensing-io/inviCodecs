//! The golden vectors: small chunks that take every path of the format.

use super::{Random, phase, phase_units, raw, restless_phase, steady};
use invicodecs::raw::Params;

pub enum Samples {
    Raw(Vec<i16>, Params),
    Phase(Vec<f32>),
}

pub struct Vector {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub samples: Samples,
}

fn ints(name: &'static str, rows: usize, cols: usize, x: Vec<i16>) -> Vector {
    Vector { name, rows, cols, samples: Samples::Raw(x, Params::SAMPLES) }
}

fn floats(name: &'static str, rows: usize, cols: usize, x: Vec<f32>) -> Vector {
    Vector { name, rows, cols, samples: Samples::Phase(x) }
}

pub fn vectors() -> Vec<Vector> {
    let mut r = Random::new(77);
    let mut all = vec![
        ints("raw-typical", 40, 200, raw(40, 200, 3000, 1)),
        ints("raw-several-segments", 200, 100, raw(200, 100, 6000, 2)),
        ints("raw-few-lines", 9, 150, raw(9, 150, 3000, 3)),
        ints("raw-low-bits-zero", 35, 97, raw(35, 97, 500, 4).iter().map(|&v| v << 4).collect()),
        ints("raw-steady", 40, 210, steady(40, 210, 6000, (1, 0), 22)),
        ints("raw-steady-1-in-2", 50, 220, steady(50, 220, 9000, (2, 1), 23)),
        ints("raw-steady-1-in-4", 60, 309, steady(60, 309, 9000, (4, 0), 24)),
        ints("raw-steady-low-bits-zero", 40, 210, steady(40, 210, 1200, (1, 0), 25).iter().map(|&v| v << 3).collect()),
        ints("raw-constant", 20, 40, vec![-1234; 800]),
        ints("raw-stored", 6, 50, (0..300).map(|_| r.next() as i16).collect()),
    ];
    // rare values of any size: the tokens with raw bits, and wrap-around
    let mut events = raw(48, 130, 900, 5);
    for _ in 0..200 {
        let i = r.below(events.len() as u64) as usize;
        events[i] = (r.next() as i16) >> r.below(12);
    }
    events[100] = i16::MIN;
    events[101] = i16::MAX;
    all.push(ints("raw-events", 48, 130, events));
    all.push(Vector {
        name: "raw-long-predictor",
        rows: 24,
        cols: 300,
        samples: Samples::Raw(raw(24, 300, 4000, 6), Params::new(32, Some(8)).unwrap()),
    });
    all.push(Vector {
        name: "raw-line-predictor",
        rows: 24,
        cols: 300,
        samples: Samples::Raw(raw(24, 300, 4000, 7), Params::BASEBAND),
    });

    all.push(floats("phase-typical", 40, 200, phase(40, 200, 0.0, 11)));
    all.push(floats("phase-few-lines", 9, 803, phase(9, 803, -200.0, 12)));
    all.push(floats("phase-one-line", 1, 600, phase(1, 600, 3.0, 13)));
    all.push(floats("phase-rebased", 60, 50, phase(60, 50, 40_000.0, 14)));
    all.push(floats("phase-rebased-zero-bits", 60, 50, phase(60, 50, -1.0e6, 15)));
    all.push(floats("phase-constant", 20, 40, vec![0.0; 800]));
    all.push(floats("phase-stored", 5, 40, (0..200).map(|_| f32::from_bits(r.next() as u32)).collect()));
    // samples kept exactly, one of each kind
    let mut exact = phase(50, 90, 1.0, 16);
    for (i, v) in [
        f32::NAN,
        f32::from_bits(0xFFC0_1234),
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        -1.0e-9,
        1.0e30,
        40_000.0,
        -32_768.0,
        32_768.0,
        32_768.004,
        f32::MIN_POSITIVE,
    ]
    .into_iter()
    .enumerate()
    {
        exact[37 + 311 * i] = v;
        exact[38 + 311 * i] = v;
    }
    all.push(floats("phase-exact-samples", 50, 90, exact));
    // residuals of every size, up to the largest
    let units = phase_units(30, 120, 17);
    let steps = units.iter().enumerate().map(|(i, &v)| {
        let v = v as f64 / 1_048_576.0;
        if i % 40 == 39 { (v + f64::from(1u32 << (i / 40 % 16)) * 0.9) as f32 } else { v as f32 }
    });
    all.push(floats("phase-steps", 30, 120, steps.collect()));

    let mut r = Random::new(78);
    // Full-scale square waves: predictions beyond the range of the samples,
    // and residuals that wrap around.
    let square = |shift: u32, r: &mut Random| -> Vec<i16> {
        (0..60 * 140)
            .map(|i| {
                let (t, d) = (i / 140, i % 140);
                let high = (d / 9 + t / 13) % 2 == 0;
                let v = if high { 32767 - r.below(40) as i32 } else { -32768 + r.below(40) as i32 };
                (v >> shift << shift) as i16
            })
            .collect()
    };
    all.push(ints("raw-full-scale", 60, 140, square(0, &mut r)));
    all.push(ints("raw-full-scale-low-bits-zero", 60, 140, square(3, &mut r)));
    all.push(ints("raw-zeros", 20, 40, vec![0; 800]));
    all.push(ints("raw-few-columns", 300, 13, raw(300, 13, 2000, 8)));
    // small enough to be coded by pairs, but for a few
    let mut q = Random::new(9);
    let quiet = (0..90 * 170).map(|i| if i % 1999 == 7 { q.next() as i16 } else { q.noise(1) as i16 }).collect();
    all.push(ints("raw-pairs", 90, 170, quiet));
    // Second differences in time, each size half as frequent as the one below:
    // codes of the greatest length.
    let (mut value, mut speed) = ([0i64; 90], [0i64; 90]);
    let halves = (0..120 * 90).map(|i| {
        let size = 1i64 << r.next().trailing_zeros().min(16) >> 1;
        speed[i % 90] += if r.below(2) == 0 { size } else { -size };
        value[i % 90] += speed[i % 90];
        value[i % 90] as f32 / 8192.0
    });
    all.push(floats("phase-long-codes", 120, 90, halves.collect()));
    all.push(floats("phase-hold", 70, 200, restless_phase(70, 200, 1, 18)));
    all.push(floats("phase-zero", 40, 200, restless_phase(40, 200, 0, 19)));
    // the first line gives the bases: constant, it leaves the others as they are
    let mut far: Vec<f32> = restless_phase(70, 200, 0, 21).iter().map(|&x| x + 5000.0).collect();
    far[..200].fill(5000.0);
    all.push(floats("phase-zero-rebased", 70, 200, far));
    all
}
