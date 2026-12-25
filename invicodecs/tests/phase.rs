//! inviCodec Phase: what comes out is `round` of what went in, bit for bit,
//! whatever the kernel.

mod common;

use common::{Random, SHAPES, phase, restless_phase};
use invicodecs::phase::{Decoder, Encoder, VERSION, round};
use invicodecs::{ChunkInfo, Codec, Error, Extrapolation, HEADER_LEN, Kernel, Mode, chunk_info};

fn round_trip(x: &[f32], rows: usize, cols: usize) -> (ChunkInfo, Vec<u8>) {
    let mut first: Option<(ChunkInfo, Vec<u8>)> = None;
    for &kernel in Kernel::available() {
        let mut encoder = Encoder::new();
        encoder.set_kernel(kernel);
        let mut chunk = vec![0xAA; 7];
        let info = encoder.encode(x, rows, cols, &mut chunk).unwrap();
        assert_eq!((info.codec, info.version, info.rows, info.cols), (Codec::Phase, VERSION, rows, cols));
        assert_eq!(chunk_info(&chunk), Ok(info));
        let mut decoder = Decoder::new();
        decoder.set_kernel(kernel);
        let mut back = vec![5.0; x.len()];
        assert_eq!(decoder.decode(&chunk, &mut back), Ok(info), "{rows} x {cols}, {kernel:?}");
        for (i, (a, b)) in x.iter().zip(&back).enumerate() {
            assert_eq!(round(*a).to_bits(), b.to_bits(), "{rows} x {cols}, {kernel:?}, sample {i}: {a} gives {b}");
        }
        match &first {
            None => first = Some((info, chunk)),
            Some(f) => assert!(*f == (info, chunk), "{rows} x {cols}: {kernel:?} writes other bytes"),
        }
    }
    first.unwrap()
}

fn ratio(x: &[f32], chunk: &[u8]) -> f64 {
    size_of_val(x) as f64 / chunk.len() as f64
}

#[test]
fn every_shape() {
    for (rows, cols) in SHAPES {
        round_trip(&phase(rows, cols, 0.0, 1), rows, cols);
        round_trip(&phase(rows, cols, 1e5, 1), rows, cols);
    }
}

#[test]
fn every_number_of_columns_up_to_200() {
    for cols in 1..200 {
        round_trip(&phase(9, cols, 0.0, cols as u64), 9, cols);
    }
}

#[test]
fn every_number_of_lines_up_to_40() {
    // the decoder rebuilds several lines together
    for rows in 1..40 {
        for (cols, kind) in [(1, 0), (6, 1), (61, 0), (75, 1), (300, 0), (323, 1)] {
            round_trip(&restless_phase(rows, cols, kind, rows as u64), rows, cols);
        }
    }
}

#[test]
fn strips_of_unequal_width() {
    for cols in (195..1100).step_by(41) {
        round_trip(&phase(12, cols, 0.0, cols as u64), 12, cols);
    }
}

#[test]
fn drifts_keep_the_ratio() {
    let (rows, cols) = (256, 1024);
    let (info, chunk) = round_trip(&phase(rows, cols, 0.0, 2), rows, cols);
    assert_eq!(info.mode, Mode::Predictive);
    let near = ratio(&phase(rows, cols, 0.0, 2), &chunk);
    assert!(near > 2.3, "ratio {near}");
    for offset in [1000.0, 3000.0, -3000.0, 32_760.0, 40_000.0, -40_000.0, 1e6, -1e6, 3e8] {
        let x = phase(rows, cols, offset, 2);
        let (info, chunk) = round_trip(&x, rows, cols);
        let far = ratio(&x, &chunk);
        println!("offset {offset}: {:?}, ratio {far:.3} (near zero: {near:.3})", info.mode);
        assert!(far > near * 0.99, "offset {offset}: ratio {far}, near zero {near}");
        if offset.abs() > 33_000.0 {
            assert_eq!(info.mode, Mode::Rebased);
        }
    }
}

#[test]
fn a_drift_that_leaves_the_range_inside_the_chunk() {
    // 0 to 100 000 rad along the lines, then along the columns
    let (rows, cols) = (256, 512);
    let mut x = phase(rows, cols, 0.0, 3);
    let mut y = x.clone();
    for i in 0..x.len() {
        x[i] += (i / cols) as f32 * 400.0;
        y[i] += (i % cols) as f32 * 200.0;
    }
    round_trip(&x, rows, cols);
    let (info, chunk) = round_trip(&y, rows, cols);
    assert_eq!(info.mode, Mode::Rebased);
    assert!(ratio(&y, &chunk) > 2.0);
}

#[test]
fn the_extrapolation_follows_the_signal() {
    let (rows, cols) = (128, 700);
    // a phase whose speed wanders: the sum of the lines of the next case
    let mut drift: Vec<f32> = restless_phase(rows, cols, 1, 12).iter().map(|x| x / 64.0).collect();
    for i in cols..drift.len() {
        drift[i] += drift[i - cols];
    }
    let cases = [
        (drift, Extrapolation::Hold),
        (restless_phase(rows, cols, 1, 12), Extrapolation::Hold),
        (restless_phase(rows, cols, 0, 12), Extrapolation::Zero),
    ];
    for (x, expected) in cases {
        for offset in [0.0, 60_000.0] {
            let x: Vec<f32> = x.iter().map(|&x| x + offset).collect();
            let (info, chunk) = round_trip(&x, rows, cols);
            println!("offset {offset}: {:?}, {:?}, ratio {:.3}", info.mode, info.extrapolation, ratio(&x, &chunk));
            if offset == 0.0 {
                assert_eq!((info.mode, info.extrapolation), (Mode::Predictive, expected));
            } else {
                // the step of a float32 is so large there that it changes the signal
                assert_eq!(info.mode, Mode::Rebased);
            }
        }
    }
    // every shape, lines of the start included
    for (rows, cols) in SHAPES {
        round_trip(&restless_phase(rows, cols, 1, 13), rows, cols);
        round_trip(&restless_phase(rows, cols, 0, 13), rows, cols);
    }
}

#[test]
fn values_out_of_the_ordinary_come_back_exactly() {
    let (rows, cols) = (100, 300);
    let specials = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFFFF_FFFF),
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -1e-9,
        1e-9,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        32_768.0,
        -32_768.0,
        32_767.998,
        32_768.004,
        1024.0,
        1023.99994,
        1.0995e12,
        1.0996e12,
    ];
    for offset in [0.0, 5e4] {
        let mut x = phase(rows, cols, offset, 4);
        let mut r = Random::new(8);
        for i in 0..200 {
            let at = r.below(x.len() as u64) as usize;
            x[at] = specials[i % specials.len()];
        }
        // the first line and column too
        x[0] = f32::NAN;
        x[1] = -0.0;
        x[cols] = f32::INFINITY;
        x[rows * cols - 1] = f32::NAN;
        let (info, chunk) = round_trip(&x, rows, cols);
        assert_ne!(info.mode, Mode::Stored);
        assert!(ratio(&x, &chunk) > 2.0);
    }
}

#[test]
fn dead_columns_and_floods() {
    let (rows, cols) = (128, 1024);
    let check = |x: &[f32], least: f64| {
        let (info, chunk) = round_trip(x, rows, cols);
        let r = ratio(x, &chunk);
        println!("{:?}, ratio {r:.3}", info.mode);
        assert!(r >= least, "ratio {r}");
    };
    let good = phase(rows, cols, 0.0, 5);
    // one column in eight without a value
    let mut x = good.clone();
    x.iter_mut().enumerate().filter(|(i, _)| i % 8 == 3).for_each(|(_, v)| *v = f32::NAN);
    check(&x, 1.5);
    check(&vec![f32::NAN; rows * cols], 0.99);
    check(&vec![f32::INFINITY; rows * cols], 0.99);
    check(&vec![-0.0; rows * cols], 3.9);
    check(&vec![0.0; rows * cols], 500.0);
    check(&vec![1.5; rows * cols], 200.0);
    check(&vec![123_456.0; rows * cols], 200.0);
    let mut r = Random::new(6);
    let bits: Vec<f32> = (0..rows * cols).map(|_| f32::from_bits(r.next() as u32)).collect();
    check(&bits, 0.99);
    let halves: Vec<f32> = (0..rows * cols).map(|i| if i % 2 == 0 { good[i] } else { f32::NAN }).collect();
    check(&halves, 0.99);
    // huge steps from one sample to the next, inside the range and beyond
    for scale in [1e2f32, 3e4, 6e4, 1e9, 1e13] {
        let jumps: Vec<f32> = (0..rows * cols).map(|_| (r.next() as i32 as f32 / 2_147_483_648.0) * scale).collect();
        check(&jumps, 0.99);
        let blocks: Vec<f32> = (0..rows * cols).map(|i| if i / 50 % 2 == 0 { scale } else { -scale }).collect();
        check(&blocks, 0.99);
    }
}

#[test]
fn small_random_chunks() {
    let mut r = Random::new(9);
    for (rows, cols) in SHAPES {
        let bits: Vec<f32> = (0..rows * cols).map(|_| f32::from_bits(r.next() as u32)).collect();
        let (_, chunk) = round_trip(&bits, rows, cols);
        assert!(chunk.len() <= HEADER_LEN + 4 * bits.len());
    }
}

#[test]
fn a_context_reused_gives_the_same_chunks() {
    let (mut encoder, mut decoder) = (Encoder::new(), Decoder::new());
    let mut chunk = Vec::new();
    for offset in [0.0, 1e5, 2500.0] {
        for (rows, cols) in SHAPES {
            let x = phase(rows, cols, offset, 10);
            encoder.encode(&x, rows, cols, &mut chunk).unwrap();
            let mut fresh = Vec::new();
            Encoder::new().encode(&x, rows, cols, &mut fresh).unwrap();
            assert_eq!(chunk, fresh);
            let mut back = vec![0.0; x.len()];
            decoder.decode(&chunk, &mut back).unwrap();
            assert!(x.iter().zip(&back).all(|(a, b)| round(*a).to_bits() == b.to_bits()));
        }
    }
}

#[test]
fn encoding_twice_changes_nothing() {
    let (rows, cols) = (64, 512);
    let x = phase(rows, cols, 0.0, 11);
    let (_, first) = round_trip(&x, rows, cols);
    let rounded: Vec<f32> = x.iter().map(|&v| round(v)).collect();
    let (_, second) = round_trip(&rounded, rows, cols);
    assert_eq!(first, second);
}

#[test]
fn the_other_codec_s_chunks_are_refused() {
    let mut chunk = Vec::new();
    Encoder::new().encode(&[1.0, 2.0], 1, 2, &mut chunk).unwrap();
    assert_eq!(invicodecs::raw::Decoder::new().decode(&chunk, &mut [0; 2]), Err(Error::WrongCodec(Codec::Phase)));
    invicodecs::raw::Encoder::new().encode(&[1, 2], 1, 2, &mut chunk).unwrap();
    assert_eq!(Decoder::new().decode(&chunk, &mut [0.0; 2]), Err(Error::WrongCodec(Codec::Raw)));
}
