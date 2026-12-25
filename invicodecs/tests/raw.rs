//! inviCodec Raw: what comes out is what went in, whatever the kernel.

mod common;

use common::{Random, SHAPES, raw, steady};
use invicodecs::raw::{Decoder, Encoder, Params, VERSION};
use invicodecs::{ChunkInfo, Codec, Error, HEADER_LEN, Kernel, Mode, chunk_info};

/// Encodes and decodes with every kernel, checks that they agree, and returns
/// the chunk.
fn round_trip_with(params: Params, x: &[i16], rows: usize, cols: usize) -> (ChunkInfo, Vec<u8>) {
    let mut first: Option<(ChunkInfo, Vec<u8>)> = None;
    for &kernel in Kernel::available() {
        let mut encoder = Encoder::with_params(params);
        encoder.set_kernel(kernel);
        let mut chunk = vec![0xAA; 7];
        let info = encoder.encode(x, rows, cols, &mut chunk).unwrap();
        assert_eq!((info.codec, info.version, info.rows, info.cols), (Codec::Raw, VERSION, rows, cols));
        assert_eq!(chunk_info(&chunk), Ok(info));
        let mut decoder = Decoder::new();
        decoder.set_kernel(kernel);
        let mut back = vec![0x5555; x.len()];
        assert_eq!(decoder.decode(&chunk, &mut back), Ok(info), "{rows} x {cols}, {kernel:?}");
        assert!(back == x, "{rows} x {cols}, {kernel:?}");
        match &first {
            None => first = Some((info, chunk)),
            Some(f) => assert!(*f == (info, chunk), "{rows} x {cols}: {kernel:?} writes other bytes"),
        }
    }
    first.unwrap()
}

fn round_trip(x: &[i16], rows: usize, cols: usize) -> (ChunkInfo, Vec<u8>) {
    round_trip_with(Params::SAMPLES, x, rows, cols)
}

#[test]
fn every_shape() {
    for (rows, cols) in SHAPES {
        round_trip(&raw(rows, cols, 1500, 1), rows, cols);
    }
}

#[test]
fn every_number_of_columns_up_to_200() {
    for cols in 1..200 {
        round_trip(&raw(19, cols, 700, cols as u64), 19, cols);
    }
}

#[test]
fn every_number_of_lines_up_to_70() {
    for rows in 1..70 {
        round_trip(&raw(rows, 77, 700, rows as u64), rows, 77);
    }
}

#[test]
fn realistic_samples_compress() {
    let (rows, cols) = (256, 2048);
    let x = raw(rows, cols, 1500, 2);
    let (info, chunk) = round_trip(&x, rows, cols);
    assert_eq!((info.mode, info.shift), (Mode::Predictive, 0));
    let ratio = (2 * x.len()) as f64 / chunk.len() as f64;
    assert!(ratio > 1.6, "ratio {ratio}");
}

#[test]
fn small_residuals_go_by_pairs() {
    // Most samples are the one before: the residuals one by one would take a
    // bit or more each.
    let (rows, cols) = (256, 1000);
    let mut r = Random::new(6);
    let x: Vec<i16> = (0..rows * cols).map(|_| 100 + i16::from(r.below(16) == 0)).collect();
    let (_, chunk) = round_trip(&x, rows, cols);
    let bits = (8 * chunk.len()) as f64 / x.len() as f64;
    assert!(bits < 0.75, "{bits} bits per sample");
    for (rows, cols) in SHAPES {
        let mut x: Vec<i16> = (0..rows * cols).map(|_| r.noise(1) as i16).collect();
        round_trip(&x, rows, cols);
        x[rows * cols / 2] = i16::MIN;
        round_trip(&x, rows, cols);
    }
}

#[test]
fn steady_low_bits_take_less_room() {
    let (rows, cols) = (128, 1024);
    let free = raw(rows, cols, 6000, 5);
    let (_, chunk) = round_trip(&free, rows, cols);
    let without = chunk.len();
    for (period, first) in [(1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)] {
        let (_, chunk) = round_trip(&steady(rows, cols, 6000, (period, first), 5), rows, cols);
        // about a bit less for each of these columns
        assert!(chunk.len() < without - rows * cols / 8 / period, "{first} + {period} n: {} of {without}", chunk.len());
        for (rows, cols) in SHAPES {
            round_trip(&steady(rows, cols, 6000, (period, first), 6), rows, cols);
        }
        for cols in 1..150 {
            round_trip(&steady(19, cols, 6000, (period, first), 7), 19, cols);
        }
    }
    // low bits that would pay, in residuals too small for them
    let quiet: Vec<i16> = free.iter().map(|&v| (v & 0x400) >> 8).collect();
    round_trip(&quiet, rows, cols);
}

#[test]
fn every_shift_is_found_and_costs_nothing() {
    let (rows, cols) = (64, 512);
    let full = raw(rows, cols, 6000, 3);
    let mut sizes = Vec::new();
    for shift in 0..16u32 {
        let x: Vec<i16> = full.iter().map(|&v| v >> shift << shift).collect();
        let used = x.iter().fold(0, |a, &v| a | v).trailing_zeros().min(15);
        let (info, chunk) = round_trip(&x, rows, cols);
        if info.mode == Mode::Predictive {
            assert_eq!(info.shift as u32, used, "shift {shift}");
        }
        sizes.push(chunk.len());
        // one sample breaks the zero bits: nothing is left out any more
        let mut y = x.clone();
        y[rows * cols / 2 + 7] |= 1;
        let (info, _) = round_trip(&y, rows, cols);
        assert_eq!(info.shift, 0, "shift {shift}, one odd sample");
    }
    // each bit left out saves about one bit per sample while there is noise
    for shift in 1..6 {
        assert!(sizes[shift] < sizes[shift - 1] - rows * cols / 8 * 8 / 10, "shift {shift}: {sizes:?}");
    }
}

#[test]
fn constants_and_extremes() {
    let (rows, cols) = (50, 333);
    for v in [0, 1, -1, 5, i16::MIN, i16::MAX, 0x4000] {
        let (info, chunk) = round_trip(&vec![v; rows * cols], rows, cols);
        assert_eq!(info.mode, Mode::Predictive);
        assert!(chunk.len() < rows * cols / 8, "constant {v}: {} bytes", chunk.len());
    }
    // jumps over the whole range, in both directions
    for step in 1..9 {
        let x: Vec<i16> = (0..rows * cols).map(|i| if i / step % 2 == 0 { i16::MIN } else { i16::MAX }).collect();
        round_trip(&x, rows, cols);
        let x: Vec<i16> =
            (0..rows * cols).map(|i| if i / cols / step % 2 == 0 { i16::MIN } else { i16::MAX }).collect();
        round_trip(&x, rows, cols);
    }
    let ramp: Vec<i16> = (0..rows * cols).map(|i| (i * 7) as i16).collect();
    round_trip(&ramp, rows, cols);
}

#[test]
fn random_samples_are_stored() {
    let mut r = Random::new(4);
    for (rows, cols) in [(64, 1024), (1, 1), (300, 5), (17, 100)] {
        let x: Vec<i16> = (0..rows * cols).map(|_| r.next() as i16).collect();
        let (info, chunk) = round_trip(&x, rows, cols);
        assert_eq!((info.mode, chunk.len()), (Mode::Stored, HEADER_LEN + 2 * x.len()));
    }
}

#[test]
fn rare_events_of_every_size() {
    // quiet samples with outliers of every bit length: every token occurs
    let mut r = Random::new(5);
    let (rows, cols) = (120, 700);
    let mut x: Vec<i16> = (0..rows * cols).map(|_| r.noise(2) as i16).collect();
    for i in 0..600 {
        let at = r.below(x.len() as u64) as usize;
        x[at] = (r.next() as i16) >> (i % 16);
    }
    let (info, _) = round_trip(&x, rows, cols);
    assert_eq!(info.mode, Mode::Predictive);
}

#[test]
fn every_shape_of_predictor() {
    for order in [0, 1, 2, 7, 8, 9, 24, 31, 32] {
        for radius in [None, Some(0), Some(1), Some(2), Some(5), Some(8)] {
            let params = Params::new(order, radius).unwrap();
            for (rows, cols) in [(40, 300), (17, 20), (3, 40), (90, 65)] {
                round_trip_with(params, &raw(rows, cols, 3000, 6), rows, cols);
            }
        }
    }
    assert_eq!(Params::new(33, None), None);
    assert_eq!(Params::new(8, Some(9)), None);
}

#[test]
fn a_context_reused_gives_the_same_chunks() {
    let (mut encoder, mut decoder) = (Encoder::new(), Decoder::new());
    let mut chunk = Vec::new();
    for round in 0..2 {
        for (i, (rows, cols)) in SHAPES.into_iter().enumerate() {
            let x = raw(rows, cols, 400 << (i % 6), 7 + round);
            encoder.encode(&x, rows, cols, &mut chunk).unwrap();
            let mut fresh = Vec::new();
            Encoder::new().encode(&x, rows, cols, &mut fresh).unwrap();
            assert_eq!(chunk, fresh);
            let mut back = vec![0; x.len()];
            decoder.decode(&chunk, &mut back).unwrap();
            assert_eq!(back, x);
        }
    }
}

#[test]
fn wrong_shapes_are_refused() {
    let mut out = Vec::new();
    for (rows, cols, samples) in [(0, 5, 0), (5, 0, 0), (2, 3, 5), (2, 3, 7), (usize::MAX, 2, 4), (1 << 29, 1, 9)] {
        let error = Encoder::new().encode(&vec![0; samples], rows, cols, &mut out).unwrap_err();
        assert_eq!(error, Error::Shape { rows, cols, samples });
    }
    Encoder::new().encode(&[1, 2, 3, 4], 2, 2, &mut out).unwrap();
    assert_eq!(Decoder::new().decode(&out, &mut [0; 3]), Err(Error::Size { found: 4, expected: 3 }));
}
