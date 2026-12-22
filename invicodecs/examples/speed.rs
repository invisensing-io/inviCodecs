//! Speed of the codecs on synthetic signals, on one core.
//!
//! `cargo run --release -p invicodecs --example speed`
//!
//! The ratios say little about real recordings: the signals are made up.

#[path = "../tests/common/mod.rs"]
mod common;

use invicodecs::{Kernel, phase, raw};
use std::hint::black_box;
use std::time::Instant;

const ROWS: usize = 256;
const COLS: usize = 1024;

/// Best of several runs of `f`, in MB (10^6 bytes) of samples per second.
fn speed<R>(bytes: usize, mut f: impl FnMut() -> R) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..20 {
        let start = Instant::now();
        for _ in 0..5 {
            black_box(f());
        }
        best = best.min(start.elapsed().as_secs_f64() / 5.0);
    }
    bytes as f64 / 1e6 / best
}

fn line(codec: &str, kernel: Kernel, bytes: usize, chunk: usize, encode: f64, decode: f64) {
    let ratio = bytes as f64 / chunk as f64;
    println!(
        "{codec:16} {:8} ratio {ratio:5.2}   encode {encode:5.0} MB/s   decode {decode:5.0} MB/s",
        format!("{kernel:?}")
    );
}

fn main() {
    let samples = common::raw(ROWS, COLS, 3000, 1);
    let radians = common::phase(ROWS, COLS, 0.0, 1);
    println!("chunks of {ROWS} x {COLS} synthetic samples, one core");
    for &kernel in Kernel::available() {
        let mut encoder = raw::Encoder::new();
        encoder.set_kernel(kernel);
        let mut decoder = raw::Decoder::new();
        decoder.set_kernel(kernel);
        let (mut chunk, mut back) = (Vec::new(), samples.clone());
        let bytes = size_of_val(&samples[..]);
        let encode = speed(bytes, || encoder.encode(&samples, ROWS, COLS, &mut chunk).unwrap());
        let decode = speed(bytes, || decoder.decode(&chunk, &mut back).unwrap());
        assert!(back == samples);
        line("inviCodec Raw", kernel, bytes, chunk.len(), encode, decode);

        let mut encoder = phase::Encoder::new();
        encoder.set_kernel(kernel);
        let mut decoder = phase::Decoder::new();
        decoder.set_kernel(kernel);
        let (mut chunk, mut back) = (Vec::new(), radians.clone());
        let bytes = size_of_val(&radians[..]);
        let encode = speed(bytes, || encoder.encode(&radians, ROWS, COLS, &mut chunk).unwrap());
        let decode = speed(bytes, || decoder.decode(&chunk, &mut back).unwrap());
        assert!(back.iter().zip(&radians).all(|(b, x)| *b == phase::round(*x)));
        line("inviCodec Phase", kernel, bytes, chunk.len(), encode, decode);
    }
}
