#![no_main]
//! Any samples in any shape come back exactly, whatever the predictor, and
//! every kernel writes the same chunk.
//!
//! `cargo +nightly fuzz run round_trip fuzz/corpus/round_trip golden`

use invicodecs::raw::Params;
use invicodecs::{Kernel, phase, raw};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&[codec, cols, order, radius], bytes)) = data.split_first_chunk::<4>() else { return };
    let mut chunks = Vec::new();
    if codec & 1 == 0 {
        let x: Vec<i16> = bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        let cols = (cols as usize + 1).min(x.len());
        if cols == 0 {
            return;
        }
        let rows = x.len() / cols;
        let x = &x[..rows * cols];
        let params = Params::new(order as usize % 33, (radius as usize % 10).checked_sub(1)).unwrap();
        for &kernel in Kernel::available() {
            let mut e = raw::Encoder::with_params(params);
            e.set_kernel(kernel);
            let mut chunk = Vec::new();
            e.encode(x, rows, cols, &mut chunk).unwrap();
            let mut d = raw::Decoder::new();
            d.set_kernel(kernel);
            let mut y = vec![0; x.len()];
            d.decode(&chunk, &mut y).unwrap();
            assert!(x == y);
            chunks.push(chunk);
        }
    } else {
        let x: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let cols = (cols as usize + 1).min(x.len());
        if cols == 0 {
            return;
        }
        let rows = x.len() / cols;
        let x = &x[..rows * cols];
        for &kernel in Kernel::available() {
            let mut e = phase::Encoder::new();
            e.set_kernel(kernel);
            let mut chunk = Vec::new();
            e.encode(x, rows, cols, &mut chunk).unwrap();
            let mut d = phase::Decoder::new();
            d.set_kernel(kernel);
            let mut y = vec![0.0; x.len()];
            d.decode(&chunk, &mut y).unwrap();
            assert!(x.iter().zip(&y).all(|(x, y)| phase::round(*x).to_bits() == y.to_bits()));
            chunks.push(chunk);
        }
    }
    assert!(chunks.iter().all(|c| *c == chunks[0]), "the kernels write different chunks");
});
