#![no_main]
//! Any bytes given to the decoders: no panic, and every kernel says the same.
//!
//! `cargo +nightly fuzz run decode fuzz/corpus/decode golden`

use invicodecs::{Codec, Error, Kernel, chunk_info, phase, raw};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(info) = chunk_info(data) else { return };
    // the samples a reader is ready to receive
    if info.samples() > 1 << 16 {
        return;
    }
    let mut results = Vec::new();
    for &kernel in Kernel::available() {
        let (result, bytes) = match info.codec {
            Codec::Raw => {
                let mut x = vec![0i16; info.samples()];
                let mut d = raw::Decoder::new();
                d.set_kernel(kernel);
                (d.decode(data, &mut x), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
            }
            Codec::Phase => {
                let mut x = vec![0f32; info.samples()];
                let mut d = phase::Decoder::new();
                d.set_kernel(kernel);
                (d.decode(data, &mut x), x.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
        };
        // The checksum comes last: the samples it refuses are decoded, and the
        // kernels must agree on them too.
        let decoded = matches!(result, Ok(_) | Err(Error::Checksum));
        results.push((result, decoded.then_some(bytes)));
    }
    assert!(results.iter().all(|r| *r == results[0]), "the kernels disagree");
});
