//! The rounding of inviCodec Phase, on every float32 there is.

use invicodecs::phase::{Decoder, Encoder, round};
use invicodecs::{Kernel, Mode};

/// The rounding as FORMAT.md defines it, in exact arithmetic: a float32 times
/// 8192 is exact in float64, and so is the quotient.
fn reference(x: f32) -> f32 {
    if x.is_finite() { ((x as f64 * 8192.0).round_ties_even() / 8192.0) as f32 } else { x }
}

/// Calls `f` with every block of 2^20 consecutive bit patterns, on all cores.
fn every_float<S>(start: impl Fn() -> S + Sync, f: impl Fn(&mut S, u32) + Sync) {
    let next = std::sync::atomic::AtomicU32::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut state = start();
                loop {
                    let block = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if block >= 4096 {
                        return;
                    }
                    f(&mut state, block << 20);
                }
            });
        }
    });
}

#[test]
fn every_float_is_rounded_as_the_reference() {
    every_float(
        || (),
        |_, first| {
            for bits in first..=first + 0xF_FFFF {
                let x = f32::from_bits(bits);
                let (r, e) = (round(x), reference(x));
                assert!(r.to_bits() == e.to_bits(), "{x:e} ({bits:#010x}): {r:e} for {e:e}");
                if x.is_finite() {
                    assert!((r as f64 - x as f64).abs() <= 1.0 / 16384.0);
                }
            }
        },
    );
}

/// 32 GB through each kernel: about 20 s on 16 cores, so not by default.
/// `cargo test --release -p invicodecs --test rounding -- --ignored`
#[test]
#[ignore = "long"]
fn every_float_comes_back_rounded_from_the_codec() {
    let modes = std::sync::Mutex::new([0u32; 3]);
    let start = || {
        let codecs = |&kernel: &Kernel| {
            let mut codecs = (Encoder::new(), Decoder::new());
            codecs.0.set_kernel(kernel);
            codecs.1.set_kernel(kernel);
            codecs
        };
        let codecs: Vec<_> = Kernel::available().iter().map(codecs).collect();
        (codecs, Vec::new(), vec![0f32; 1 << 20], Vec::new())
    };
    every_float(start, |(codecs, x, y, chunk), first| {
        x.clear();
        x.extend((first..=first + 0xF_FFFF).map(f32::from_bits));
        for (encoder, decoder) in codecs {
            let info = encoder.encode(x, 1024, 1024, chunk).unwrap();
            decoder.decode(chunk, y).unwrap();
            for (x, y) in x.iter().zip(&*y) {
                assert!(reference(*x).to_bits() == y.to_bits(), "{x:e} gives {y:e}");
            }
            modes.lock().unwrap()[info.mode as usize] += 1;
        }
    });
    let modes = modes.into_inner().unwrap();
    println!("predictive, rebased, stored chunks: {modes:?}");
    assert_eq!(modes.iter().sum::<u32>() as usize, 4096 * Kernel::available().len());
    assert!(modes[Mode::Predictive as usize] > 0 && modes[Mode::Rebased as usize] > 0);
}
