//! Damaged, truncated and made-up chunks: always an error, never a panic.

mod common;

use common::Random;
use common::vectors::{Samples, vectors};
use invicodecs::{Codec, Error, HEADER_LEN, Kernel, Mode, chunk_info, phase, raw};

/// The checksum as FORMAT.md defines it, bit by bit.
fn crc32c(parts: [&[u8]; 3]) -> u32 {
    let mut crc = !0u32;
    for &b in parts.into_iter().flatten() {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 == 1 { crc >> 1 ^ 0x82F6_3B78 } else { crc >> 1 };
        }
    }
    !crc
}

/// Gives a chunk the checksum that goes with its header, its body and the
/// samples it should decode to.
fn seal(chunk: &mut [u8], decoded: &[u8]) {
    let crc = crc32c([decoded, &chunk[..16], &chunk[HEADER_LEN..]]);
    chunk[16..20].copy_from_slice(&crc.to_le_bytes());
}

struct Decoders {
    raw: Vec<raw::Decoder>,
    phase: Vec<phase::Decoder>,
}

impl Decoders {
    fn new() -> Self {
        let mut decoders = Decoders { raw: Vec::new(), phase: Vec::new() };
        for &kernel in Kernel::available() {
            decoders.raw.push(raw::Decoder::new());
            decoders.raw.last_mut().unwrap().set_kernel(kernel);
            decoders.phase.push(phase::Decoder::new());
            decoders.phase.last_mut().unwrap().set_kernel(kernel);
        }
        decoders
    }

    /// Decodes with every kernel, as `samples` samples of `codec`; they must
    /// agree on the samples and on the error.
    fn decode(&mut self, codec: Codec, chunk: &[u8], samples: usize) -> Result<Vec<u8>, Error> {
        let mut results = Vec::new();
        match codec {
            Codec::Raw => {
                for d in &mut self.raw {
                    let mut x = vec![0i16; samples];
                    let r = d.decode(chunk, &mut x);
                    results.push(r.map(|_| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
                }
            }
            Codec::Phase => {
                for d in &mut self.phase {
                    let mut x = vec![0f32; samples];
                    let r = d.decode(chunk, &mut x);
                    results.push(r.map(|_| x.iter().flat_map(|v| v.to_le_bytes()).collect()));
                }
            }
        }
        let first = results.swap_remove(0);
        assert!(results.iter().all(|r| *r == first), "the kernels disagree");
        first
    }
}

/// The golden vectors: codec, chunk and decoded bytes.
fn chunks() -> Vec<(&'static str, Codec, Vec<u8>, Vec<u8>)> {
    let mut all = Vec::new();
    for v in vectors() {
        let mut chunk = Vec::new();
        let (codec, decoded) = match v.samples {
            Samples::Raw(x, params) => {
                raw::Encoder::with_params(params).encode(&x, v.rows, v.cols, &mut chunk).unwrap();
                (Codec::Raw, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
            }
            Samples::Phase(x) => {
                phase::Encoder::new().encode(&x, v.rows, v.cols, &mut chunk).unwrap();
                (Codec::Phase, x.iter().flat_map(|&v| phase::round(v).to_le_bytes()).collect())
            }
        };
        all.push((v.name, codec, chunk, decoded));
    }
    all
}

#[test]
fn the_checksum_is_the_one_of_the_format() {
    assert_eq!(crc32c([b"1234", b"56789", b""]), 0xE306_9283);
    for (name, _, mut chunk, decoded) in chunks() {
        let before = chunk.clone();
        seal(&mut chunk, &decoded);
        assert!(chunk == before, "{name}");
    }
}

#[test]
fn every_damaged_byte_is_an_error() {
    const THREADS: usize = 8;
    let chunks = chunks();
    let check = |thread: usize| {
        let mut d = Decoders::new();
        let mut r = Random::new(1 + thread as u64);
        for (name, codec, chunk, decoded) in &chunks {
            let samples = decoded.len() / codec.sample_size();
            let mut bad = chunk.clone();
            for i in (thread..chunk.len()).step_by(THREADS) {
                // one bit, then the byte replaced
                for change in [1 << r.below(8), 1 + r.below(255) as u8] {
                    bad[i] ^= change;
                    assert!(d.decode(*codec, &bad, samples).is_err(), "{name}, byte {i}");
                    bad[i] ^= change;
                }
            }
            assert!(d.decode(*codec, &bad, samples).unwrap() == *decoded);
        }
    };
    std::thread::scope(|s| {
        for thread in 0..THREADS {
            s.spawn(move || check(thread));
        }
    });
}

#[test]
fn every_truncation_and_extension_is_an_error() {
    let mut d = Decoders::new();
    for (name, codec, mut chunk, decoded) in chunks() {
        let samples = decoded.len() / codec.sample_size();
        for len in 0..chunk.len() {
            assert!(d.decode(codec, &chunk[..len], samples).is_err(), "{name}, {len} bytes");
        }
        for extra in 1..=9 {
            chunk.push(0);
            assert!(d.decode(codec, &chunk, samples).is_err(), "{name}, {extra} bytes more");
        }
        // even with a checksum that covers them
        seal(&mut chunk, &decoded);
        assert!(d.decode(codec, &chunk, samples).is_err(), "{name}");
    }
}

/// Several changes at once, in the places that steer the decoder.
#[test]
fn heavy_damage_is_an_error() {
    let mut d = Decoders::new();
    let mut r = Random::new(2);
    for (name, codec, chunk, decoded) in chunks() {
        let samples = decoded.len() / codec.sample_size();
        for round in 0..3000 {
            let mut bad = chunk.clone();
            let body = (bad.len() - HEADER_LEN) as u64;
            // half of the time, only the head of the body: sizes and tables
            let within = if round % 2 == 0 { body.min(200) } else { body };
            for _ in 0..1 + r.below(6) {
                let at = HEADER_LEN + r.below(within) as usize;
                match r.below(4) {
                    0 => bad[at] = 0,
                    1 => bad[at] = 0xFF,
                    2 => bad[at] = r.next() as u8,
                    _ => {
                        let from = HEADER_LEN + r.below(body) as usize;
                        let len = (r.below(64) as usize).min(bad.len() - at.max(from));
                        bad.copy_within(from..from + len, at);
                    }
                }
            }
            if bad != chunk {
                assert!(d.decode(codec, &bad, samples).is_err(), "{name}, round {round}");
            }
        }
    }
}

/// A valid header, then anything.
#[test]
fn made_up_bodies_are_errors() {
    let mut d = Decoders::new();
    let mut r = Random::new(3);
    for (name, codec, chunk, _) in chunks() {
        for round in 0..2000 {
            let mut bad = chunk[..HEADER_LEN].to_vec();
            let (rows, cols) = (1 + r.below(70) as u32, 1 + r.below(300) as u32);
            bad[8..12].copy_from_slice(&rows.to_le_bytes());
            bad[12..16].copy_from_slice(&cols.to_le_bytes());
            let len = r.below(3000);
            let mask = [0xFF, 0x0F, 0x03, 0x00][r.below(4) as usize];
            bad.extend((0..len).map(|_| r.next() as u8 & mask));
            let samples = (rows * cols) as usize;
            assert!(d.decode(codec, &bad, samples).is_err(), "{name}, round {round}");
        }
    }
}

#[test]
fn versions() {
    let mut d = Decoders::new();
    for (name, codec, chunk, decoded) in chunks() {
        let samples = decoded.len() / codec.sample_size();
        let mut with = |at: usize, v: u8| {
            let mut c = chunk.clone();
            c[at] = v;
            seal(&mut c, &decoded);
            (d.decode(codec, &c, samples), chunk_info(&c))
        };
        // a newer encoder of the same major version: read
        let (r, info) = with(6, 9);
        assert!(r.unwrap() == decoded, "{name}");
        let major = codec.version().major;
        assert_eq!(info.unwrap().version.to_string(), format!("{major}.9"));
        // another major version, a newer codec or format: refused, and said so
        for v in [2, 3, 255] {
            let v = if v == major { 1 } else { v };
            let (r, info) = with(5, v);
            assert!(matches!(r, Err(Error::UnsupportedVersion(c, w)) if c == codec && w.major == v));
            assert_eq!(r.err(), info.err());
            let v = v.max(2);
            assert_eq!(with(3, v).0, Err(Error::UnsupportedFormat(v)));
        }
        for v in [0, 3, 255] {
            assert_eq!(with(4, v).0, Err(Error::UnsupportedCodec(v)));
        }
        // numbers no version uses
        assert!(matches!(with(5, 0).0, Err(Error::Corrupt(_))));
        assert_eq!(with(3, 0).0, Err(Error::NotAChunk));
        for at in 0..3 {
            assert_eq!(with(at, b'x').0, Err(Error::NotAChunk));
        }
    }
}

#[test]
fn headers() {
    for (name, codec, chunk, decoded) in chunks() {
        let info = chunk_info(&chunk).unwrap();
        for v in 0..=255u8 {
            let mut c = chunk.clone();
            c[7] = v;
            let mode = match (codec, v & 15, v >> 4) {
                (Codec::Raw, 0, _) | (Codec::Phase, 0, 0..=1) => Mode::Predictive,
                (Codec::Phase, 1, 0..=1) => Mode::Rebased,
                (_, 2, 0) => Mode::Stored,
                // stored samples have no parameter
                (_, 2, _) => {
                    assert!(matches!(chunk_info(&c), Err(Error::Corrupt(_))), "{name}, mode byte {v}");
                    continue;
                }
                // of a later version, maybe: refused, and said so
                _ => {
                    seal(&mut c, &decoded);
                    assert_eq!(chunk_info(&c), Err(Error::UnsupportedMode(codec, v)), "{name}");
                    assert_eq!(
                        Decoders::new().decode(codec, &c, info.samples()),
                        Err(Error::UnsupportedMode(codec, v))
                    );
                    continue;
                }
            };
            let read = chunk_info(&c).unwrap();
            let parameter = if codec == Codec::Raw { read.shift } else { read.extrapolation as u8 };
            assert_eq!((read.mode, parameter), (mode, v >> 4));
            // The body does not go with another mode or parameter, except for
            // samples that are all zero, which stay so, and for the first line,
            // which does not depend on the extrapolation.
            seal(&mut c, &decoded);
            let r = Decoders::new().decode(codec, &c, info.samples());
            let same = v == chunk[7]
                || (mode == info.mode
                    && (decoded.iter().all(|&b| b == 0) || (codec == Codec::Phase && info.rows == 1)));
            assert_eq!(r.is_ok(), same, "{name}, mode byte {v}");
            assert!(r.is_err() || r.unwrap() == decoded);
        }
        for (rows, cols) in [(0, 5), (5, 0), (u32::MAX, u32::MAX), (1 << 14, (1 << 14) + 1), (1 << 16, 1 << 16)] {
            let mut c = chunk.clone();
            c[8..12].copy_from_slice(&rows.to_le_bytes());
            c[12..16].copy_from_slice(&cols.to_le_bytes());
            assert!(matches!(chunk_info(&c), Err(Error::Corrupt(_))), "{rows} x {cols}");
        }
    }
}

/// A chunk that claims a large shape does not make the decoder allocate: the
/// reader must first offer as many samples.
#[test]
fn sizes_are_checked_before_anything_else() {
    for (_, codec, mut chunk, _) in chunks() {
        chunk[8..12].copy_from_slice(&(1u32 << 14).to_le_bytes());
        chunk[12..16].copy_from_slice(&(1u32 << 14).to_le_bytes());
        let r = Decoders::new().decode(codec, &chunk, 100);
        assert_eq!(r, Err(Error::Size { found: 1 << 28, expected: 100 }));
    }
}
