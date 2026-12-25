//! The chunks of `golden/`: written byte for byte the same by this version,
//! and read by every later one.
//!
//! For each vector, `<name>.ivc` is the chunk, and `<name>.i16` or
//! `<name>.f32` the decoded samples (little-endian). The input is synthetic,
//! made by `tests/common`. After a change of an encoder that is meant (a new
//! minor or major version of the codec), `INVICODECS_WRITE_GOLDEN=1` writes
//! the files again; the former ones then stay, renamed, for the decoder.

mod common;

use common::crafted::crafted;
use common::vectors::{Samples, vectors};
use invicodecs::{Codec, Extrapolation, HEADER_LEN, Kernel, Mode, chunk_info, phase, raw};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../golden")
}

fn check(file: &str, bytes: &[u8]) {
    let path = folder().join(file);
    if std::env::var_os("INVICODECS_WRITE_GOLDEN").is_some() {
        std::fs::write(&path, bytes).unwrap();
    }
    let expected = std::fs::read(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert!(expected == bytes, "{file}: other bytes than the golden file");
}

#[test]
fn the_encoders_write_the_golden_chunks() {
    let mut modes = BTreeSet::new();
    for v in vectors() {
        for &kernel in Kernel::available() {
            let mut chunk = Vec::new();
            let (extension, decoded) = match &v.samples {
                Samples::Raw(x, params) => {
                    let mut encoder = raw::Encoder::with_params(*params);
                    encoder.set_kernel(kernel);
                    encoder.encode(x, v.rows, v.cols, &mut chunk).unwrap();
                    ("i16", x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                }
                Samples::Phase(x) => {
                    let mut encoder = phase::Encoder::new();
                    encoder.set_kernel(kernel);
                    encoder.encode(x, v.rows, v.cols, &mut chunk).unwrap();
                    ("f32", x.iter().flat_map(|&v| phase::round(v).to_le_bytes()).collect())
                }
            };
            check(&format!("{}.ivc", v.name), &chunk);
            check(&format!("{}.{extension}", v.name), &decoded);
            let info = chunk_info(&chunk).unwrap();
            modes.insert(format!("{:?} {:?}", info.codec, info.mode));
            if info.codec == Codec::Phase {
                modes.insert(format!("{:?}", info.extrapolation));
            }
            let expected = match v.name {
                "phase-hold" => Extrapolation::Hold,
                "phase-zero" | "phase-zero-rebased" => Extrapolation::Zero,
                _ => info.extrapolation,
            };
            assert_eq!(info.extrapolation, expected, "{}", v.name);
            assert_eq!(info.mode == Mode::Stored, v.name.ends_with("-stored"), "{}", v.name);
            assert_eq!(info.mode == Mode::Rebased, v.name.contains("-rebased"), "{}", v.name);
            assert_eq!(
                info.shift != 0,
                ["raw-constant", "raw-zeros"].contains(&v.name) || v.name.ends_with("-low-bits-zero"),
                "{}",
                v.name
            );
            // the period of the steady columns, in the body
            if info.codec == Codec::Raw && info.mode == Mode::Predictive {
                let period = match v.name {
                    "raw-steady" | "raw-steady-low-bits-zero" => 1,
                    "raw-steady-1-in-2" => 2,
                    "raw-steady-1-in-4" => 4,
                    _ => 0,
                };
                assert_eq!(chunk[HEADER_LEN + 4], period, "{}", v.name);
            }
        }
    }
    assert_eq!(modes.len(), 7, "{modes:?}");
}

/// The chunks that no encoder writes: see `common/crafted.rs`.
#[test]
fn the_golden_chunks_made_by_hand_overflow_everywhere() {
    for c in crafted() {
        for (event, count) in &c.events {
            assert!(*count > 0, "{}: no overflow or clamp of the {event}", c.name);
        }
        check(&format!("{}.ivc", c.name), &c.chunk);
        let extension = if c.name.starts_with("raw") { "i16" } else { "f32" };
        check(&format!("{}.{extension}", c.name), &c.decoded);
    }
}

/// Every chunk of the folder, whichever version wrote it.
#[test]
fn the_decoders_read_every_golden_chunk() {
    let mut chunks = 0;
    for entry in std::fs::read_dir(folder()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "ivc") {
            continue;
        }
        chunks += 1;
        let chunk = std::fs::read(&path).unwrap();
        let info = chunk_info(&chunk).unwrap();
        for &kernel in Kernel::available() {
            let (extension, decoded) = match info.codec {
                Codec::Raw => {
                    let mut x = vec![0i16; info.samples()];
                    let mut decoder = raw::Decoder::new();
                    decoder.set_kernel(kernel);
                    decoder.decode(&chunk, &mut x).unwrap();
                    ("i16", x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                }
                Codec::Phase => {
                    let mut x = vec![0f32; info.samples()];
                    let mut decoder = phase::Decoder::new();
                    decoder.set_kernel(kernel);
                    decoder.decode(&chunk, &mut x).unwrap();
                    ("f32", x.iter().flat_map(|v| v.to_le_bytes()).collect())
                }
            };
            let expected = std::fs::read(path.with_extension(extension)).unwrap();
            assert!(decoded == expected, "{}, {kernel:?}", path.display());
        }
    }
    assert!(chunks >= vectors().len() + crafted().len());
}
