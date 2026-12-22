//! The filter called as HDF5 calls it, without HDF5: memory then comes from
//! the C library. `tools/h5py_roundtrip.py` covers the plugin in HDF5.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(data: *mut c_void);
}

/// Runs the filter; `None` if it fails, which must leave the buffer alone.
fn call(flags: c_uint, values: &[c_uint], input: &[u8]) -> Option<Vec<u8>> {
    // SAFETY: a buffer of malloc, as the filter expects without HDF5, freed
    // once whatever pointer the filter leaves.
    unsafe {
        let given = malloc(input.len().max(1));
        given.cast::<u8>().copy_from_nonoverlapping(input.as_ptr(), input.len());
        let (mut buffer, mut capacity) = (given, input.len());
        let len = filter(flags, values.len(), values.as_ptr(), input.len(), &mut capacity, &mut buffer);
        let result = if len == 0 {
            assert_eq!((buffer, capacity), (given, input.len()), "a failure keeps the buffer");
            assert_eq!(std::slice::from_raw_parts(buffer.cast::<u8>(), input.len()), input);
            None
        } else {
            assert_eq!(capacity, len);
            Some(std::slice::from_raw_parts(buffer.cast::<u8>(), len).to_vec())
        };
        free(buffer);
        result
    }
}

fn ramp(rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols).flat_map(|i| ((i % 977) as i16 * 13 - 6000).to_le_bytes()).collect()
}

fn slope(rows: usize, cols: usize) -> Vec<u8> {
    // multiples of 2^-13: kept as they are
    (0..rows * cols).flat_map(|i| ((i % 977) as f32 / 1024.0 - 0.25).to_le_bytes()).collect()
}

#[test]
fn both_codecs_there_and_back() {
    for (rows, cols) in [(1, 1), (64, 100), (256, 1024)] {
        for (codec, data) in [(Codec::Raw, ramp(rows, cols)), (Codec::Phase, slope(rows, cols))] {
            let values = options(codec, rows, cols).unwrap();
            let chunk = call(0, &values, &data).unwrap();
            assert_eq!(chunk_info(&chunk).unwrap().codec, codec);
            assert_eq!(call(FLAG_REVERSE, &values, &chunk).unwrap(), data);
            // flags of HDF5 other than the direction change nothing
            assert_eq!(call(FLAG_REVERSE | 1, &values, &chunk).unwrap(), data);
        }
    }
}

#[test]
fn bytes_that_are_not_ours_never_become_data() {
    let values = options(Codec::Raw, 64, 100).unwrap();
    let data = ramp(64, 100);
    let chunk = call(0, &values, &data).unwrap();
    for bad in [&data[..], &[0; 4096], b"i", b"iVC", &chunk[..19], &chunk[..chunk.len() - 1]] {
        assert_eq!(call(FLAG_REVERSE, &values, bad), None);
    }
    for i in 0..chunk.len() {
        let mut bad = chunk.clone();
        bad[i] ^= 0x40;
        assert_eq!(call(FLAG_REVERSE, &values, &bad), None, "byte {i}");
    }
}

#[test]
fn a_chunk_must_agree_with_its_dataset() {
    let chunk = call(0, &options(Codec::Raw, 64, 100).unwrap(), &ramp(64, 100)).unwrap();
    for (codec, rows, cols) in
        [(Codec::Raw, 100, 64), (Codec::Raw, 64, 99), (Codec::Raw, 16384, 16384), (Codec::Phase, 64, 100)]
    {
        assert_eq!(call(FLAG_REVERSE, &options(codec, rows, cols).unwrap(), &chunk), None);
    }
}

#[test]
fn options_are_checked() {
    let good = options(Codec::Raw, 64, 100).unwrap();
    assert_eq!(good, [1, 1, 2, 0, 64, 100]);
    assert_eq!(options(Codec::Phase, 256, 1024), Some([1, 2, 4, 1, 256, 1024]));
    assert_eq!(options(Codec::Raw, 0, 100), None);
    assert_eq!(options(Codec::Raw, 1 << 15, 1 << 14), None);
    assert_eq!(options(Codec::Raw, usize::MAX, 2), None);
    let data = ramp(64, 100);
    assert!(call(0, &good, &data).is_some());
    for (i, v) in [(0, 0), (0, 2), (1, 0), (1, 3), (1, 257), (2, 4), (3, 1), (4, 0), (4, u32::MAX), (5, 99)] {
        let mut bad = good;
        bad[i] = v;
        assert_eq!(call(0, &bad, &data), None, "option {i} = {v}");
    }
    for n in 0..OPTIONS {
        assert_eq!(call(0, &good[..n], &data), None, "{n} options");
    }
    assert_eq!(call(0, &good, &data[..data.len() - 1]), None);
    assert_eq!(call(0, &good, &[]), None);
}

#[test]
fn several_threads_at_once() {
    let data = ramp(64, 1000);
    let values = options(Codec::Raw, 64, 1000).unwrap();
    std::thread::scope(|s| {
        for _ in 0..24 {
            s.spawn(|| {
                for _ in 0..10 {
                    let chunk = call(0, &values, &data).unwrap();
                    assert!(call(FLAG_REVERSE, &values, &chunk).unwrap() == data);
                }
            });
        }
    });
    assert!(IDLE.lock().unwrap().len() <= KEEP_CODECS);
}

#[test]
fn registration_covers_every_identifier() {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn h5z_register(class: *const c_void) -> c_int {
        // SAFETY: `register` gives a class.
        let class = unsafe { &*class.cast::<FilterClass>() };
        assert_eq!(class.id, FILTER_IDS[SEEN.fetch_add(1, Ordering::Relaxed)]);
        assert_eq!((class.version, class.encoder_present, class.decoder_present), (1, 1, 1));
        0
    }
    unsafe extern "C" fn refuses(_: *const c_void) -> c_int {
        -1
    }
    // SAFETY: functions of the type of `H5Zregister`.
    unsafe {
        assert!(register(h5z_register));
        assert!(!register(refuses));
    }
    assert_eq!(SEEN.load(Ordering::Relaxed), FILTER_IDS.len());
    assert!(FILTER_IDS.contains(&FILTER_ID) && FILTER_IDS.contains(&48213));
}

#[test]
fn identifier_of_the_plugin() {
    assert_eq!(parse_id("48213"), 48213);
    assert_eq!(parse_id("256"), 256);
    for bad in ["", "255", "65536", "4294967552", "12x", "-300"] {
        assert!(catch_unwind(|| parse_id(bad)).is_err(), "{bad}");
    }
}

#[test]
fn a_program_without_hdf5_gets_an_error() {
    // SAFETY: the function handles any numbers.
    assert_eq!(unsafe { set_local(1, 2, 3) }, -1);
    // SAFETY: finds nothing.
    assert!(!unsafe { resolve_with(|_| std::ptr::null()) });
}
