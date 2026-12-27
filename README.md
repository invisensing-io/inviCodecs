# inviCodecs

Compression codecs for distributed acoustic sensing (DAS), in Rust, with an
HDF5 filter.

| Codec | Samples | Loss |
|---|---|---|
| **inviCodec Raw** | int16, as digitised | none |
| **inviCodec Phase** | float32 phase, in radians | rounding to a multiple of 2^-13 rad (error at most 0.000061 rad), nothing else |

General compressors see bytes; these codecs see an image, time by position
along the fibre, where every sample resembles its neighbours. Each chunk carries
its own predictors and tables, and is decoded without any other.

- **Exact.** inviCodec Raw gives back every bit. inviCodec Phase gives back the
  rounded samples bit for bit, with infinities, NaNs and negative zeros. Each
  chunk has a CRC-32C of the samples it decodes to.
- **The same bytes everywhere.** AVX2 is used if the processor has it, whatever
  the build options; the portable code writes and reads the same chunks.
- **Safe with any input.** A damaged or hostile chunk is an error: no panic,
  and no allocation from a size that was not checked.
- **Described.** [FORMAT.md](FORMAT.md) is enough to write another decoder.
  `golden/` has chunks to test it with.

**Status:** 0.1.0 is the first release. The format is frozen from it on: every
later version reads the files it writes.

## In Rust

The crate `invicodecs` has no dependency.

```rust
use invicodecs::{Error, chunk_info, raw};

fn main() -> Result<(), Error> {
    // 256 lines (time) of 1000 samples (position)
    let samples: Vec<i16> = (0..256_000).map(|i| (i % 1000) as i16).collect();

    let mut chunk = Vec::new();
    raw::Encoder::new().encode(&samples, 256, 1000, &mut chunk)?;

    let info = chunk_info(&chunk)?;
    let mut decoded = vec![0i16; info.samples()];
    raw::Decoder::new().decode(&chunk, &mut decoded)?;
    assert_eq!(decoded, samples);
    Ok(())
}
```

`phase::Encoder` and `phase::Decoder` do the same with `f32`. Encoders and
decoders keep their buffers: use the same one for many chunks, one per thread.

Chunks of about 256 lines and 1000 to 2000 columns are a good choice. Smaller
ones pay more for their tables; larger ones gain little.

## In HDF5: h5py, MATLAB, and other programs

`invicodecs-hdf5` is a filter plugin for HDF5 1.10 and newer.

```sh
cargo build --release -p invicodecs-hdf5
mkdir -p ~/hdf5-plugins
cp target/release/libinvicodecs_hdf5.so ~/hdf5-plugins/   # .dylib on macOS, invicodecs_hdf5.dll on Windows
export HDF5_PLUGIN_PATH=~/hdf5-plugins
```

Programs then read the files without any change. To write them with h5py:

```python
import h5py, numpy as np

with h5py.File("das.h5", "w") as f:
    # int16: lossless
    f.create_dataset("raw", data=raw, chunks=(256, 2000), compression=48213)
    # float32 phase, rounded to 2^-13 rad: the options (1, 2) ask for it
    f.create_dataset("phase", data=phase, chunks=(256, 1000),
                     compression=48213, compression_opts=(1, 2))
```

The last dimension must be the position along the fibre. The filter must be the
first of the dataset (no `shuffle`).

A Rust program that links HDF5 can register the filter itself instead:
`invicodecs_hdf5::register`.

**About the identifier.** 48213 is an interim number, not registered with The
HDF Group. An official one will replace it in new files; files written with
48213 will stay readable. A plugin library answers to a single identifier:
`INVICODECS_PLUGIN_ID=<number> cargo build ...` builds one for another number.

## Speed

`cargo run --release -p invicodecs --example speed` measures it on your machine,
with synthetic signals.

## Tests

```sh
cargo test --workspace
# every float32 through the codec: about 20 s on 16 cores
cargo test --release -p invicodecs --test rounding -- --ignored
# the plugin in HDF5 (needs h5py)
HDF5_PLUGIN_PATH=~/hdf5-plugins python tools/h5py_roundtrip.py
# needs cargo-fuzz
cargo +nightly fuzz run decode fuzz/corpus/decode golden
```

Tested on x86-64 Linux. The workflow in `.github` also covers macOS on arm64
and Windows. Only little-endian targets are supported.

## License

MIT, see [LICENSE](LICENSE). Copyright Invisensing.
