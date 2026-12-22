#!/usr/bin/env python3
"""Round trip of both codecs through h5py and the filter plugin.

    HDF5_PLUGIN_PATH=<folder of the plugin> python tools/h5py_roundtrip.py

Needs numpy and h5py. All signals are synthetic. Every file is read back in
another process, which never wrote with the filter.
"""

import os
import subprocess
import sys
import tempfile

import h5py
import numpy as np

# The identifier the plugin was built with.
FILTER = int(os.environ.get("INVICODECS_PLUGIN_ID", "48213"))
RAW = (1, 1)
PHASE = (1, 2)


def rounded(x):
    """What inviCodec Phase stores: multiples of 2^-13 rad, ties to even."""
    with np.errstate(invalid="ignore"):
        big = ~(np.abs(x) < 1024)  # already a multiple of 2^-13; also NaN
    return np.where(big, x, np.rint(x * np.float32(8192)) / np.float32(8192)).astype(np.float32)


def signals():
    rng = np.random.default_rng(1)
    t = np.arange(700)[:, None]
    d = np.arange(1000)[None, :]
    fringe = 3000 * np.cos(0.9 * d + 2 * np.sin(2 * np.pi * t / 160 + d / 50))
    raw = (fringe + rng.normal(0, 40, fringe.shape)).astype("<i2")
    phase = np.cumsum(rng.normal(0, 0.02, fringe.shape), axis=0) + 5 * np.sin(2 * np.pi * t / 300 + d / 90)
    phase = phase.astype("<f4")
    holes = phase.copy()
    holes[100:140, 200:260] = np.nan
    holes[3, 7] = np.inf
    holes[4, 7] = -0.0
    return {
        # name: samples, chunks, options
        "raw": (raw, (256, 1000), RAW),
        "raw, no options": (raw, (256, 1000), None),
        "raw, partial chunks": (raw, (300, 384), RAW),
        "raw, one line per chunk": (raw[:20], (1, 1000), RAW),
        "raw, three axes": (raw.reshape(7, 100, 1000), (2, 100, 500), RAW),
        "raw, one axis": (raw[:, 5], (256,), RAW),
        "raw, extremes": (rng.choice(np.array([-32768, 32767], "<i2"), (256, 200)), (256, 200), RAW),
        "phase": (phase, (256, 1000), PHASE),
        "phase, partial chunks": (phase, (300, 384), PHASE),
        "phase, drift": (phase + np.float32(40_000), (256, 1000), PHASE),
        "phase, not finite": (holes, (256, 1000), PHASE),
        "phase, three axes": (phase.reshape(7, 100, 1000), (2, 100, 500), PHASE),
    }


def check(name):
    with h5py.File(name, "r") as f:
        for key, (x, chunks, _) in signals().items():
            y = f[key][...]
            want = rounded(x) if x.dtype.kind == "f" else x
            same = (y.view(np.uint32) == want.view(np.uint32)) if x.dtype.kind == "f" else (y == want)
            assert y.dtype == x.dtype and same.all(), f"{key}: {np.count_nonzero(~same)} samples differ"
            values = f[key]._filters[str(FILTER)]
            codec, size = (2, 4) if x.dtype.kind == "f" else (1, 2)
            shape = (int(np.prod(chunks[:-1])), chunks[-1])
            assert values == (1, codec, size, codec - 1, *shape), f"{key}: options {values}"
            print(f"  {key:26} chunks {str(chunks):16} ratio {x.nbytes / f[key].id.get_storage_size():.3f}")
        empty = f["never written"][...]
        assert (empty == 7).all()


def refused(what, part, action):
    try:
        action()
    except (OSError, ValueError) as e:
        assert part in str(e), f"{what}: refused for another reason: {e}"
        print(f"  {what:44} {type(e).__name__}: {str(e)[:110]}")
        return
    raise AssertionError(f"{what}: accepted")


def refusals(folder):
    # An error, never data.
    with h5py.File(os.path.join(folder, "refusals.h5"), "w") as f:
        def create(name, dtype, options, **more):
            args = dict(shape=(64, 64), chunks=(64, 64), dtype=dtype, compression=FILTER, compression_opts=options)
            return f.create_dataset(name, **{**args, **more})

        print("refused when the dataset is created")
        refused("float32 without options", "ask for it with", lambda: create("a", "<f4", None))
        refused("float32 as inviCodec Raw", "the options are", lambda: create("b", "<f4", RAW))
        refused("int16 as inviCodec Phase", "the options are", lambda: create("c", "<i2", PHASE))
        refused("uint16", "signed integers only", lambda: create("d", "<u2", None))
        refused("int32", "the options are", lambda: create("e", "<i4", None))
        refused("float64", "the options are", lambda: create("f", "<f8", PHASE))
        refused("big-endian int16", "little-endian", lambda: create("g", ">i2", None))
        refused("unknown codec", "the options are", lambda: create("h", "<i2", (1, 9)))
        refused("newer options", "the options are", lambda: create("i", "<i2", (2, 1)))
        refused("shuffle before the codec", "first filter", lambda: create("j", "<f4", PHASE, shuffle=True))

        print("refused when a chunk is read")
        x = np.arange(64 * 64, dtype="<i2").reshape(64, 64)
        good = create("good", "<i2", RAW)
        good[...] = x
        _, chunk = good.id.read_direct_chunk((0, 0))
        other = create("other", "<f4", PHASE)
        other[...] = 1.0
        _, phase_chunk = other.id.read_direct_chunk((0, 0))
        flipped = bytearray(chunk)
        flipped[len(chunk) // 2] ^= 1
        newer = bytearray(chunk)
        newer[5] += 1
        # Here h5py shows the line of HDF5; the reason is deeper in the stack.
        failure = "filter returned failure during read"
        for name, data in {
            "bytes of another filter": x.tobytes(),
            "zeros": bytes(1000),
            "one byte": b"i",
            "a flipped bit": bytes(flipped),
            "a truncated chunk": chunk[:-1],
            "extra bytes": chunk + b"\0",
            "a chunk of the other codec": phase_chunk,
            "a newer codec version": bytes(newer),
        }.items():
            bad = create(name, "<i2", RAW)
            bad.id.write_direct_chunk((0, 0), data)
            refused(name, failure, lambda: bad[...])
        small = create("small", "<i2", RAW, chunks=(32, 64))
        small.id.write_direct_chunk((0, 0), chunk)
        refused("a chunk of another shape", failure, lambda: small[...])
        assert (good[...] == x).all()


def main():
    print(f"h5py {h5py.__version__}, HDF5 {h5py.version.hdf5_version}, filter {FILTER}")
    with tempfile.TemporaryDirectory() as folder:
        name = os.path.join(folder, "roundtrip.h5")
        with h5py.File(name, "w") as f:
            for key, (x, chunks, options) in signals().items():
                f.create_dataset(key, data=x, chunks=chunks, compression=FILTER, compression_opts=options)
            f.create_dataset(
                "never written", (512, 64), "<i2", chunks=(256, 64), compression=FILTER, fillvalue=7
            )
        print("written, then read by another process")
        subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--check", name], check=True)
        refusals(folder)
    print("OK")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check(sys.argv[2])
    else:
        main()
