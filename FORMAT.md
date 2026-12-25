# inviCodecs chunk format, version 1

This document describes the bytes of a chunk completely: a decoder can be
written from it alone. The chunks in `golden/`, each with its decoded samples,
are there to check one. No encoder would write those named `overflow`: their
integers go past every width where this document says that a value wraps.

Two codecs share the format:

| Codec | Samples | Loss |
|---|---|---|
| **inviCodec Raw** (codec 1), version 2.0 | int16 | none |
| **inviCodec Phase** (codec 2), version 2.0 | float32 phase in radians | rounding to a multiple of 2^-13 rad, nothing else |

Contents:

1. [Conventions](#1-conventions)
2. [Chunk](#2-chunk): header, checksum
3. [Versions](#3-versions): how they evolve, what a decoder does with a newer one
4. [Stored body](#4-stored-body)
5. [inviCodec Raw, version 2](#5-invicodec-raw-version-2)
6. [inviCodec Phase, version 2](#6-invicodec-phase-version-2)
7. [Inside HDF5](#7-inside-hdf5)
8. [Notes for encoders](#8-notes-for-encoders)

## 1. Conventions

A chunk holds a rectangle of samples: `rows` lines of `cols` samples. A line is
one instant, a column one position along the fibre. `x[t][d]` is the sample of
line `t` and column `d`, both counted from 0. The *decoded bytes* are the
samples line after line, `x[0][0], x[0][1]...`, little-endian.

- All numbers are little-endian. `u8`, `u16`, `u32` are unsigned integers,
  `i16`, `i32` two's complement, `f32` IEEE 754 binary32.
- `a / b` between integers rounds down; `ceil(a / b)` rounds up.
- `v >> s` on a signed number is the arithmetic shift (it rounds down).
- *wrapping* arithmetic keeps the low 32 bits (or as many as stated) of the
  result, read as a signed number.
- `clamp(v, low, high)` is the nearest number to `v` between `low` and `high`.
- `bitlen(u)` is the number of bits of `u`: 0 for 0, else
  `floor(log2(u)) + 1`.
- **Zig-zag**: a signed number `r` is written as the unsigned number `2 r` if
  `r >= 0`, `-2 r - 1` otherwise. Back: `(u >> 1) xor -(u and 1)`.
- **varint** (unsigned LEB128): groups of 7 bits, least significant first, one
  per byte; the top bit of a byte is 1 if another byte follows. At most 64
  bits: 10 bytes, the tenth being 0 or 1.
- **Bit stream**: bits fill each byte from its least significant bit. A field
  of `n` bits is written least significant bit first. The bits left in the
  last byte are 0.

A decoder must check everything it reads. A chunk that breaks a rule of this
document is corrupt: the decoder reports an error, and gives no samples. In
particular, it never reads past the end of the chunk or of a bit stream, and
never allocates memory for a size it has not checked.

Some things no encoder does are harmless, and a decoder need not look for them:
a varint longer than necessary, a code length of 0 at the ends of a table
(`first`, `last`), a residual other than 0 where a pair has no second column, an
exception that repeats what the integer gives, a stored or exact phase sample
that is not rounded. A decoder may refuse them or not; either way the checksum
tells whether the samples are the ones the encoder meant.

## 2. Chunk

A chunk is a header of 20 bytes, then the body, up to the end of the chunk.
The length of the chunk itself is not written: the container knows it.

| Bytes | Field | Value |
|---|---|---|
| 0-2 | magic | `69 56 43` (`iVC`) |
| 3 | format version | 1 |
| 4 | codec | 1 = inviCodec Raw, 2 = inviCodec Phase |
| 5 | codec version, major | 1 or more |
| 6 | codec version, minor | |
| 7 | mode (bits 0-3) and its parameter (bits 4-7) | see below |
| 8-11 | `rows`, u32 | |
| 12-15 | `cols`, u32 | |
| 16-19 | checksum, u32 | see below |

`rows` and `cols` are 1 or more, and `rows * cols` is at most 2^28. A chunk of a
few dozen bytes may well declare 2^28 samples: a decoder compares `rows` and
`cols` with the shape its caller expects before it allocates anything.

The fields are checked in the order of the table: a chunk of a newer version or
of an unknown codec is reported as such, whatever its mode.

**Mode:**

| Codec | Mode | Name | Parameter | Body |
|---|---|---|---|---|
| Raw | 0 | predictive | low bits left out, 0 to 15 | section 5 |
| Phase | 0 | predictive | extrapolation, 0 or 1 | section 6 |
| Phase | 1 | rebased | extrapolation, 0 or 1 | section 6 |
| both | 2 | stored | 0 | section 4 |

The *extrapolation* is what the prediction starts from (section 6.5): 0 =
*hold*, 1 = *zero*.

A later version of a codec may add modes and extrapolations. A decoder that
meets a combination of codec, mode and parameter which is not in this table
refuses the chunk, and says that a newer version wrote it. The only exception is
a stored chunk whose parameter is not 0: it is corrupt.

**Checksum:** CRC-32C (Castagnoli: polynomial 0x1EDC6F41, reflected 0x82F63B78,
initial value and final XOR 0xFFFFFFFF; the CRC-32C of the ASCII digits
`123456789` is 0xE3069283) of these bytes, in this order:

1. the decoded bytes (`rows * cols` samples of 2 or 4 bytes);
2. bytes 0 to 15 of the header;
3. the body.

It covers what the chunk decodes to as well as the chunk itself: a decoder
that finds the right checksum has produced the samples the encoder meant. A
decoder must compute it and refuse a chunk that does not match.

## 3. Versions

Three numbers may change, each for its own reason.

**Format version** (byte 3): the layout of the header. Bytes 0 to 3 keep their
meaning in every version; the rest may change. A decoder that meets a format
version it does not know reports that the chunk comes from a newer version, and
reads nothing more.

**Codec** (byte 4): a new codec gets a new number. A decoder that does not know
it says so.

**Codec version** (bytes 5 and 6): each codec has its own, and every chunk
says which version of the codec wrote it.

- The **major** number changes when the bytes get another meaning. A decoder
  refuses a major number greater than the ones it knows, and says that the chunk
  was written by a newer version. It goes on reading every older one that was
  released: a file does not expire. Major number 0 is corrupt. Version 1 of both
  codecs was never released; nothing has to read it.
- The **minor** number changes when the encoder writes different bytes and the
  existing ones keep their meaning: a better choice of the predictors, or a new
  mode or extrapolation (byte 7). A decoder must accept any minor number. It
  reads every chunk whose mode and parameter it knows, and refuses the others as
  section 2 says. The number is there to know, later, which encoder wrote a
  file.
- A change that alters neither the bytes nor their meaning (speed, a bug that
  did not affect the chunks) changes neither number. It is in the version of the
  library, which chunks do not record.

`CHANGELOG.md` lists the versions of each codec. The format is final from the
first tagged release of the library on; chunks written before it may not be
readable later.

## 4. Stored body

The body is the decoded bytes, `rows * cols` samples, and nothing else. An
encoder uses this mode when the other ones do not make the chunk smaller.

For inviCodec Phase, the samples are the *rounded* ones (section 6.1).

## 5. inviCodec Raw, version 2

Each sample is predicted from its neighbours; the residuals are coded with
static Huffman codes, in 32 bit streams.

### 5.1 Lines, bands, segments, strips

- **Values.** With `L` the number of low bits left out (byte 7, bits 4-7), the
  codec works on the values `v[t][d] = x[t][d] >> L`. The encoder left out only
  bits that were 0 in all samples. The decoder returns `x = v << L`, keeping 16
  bits.
- **Bands.** The lines form 16 bands. With `q = rows / 16` and
  `r = rows mod 16`, band `b` starts at line `b q + min(b, r)` (band 16 would
  start at `rows`). With less than 16 lines, the last bands are empty. The first
  line of each band is predicted without the line before, so that a decoder can
  rebuild the 16 bands side by side.
- **Segments.** `S` consecutive columns share their predictors: segment `s`
  covers the columns `s S` to `min((s + 1) S, cols) - 1`. There are
  `ceil(cols / S)` segments.
- **Steady columns.** A chunk may have a period `G`: 1, 2 or 4. The columns
  `F`, `F + G`, `F + 2 G`..., with `F < G`, are then *steady*: their two low bits
  hardly change from one to the next, and are coded apart. `G = 0` means that
  there are none; `F` is then 0.
- **Strips.** For the entropy coder, the columns form 32 strips. Without steady
  columns, strip `i` starts at the column `i cols / 32` (rounded down). With
  them, every strip but the first starts at a steady column: with `o = 0` if
  `F = 0`, else `o = G - F`, and `n = (cols + o) / G` (rounded down), which must
  be 32 or more, strip `i` starts at the column `G (i n / 32) - o`, or 0 for
  `i = 0`. A strip ends where the next one starts, and the last one with the
  line. With less than 32 columns, some strips are empty. `W` is the number of
  columns of the last strip, which no other exceeds.

This mode requires `rows * 32 * W <= 2^28`; a chunk of another shape is stored.

### 5.2 Body

| Field | Type | Value |
|---|---|---|
| `P` | u8 | columns before the sample used by the predictors, 0 to 32 |
| `J1` | u8 | 0 to 9. 0: the predictors do not use the line before; else `J = J1 - 1` (0 to 8) |
| `S` | u16 | columns of a segment, 1 or more |
| `G + F` | u8 | steady columns: 0 for none; `G` is the largest power of two in the byte, `F` the rest. 8 or more is an error |
| predictors | | for each segment: a *start* predictor, then, if `J1` is not 0, a *full* predictor |
| `N` | u8 | residuals per symbol: 1, or 2 if `G = 0` (section 5.4) |
| codes | | section 5.4 |
| 32 streams | | section 5.5 |

Nothing follows the last stream.

A predictor is:

| Field | Type | |
|---|---|---|
| `shift` | u8 | 0 to 14 |
| `bias` | i32 | |
| `a[1]` to `a[P]` | i16 each | coefficients of the columns `d - 1`, `d - 2`, ... `d - P` |
| `b[-J]` to `b[J]` | i16 each | full predictors only: coefficients of the columns `d - J` to `d + J` of the line before |

### 5.3 Prediction

Let `low = -32768 >> L` and `high = 32767 >> L`. The value of line `t`, column
`d` is

    v[t][d] = prediction + residual        (wrapping, 16 bits)

where the residual comes from section 5.5. The wrap is on 16 bits whatever `L`,
and the result is not clamped. The prediction is:

- **in the first `P` columns** (`d < P`): `v[t][d-1]` if `d > 0`; for `d = 0`,
  `v[t-1][0]`, or 0 if `t` is the first line of a band;
- **elsewhere**, with the predictor of the segment of column `d` (the *start*
  one if `t` is the first line of a band or if `J1` is 0, the *full* one
  otherwise):

      sum = bias + a[1] v[t][d-1] + ... + a[P] v[t][d-P]
                 + b[-J] v[t-1][d-J] + ... + b[J] v[t-1][d+J]     (wrapping, 32 bits)
      prediction = clamp(sum >> shift, low, high)

  The second line of the sum is for the full predictor only. A column outside
  the line (`d + J >= cols`, or `d - J < 0`) counts as 0.

**In a steady column**, the residual says in turn how the two low bits differ
from the expected ones, and how many steps of 4 there are from the prediction to
the value. The entropy coder gives a number `u` below 2^16 (section 5.4), and

    expected = (v[t][d-G] and 1) + (v[t-1][d] and 2)
    low      = expected xor (u mod 4)                       (0 to 3)
    nearest  = the number among prediction - 1 to prediction + 2 whose two low bits are low
    v[t][d]  = nearest + 4 * unzigzag(u / 4)                (wrapping, 16 bits)

`v[t][d-G]` counts as 0 if `d < G`, and `v[t-1][d]` on the first line of a
band. The prediction is the same as for the other columns. As a negative number
`x` has the low bits of `x mod 2^16`, `nearest` is `y - ((y - low) and 3)` with
`y = prediction + 2`.

### 5.4 Symbols and codes

The zig-zagged residual `u` is taken modulo 2^16, like the samples: the residual
is a signed 16-bit number, and `u` is below 2^16. It is a *class* and raw bits.

**One residual per symbol** (`N = 1`). The symbol is the class:

- `u < 16`: the class is `u`, without raw bits;
- otherwise, with `s = bitlen(u)` (5 to 16), the class is
  `16 + 4 (s - 5) + (bits s - 2 and s - 3 of u, as a number from 0 to 3)`,
  followed by the `s - 3` low bits of `u`.

There are 64 classes. A class `k >= 16` thus has `n = (k - 16) / 4 + 2` raw bits
`w`, and stands for `u = ((4 + (k mod 4)) << n) + w`.

In a steady column, the symbol is `4 k + (u mod 4)`, where `k` is the class of
`u / 4` (rounded down); the raw bits are those of `u / 4`. There are 224 symbols.

**Two residuals per symbol** (`N = 2`), for residuals so small that a code of a
whole number of bits for each would waste some. In each strip, the columns go by
two: columns `2 i` and `2 i + 1` of the strip make a pair. If the strip has an
odd number of columns, the second residual of the last pair is 0 and stands for
no sample. The classes are coarser:

| Class | `u` | Raw bits |
|---|---|---|
| 0 to 7 | the class | none |
| 8 to 13 | `((2 + (k and 1)) << n) + w` (8 to 63) | `n = k / 2 - 2` (2 to 4) |
| 14 | `64 + w` | 6 |
| 15 | `w` | 16 |

The symbol of a pair is `16 k1 + k2`, with `k1` the class of the first residual
and `k2` that of the second: there are 256 symbols. The raw bits of the first
residual come before those of the second.

**Contexts, `N = 1`.** The code of a symbol is chosen by its *context*: how large
the residuals have been lately in its column and in the two next to it. The
*level* `y` of a residual is its size to half an octave: `y = u` if `u < 2`, else
`2 (bitlen(u) - 1) + (the bit under the leading one)`, 31 at most. With `A` the
running average of the levels of a column, in integers:

    A[-1][d] = 0
    A[0][d]  = 16 y[0][d]
    A[t][d]  = A[t-1][d] - (A[t-1][d] >> 3) + 2 y[t][d]
    context  = (A[t-1][d-1] + 2 A[t-1][d] + A[t-1][d+1]) >> 6        (0 to 31)

where a column next to `d` that is not in the strip of `d` is replaced by `d`
itself. The lines are those of the chunk: bands do not matter here. In a steady
column, `u` is the whole number, its two low bits included. As the contexts of a
line come from the lines before, a decoder knows them all before it reads the
line.

**Contexts, `N = 2`.** The context is the sum of the bit lengths of residuals
already decoded. For the pair of the columns `d` and `d + 1` of line `t`:

    context = bitlen(u[t-1][d]) + bitlen(u[t-1][d+1]) + bitlen(u[t][d-1])            (0 to 48)

- on line 0, `bitlen(u[t-1][...])` counts as 0;
- in the first column of a strip, `bitlen(u[t][d-1])` is replaced by
  `bitlen(u[t-1][d])`;
- where a pair has no second column, `bitlen(u[t-1][d+1])` counts as 0.

The codes are written as described in section 6.6:

| Codes | Contexts | Symbols | Bits of a symbol (`q`) |
|---|---|---|---|
| `N = 1`, columns that are not steady; absent if `G = 1` | 32 | 64 | 6 |
| `N = 1`, steady columns; absent if `G = 0` | 32 | 224 | 8 |
| `N = 2` | 49 | 256 | 8 |

Where both of the first two are there, they come in this order, each with its
number of codes and its own bit stream.

### 5.5 Streams

One stream per strip:

| Field | Type | |
|---|---|---|
| width | 6 bits | `w`, 0 to 32 |
| lengths | 32 x `w` bits | bytes of each stream |
| | | zero bits up to the end of the byte |
| streams | 32 bit streams | one after the other |

The stream of a strip holds its symbols, line after line, column after column
(pair after pair): for each, its code, then its raw bits. A symbol takes at most
24 bits if `N = 1`, and 43 if `N = 2`. A strip without columns has a stream of 0
bytes.

Each stream ends with its last symbol: less than 8 bits remain, all 0. A decoder
must check it. The streams are independent of each other.

## 6. inviCodec Phase, version 2

The samples are rounded to integer multiples of 2^-13 rad; the integers are
predicted, and the residuals get Huffman codes.

### 6.1 Rounding

This is the only loss of the codec. The rounded sample is

    round(x) = 2^-13 * nearest integer to (2^13 x), ties to even

It is computed exactly: the result is a float32 for every float32 `x`. In
particular:

- the error is at most 2^-14 rad (0.000061 rad);
- if `|x| >= 1024`, `x` is a multiple of 2^-13 already, and `round(x) = x`;
- the sign of a zero is kept: `round(-0.00001) = -0.0`;
- infinities and NaNs do not change, down to the last bit of a NaN.

The decoded samples are `round(x)`, bit for bit.

### 6.2 Body

| Field | Type | Value |
|---|---|---|
| bases | | rebased mode only: section 6.3 |
| `c[0]` to `c[10]` | f32 each | coefficients, from -16 to 16 included; a NaN is corrupt |
| exceptions | | section 6.4 |
| codes | | section 6.6 |
| 32 streams | | section 6.7 |

Nothing follows the last stream.

The body gives an integer `k[t][d]` for every sample. In the predictive mode,
the sample is `k * 2^-13`. An encoder only uses it where this is an exact
float32, up to `|k| = 2^28`; a decoder that meets another value converts `k` to
the nearest float32, ties to even.

### 6.3 Bases (rebased mode)

Far from zero, the integers are taken relative to one base per column:

| Field | Type | |
|---|---|---|
| `Z` | u8 | 0 to 32: low bits that are 0 in all integers, and left out |
| deltas | `cols` x varint | zig-zag of `base[d] - base[d-1]`, with `base[-1] = 0` |

The sums `base[d]` are wrapping, 64 bits. The sample is then

    ((base[d] + k[t][d]) << Z) * 2^-13

with 64-bit wrapping integers, converted to the nearest float32, ties to even
(the conversion is exact in a chunk made by an encoder). `Z` is written here
only: byte 7 of the header does not hold it.

### 6.4 Exceptions

Samples that are not given by their integer: negative zeros, infinities, NaNs,
and values out of the range of the integers. The list is in increasing order of
position (`t cols + d`):

| Field | Type | |
|---|---|---|
| number of exceptions | varint | |
| for each: `g` | varint | `2 * gap + exact` |
| then, if `exact` is 1 | u32 | the bits of the float32 |

`gap` is the number of samples between the previous exception (or the start of
the chunk) and this one: its position is `previous position + 1 + gap`, with
-1 as the position before the first. If `exact` is 0, the sample is -0.0
(bits 0x80000000). Positions are below `rows * cols`.

The integers of these samples exist, and take part in the prediction like the
others; the values of the list replace the samples at the end.

### 6.5 Prediction

    k[t][d] = prediction + residual        (wrapping, 32 bits)

- **Line 0:** the prediction is `k[0][d-1]`, and 0 for the column 0.
- **The other lines:** the extrapolation `p`, the same for the whole chunk (byte
  7, bits 4-7), and a correction made of its errors around the sample.

  | Extrapolation | `p[t][d]` | From line |
  |---|---|---|
  | 0, hold | `k[t-1][d]` | 1 |
  | 1, zero | 0 | 0 |

      e[t][d] = float32(k[t][d] - p[t][d])                 (the difference is wrapping, 32 bits)

  `float32()` rounds to the nearest, ties to even. `e` is 0 on the lines before
  the one of the last column of the table, and outside the columns of the chunk;
  the strips of section 6.7 do not matter here. So on line 0, `e` is 0 with
  *hold* and `float32(k[0][d])` with *zero*; the prediction of line 0 itself is
  the one above, whatever the extrapolation. Then

      s = c[5] e[t-1][d] + c[6] e[t-1][d-1]
      s = s + c[7] e[t-1][d+1]
      s = s + c[8] e[t-1][d-2]
      s = s + c[9] e[t-1][d+2]
      s = s + c[10] e[t-2][d]
      s = s + c[4] e[t][d-5]
      s = s + c[3] e[t][d-4]
      s = s + c[2] e[t][d-3]
      s = s + c[1] e[t][d-2]
      s = s + c[0] e[t][d-1]

      correction = nearest integer to s, ties to even; -2^31 if s is not from -2^31 to below 2^31
      prediction = p[t][d] + correction                    (wrapping, 32 bits)

**The arithmetic of `s` is normative**: float32 operations, each rounded to the
nearest (ties to even), in the order written, without fused multiply-add and
without excess precision. Any other way gives other predictions, and wrong
samples. (Each prediction needs the sample before it on the line, but no sample
of the line before beyond the column `d + 2`: a decoder can rebuild several lines
side by side, each a few columns behind the one before. Flushing subnormal
numbers to zero makes no difference: a term that small never changes a sum that
is rounded to an integer.)

### 6.6 Symbols and codes

**Symbols.** The symbol of a zig-zagged residual `u` is its size to half an
octave, and the bits below follow raw:

- `u < 2`: the symbol is `u`, without raw bits;
- otherwise, with `s = bitlen(u)` (2 to 32), the symbol is
  `2 (s - 1) + (bit s - 2 of u)`, followed by the `s - 2` low bits of `u`.

There are 64 symbols. A symbol `k >= 2` thus has `n = floor(k / 2) - 1` raw bits
`w`, and stands for `u = ((2 + (k mod 2)) << n) + w`.

**Contexts.** The code of a symbol is chosen by its *context*, a mean of the
symbols around it: a running average of the symbols of its column, and the
symbol on its left. With `y[t][d]` the symbol of line `t`, column `d`, and `A` the
average, in integers:

    A[-1][d] = 0
    A[0][d] = 16 y[0][d]
    A[t][d] = A[t-1][d] + ((16 y[t][d] - A[t-1][d]) >> 2)     (rounded down)

    context = (3 A[t-1][d] + 16 y[t][d-1]) >> 6               (0 to 63)

In the first column of a strip (section 6.7), `A[t-1][d]` takes the place of
`16 y[t][d-1]`.

**Codes.** Contexts next to each other may share a code. The codes are written in
one bit stream, here with 64 contexts and symbols of 6 bits (`q = 6`); section
5.4 gives the other two cases:

| Field | Type | Value |
|---|---|---|
| number of codes | 4 bits | the number, 1 to 16, minus 1 |
| for each code, one after the other: | | |
| contexts | 6 bits | how many contexts take it, minus 1; not written for the last code |
| lengths | | the lengths of this code: see below |

The first code is the one of the first contexts, from 0 on; the second code, of
those that follow, and so on. The last code takes all the contexts that are
left, at least one.

The lengths of a code are one bit, 0 if no residual uses it, or 1 followed by
`first` and `last` (`q` bits each), the first and last symbols present
(`first <= last`, below the number of symbols), and 4 bits for each symbol from
`first` to `last`: 0 if the symbol is absent, else the length of its code plus 1.

Codes have 0 to 11 bits. The code is complete: the sum of `2^(11 - length)` over
the symbols present is 2048. A symbol alone in its code has a length of 0: it
takes no bit. The bit stream ends with the last code: less than 8 bits remain,
all 0. No residual uses a code without symbols (a decoder that does not look for
it finds out at the end of the streams, or from the checksum).

The codes are canonical. The symbols are taken by increasing length, then by
increasing value; the first code is 0; the next code is the previous one plus 1,
shifted left by the difference of the lengths. In the streams, a code is
written **most significant bit first** (the other fields least significant bit
first).

### 6.7 Streams

The columns form 32 strips, as in section 5.1 without steady columns, whatever
the width of the chunk. There is one stream per strip, written with their lengths as in section 5.5.

The stream of a strip holds its residuals, line after line, column after column:
for each, its code, then its raw bits, at most 41 bits in all. A strip without
columns has a stream of 0 bytes.

Each stream ends with its last residual: less than 8 bits remain, all 0. A
decoder must check it. The streams are independent of each other.

## 7. Inside HDF5

The crate `invicodecs-hdf5` is an HDF5 filter. A chunk of the dataset is one
chunk of this format, without anything around it.

**Identifier: 48213.** This number is **interim and not registered**: it comes
from the range 32768 to 65535 that The HDF Group leaves to private use. When an
official identifier is assigned, new files will use it, and readers must go on
accepting 48213 as well, for ever: files written with it exist. Another product
may use the same private number for something else. So the identifier does not
prove that a chunk is of this format; **the magic of the chunk does**. A filter
that gets a chunk without it must report an error, and never return data.

**Chunk shape.** `cols` is the last dimension of the HDF5 chunk, `rows` the
product of the others (1 if there is none). HDF5 fills up the chunks at the
edges of a dataset: all chunks have the full shape.

**Options** (`cd_values`), six numbers in the dataset:

| Index | Value |
|---|---|
| 0 | version of these options: 1 |
| 1 | codec: 1 = inviCodec Raw, 2 = inviCodec Phase |
| 2 | bytes per sample: 2 or 4 |
| 3 | HDF5 class of the samples: 0 = integer, 1 = float |
| 4 | `rows` |
| 5 | `cols` |

A program that creates a dataset gives none, or the first two; the filter fills
in the others (`set_local`). Without options, int16 gets inviCodec Raw. float32
is refused without the options `1, 2`, since inviCodec Phase is not lossless and
has to be asked for.

The filter accepts little-endian signed 16-bit integers (codec 1) and
little-endian 32-bit floats (codec 2). It must be the first filter of the
dataset: after a shuffle, for instance, the bytes are not samples any more.
Another filter, such as a checksum, may follow.

A decoder checks that the header of a chunk agrees with the options (codec,
`rows`, `cols`) before it allocates anything. A version of the options greater
than 1 is refused, with a message that says so.

## 8. Notes for encoders

This section is not normative: any chunk that follows the sections above is
valid. The library of this repository writes chunks as follows.

**inviCodec Raw.** By default `P = 8` and `J = 2`; the line before is not used
in chunks of 16 lines or less. `S` is the smallest power of two from 32 to 1024
for which `S * rows` is at least 450 times the number of coefficients of a
predictor, bias included. The predictors are least-squares fits on a sample of
32 to 64 lines, or 16 to 32 if `P > 8`. Each context starts with a code of its own; the two neighbours whose
merging saves the most bits, or costs the least, table included, are merged,
until there are 16 codes or less and no merging saves anything. Pairs are tried
when the residuals would take less than 4 bits each one by one, and kept if they
take less.

`G` and `F` are the ones that save the most, as judged on 8 lines: a column has
the expected low bits half of the time or more, where random ones would be right
once in 4. Some digitisers give such samples, in every column or in one of 4:
most of the time, the two low bits stay the same along the line. `F` depends on
where the recording starts to keep the columns. A chunk that
would take less than 4 bits per residual is coded again without steady columns.

**inviCodec Phase.** The coefficients are a weighted least-squares fit on a
sample of the chunk: 1000 to 3000 samples, in blocks of 32 columns spread over
one line in 32; the first passes, and the choice of the extrapolation, look at a
third of them. The size of a chunk is a sum of logarithms of residuals, not of
squares, so each sample is weighted by the inverse of the mean square of the
residuals around it: a loud place does not decide for the quiet ones. The
weights come from the previous pass of the fit, which is repeated until it gains
nothing. The encoder tries both extrapolations, and keeps *hold* unless *zero*
makes the residuals of the sample smaller by 1/32 bit per sample or more. *Hold*
suits a phase that drifts, *zero* one whose lines have little to do with each
other. Integers are predicted up to a magnitude of 2^28 (32 768 rad). The
rebased mode is used when more than 1/1024 of the samples are beyond that, or
when all integers share enough low zero bits to pay for the bases (float32
samples far from zero are multiples of a larger step). The base of a column is
its first finite integer. The integer of an exception is the one of the line
before, which costs the least.

**Both.** A chunk is stored if its body would not be at least 1/64 smaller than
the decoded bytes.
