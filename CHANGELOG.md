# Changelog

The library and each codec have their own version. The version of the codec is
in every chunk; `FORMAT.md`, section 3, says what its two numbers mean.

## Codecs

### inviCodec Raw

- **2.0** (library 0.1.0): int16, lossless. Least-squares predictor on the line and
  the line before. Huffman codes for one residual, chosen by a running average
  of the sizes in the columns around it, or for two. 32 bit streams. Low bits
  that are always zero left out; two low bits that seldom change along the line
  coded apart, in every column or in one of 2 or 4.
- 1.0 (never released): contexts from the sizes above and on the left, no steady
  low bits; the tables took 100 bytes more.

### inviCodec Phase

- **2.0** (library 0.1.0): float32 phase rounded to 2^-13 rad. Prediction from the
  line before or from none, chosen for each chunk, with a correction of eleven
  terms (five on the left, five on the line before, one two lines before) fitted
  for the size of the residuals. Huffman codes for the size of the residuals to
  half an octave, chosen by a running average of the sizes in the same column,
  32 bit streams. One base per column for phase far from zero; every sample that
  is not a predicted integer kept exactly.
- 1.0 (never released): six terms, a straight line through the two lines before
  as a third starting point; prediction and streams in up to 8 strips.

## Library

### 0.1.0

The first release. The format is frozen from it on: every later version reads
the chunks it writes (`FORMAT.md`, section 3).

- Crate `invicodecs`: both codecs, chunk format version 1. Portable code and
  AVX2 kernels chosen when the program runs; both give the same bytes.
- Crate `invicodecs-hdf5`: HDF5 filter, as a dynamic plugin and for
  registration inside a program, under the interim identifier 48213.
