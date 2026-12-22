# Changelog

The library and each codec have their own version. The version of the codec is
in every chunk; `FORMAT.md`, section 3, says what its two numbers mean.

## Codecs

### inviCodec Raw

- **1.0** (unreleased): first version. int16, lossless. Least-squares predictor
  on the line and the line before, Huffman codes by context, for one residual or
  for two, 32 bit streams, low bits that are always zero left out.

### inviCodec Phase

- **1.0** (unreleased): first version. float32 phase rounded to 2^-13 rad.
  Prediction from the two lines before, the last one or none, chosen for each
  chunk, with a fitted correction; Huffman codes by context; one base per column
  for phase far from zero; every sample that is not a predicted integer kept
  exactly.

## Library

### Unreleased (0.1.0)

- Crate `invicodecs`: both codecs, chunk format version 1. Portable code and
  AVX2 kernels chosen when the program runs; both give the same bytes.
- Crate `invicodecs-hdf5`: HDF5 filter, as a dynamic plugin and for
  registration inside a program, under the interim identifier 48213.

Until the first tagged release, the format may still change without a new
version number.
