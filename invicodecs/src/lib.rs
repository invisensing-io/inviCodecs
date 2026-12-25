//! Compression codecs for distributed acoustic sensing (DAS).
//!
//! A chunk is a matrix of `rows` lines (time, one per optical pulse) of
//! `cols` samples (position along the fibre), compressed on its own. Two
//! codecs share one chunk format, described in `FORMAT.md`:
//!
//! - [`raw`], inviCodec Raw: int16 samples, lossless;
//! - [`phase`], inviCodec Phase: float32 phase in radians, rounded to
//!   multiples of 2^-13 rad ([`phase::round`]); everything else is exact.
//!
//! ```
//! use invicodecs::raw;
//!
//! let (rows, cols) = (64, 500);
//! let samples: Vec<i16> = (0..rows * cols).map(|i| (i % cols) as i16 - 250).collect();
//!
//! let mut chunk = Vec::new();
//! raw::Encoder::new().encode(&samples, rows, cols, &mut chunk)?;
//! assert!(chunk.len() < 2 * samples.len());
//!
//! let info = invicodecs::chunk_info(&chunk)?;
//! let mut back = vec![0i16; info.samples()];
//! raw::Decoder::new().decode(&chunk, &mut back)?;
//! assert_eq!(back, samples);
//! # Ok::<(), invicodecs::Error>(())
//! ```
//!
//! The encoders and decoders choose AVX2 kernels at run time; every kernel
//! writes the same bytes and rebuilds the same samples. A decoder never
//! panics on a corrupt chunk, and the memory it uses is proportional to the size
//! of the output its caller expects.

mod bits;
mod chunk;
mod codes;
mod crc32c;
mod error;
mod huffman;
mod kernel;
pub mod phase;
pub mod raw;
mod strips;

pub use chunk::{ChunkInfo, Codec, Extrapolation, HEADER_LEN, MAX_SAMPLES, Mode, Version, chunk_info};
pub use error::Error;
pub use kernel::Kernel;
