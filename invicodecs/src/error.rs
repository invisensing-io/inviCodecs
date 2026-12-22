use crate::chunk::{Codec, Version};
use std::fmt;

/// Why a chunk could not be encoded or decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The shape is empty, holds more than [`MAX_SAMPLES`](crate::MAX_SAMPLES)
    /// samples, or does not match the number of samples given.
    Shape {
        /// Lines asked for.
        rows: usize,
        /// Samples per line asked for.
        cols: usize,
        /// Samples given.
        samples: usize,
    },
    /// The data does not start with the magic bytes of a chunk.
    NotAChunk,
    /// The chunk layout is newer than this library.
    UnsupportedFormat(u8),
    /// The chunk was written by a codec this library does not know.
    UnsupportedCodec(u8),
    /// The chunk was written by a newer, incompatible version of its codec.
    UnsupportedVersion(Codec, Version),
    /// The chunk uses a mode or an extrapolation (byte 7 of the header) that
    /// this library does not know: a newer version of the codec wrote it.
    UnsupportedMode(Codec, u8),
    /// The chunk belongs to the other codec.
    WrongCodec(Codec),
    /// The chunk does not hold as many samples as the caller expects, or
    /// holds more than the caller allows.
    Size {
        /// Samples the chunk header declares.
        found: usize,
        /// Samples the caller expects or allows.
        expected: usize,
    },
    /// The chunk ends before its content does.
    Truncated,
    /// The chunk contradicts itself (the text says where).
    Corrupt(&'static str),
    /// The chunk was decoded, but its checksum does not match.
    Checksum,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::Shape { rows, cols, samples } => {
                write!(f, "a chunk of {rows} x {cols} samples cannot be made of {samples} samples")
            }
            Error::NotAChunk => write!(f, "not an inviCodecs chunk"),
            Error::UnsupportedFormat(v) => {
                write!(f, "chunk format {v} is newer than this library: update it")
            }
            Error::UnsupportedCodec(c) => {
                write!(f, "codec {c} is not known to this library: update it")
            }
            Error::UnsupportedVersion(c, v) => {
                write!(f, "written by {c} {v}, which this library cannot read: update it")
            }
            Error::UnsupportedMode(c, m) => {
                write!(f, "mode {m:#04x} of {c} is not known to this library: update it")
            }
            Error::WrongCodec(c) => write!(f, "this chunk was written by {c}"),
            Error::Size { found, expected } => {
                write!(f, "the chunk holds {found} samples where {expected} are expected")
            }
            Error::Truncated => write!(f, "truncated chunk"),
            Error::Corrupt(what) => write!(f, "corrupt chunk: {what}"),
            Error::Checksum => write!(f, "corrupt chunk: the checksum does not match"),
        }
    }
}

impl std::error::Error for Error {}
