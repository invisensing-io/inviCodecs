//! The chunk: a 20-byte header, then the body written by one codec.

use crate::Error;
use crate::crc32c::{self, Crc32c};
use crate::kernel::Kernel;
use std::fmt;

#[cfg(target_endian = "big")]
compile_error!("invicodecs supports little-endian targets only");

/// Bytes of the chunk header.
pub const HEADER_LEN: usize = 20;

/// Most samples a chunk may hold.
pub const MAX_SAMPLES: usize = 1 << 28;

/// First bytes of every chunk; the layout version follows them.
const MAGIC: [u8; 3] = *b"iVC";

/// Version of the header layout.
const FORMAT_VERSION: u8 = 1;

/// Header bytes the checksum covers: all of them but the checksum.
const COVERED: usize = HEADER_LEN - 4;

/// A codec of the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Codec {
    /// inviCodec Raw: int16 samples, lossless.
    Raw = 1,
    /// inviCodec Phase: float32 phase in radians, rounded to 2^-13 rad.
    Phase = 2,
}

impl Codec {
    /// The codec of a given identifier in the chunk header.
    pub fn from_id(id: u8) -> Option<Codec> {
        match id {
            1 => Some(Codec::Raw),
            2 => Some(Codec::Phase),
            _ => None,
        }
    }

    /// The version this library writes.
    pub fn version(self) -> Version {
        match self {
            Codec::Raw => crate::raw::VERSION,
            Codec::Phase => crate::phase::VERSION,
        }
    }

    /// Bytes of one decoded sample.
    pub fn sample_size(self) -> usize {
        match self {
            Codec::Raw => 2,
            Codec::Phase => 4,
        }
    }
}

impl fmt::Display for Codec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Codec::Raw => "inviCodec Raw",
            Codec::Phase => "inviCodec Phase",
        })
    }
}

/// Version of a codec, recorded in every chunk.
///
/// A decoder reads every chunk whose `major` it knows, whatever the `minor`,
/// and refuses a newer `major`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    /// Changes when older decoders cannot read the chunk.
    pub major: u8,
    /// Changes when the encoder writes other bytes that every decoder of the
    /// same `major` reads.
    pub minor: u8,
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// How a chunk's body holds the samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    /// Prediction and entropy coding.
    Predictive = 0,
    /// [`Mode::Predictive`] on the differences with one base per column
    /// (inviCodec Phase only): phase that has drifted far from zero.
    Rebased = 1,
    /// The decoded samples as they are: data that does not compress.
    Stored = 2,
}

/// What the prediction of inviCodec Phase starts from, before its fitted
/// correction. The encoder chooses for each chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Extrapolation {
    /// The straight line through the two lines before.
    #[default]
    Linear = 0,
    /// The line before.
    Hold = 1,
    /// Zero: the correction does all the work.
    Zero = 2,
}

/// What a chunk header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChunkInfo {
    /// Codec that wrote the chunk.
    pub codec: Codec,
    /// Version of the codec that wrote the chunk.
    pub version: Version,
    /// How the body holds the samples.
    pub mode: Mode,
    /// Low bits, zero in every sample, that were left out (inviCodec Raw).
    pub shift: u8,
    /// What the prediction starts from (inviCodec Phase).
    pub extrapolation: Extrapolation,
    /// Lines of the chunk (the slow axis: time).
    pub rows: usize,
    /// Samples per line (the fast axis: position along the fibre).
    pub cols: usize,
}

impl ChunkInfo {
    /// Samples of the chunk.
    pub fn samples(&self) -> usize {
        self.rows * self.cols
    }

    /// Bytes of the decoded chunk.
    pub fn decoded_len(&self) -> usize {
        self.samples() * self.codec.sample_size()
    }

    fn to_bytes(self) -> [u8; COVERED] {
        let mut h = [0u8; COVERED];
        h[..3].copy_from_slice(&MAGIC);
        h[3] = FORMAT_VERSION;
        h[4] = self.codec as u8;
        h[5] = self.version.major;
        h[6] = self.version.minor;
        h[7] = self.mode as u8 | (self.shift | self.extrapolation as u8) << 4;
        h[8..12].copy_from_slice(&(self.rows as u32).to_le_bytes());
        h[12..16].copy_from_slice(&(self.cols as u32).to_le_bytes());
        h
    }
}

/// Reads the header of a chunk without decoding it.
///
/// The body and the checksum are not examined.
pub fn chunk_info(chunk: &[u8]) -> Result<ChunkInfo, Error> {
    let magic = &chunk[..chunk.len().min(MAGIC.len())];
    if magic != &MAGIC[..magic.len()] {
        return Err(Error::NotAChunk);
    }
    let h = chunk.first_chunk::<HEADER_LEN>().ok_or(Error::Truncated)?;
    if h[3] != FORMAT_VERSION {
        return Err(if h[3] > FORMAT_VERSION { Error::UnsupportedFormat(h[3]) } else { Error::NotAChunk });
    }
    let codec = Codec::from_id(h[4]).ok_or(Error::UnsupportedCodec(h[4]))?;
    let version = Version { major: h[5], minor: h[6] };
    if version.major > codec.version().major {
        return Err(Error::UnsupportedVersion(codec, version));
    }
    if version.major == 0 {
        return Err(Error::Corrupt("codec version 0"));
    }
    let unsupported = Err(Error::UnsupportedMode(codec, h[7]));
    let mode = match (h[7] & 15, codec) {
        (0, _) => Mode::Predictive,
        (1, Codec::Phase) => Mode::Rebased,
        (2, _) => Mode::Stored,
        _ => return unsupported,
    };
    let (mut shift, mut extrapolation) = (0, Extrapolation::Linear);
    match (mode, codec, h[7] >> 4) {
        (Mode::Stored, _, 0) => {}
        (Mode::Stored, ..) => return Err(Error::Corrupt("parameter of a mode that has none")),
        (_, Codec::Raw, v) => shift = v,
        (_, Codec::Phase, 0) => {}
        (_, Codec::Phase, 1) => extrapolation = Extrapolation::Hold,
        (_, Codec::Phase, 2) => extrapolation = Extrapolation::Zero,
        _ => return unsupported,
    }
    let rows = u32::from_le_bytes([h[8], h[9], h[10], h[11]]) as usize;
    let cols = u32::from_le_bytes([h[12], h[13], h[14], h[15]]) as usize;
    if check_shape(rows, cols).is_none() {
        return Err(Error::Corrupt("empty or oversized shape"));
    }
    Ok(ChunkInfo { codec, version, mode, shift, extrapolation, rows, cols })
}

/// `rows * cols` if a chunk may have this shape.
pub(crate) fn check_shape(rows: usize, cols: usize) -> Option<usize> {
    rows.checked_mul(cols).filter(|n| (1..=MAX_SAMPLES).contains(n))
}

/// Starts a chunk in `out`: room for the header, the body follows.
pub(crate) fn begin(out: &mut Vec<u8>) {
    out.clear();
    out.resize(HEADER_LEN, 0);
}

/// Whether a body of `body` bytes is worth its decoding time. A chunk that
/// saves less than 1/64 is stored instead.
pub(crate) fn worth_coding(body: usize, decoded: usize) -> bool {
    body < decoded - decoded / 64
}

/// Replaces the body by the decoded bytes themselves.
pub(crate) fn store(out: &mut Vec<u8>, decoded: &[u8]) {
    out.truncate(HEADER_LEN);
    out.extend_from_slice(decoded);
}

/// Writes the header. `crc` has covered the decoded bytes.
pub(crate) fn finish(kernel: Kernel, info: ChunkInfo, mut crc: Crc32c, out: &mut [u8]) {
    let h = info.to_bytes();
    out[..COVERED].copy_from_slice(&h);
    crc32c::update(kernel, &mut crc, &h);
    crc32c::update(kernel, &mut crc, &out[HEADER_LEN..]);
    out[COVERED..HEADER_LEN].copy_from_slice(&crc.finish().to_le_bytes());
}

/// Compares the checksum of the header with the one of what was decoded.
/// `crc` has covered the decoded bytes.
pub(crate) fn verify(kernel: Kernel, chunk: &[u8], mut crc: Crc32c) -> Result<(), Error> {
    crc32c::update(kernel, &mut crc, &chunk[..COVERED]);
    crc32c::update(kernel, &mut crc, &chunk[HEADER_LEN..]);
    if chunk[COVERED..HEADER_LEN] == crc.finish().to_le_bytes() { Ok(()) } else { Err(Error::Checksum) }
}

/// Checks a chunk against the codec and the number of samples its reader
/// expects.
pub(crate) fn open(chunk: &[u8], codec: Codec, samples: usize) -> Result<ChunkInfo, Error> {
    let info = chunk_info(chunk)?;
    if info.codec != codec {
        return Err(Error::WrongCodec(info.codec));
    }
    if info.samples() != samples {
        return Err(Error::Size { found: info.samples(), expected: samples });
    }
    Ok(info)
}

/// Plain samples whose bytes are the decoded bytes of a chunk.
pub(crate) trait Sample: Copy + Default {}
impl Sample for i16 {}
impl Sample for f32 {}

pub(crate) fn bytes_of<T: Sample>(x: &[T]) -> &[u8] {
    // SAFETY: i16 and f32 have no padding, and any byte is a valid u8.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), size_of_val(x)) }
}

pub(crate) fn bytes_of_mut<T: Sample>(x: &mut [T]) -> &mut [u8] {
    // SAFETY: as above, and any bit pattern is a valid i16 or f32.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), size_of_val(x)) }
}
