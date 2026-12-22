//! inviCodec Phase: compression of float32 phase in radians.
//!
//! The only loss is the rounding of each sample to a multiple of 2^-13 rad
//! ([`round`]): the decoded samples are exactly the rounded ones, bit for bit,
//! including infinities, NaNs and negative zeros. The rounded samples are
//! integers k = 8192 x; each is predicted from the lines before and the
//! columns before, and the residuals get a Huffman code. `FORMAT.md` describes
//! the bytes.

mod huffman;
mod predict;

use crate::Error;
use crate::bits::{Bytes, put_varint};
use crate::chunk::{self, ChunkInfo, Codec, Extrapolation, Mode, Version};
use crate::crc32c::{self, Crc32c};
use crate::kernel::{Isa, Kernel, dispatched};
use predict::{COEFFICIENTS, Coefficients, MAX_COEFFICIENT};

/// Version of inviCodec Phase this library writes.
pub const VERSION: Version = Version { major: 1, minor: 0 };

/// Step of the grid the samples are rounded to, 2^-13 rad.
pub const STEP: f32 = 1.0 / SCALE;

const SCALE: f32 = 8192.0;
const TWO_23: f32 = 8_388_608.0;

/// Largest integer that is predicted: 2^28, that is 32 768 rad.
const MAX_K: i32 = 1 << 28;
/// Magnitude (in rad) from which a sample is never predicted: 2^40, where
/// k stops being exact in f64.
const MAX_REBASED: f32 = (1u64 << 40) as f32;
/// Most zero bits the rebased mode leaves out.
const MAX_ZERO_BITS: u32 = 32;

const NEGATIVE_ZERO: u32 = 1 << 31;

/// The rounding of inviCodec Phase: to the nearest multiple of 2^-13 rad,
/// ties to even.
///
/// The error is at most 2^-14 rad (6.1e-5 rad). From 1024 rad on, a float32 is
/// already a multiple of 2^-13 and does not change; infinities and NaNs do
/// not change either, and the sign of a zero is kept.
///
/// ```
/// use invicodecs::phase::round;
/// assert_eq!(round(1.0), 1.0);
/// assert_eq!(round(0.3) * 8192.0, 2458.0);
/// assert!((round(0.3) - 0.3).abs() <= 1.0 / 16384.0);
/// ```
#[inline]
pub fn round(x: f32) -> f32 {
    let y = x * SCALE;
    let a = y.abs();
    if a < TWO_23 { ((a + TWO_23) - TWO_23).copysign(y) * STEP } else { x }
}

/// Most strips of a line.
const MAX_STRIPS: usize = 8;

/// The strips of a line: its columns, cut in up to 8 parts of 96 columns or
/// more, that the decoder rebuilds side by side.
struct Strips {
    bounds: [usize; MAX_STRIPS + 1],
    count: usize,
}

impl Strips {
    fn new(n: usize) -> Strips {
        let count = (n / 96).clamp(1, MAX_STRIPS);
        Strips { bounds: std::array::from_fn(|i| (i * n / count).min(n)), count }
    }

    fn count(&self) -> usize {
        self.count
    }

    fn bounds(&self) -> &[usize] {
        &self.bounds[..=self.count]
    }

    /// First column and end of every strip.
    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        self.bounds().windows(2).map(|b| (b[0], b[1]))
    }
}

/// Compresses chunks, reusing its buffers from one to the next.
#[derive(Default)]
pub struct Encoder {
    kernel: Option<Kernel>,
    k: Vec<i32>,
    rounded: Vec<f32>,
    /// Samples whose value is not the one of their integer.
    exceptions: Vec<u32>,
    bases: Vec<i64>,
    residuals: Vec<u32>,
    fit: [Vec<f64>; 3],
    state: predict::State,
    writer: huffman::Writer,
}

impl Encoder {
    /// An encoder with the fastest kernel.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uses `kernel`, or the portable code if this CPU cannot run it.
    pub fn set_kernel(&mut self, kernel: Kernel) {
        self.kernel = Some(kernel.usable());
    }

    /// Rounds and compresses `rows` lines of `cols` samples, given line after
    /// line, into `out`, whose content is replaced.
    pub fn encode(&mut self, samples: &[f32], rows: usize, cols: usize, out: &mut Vec<u8>) -> Result<ChunkInfo, Error> {
        if chunk::check_shape(rows, cols) != Some(samples.len()) {
            return Err(Error::Shape { rows, cols, samples: samples.len() });
        }
        let kernel = self.kernel.unwrap_or_else(Kernel::detected);
        let decoded = size_of_val(samples);
        chunk::begin(out);
        let mut crc = Crc32c::new();
        let coded = encode_body(kernel, self, samples, rows, cols, &mut crc, out);
        let (mode, extrapolation) = match coded {
            Some(coded) if chunk::worth_coding(out.len() - chunk::HEADER_LEN, decoded) => coded,
            _ => {
                chunk::store(out, &[]);
                out.extend(samples.iter().flat_map(|&x| round(x).to_le_bytes()));
                (Mode::Stored, Extrapolation::Linear)
            }
        };
        let info = ChunkInfo { codec: Codec::Phase, version: VERSION, mode, shift: 0, extrapolation, rows, cols };
        chunk::finish(kernel, info, crc, out);
        Ok(info)
    }
}

dispatched! {
    /// Writes the body of a predictive or rebased chunk, and adds the rounded
    /// samples to `crc`. `None` if it is clear that the chunk will not
    /// compress.
    fn encode_body(e: &mut Encoder, x: &[f32], rows: usize, n: usize, crc: &mut Crc32c, out: &mut Vec<u8>) -> Option<(Mode, Extrapolation)> = encode_body_with
}

/// Marks a sample to look at in the integers of a line.
const SPECIAL: i32 = i32::MIN;

#[inline(always)]
fn encode_body_with<K: Isa>(
    e: &mut Encoder,
    x: &[f32],
    rows: usize,
    n: usize,
    crc: &mut Crc32c,
    out: &mut Vec<u8>,
) -> Option<(Mode, Extrapolation)> {
    e.k.resize(x.len(), 0);
    e.rounded.resize(n, 0.0);
    e.exceptions.clear();
    // Integers, in one pass when nothing is out of the ordinary.
    let mut bits = 0;
    let mut large = 0usize;
    for (t, line) in x.chunks_exact(n).enumerate() {
        let (before, k) = e.k.split_at_mut(t * n);
        let k = &mut k[..n];
        let (or, special) = quantise(line, k, &mut e.rounded[..n]);
        bits |= or;
        crc.update::<K>(chunk::bytes_of(&e.rounded[..n]));
        if !special {
            continue;
        }
        for d in 0..n {
            if k[d] == SPECIAL {
                e.exceptions.push((t * n + d) as u32);
                let v = e.rounded[d];
                k[d] = if v == 0.0 {
                    0
                } else {
                    large += usize::from(v.abs() < MAX_REBASED);
                    // the line before, to keep the prediction quiet
                    if t > 0 { before[(t - 1) * n + d] } else { 0 }
                };
            }
        }
    }
    let mut mode = Mode::Predictive;
    // Far from zero, a float32 is a multiple of more than one step: those
    // zero bits cost one bit per sample each. A base takes about 3 bytes.
    let zero_bits = if bits == 0 { 0 } else { bits.trailing_zeros() };
    if (large > x.len() / 1024 || zero_bits as usize * rows > 24) && rebase(e, x, n, large > 0, out) {
        mode = Mode::Rebased;
    }
    // each takes a byte or more, and all but the negative zeros five
    let exact = e.exceptions.iter().filter(|&&i| round(x[i as usize]) != 0.0).count();
    if !chunk::worth_coding(e.exceptions.len() + 4 * exact, size_of_val(x)) {
        return None;
    }

    let strips = Strips::new(n);
    let (extrapolation, c) = predict::choose::<K>(&mut e.state, &e.k, rows, n, &strips, &mut e.residuals, &mut e.fit);
    for c in c {
        out.extend_from_slice(&c.to_le_bytes());
    }
    put_varint(out, e.exceptions.len() as u64);
    let mut next = 0;
    for &i in &e.exceptions {
        let v = round(x[i as usize]).to_bits();
        let gap = (i - next) as u64;
        next = i + 1;
        if v == NEGATIVE_ZERO {
            put_varint(out, gap << 1);
        } else {
            put_varint(out, gap << 1 | 1);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    e.state.begin(n, extrapolation);
    e.writer.begin(rows, n);
    e.residuals.resize(x.len(), 0);
    for t in 0..rows {
        let u = &mut e.residuals[t * n..(t + 1) * n];
        predict::residuals::<K>(&mut e.state, &e.k, t, n, &strips, &c, u);
        e.writer.count::<K>(t, u, &strips);
    }
    e.writer.finish::<K>(&e.residuals, rows, n, &strips, out);
    Some((mode, extrapolation))
}

/// Rounds a line and gives its integers, [`SPECIAL`] for a sample that is not
/// the image of an integer up to [`MAX_K`]: too large, not finite, or a
/// negative zero. Returns the OR of the integers, and whether there is any
/// such sample.
#[inline(always)]
fn quantise(x: &[f32], k: &mut [i32], rounded: &mut [f32]) -> (i32, bool) {
    let mut any = 0u32;
    let mut or = 0;
    for ((&x, k), rounded) in x.iter().zip(k).zip(rounded) {
        // as `round`, whose integer is kept
        let y = x * SCALE;
        let a = y.abs();
        let r = ((a + TWO_23) - TWO_23).copysign(y);
        *rounded = if a < TWO_23 { r * STEP } else { x };
        let integer = if a < TWO_23 { r } else { y };
        let fits = a <= MAX_K as f32;
        // SAFETY: finite and at most 2^28, or 0.
        let v: i32 = unsafe { (if fits { integer } else { 0.0 }).to_int_unchecked() };
        let special = !fits | ((v == 0) & (x.to_bits() >> 31 != 0));
        any |= special as u32;
        or |= v;
        *k = if special { SPECIAL } else { v };
    }
    (or, any != 0)
}

/// The integer of a rounded sample below [`MAX_REBASED`], exact in f64.
#[inline(always)]
fn wide_integer(rounded: f32) -> i64 {
    (rounded as f64 * SCALE as f64) as i64
}

/// Recomputes the integers of the encoder as differences with one base per
/// column, and writes the bases. Does nothing and returns false if `needed`
/// and there would be as many exceptions as before.
#[inline(always)]
fn rebase(e: &mut Encoder, x: &[f32], n: usize, needed: bool, out: &mut Vec<u8>) -> bool {
    let value = |x: f32| -> Option<i64> {
        let r = round(x);
        (r.abs() < MAX_REBASED).then(|| wide_integer(r))
    };
    // the base of a column: its first integer
    e.bases.clear();
    e.bases.extend(x[..n].iter().map(|&x| value(x).unwrap_or(i64::MAX)));
    let mut or = 0;
    for line in x.chunks_exact(n) {
        for (&x, base) in line.iter().zip(&mut e.bases) {
            let Some(v) = value(x) else { continue };
            or |= v;
            if *base == i64::MAX {
                *base = v;
            }
        }
    }
    let zero_bits = if or == 0 { 0 } else { or.trailing_zeros().min(MAX_ZERO_BITS) };
    for b in &mut e.bases {
        *b = if *b == i64::MAX { 0 } else { *b >> zero_bits };
    }
    let shifted = |x: f32, base: i64| -> Option<i32> {
        let k = (value(x)? >> zero_bits) - base;
        (k.abs() <= MAX_K as i64).then_some(k as i32)
    };
    if needed {
        let left = x
            .chunks_exact(n)
            .flat_map(|line| line.iter().zip(&e.bases))
            .filter(|&(&x, &b)| shifted(x, b).is_none() || round(x).to_bits() == NEGATIVE_ZERO);
        if left.count() >= e.exceptions.len() {
            return false;
        }
    }
    e.exceptions.clear();
    for i in 0..x.len() {
        let k = shifted(x[i], e.bases[i % n]);
        if k.is_none() || round(x[i]).to_bits() == NEGATIVE_ZERO {
            e.exceptions.push(i as u32);
        }
        e.k[i] = k.unwrap_or(if i >= n { e.k[i - n] } else { 0 });
    }
    out.push(zero_bits as u8);
    let mut before = 0;
    for &b in &e.bases {
        let delta = b - before;
        put_varint(out, (delta << 1 ^ delta >> 63) as u64);
        before = b;
    }
    true
}

/// Decompresses chunks, reusing its buffers from one to the next.
#[derive(Default)]
pub struct Decoder {
    kernel: Option<Kernel>,
    /// One line of residuals, and the last three lines of integers.
    residuals: Vec<u32>,
    k: [Vec<i32>; 3],
    bases: Vec<i64>,
    exceptions: Vec<(u32, u32)>,
    state: predict::State,
    reader: huffman::Reader,
}

impl Decoder {
    /// A decoder with the fastest kernel.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uses `kernel`, or the portable code if this CPU cannot run it.
    pub fn set_kernel(&mut self, kernel: Kernel) {
        self.kernel = Some(kernel.usable());
    }

    /// Decompresses a chunk into `samples`, line after line.
    ///
    /// `samples` must have the size of the chunk (see
    /// [`chunk_info`](crate::chunk_info)): the memory the decoder uses is
    /// bounded by it, whatever the chunk says. After an error, the content of
    /// `samples` is unspecified.
    pub fn decode(&mut self, chunk: &[u8], samples: &mut [f32]) -> Result<ChunkInfo, Error> {
        let info = chunk::open(chunk, Codec::Phase, samples.len())?;
        let kernel = self.kernel.unwrap_or_else(Kernel::detected);
        let body = &chunk[chunk::HEADER_LEN..];
        if info.mode == Mode::Stored {
            let bytes = chunk::bytes_of_mut(samples);
            if body.len() != bytes.len() {
                return Err(if body.len() < bytes.len() { Error::Truncated } else { Error::Corrupt("extra bytes") });
            }
            bytes.copy_from_slice(body);
        } else {
            decode_body(kernel, self, body, &info, samples)?;
        }
        let mut crc = Crc32c::new();
        crc32c::update(kernel, &mut crc, chunk::bytes_of(samples));
        chunk::verify(kernel, chunk, crc)?;
        Ok(info)
    }
}

dispatched! {
    fn decode_body(d: &mut Decoder, body: &[u8], info: &ChunkInfo, out: &mut [f32]) -> Result<(), Error> = decode_body_with
}

#[inline(always)]
fn decode_body_with<K: Isa>(d: &mut Decoder, body: &[u8], info: &ChunkInfo, out: &mut [f32]) -> Result<(), Error> {
    let n = info.cols;
    let mut r = Bytes::new(body);
    let mut zero_bits = 0;
    d.bases.clear();
    if info.mode == Mode::Rebased {
        zero_bits = r.u8()? as u32;
        if zero_bits > MAX_ZERO_BITS {
            return Err(Error::Corrupt("zero bits"));
        }
        let mut base = 0i64;
        for _ in 0..n {
            let delta = r.varint()?;
            base = base.wrapping_add((delta >> 1) as i64 ^ -((delta & 1) as i64));
            d.bases.push(base);
        }
    }
    let mut c: Coefficients = [0.0; COEFFICIENTS];
    for c in &mut c {
        *c = f32::from_le_bytes(r.array()?);
        // The arithmetic below needs finite numbers.
        if c.is_nan() || c.abs() > MAX_COEFFICIENT {
            return Err(Error::Corrupt("coefficients"));
        }
    }
    d.exceptions.clear();
    let mut next = 0u64;
    for _ in 0..r.varint()? {
        let gap = r.varint()?;
        let i = next + (gap >> 1);
        if i >= out.len() as u64 {
            return Err(Error::Corrupt("position of an exact sample"));
        }
        next = i + 1;
        let bits = if gap & 1 == 0 { NEGATIVE_ZERO } else { r.u32()? };
        d.exceptions.push((i as u32, bits));
    }
    let strips = Strips::new(n);
    d.reader.begin(&mut r, n, &strips)?;
    if !r.is_empty() {
        return Err(Error::Corrupt("extra bytes"));
    }
    d.residuals.resize(n, 0);
    for line in &mut d.k {
        line.resize(n, 0);
    }
    d.state.begin(n, info.extrapolation);
    for (t, out) in out.chunks_exact_mut(n).enumerate() {
        d.reader.line::<K>(&strips, &mut d.residuals)?;
        // the lines t, t - 1 and t - 2
        d.k.rotate_right(1);
        let [k, k1, k2] = &mut d.k;
        predict::rebuild::<K>(&mut d.state, t, k1, k2, &strips, &c, &d.residuals, k);
        if info.mode == Mode::Rebased {
            for ((o, &k), &base) in out.iter_mut().zip(&*k).zip(&d.bases) {
                let k = base.wrapping_add(k as i64).wrapping_shl(zero_bits);
                *o = (k as f64 * STEP as f64) as f32;
            }
        } else {
            // up to 2^28 in magnitude, and exact: k is a float32 times 8192
            for (o, &k) in out.iter_mut().zip(&*k) {
                *o = k as f32 * STEP;
            }
        }
    }
    d.reader.finish(&strips)?;
    for &(i, bits) in &d.exceptions {
        out[i as usize] = f32::from_bits(bits);
    }
    Ok(())
}
