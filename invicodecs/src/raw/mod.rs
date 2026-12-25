//! inviCodec Raw: lossless compression of int16 samples.
//!
//! Made for the raw samples of a DAS interrogator: one line per optical
//! pulse, one column per position along the fibre. Each sample is predicted
//! from its neighbours on the same line and on the line before, with
//! coefficients fitted on the chunk itself, and the residuals get static
//! Huffman codes. `FORMAT.md` describes the bytes.

mod context;
mod entropy;
mod fit;
mod model;
mod predict;

use crate::bits::Bytes;
use crate::chunk::{self, ChunkInfo, Codec, Extrapolation, Mode, Version};
use crate::crc32c::{self, Crc32c};
use crate::kernel::{Isa, Kernel, dispatched};
use crate::strips::{STRIPS, Strips};
use crate::{Error, MAX_SAMPLES};
use predict::{BANDS, Lanes, PAD, Steady};

/// Version of inviCodec Raw this library writes.
pub const VERSION: Version = Version { major: 2, minor: 0 };

/// Most columns before a sample that a predictor may use.
pub const MAX_ORDER: usize = 32;
/// Most columns on each side of a sample, on the line before, that a
/// predictor may use.
pub const MAX_RADIUS: usize = 8;

/// Shape of the predictors. It changes the size and the speed, never the
/// decoded samples; it is written in the chunk, so a decoder needs no
/// parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    order: usize,
    radius: Option<usize>,
}

impl Params {
    /// Samples of a photodetector, as digitised: the 8 columns before the
    /// sample, and 5 columns of the line before.
    pub const SAMPLES: Params = Params { order: 8, radius: Some(2) };

    /// Baseband I or Q components in separate planes: the 24 columns before
    /// the sample.
    pub const BASEBAND: Params = Params { order: 24, radius: None };

    /// Predicts a sample from the `order` columns before it and, if `radius`
    /// is given, from the 2 radius + 1 columns around it on the line before.
    /// `None` above [`MAX_ORDER`] or [`MAX_RADIUS`].
    pub fn new(order: usize, radius: Option<usize>) -> Option<Params> {
        (order <= MAX_ORDER && radius.is_none_or(|j| j <= MAX_RADIUS)).then_some(Params { order, radius })
    }

    fn time_taps(self) -> usize {
        self.radius.map_or(0, |j| 2 * j + 1)
    }

    /// Columns that share a predictor: the smallest power of two, from 32 to
    /// 1024, that gives 450 samples to each coefficient.
    fn segment(self, rows: usize) -> usize {
        let needed = 450 * (self.order + self.time_taps() + 1);
        let mut w = 32;
        while w < 1024 && w * rows < needed {
            w *= 2;
        }
        w
    }
}

impl Default for Params {
    fn default() -> Self {
        Params::SAMPLES
    }
}

/// Values a sample can take once its low bits are left out.
#[derive(Clone, Copy)]
struct SampleRange {
    low: i32,
    high: i32,
}

impl SampleRange {
    fn new(shift: u32) -> Self {
        Self { low: i16::MIN as i32 >> shift, high: i16::MAX as i32 >> shift }
    }

    #[inline(always)]
    fn clamp(self, v: i32) -> i32 {
        v.clamp(self.low, self.high)
    }
}

/// Predictors of the segments of a chunk, all with as many taps.
#[derive(Default)]
struct Coefficients {
    /// Shift and constant.
    heads: Vec<(u8, i32)>,
    taps: Vec<i16>,
    per_set: usize,
    /// For the encoder: the taps as the vector kernel multiplies them.
    pairs: Vec<i32>,
    pairs_per_set: usize,
}

impl Coefficients {
    /// Predictors of `order` taps on the line and `time` on the one before.
    fn reset(&mut self, order: usize, time: usize) {
        self.heads.clear();
        self.taps.clear();
        self.pairs.clear();
        self.per_set = order + time;
        self.pairs_per_set = order.div_ceil(2) + time.div_ceil(2);
    }

    fn push(&mut self, (shift, bias, taps): &(u8, i32, Vec<i16>), order: usize) {
        debug_assert_eq!(taps.len(), self.per_set);
        self.heads.push((*shift, *bias));
        self.taps.extend_from_slice(taps);
        let (distance, time) = taps.split_at(order);
        // in memory order, the older sample of a pair comes first
        self.pairs.extend(distance.chunks(2).map(|c| predict::pair(c.get(1).copied().unwrap_or(0), c[0])));
        self.pairs.extend(time.chunks(2).map(|c| predict::pair(c[0], c.get(1).copied().unwrap_or(0))));
    }

    fn read(&mut self, r: &mut Bytes) -> Result<(), Error> {
        let shift = r.u8()?;
        if shift > MAX_SHIFT {
            return Err(Error::Corrupt("shift of a predictor"));
        }
        let bias = r.u32()? as i32;
        let taps = r.take(2 * self.per_set)?;
        self.heads.push((shift, bias));
        self.taps.extend(taps.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes([c[0], c[1]])));
        Ok(())
    }

    fn write(&self, segment: usize, out: &mut Vec<u8>) {
        let (shift, bias) = self.heads[segment];
        out.push(shift);
        out.extend_from_slice(&bias.to_le_bytes());
        for t in &self.taps[segment * self.per_set..][..self.per_set] {
            out.extend_from_slice(&t.to_le_bytes());
        }
    }

    #[inline(always)]
    fn get(&self, segment: usize, order: usize) -> Predictor<'_> {
        let (shift, bias) = self.heads[segment];
        let (distance, time) = self.taps[segment * self.per_set..][..self.per_set].split_at(order);
        let pairs = self.pairs.get(segment * self.pairs_per_set..).unwrap_or_default();
        let pairs = pairs.get(..self.pairs_per_set).unwrap_or_default();
        Predictor { order, shift: shift as u32, bias, distance, time, pairs }
    }
}

/// Largest shift of a predictor.
const MAX_SHIFT: u8 = 14;

struct Predictor<'a> {
    order: usize,
    shift: u32,
    bias: i32,
    distance: &'a [i16],
    time: &'a [i16],
    pairs: &'a [i32],
}

impl Predictor<'_> {
    /// Taps of the columns d - 1, d - 2...
    #[inline(always)]
    fn distance(&self) -> &[i16] {
        self.distance
    }
}

/// First line of every band, then `rows`; the bands beyond the number of
/// lines are empty.
fn band_starts(rows: usize) -> [usize; BANDS + 1] {
    let (q, r) = (rows / BANDS, rows % BANDS);
    std::array::from_fn(|b| b * q + b.min(r))
}

/// The strips of a chunk, if it can be coded: the decoder keeps one value per
/// lane and step, which narrow chunks waste.
fn strips(rows: usize, cols: usize, steady: Steady) -> Option<Strips> {
    let strips = steady.strips(cols)?;
    rows.checked_mul(strips.width * STRIPS).is_some_and(|n| n <= MAX_SAMPLES).then_some(strips)
}

/// The columns of `x` whose two low bits are steady enough to be worth
/// coding apart, judged on 8 lines.
#[inline(always)]
fn find_steady(x: &[i16], rows: usize, n: usize, shift: u32) -> Steady {
    let mut best = (0.0, Steady::default());
    for period in [4, 2, 1] {
        let mut judged = false;
        for first in 0..period {
            let Some(steady) = Steady::new(period, first).filter(|&s| strips(rows, n, s).is_some()) else { continue };
            let (mut same, mut count) = (0, 0);
            for t in (1..rows).step_by((rows / 8).max(1)) {
                let above = &x[(t - 1) * n + first..t * n];
                let line = &x[t * n + first..(t + 1) * n];
                same += match period {
                    1 => as_expected::<1>(line, above, shift),
                    2 => as_expected::<2>(line, above, shift),
                    _ => as_expected::<4>(line, above, shift),
                };
                count += line.len() / period - 1;
            }
            // Bits drawn at random are the expected ones once in 4. The bits
            // saved for a column grow about as the square of what is above.
            let excess = 4.0 * same as f64 / count.max(1) as f64 - 1.0;
            let gain = excess * excess / period as f64;
            if excess > 1.0 && gain > best.0 {
                best = (gain, steady);
            }
            judged = true;
        }
        if judged && best.1.is_none() {
            // a shorter period has such columns too
            break;
        }
    }
    best.1
}

/// Columns of a line whose two low bits are the expected ones, among the
/// multiples of P but 0. The lines start at a steady column.
#[inline(always)]
fn as_expected<const P: usize>(line: &[i16], above: &[i16], shift: u32) -> u32 {
    let columns = |x| <[i16]>::as_chunks::<P>(x).0.iter().map(|c| c[0] >> shift);
    let (left, next) = (columns(line), columns(line).skip(1));
    let expected = left.zip(columns(above).skip(1)).map(|(left, above)| predict::expected(left, above));
    next.zip(expected).map(|(v, expected)| u32::from((v ^ expected) & 3 == 0)).sum()
}

/// Compresses chunks, reusing its buffers from one to the next.
#[derive(Default)]
pub struct Encoder {
    kernel: Option<Kernel>,
    params: Params,
    fit: fit::Scratch,
    starts: Coefficients,
    fulls: Coefficients,
    cur: Vec<i16>,
    prev: Vec<i16>,
    residuals: Vec<u16>,
    columns: context::Columns,
    symbols: Vec<u32>,
    counts: Vec<u32>,
    writer: entropy::Writer,
}

impl Encoder {
    /// An encoder with the default parameters and the fastest kernel.
    pub fn new() -> Self {
        Self::default()
    }

    /// An encoder with other parameters.
    pub fn with_params(params: Params) -> Self {
        Self { params, ..Self::default() }
    }

    /// Uses `kernel`, or the portable code if this CPU cannot run it.
    pub fn set_kernel(&mut self, kernel: Kernel) {
        self.kernel = Some(kernel.usable());
    }

    /// Compresses `rows` lines of `cols` samples, given line after line, into
    /// `out`, whose content is replaced.
    pub fn encode(&mut self, samples: &[i16], rows: usize, cols: usize, out: &mut Vec<u8>) -> Result<ChunkInfo, Error> {
        if chunk::check_shape(rows, cols) != Some(samples.len()) {
            return Err(Error::Shape { rows, cols, samples: samples.len() });
        }
        let kernel = self.kernel.unwrap_or_else(Kernel::detected);
        let bytes = chunk::bytes_of(samples);
        let mut info = ChunkInfo {
            codec: Codec::Raw,
            version: VERSION,
            mode: Mode::Predictive,
            shift: 0,
            extrapolation: Extrapolation::default(),
            rows,
            cols,
        };
        chunk::begin(out);
        let codable = strips(rows, cols, Steady::default()).is_some();
        if codable {
            info.shift = encode_body(kernel, self, samples, rows, cols, out) as u8;
        }
        if !codable || !chunk::worth_coding(out.len() - chunk::HEADER_LEN, bytes.len()) {
            info.shift = 0;
            info.mode = Mode::Stored;
            chunk::store(out, bytes);
        }
        let mut crc = Crc32c::new();
        crc32c::update(kernel, &mut crc, bytes);
        chunk::finish(kernel, info, crc, out);
        Ok(info)
    }
}

dispatched! {
    /// Writes the body of a predictive chunk; returns the number of low bits
    /// left out.
    fn encode_body(e: &mut Encoder, x: &[i16], rows: usize, n: usize, out: &mut Vec<u8>) -> u32 = encode_body_with
}

#[inline(always)]
fn encode_body_with<K: Isa>(e: &mut Encoder, x: &[i16], rows: usize, n: usize, out: &mut Vec<u8>) -> u32 {
    let Params { order, radius } = e.params;
    // The low bits that are zero in every sample.
    let shift = x.iter().fold(0, |a, &v| a | v).trailing_zeros().min(15);
    // Up to 16 lines, every line is the first of its band.
    let radius = radius.filter(|_| rows > BANDS);
    let segment = e.params.segment(rows);

    fit::fit::<K>(x, rows, n, shift, order, radius, segment, &mut e.fit, &mut e.starts, &mut e.fulls);
    out.push(order as u8);
    out.push(radius.map_or(0, |j| j as u8 + 1));
    out.extend_from_slice(&(segment as u16).to_le_bytes());
    let steady_at = out.len();
    out.push(0);
    let segments = n.div_ceil(segment);
    for s in 0..segments {
        e.starts.write(s, out);
        if radius.is_some() {
            e.fulls.write(s, out);
        }
    }

    let steady = find_steady(x, rows, n, shift);
    out[steady_at] = steady.byte();
    if !encode_residuals::<K>(e, x, rows, n, shift, radius, segment, steady, out) {
        out[steady_at] = 0;
        encode_residuals::<K>(e, x, rows, n, shift, radius, segment, Steady::default(), out);
    }
    shift
}

/// Writes the codes and the streams; nothing, and returns false, if the chunk
/// is better without steady columns.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn encode_residuals<K: Isa>(
    e: &mut Encoder,
    x: &[i16],
    rows: usize,
    n: usize,
    shift: u32,
    radius: Option<usize>,
    segment: usize,
    steady: Steady,
    out: &mut Vec<u8>,
) -> bool {
    let order = e.params.order;
    let range = SampleRange::new(shift);
    let segments = n.div_ceil(segment);
    let strips = strips(rows, n, steady).expect("a shape that was checked");
    let keys = if steady.is_none() { entropy::STEADY_KEYS } else { entropy::KEYS };
    for line in [&mut e.cur, &mut e.prev] {
        line.clear();
        line.resize(n + 2 * PAD, 0);
    }
    e.residuals.resize(n, 0);
    e.columns.begin(n);
    e.symbols.resize(rows * n, 0);
    e.counts.clear();
    e.counts.resize(4 * keys, 0);
    let bands = band_starts(rows);
    let edge = order.min(n);
    let mut band = 0;
    for t in 0..rows {
        // The first line of a band is predicted from itself alone, so that
        // the decoder can start every band at once.
        while bands[band] < t {
            band += 1;
        }
        let first = bands[band] == t;
        std::mem::swap(&mut e.cur, &mut e.prev);
        for (o, &v) in e.cur[PAD..PAD + n].iter_mut().zip(&x[t * n..(t + 1) * n]) {
            *o = v >> shift;
        }
        let set = if first || radius.is_none() { &e.starts } else { &e.fulls };
        for s in 0..segments {
            let (a, b) = (s * segment, ((s + 1) * segment).min(n));
            let p = set.get(s, order);
            predict::residuals::<K>(&e.cur, &e.prev, a, b, &p, range, steady, !first, &mut e.residuals);
        }
        // the first columns: from the column before; column 0, from the line
        for d in 0..edge {
            let predicted = match d {
                0 if first => 0,
                0 => e.prev[PAD],
                _ => e.cur[PAD + d - 1],
            };
            let v = e.cur[PAD + d];
            e.residuals[d] = if steady.has(d) {
                let above = if first { 0 } else { e.prev[PAD + d] };
                predict::steady_residual(v, predicted, e.cur[PAD + d - steady.period()], above)
            } else {
                predict::zigzag(v.wrapping_sub(predicted))
            };
        }
        let line = &mut e.symbols[t * n..(t + 1) * n];
        predict::symbols::<K>(&e.residuals[..n], &e.columns.contexts, steady, &mut e.columns.levels, line);
        e.columns.next(&strips);
        // four counters in turn: equal neighbours do not wait for each other
        let (c0, rest) = e.counts.split_at_mut(keys);
        let (c1, rest) = rest.split_at_mut(keys);
        let (c2, c3) = rest.split_at_mut(keys);
        let mut quads = line.chunks_exact(4);
        for q in &mut quads {
            c0[(q[0] >> entropy::KEY_SHIFT) as usize] += 1;
            c1[(q[1] >> entropy::KEY_SHIFT) as usize] += 1;
            c2[(q[2] >> entropy::KEY_SHIFT) as usize] += 1;
            c3[(q[3] >> entropy::KEY_SHIFT) as usize] += 1;
        }
        for &v in quads.remainder() {
            c0[(v >> entropy::KEY_SHIFT) as usize] += 1;
        }
    }

    let (counts, others) = e.counts.split_at_mut(keys);
    for others in others.chunks_exact(keys) {
        for (c, o) in counts.iter_mut().zip(others) {
            *c += o;
        }
    }
    e.writer.write::<K>(&e.symbols, counts, rows, &strips, steady, out)
}

/// Decompresses chunks, reusing its buffers from one to the next.
#[derive(Default)]
pub struct Decoder {
    kernel: Option<Kernel>,
    starts: Coefficients,
    fulls: Coefficients,
    reader: entropy::Reader,
    residuals: Vec<i16>,
    line: Vec<Lanes>,
    cur: Vec<Lanes>,
    prev: Vec<Lanes>,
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
    pub fn decode(&mut self, chunk: &[u8], samples: &mut [i16]) -> Result<ChunkInfo, Error> {
        let info = chunk::open(chunk, Codec::Raw, samples.len())?;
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
    fn decode_body(d: &mut Decoder, body: &[u8], info: &ChunkInfo, out: &mut [i16]) -> Result<(), Error> = decode_body_with
}

#[inline(always)]
fn decode_body_with<K: Isa>(d: &mut Decoder, body: &[u8], info: &ChunkInfo, out: &mut [i16]) -> Result<(), Error> {
    let (rows, n) = (info.rows, info.cols);
    let mut r = Bytes::new(body);
    let order = r.u8()? as usize;
    let radius = (r.u8()? as usize).checked_sub(1);
    let segment = r.u16()? as usize;
    let params = Params::new(order, radius).ok_or(Error::Corrupt("shape of the predictors"))?;
    if segment == 0 {
        return Err(Error::Corrupt("segments without columns"));
    }
    let steady = Steady::from_byte(r.u8()?).ok_or(Error::Corrupt("steady columns"))?;
    let strips = strips(rows, n, steady).ok_or(Error::Corrupt("chunk too narrow for this mode"))?;
    let segments = n.div_ceil(segment);
    d.starts.reset(order, 0);
    d.fulls.reset(order, params.time_taps());
    for _ in 0..segments {
        d.starts.read(&mut r)?;
        if radius.is_some() {
            d.fulls.read(&mut r)?;
        }
    }
    d.reader.begin(&mut r, &strips, steady)?;
    if !r.is_empty() {
        return Err(Error::Corrupt("extra bytes"));
    }
    let per_line = strips.width * STRIPS;
    d.residuals.resize(rows * per_line, 0);
    d.reader.decode::<K>(rows, &strips, &mut d.residuals)?;

    let shift = info.shift as u32;
    let range = SampleRange::new(shift);
    d.line.resize(strips.skipped + n, [0; BANDS]);
    for line in [&mut d.cur, &mut d.prev] {
        line.clear();
        line.resize(n + 2 * PAD, [0; BANDS]);
    }
    let bands = band_starts(rows);
    let edge = order.min(n);
    // The first bands are the longest: at line i of the bands, the bands that
    // still have one are the first ones. The lanes of the others are not used.
    for i in 0..bands[1] {
        let alive = (0..BANDS).take_while(|&b| bands[b] + i < bands[b + 1]).count();
        let at: [usize; BANDS] = std::array::from_fn(|b| if b < alive { bands[b] + i } else { 0 });
        predict::gather_bands::<K>(&d.residuals, &at, &strips, &mut d.line);
        let line = &d.line[strips.skipped..];
        for c in 0..edge {
            let before = match c {
                0 if i == 0 => [0; BANDS],
                0 => d.prev[PAD],
                _ => d.cur[PAD + c - 1],
            };
            d.cur[PAD + c] = predict::samples(&line[c], &before, &d.cur, &d.prev, c, steady);
        }
        let set = if i == 0 || radius.is_none() { &d.starts } else { &d.fulls };
        for s in 0..segments {
            let (a, b) = ((s * segment).max(edge), ((s + 1) * segment).min(n));
            if a < b {
                predict::rebuild::<K>(&mut d.cur, &d.prev, line, a, b, &set.get(s, order), range, steady);
            }
        }
        predict::scatter_bands::<K>(&d.cur[PAD..PAD + n], &at, alive, shift, out);
        std::mem::swap(&mut d.cur, &mut d.prev);
    }
    Ok(())
}
