//! Entropy coding of the phase residuals: static Huffman codes by context, and
//! one bit stream for each of 32 strips of columns.
//!
//! The symbol of a zig-zagged residual u gives its bit length and the bit under
//! its leading one, that is its size to half an octave: u itself below 2, then
//! 2 (s - 1) + that bit, with s = bit length of u. The s - 2 bits below follow
//! the code in the same stream.
//!
//! The context is a weighted mean of the symbols around the residual: a running
//! average of those of its column on the lines before, and the symbol of the
//! column before. Contexts next to each other share a code ([`Codes`]).

use crate::Error;
use crate::bits::Bytes;
use crate::codes::{Codes, MAX_TABLES};
use crate::huffman::{self, Bits, MAX_CODE, ROOM, SLOTS};
use crate::kernel::Isa;
use crate::strips::{self, LANES, STRIPS, Strips};

pub(crate) const SYMBOLS: usize = 64;
/// As the symbols, of which they are means.
pub(crate) const CONTEXTS: usize = 64;
const KEYS: usize = CONTEXTS * SYMBOLS;

const STREAMS: Error = Error::Corrupt("bit streams");

/// Bits that follow the code of a symbol.
const fn raw_bits(symbol: u32) -> u32 {
    if symbol < 4 { 0 } else { symbol / 2 - 1 }
}

/// Symbol of a zig-zagged residual.
#[inline(always)]
fn symbol(u: u32) -> u32 {
    let s = 32 - u.leading_zeros();
    if s < 2 { u } else { 2 * (s - 1) + (u >> (s - 2) & 1) }
}

/// The residual of each symbol whose raw bits are all zero.
const FIRST: [u32; SYMBOLS] = {
    let mut t = [0; SYMBOLS];
    let mut s = 0;
    while s < SYMBOLS as u32 {
        t[s as usize] = if s < 2 { s } else { (2 | (s & 1)) << raw_bits(s) };
        s += 1;
    }
    t
};

/// The averages move by 2^-RATE of the difference with the symbols of a line.
const RATE: u32 = 2;

/// Takes a line into the averages of the columns. They are in 1/16 of a symbol,
/// and `symbols` as well; on the first line they become the symbols.
#[inline(always)]
fn average(averages: &mut [u32], symbols: &[u32], first_line: bool) {
    let rate = if first_line { 0 } else { RATE };
    for (a, &s) in averages.iter_mut().zip(symbols) {
        *a = (*a as i32 + ((s as i32 - *a as i32) >> rate)) as u32;
    }
}

/// The context, from the average of the column and 16 times the symbol on its
/// left (or the average again in the first column of a strip): below
/// [`CONTEXTS`] since both are at most 16 x 63.
#[inline(always)]
fn context(average: u32, left: u32) -> u32 {
    (3 * average + left) >> 6
}

/// Buffers of the encoder.
#[derive(Default)]
pub(crate) struct Writer {
    averages: Vec<u32>,
    /// 16 times the symbols of a line, after a 0.
    symbols: Vec<u32>,
    /// Context x SYMBOLS + symbol of every sample, then LANES more values.
    keys: Vec<u16>,
    counts: Vec<u32>,
    /// Per key, as [`Codes::expand`] gives them.
    codes: Vec<u32>,
    streams: Vec<u8>,
}

impl Writer {
    /// Starts a chunk of `rows` lines of `n` columns.
    pub(crate) fn begin(&mut self, rows: usize, n: usize) {
        self.symbols.clear();
        self.symbols.resize(n + 1, 0);
        self.averages.clear();
        self.averages.resize(n, 0);
        self.keys.resize(rows * n + LANES, 0);
        self.counts.clear();
        self.counts.resize(4 * KEYS, 0);
    }

    /// Counts the symbols of line `t`.
    #[inline(always)]
    pub(crate) fn count<K: Isa>(&mut self, t: usize, u: &[u32], strips: &Strips) {
        let n = u.len();
        let symbols = &mut self.symbols[1..n + 1];
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `K::AVX2`, and both slices have n values.
        let first = if K::AVX2 { unsafe { avx2::symbols(u, symbols) } } else { 0 };
        #[cfg(not(target_arch = "x86_64"))]
        let first = 0;
        for (s, &u) in symbols[first..].iter_mut().zip(&u[first..]) {
            *s = 16 * symbol(u);
        }
        let averages = &mut self.averages[..n];
        let keys = &mut self.keys[t * n..(t + 1) * n];
        for ((key, &a), &[left, s]) in keys.iter_mut().zip(&*averages).zip(self.symbols.array_windows()) {
            *key = (context(a, left) * SYMBOLS as u32 + s / 16) as u16;
        }
        for (d, _) in strips.iter() {
            keys[d] = (context(averages[d], averages[d]) * SYMBOLS as u32 + self.symbols[d + 1] / 16) as u16;
        }
        average(averages, &self.symbols[1..], t == 0);
        // four counters in turn: equal neighbours do not wait for each other
        let (c0, rest) = self.counts.split_at_mut(KEYS);
        let (c1, rest) = rest.split_at_mut(KEYS);
        let (c2, c3) = rest.split_at_mut(KEYS);
        let mut quads = keys.chunks_exact(4);
        for q in &mut quads {
            c0[q[0] as usize] += 1;
            c1[q[1] as usize] += 1;
            c2[q[2] as usize] += 1;
            c3[q[3] as usize] += 1;
        }
        for &k in quads.remainder() {
            c0[k as usize] += 1;
        }
    }

    /// Writes the codes and the streams of the residuals `u`, whose lines
    /// were all counted. `u` has [`OVERRUN`] values more, that do not count.
    #[inline(always)]
    pub(crate) fn finish<K: Isa>(&mut self, u: &[u32], rows: usize, n: usize, strips: &Strips, out: &mut Vec<u8>) {
        assert!(u.len() == rows * n + OVERRUN && self.keys.len() == rows * n + LANES);
        let (counts, rest) = self.counts.split_at_mut(KEYS);
        for more in rest.chunks_exact(KEYS) {
            for (a, b) in counts.iter_mut().zip(more) {
                *a += b;
            }
        }
        let codes = Codes::<CONTEXTS, SYMBOLS>::new(counts.as_chunks().0);
        codes.write(out);
        self.codes.clear();
        codes.expand(raw_bits, &mut self.codes);
        assert!(self.codes.len() == KEYS);

        // a code and its raw bits take at most 11 + 30 bits; room for the last
        // write of every stream
        let room = |i: usize| strips.start[i] * rows * 6 + i * ROOM;
        if self.streams.len() < room(STRIPS) {
            self.streams.resize(room(STRIPS), 0);
        }
        let mut streams = [Bits::default(); STRIPS];
        for t in 0..rows {
            for (i, bits) in streams.iter_mut().enumerate() {
                let columns = t * n + strips.start[i]..t * n + strips.start[i + 1];
                let stream = &mut self.streams[room(i)..room(i + 1)];
                #[cfg(target_arch = "x86_64")]
                if K::AVX2 {
                    // SAFETY: `K::AVX2`; `u` and `keys` have 8 values after the
                    // last column; the keys are below KEYS, the length of
                    // `codes`; `stream` has ROOM bytes more than the 6 that a
                    // sample does not fill.
                    unsafe { avx2::write(u, &self.keys, columns, &self.codes, bits, stream) };
                    continue;
                }
                for (&u, &key) in u[columns.clone()].iter().zip(&self.keys[columns]) {
                    let (word, len) = code_and_raw(u, key, &self.codes);
                    bits.put(word, len, stream);
                }
            }
        }
        strips::write_lengths(&streams.map(|bits| bits.len()), out);
        for (i, bits) in streams.iter().enumerate() {
            out.extend_from_slice(&self.streams[room(i)..][..bits.len()]);
        }
    }
}

/// The code of a residual followed by its raw bits, and their number.
#[inline(always)]
fn code_and_raw(u: u32, key: u16, codes: &[u32]) -> (u64, u32) {
    let code = codes[key as usize];
    let (len, all) = (code >> 16 & 15, code >> 24);
    ((code & 0xFFFF) as u64 | (u as u64) << len & ((1 << all) - 1), all)
}

/// Buffers of the decoder.
#[derive(Default)]
pub(crate) struct Reader {
    /// Per code and next 11 bits: length of the code (4 bits), symbol (6 bits),
    /// and bits of the whole sample (6 bits).
    slots: Vec<u16>,
    /// First slot of the code of every context.
    tables: [[u32; CONTEXTS / 2]; 2],
    /// Averages of the columns; for the vector kernel step after step, that is
    /// column j of the 32 strips together.
    averages: Vec<u32>,
    /// 16 times the symbols of a line, in the portable code; its residuals,
    /// step after step, in the vector kernel.
    line: Vec<u32>,
    first_line: bool,
    /// The streams, then the bytes that a line may read past their end.
    bytes: Vec<u8>,
    /// First byte and end of every stream.
    first: [u32; STRIPS],
    end: [u32; STRIPS],
    /// Next bit of every stream, from its first byte.
    at: [u32; STRIPS],
}

/// Most bits of a sample: a code and 30 raw bits.
const MAX_SAMPLE: usize = MAX_CODE as usize + raw_bits(SYMBOLS as u32 - 1) as usize;

/// Values that [`Reader::line`] may write after the last column.
pub(crate) const OVERRUN: usize = LANES;
/// Strips that the portable code reads in turn.
const TOGETHER: usize = 8;

impl Reader {
    /// Reads the codes, and finds the streams.
    pub(crate) fn begin(&mut self, r: &mut Bytes, strips: &Strips) -> Result<(), Error> {
        let (map, codes) = Codes::<CONTEXTS, SYMBOLS>::read(r)?;
        for (table, &code) in self.tables.as_flattened_mut().iter_mut().zip(&map) {
            *table = code as u32 * SLOTS as u32;
        }
        // A code without symbols reads symbol 0: no valid chunk uses it. One
        // slot more, since the vector kernel reads them by two.
        self.slots.resize(MAX_TABLES * SLOTS + 1, 0);
        for (slots, lengths) in self.slots.as_chunks_mut::<SLOTS>().0.iter_mut().zip(&codes) {
            match lengths {
                Some(lengths) => {
                    let entry = |s, l| (l | (s as u32) << 4 | (l + raw_bits(s as u32)) << 10) as u16;
                    huffman::fill(slots, lengths, entry);
                }
                None => slots.fill(0),
            }
        }
        // whole blocks of 8 steps
        let values = strips.width.next_multiple_of(8) * STRIPS;
        self.averages.clear();
        self.averages.resize(values, 0);
        self.line.resize(values, 0);
        self.first_line = true;
        let lens = strips::read_lengths(r)?;
        let padding = strips.width * MAX_SAMPLE / 8 + 16;
        self.bytes.clear();
        for (i, len) in lens.into_iter().enumerate() {
            let stream = r.take(len)?;
            self.first[i] = self.bytes.len() as u32;
            self.bytes.extend_from_slice(stream);
            // The vector kernel has signed 32-bit positions; a chunk of an
            // encoder is smaller than its samples, at most 2^30 bytes.
            if self.bytes.len() > i32::MAX as usize - padding {
                return Err(STREAMS);
            }
            self.end[i] = self.bytes.len() as u32;
        }
        self.bytes.resize(self.bytes.len() + padding, 0);
        self.at = [0; STRIPS];
        Ok(())
    }

    /// Decodes the residuals of the next line into the first values of `u`,
    /// which has [`OVERRUN`] more.
    #[inline(always)]
    pub(crate) fn line<K: Isa>(&mut self, strips: &Strips, u: &mut [u32]) -> Result<(), Error> {
        assert!(self.slots.len() > MAX_TABLES * SLOTS && u.len() >= strips.start[STRIPS] + OVERRUN);
        let values = strips.width.next_multiple_of(8) * STRIPS;
        assert!(self.averages.len() == values && self.line.len() == values);
        #[cfg(target_arch = "x86_64")]
        if K::AVX2 {
            // SAFETY: `K::AVX2`; the size of the buffers was just checked, the
            // codes of `tables` are below MAX_TABLES, and at the start of a
            // line every stream is inside its bytes: a line reads at most
            // `width` samples from there, and the padding of `begin` follows.
            unsafe { avx2::line(self, strips, u) };
        }
        if !K::AVX2 {
            for first in (0..STRIPS).step_by(TOGETHER) {
                self.strips(first, strips, u);
            }
            average(&mut self.averages, &self.line, self.first_line);
        }
        self.first_line = false;
        // Checked after every line: the reads rely on it.
        for i in 0..STRIPS {
            self.first[i] += self.at[i] / 8;
            self.at[i] %= 8;
            if 8 * self.first[i] as u64 + self.at[i] as u64 > 8 * self.end[i] as u64 {
                return Err(STREAMS);
            }
        }
        Ok(())
    }

    /// Checks that every stream was read to its end, but for the zero bits
    /// that fill its last byte.
    pub(crate) fn finish(&self) -> Result<(), Error> {
        let finished = |i: usize| {
            let at = 8 * self.first[i] as usize + self.at[i] as usize;
            huffman::finished(&self.bytes, at, self.end[i] as usize)
        };
        if (0..STRIPS).all(finished) { Ok(()) } else { Err(STREAMS) }
    }

    /// One line of TOGETHER strips from number `first`, sample after sample in
    /// turn: a sample waits for the one on its left, not for those of the other
    /// strips.
    #[inline(always)]
    fn strips(&mut self, first: usize, strips: &Strips, u: &mut [u32]) {
        let columns: [_; TOGETHER] = std::array::from_fn(|l| strips.columns(first + l));
        let bytes: [_; TOGETHER] = std::array::from_fn(|l| &self.bytes[self.first[first + l] as usize..]);
        let mut at: [usize; TOGETHER] = std::array::from_fn(|l| self.at[first + l] as usize);
        let mut left: [u32; TOGETHER] = columns.clone().map(|c| self.averages[c.start]);
        let mut sample = |l: usize, d: usize| {
            let word = u64::from_le_bytes(*bytes[l][at[l] / 8..].first_chunk().unwrap()) >> (at[l] % 8);
            let table = self.tables.as_flattened()[context(self.averages[d], left[l]) as usize];
            let slot = self.slots[table as usize + (word as usize & (SLOTS - 1))] as u32;
            let (len, s, all) = (slot & 15, slot >> 4 & 63, slot >> 10);
            u[d] = FIRST[s as usize] | ((word & ((1u64 << all) - 1)) >> len) as u32;
            left[l] = 16 * s;
            self.line[d] = left[l];
            at[l] += all as usize;
        };
        let common = columns.iter().map(|c| c.len()).min().unwrap_or(0);
        for j in 0..common {
            for (l, c) in columns.iter().enumerate() {
                sample(l, c.start + j);
            }
        }
        for (l, c) in columns.iter().enumerate() {
            for d in c.start + common..c.end {
                sample(l, d);
            }
        }
        for (l, at) in at.into_iter().enumerate() {
            self.at[first + l] = at as u32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::huffman::avx2::{MAX_WORD, put8};
    use crate::kernel::transpose8;
    use crate::strips::FIRST_LANES;
    use core::arch::x86_64::*;

    /// 16 times the symbols, by 8 columns; returns the first column left.
    ///
    /// # Safety
    /// Both slices have the same length.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn symbols(u: &[u32], symbols: &mut [u32]) -> usize {
        let mut d = 0;
        while d + 8 <= u.len() {
            // SAFETY: 8 values at d in both slices.
            unsafe {
                let u = _mm256_loadu_si256(u.as_ptr().add(d).cast());
                // The exponent and the first bit of the mantissa of the
                // conversion to f32. Clearing the second bit under the leading
                // one keeps it from rounding up to them.
                let v = _mm256_cvtepi32_ps(_mm256_andnot_si256(_mm256_srli_epi32(u, 2), u));
                let s = _mm256_srli_epi32(_mm256_castps_si256(v), 22);
                let s = _mm256_sub_epi32(s, _mm256_set1_epi32(2 * 127));
                // 0 and 1 are themselves
                let s = _mm256_max_epi32(s, _mm256_min_epu32(u, _mm256_set1_epi32(1)));
                // from 2^31 on, the conversion sees a negative number
                let largest = _mm256_add_epi32(_mm256_srli_epi32(u, 30), _mm256_set1_epi32(60));
                let (s, largest) = (_mm256_castsi256_ps(s), _mm256_castsi256_ps(largest));
                let s = _mm256_castps_si256(_mm256_blendv_ps(s, largest, _mm256_castsi256_ps(u)));
                _mm256_storeu_si256(symbols.as_mut_ptr().add(d).cast(), _mm256_slli_epi32(s, 4));
            }
            d += 8;
        }
        d
    }

    /// Appends the samples of some columns, by 8.
    ///
    /// # Safety
    /// `u` and `keys` have 8 values after the last of the columns, the keys are
    /// below the length of `codes`, and `out` has ROOM bytes after the last one
    /// that the samples fill.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline]
    pub(super) unsafe fn write(
        u: &[u32],
        keys: &[u16],
        columns: std::ops::Range<usize>,
        codes: &[u32],
        bits: &mut Bits,
        out: &mut [u8],
    ) {
        for d in columns.clone().step_by(8) {
            // SAFETY: 8 values at d in both slices, and keys inside `codes`.
            // Those past the last column become nothing: an empty code.
            let (v, code) = unsafe {
                let lanes = _mm256_loadu_si256(FIRST_LANES[(columns.end - d).min(8)].as_ptr().cast());
                let key = _mm256_cvtepu16_epi32(_mm_loadu_si128(keys.as_ptr().add(d).cast()));
                let code = _mm256_i32gather_epi32::<4>(codes.as_ptr().cast(), key);
                (_mm256_loadu_si256(u.as_ptr().add(d).cast()), _mm256_and_si256(code, lanes))
            };
            let all = _mm256_srli_epi32(code, 24);
            let long = _mm256_cmpgt_epi32(all, _mm256_set1_epi32(MAX_WORD));
            if _mm256_testz_si256(long, long) == 0 {
                for i in d..columns.end.min(d + 8) {
                    let (word, len) = code_and_raw(u[i], keys[i], codes);
                    bits.put(word, len, out);
                }
                continue;
            }
            // as `code_and_raw`
            let len = _mm256_and_si256(_mm256_srli_epi32(code, 16), _mm256_set1_epi32(15));
            let word = _mm256_or_si256(
                _mm256_blend_epi16(code, _mm256_setzero_si256(), 0b1010_1010),
                _mm256_sllv_epi32(v, len),
            );
            let word = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), all), word);
            // SAFETY: the caller's.
            unsafe { put8(bits, word, all, out) };
        }
    }

    struct Tables {
        slots: *const i32,
        tables: *const i32,
        bytes: *const u8,
        /// How fast the averages move.
        rate: __m128i,
    }

    struct Group {
        /// First byte of the streams, next bit, 16 times the symbols on the
        /// left.
        first: __m256i,
        at: __m256i,
        left: __m256i,
        /// Strips that have the last column.
        lanes: __m256i,
    }

    /// The bits of 8 samples from their raw bits on: 32 of them.
    ///
    /// # Safety
    /// 8 bytes can be read at each position.
    #[target_feature(enable = "avx2")]
    #[cold]
    #[inline(never)]
    unsafe fn long_raw(bytes: *const u8, first: __m256i, at: __m256i) -> __m256i {
        let byte = _mm256_add_epi32(first, _mm256_srli_epi32(at, 3));
        let bit = _mm256_and_si256(at, _mm256_set1_epi32(7));
        let half = |byte: __m128i, bit: __m128i| {
            // SAFETY: the caller's.
            let word = unsafe { _mm256_i32gather_epi64::<1>(bytes.cast(), byte) };
            let word = _mm256_srlv_epi64(word, _mm256_cvtepu32_epi64(bit));
            _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(word, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0)))
        };
        let low = half(_mm256_castsi256_si128(byte), _mm256_castsi256_si128(bit));
        let high = half(_mm256_extracti128_si256(byte, 1), _mm256_extracti128_si256(bit, 1));
        _mm256_set_m128i(high, low)
    }

    /// One column of 8 strips.
    ///
    /// # Safety
    /// `averages` and `out` point to 8 values; 4 bytes can be read at the
    /// position of every stream, and 8 bytes 11 bits further; the slots cover
    /// every code of the tables.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn step<const FIRST: bool, const LAST: bool>(
        group: &mut Group,
        t: &Tables,
        averages: *mut __m256i,
        out: *mut __m256i,
    ) {
        // SAFETY: the caller's.
        let average = unsafe { _mm256_loadu_si256(averages) };
        // as `context`
        let three = _mm256_add_epi32(average, _mm256_add_epi32(average, average));
        let context = _mm256_srli_epi32(_mm256_add_epi32(three, if FIRST { average } else { group.left }), 6);
        let byte = _mm256_add_epi32(group.first, _mm256_srli_epi32(group.at, 3));
        // SAFETY: the contexts are below CONTEXTS; the rest is the caller's.
        let (table, word) = unsafe {
            (_mm256_i32gather_epi32::<4>(t.tables, context), _mm256_i32gather_epi32::<1>(t.bytes.cast(), byte))
        };
        // 25 bits or more
        let word = _mm256_srlv_epi32(word, _mm256_and_si256(group.at, _mm256_set1_epi32(7)));
        let index = _mm256_add_epi32(table, _mm256_and_si256(word, _mm256_set1_epi32(SLOTS as i32 - 1)));
        // SAFETY: the caller's; two slots are read, the first one counts.
        let slot = unsafe { _mm256_i32gather_epi32::<2>(t.slots, index) };
        let len = _mm256_and_si256(slot, _mm256_set1_epi32(15));
        let symbol = _mm256_and_si256(slot, _mm256_set1_epi32(0x3F0));
        let mut all = _mm256_and_si256(_mm256_srli_epi32(slot, 10), _mm256_set1_epi32(63));
        let k = _mm256_sub_epi32(all, len);
        let mut raw = _mm256_srlv_epi32(word, len);
        let long = _mm256_cmpgt_epi32(all, _mm256_set1_epi32(25));
        if _mm256_testz_si256(long, long) == 0 {
            // SAFETY: the caller's.
            raw = unsafe { long_raw(t.bytes, group.first, _mm256_add_epi32(group.at, len)) };
        }
        let raw = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), k), raw);
        // the two bits above the raw ones: the last one of the symbol under a
        // one, but for the symbols 0 and 1
        let s = _mm256_srli_epi32(symbol, 4);
        let leading = _mm256_and_si256(_mm256_min_epu32(s, _mm256_set1_epi32(2)), _mm256_set1_epi32(2));
        let top = _mm256_or_si256(_mm256_and_si256(s, _mm256_set1_epi32(1)), leading);
        let u = _mm256_or_si256(_mm256_sllv_epi32(top, k), raw);
        if LAST {
            all = _mm256_and_si256(all, group.lanes);
        }
        group.at = _mm256_add_epi32(group.at, all);
        group.left = symbol;
        let moved = _mm256_add_epi32(average, _mm256_sra_epi32(_mm256_sub_epi32(symbol, average), t.rate));
        // SAFETY: the caller's.
        unsafe {
            _mm256_storeu_si256(averages, moved);
            _mm256_storeu_si256(out, u);
        }
    }

    /// One line of all strips.
    ///
    /// # Safety
    /// `r.averages` and `r.line` have 32 values per step, up to a multiple of
    /// 8 steps; `out` has OVERRUN values after the last column; every stream
    /// is inside its bytes, with room for a line after the last one; the slots
    /// cover every code of the tables.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn line(r: &mut Reader, strips: &Strips, out: &mut [u32]) {
        const GROUPS: usize = STRIPS / LANES;
        let w = strips.width;
        let mut groups: [Group; GROUPS] = std::array::from_fn(|g| {
            let full: [i32; LANES] =
                std::array::from_fn(|l| if strips.columns(g * LANES + l).len() == w { -1 } else { 0 });
            // SAFETY: 8 strips are 32 bytes.
            unsafe {
                Group {
                    first: _mm256_loadu_si256(r.first.as_ptr().add(g * LANES).cast()),
                    at: _mm256_loadu_si256(r.at.as_ptr().add(g * LANES).cast()),
                    left: _mm256_setzero_si256(),
                    lanes: _mm256_loadu_si256(full.as_ptr().cast()),
                }
            }
        });
        let tables = Tables {
            slots: r.slots.as_ptr().cast(),
            tables: r.tables.as_ptr().cast(),
            bytes: r.bytes.as_ptr(),
            rate: _mm_cvtsi32_si128(if r.first_line { 0 } else { RATE as i32 }),
        };
        let (averages, line) = (r.averages.as_mut_ptr(), r.line.as_mut_ptr());
        macro_rules! step {
            ($first:literal, $last:literal, $j:expr) => {
                for (g, group) in groups.iter_mut().enumerate() {
                    let o = ($j * GROUPS + g) * LANES;
                    // SAFETY: `o + 8` is at most w * 32, and a line takes at
                    // most MAX_SAMPLE bits per step from a stream.
                    unsafe { step::<$first, $last>(group, &tables, averages.add(o).cast(), line.add(o).cast()) };
                }
            };
        }
        if w == 1 {
            step!(true, true, 0);
        } else {
            step!(true, false, 0);
            for j in 1..w - 1 {
                step!(false, false, j);
            }
            step!(false, true, w - 1);
        }
        for (g, group) in groups.iter().enumerate() {
            // SAFETY: 8 strips are 32 bytes.
            unsafe { _mm256_storeu_si256(r.at.as_mut_ptr().add(g * LANES).cast(), group.at) };
        }
        // From steps to columns, by blocks of 8. The last block may write past
        // the end of its strip, over the first columns of the next ones: so it
        // comes first, and the strips in order.
        let last = (w - 1) / 8;
        for g in 0..GROUPS {
            for block in std::iter::once(last).chain(0..last) {
                // SAFETY: the steps are inside `line`; the last strip writes at
                // most 7 values after the last column.
                unsafe {
                    let columns = transpose8(std::array::from_fn(|q| {
                        _mm256_loadu_si256(line.add(((8 * block + q) * GROUPS + g) * LANES).cast())
                    }));
                    for (l, columns) in columns.into_iter().enumerate() {
                        let d = strips.start[g * LANES + l] + 8 * block;
                        _mm256_storeu_si256(out.as_mut_ptr().add(d).cast(), columns);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values around every power of two and every half between two.
    fn values() -> Vec<u32> {
        let mut v: Vec<u32> = (0..2000).collect();
        for s in 8..32 {
            for middle in [1u32 << s, 3 << (s - 1)] {
                v.extend((0..200).flat_map(|i| [middle.wrapping_sub(i), middle.wrapping_add(i)]));
            }
        }
        v.extend((0..200).map(|i| u32::MAX - i));
        v
    }

    #[test]
    fn a_symbol_and_its_raw_bits_give_the_residual() {
        for u in values() {
            let s = symbol(u);
            let raw = raw_bits(s);
            assert!(s < SYMBOLS as u32 && raw <= 30);
            assert_eq!(FIRST[s as usize] | (u & ((1 << raw) - 1)), u);
        }
        assert_eq!(symbol(u32::MAX), 63);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_vector_symbols_are_the_same() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let u = values();
        let mut symbols = vec![0u32; u.len()];
        // SAFETY: AVX2 was just detected; the lengths are the same.
        let done = unsafe { avx2::symbols(&u, &mut symbols) };
        assert!(done > u.len() - 8);
        for (&u, &s) in u[..done].iter().zip(&symbols) {
            assert_eq!(16 * symbol(u), s, "{u}");
        }
    }
}
