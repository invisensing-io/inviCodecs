//! Entropy coding of the residuals: static Huffman codes, one bit stream for
//! each of 32 strips of columns.
//!
//! The streams are independent of each other. In a stream, a symbol is its
//! code then its raw bits, at most 24 bits for a residual alone and 43 for a
//! pair: one read gives both, and the next symbol starts right after them.
//! The decoder advances the 32 strips side by side.

use super::context::{self, CONTEXTS};
use super::model::{self, CLASSES, PAIR_CLASSES, PAIR_SUMS, PAIR_SYMBOLS, STEADY_CLASSES, bit_length, level};
use super::predict::Steady;
use crate::Error;
use crate::bits::Bytes;
use crate::codes::Codes;
use crate::huffman::{self, Bits, ROOM, SLOTS};
use crate::kernel::Isa;
use crate::strips::{self, LANES, STRIPS, Strips};

const STREAMS: Error = Error::Corrupt("bit streams");

/// What the encoder keeps of a residual: raw bits (15), and the key above:
/// context x CLASSES + class, or for a steady column
/// STEADY_KEYS + context x STEADY_CLASSES + class.
pub(crate) const KEY_SHIFT: u32 = 15;
pub(crate) const STEADY_KEYS: usize = CONTEXTS * CLASSES;
pub(crate) const KEYS: usize = STEADY_KEYS + CONTEXTS * STEADY_CLASSES;

/// The residual of a symbol of a column that is not steady.
#[inline(always)]
fn residual(symbol: u32) -> u32 {
    model::base((symbol >> KEY_SHIFT) as usize % CLASSES) + (symbol & 0x7FFF)
}

/// Buffers of the encoder.
#[derive(Default)]
pub(crate) struct Writer {
    codes: Vec<u32>,
    streams: Vec<u8>,
    pairs: Vec<Pair>,
}

/// A pair of residuals: its raw bits, their number, its key.
#[derive(Clone, Copy, Default)]
struct Pair {
    raw: u32,
    count: u16,
    key: u16,
}

/// Below this number of bits per residual, pairs are worth a try.
const TRY_PAIRS: u64 = 4;

impl Writer {
    /// Writes the codes and the streams of `symbols` (`rows` lines of columns),
    /// of which `counts` has the number of each key. With steady columns, writes
    /// nothing and returns false if the residuals are small enough to try pairs,
    /// which such a chunk cannot have.
    #[inline(always)]
    pub(crate) fn write<K: Isa>(
        &mut self,
        symbols: &[u32],
        counts: &[u32],
        rows: usize,
        strips: &Strips,
        steady: Steady,
        out: &mut Vec<u8>,
    ) -> bool {
        assert!(
            symbols.len() == rows * strips.start[STRIPS]
                && (counts.len() == KEYS || steady.is_none() && counts.len() == STEADY_KEYS)
        );
        let (counts, steady_counts) = counts.split_at(STEADY_KEYS);
        let mut bits = 0;
        let codes = (steady.period() != 1).then(|| {
            let counts = counts.as_chunks::<CLASSES>().0;
            let codes = Codes::<CONTEXTS, CLASSES>::new(counts);
            bits += codes.bits + raw_total(counts, model::raw_bits);
            codes
        });
        let steady_codes = (!steady.is_none()).then(|| {
            let counts = steady_counts.as_chunks::<STEADY_CLASSES>().0;
            let codes = Codes::<CONTEXTS, STEADY_CLASSES>::new(counts);
            bits += codes.bits + raw_total(counts, model::steady_raw_bits);
            codes
        });
        // 3 bytes a residual, and room for the last write
        let room = rows * strips.width * 3 + ROOM;
        let mut streams = [Bits::default(); STRIPS];
        if bits < TRY_PAIRS * symbols.len() as u64 {
            if !steady.is_none() {
                return false;
            }
            let (pairs, raw) = self.pair(symbols, rows, strips);
            if pairs.bits + raw < bits {
                out.push(2);
                pairs.write(out);
                // the raw bits of a pair do not depend on its symbol alone
                self.codes.clear();
                pairs.expand(|_| 0, &mut self.codes);
                // at most 43 bits for two residuals, or for one that is alone
                let room = rows * strips.width.div_ceil(2) * 6 + ROOM;
                self.streams.resize(room * STRIPS, 0);
                let mut pairs = self.pairs.iter();
                for _ in 0..rows {
                    for (i, (stream, bits)) in self.streams.chunks_exact_mut(room).zip(&mut streams).enumerate() {
                        let half = strips.columns(i).len().div_ceil(2);
                        for p in pairs.by_ref().take(half) {
                            let code = self.codes[p.key as usize];
                            let len = code >> 16 & 15;
                            bits.put((code & 0xFFFF) as u64 | (p.raw as u64) << len, len + p.count as u32, stream);
                        }
                    }
                }
                self.finish(streams, room, out);
                return true;
            }
        }
        out.push(1);
        self.codes.clear();
        match &codes {
            Some(codes) => {
                codes.write(out);
                codes.expand(|class| model::raw_bits(class as usize), &mut self.codes);
            }
            None => self.codes.resize(STEADY_KEYS, 0),
        }
        match &steady_codes {
            Some(codes) => {
                codes.write(out);
                codes.expand(|class| model::steady_raw_bits(class as usize), &mut self.codes);
            }
            None => self.codes.resize(KEYS, 0),
        }
        self.streams.resize(room * STRIPS, 0);
        for line in symbols.chunks_exact(strips.start[STRIPS]) {
            for (i, (stream, bits)) in self.streams.chunks_exact_mut(room).zip(&mut streams).enumerate() {
                let symbols = &line[strips.columns(i)];
                #[cfg(target_arch = "x86_64")]
                if K::AVX2 {
                    assert!(self.codes.len() == KEYS);
                    // SAFETY: `K::AVX2`; the keys were counted, so they are
                    // below KEYS, the length of `codes`; `stream` has ROOM
                    // bytes more than the 3 that a symbol does not fill.
                    unsafe { avx2::write(symbols, &self.codes, bits, stream) };
                    continue;
                }
                for &v in symbols {
                    let code = self.codes[(v >> KEY_SHIFT) as usize];
                    let len = code >> 16 & 15;
                    let word = code & 0xFFFF | (v & 0x7FFF) << len;
                    bits.put(word as u64, code >> 24, stream);
                }
            }
        }
        self.finish(streams, room, out);
        true
    }

    /// Makes the pairs, their codes, and counts their raw bits.
    #[inline(always)]
    fn pair(&mut self, symbols: &[u32], rows: usize, strips: &Strips) -> (Codes<PAIR_SUMS, PAIR_SYMBOLS>, u64) {
        let n = strips.start[STRIPS];
        let mut counts = vec![[0u32; PAIR_SYMBOLS]; PAIR_SUMS];
        let mut raw_bits = 0;
        self.pairs.clear();
        self.pairs.reserve(rows * strips.width.div_ceil(2) * STRIPS);
        // bit lengths of the line before, with a 0 after each strip
        let mut up = vec![0u8; n + STRIPS + 1];
        for line in symbols.chunks_exact(n).take(rows) {
            for i in 0..STRIPS {
                let residuals = &line[strips.columns(i)];
                let up = &mut up[strips.start[i] + i..][..residuals.len() + 1];
                let mut left = up[0];
                for (d, two) in residuals.chunks(2).enumerate() {
                    let (a, b) = (residual(two[0]), two.get(1).map_or(0, |&s| residual(s)));
                    let ((ca, ka), (cb, kb)) = (model::pair_class(a), model::pair_class(b));
                    let above = &mut up[2 * d..2 * d + 2];
                    let sum = (above[0] + above[1] + left) as usize;
                    let symbol = (ca << 4 | cb) as usize;
                    counts[sum][symbol] += 1;
                    let raw = a & ((1 << ka) - 1) | (b & ((1 << kb) - 1)) << ka;
                    raw_bits += (ka + kb) as u64;
                    self.pairs.push(Pair { raw, count: (ka + kb) as u16, key: (sum * PAIR_SYMBOLS + symbol) as u16 });
                    left = bit_length(b) as u8;
                    (above[0], above[1]) = (bit_length(a) as u8, left);
                }
            }
        }
        (Codes::new(&counts), raw_bits)
    }

    /// The length of every stream, then the streams.
    fn finish(&self, streams: [Bits; STRIPS], room: usize, out: &mut Vec<u8>) {
        strips::write_lengths(&streams.map(|s| s.len()), out);
        for (s, bytes) in streams.iter().zip(self.streams.chunks_exact(room)) {
            out.extend_from_slice(&bytes[..s.len()]);
        }
    }
}

/// Raw bits of the residuals counted, with `raw_bits` for each class.
fn raw_total<const N: usize>(counts: &[[u32; N]], raw_bits: impl Fn(usize) -> u32) -> u64 {
    counts.iter().flat_map(|c| c.iter().enumerate()).map(|(s, &c)| raw_bits(s) as u64 * c as u64).sum()
}

/// The codes of a chunk, for the decoder.
#[derive(Default)]
struct Tables {
    /// Per code and next 11 bits. Alone: length of the code (4 bits), number
    /// of raw bits (4), level of the residual (5), its first value.
    /// Pairs: length of the code (4 bits), numbers of raw bits (5 each), first
    /// values (7 each).
    slots: Vec<u32>,
    /// Code of every context, for the vector kernel by 16.
    map: [[u8; 16]; 4],
}

impl Tables {
    fn build<const S: usize, const N: usize>(
        &mut self,
        r: &mut Bytes,
        entry: impl Fn(usize, u32) -> u32,
    ) -> Result<(), Error> {
        let (map, codes) = Codes::<S, N>::read(r)?;
        self.map.as_flattened_mut()[..S].copy_from_slice(&map);
        self.map.as_flattened_mut()[S..].fill(0);
        // a code without symbols decodes as anything: no valid chunk uses it
        self.slots.clear();
        self.slots.resize(codes.len() * SLOTS, 0);
        for (slots, lengths) in self.slots.as_chunks_mut::<SLOTS>().0.iter_mut().zip(&codes) {
            if let Some(lengths) = lengths {
                huffman::fill(slots, lengths, &entry);
            }
        }
        Ok(())
    }

    /// The entry of the next symbol of a stream.
    #[inline(always)]
    fn entry(&self, context: u8, word: u64) -> u32 {
        let table = self.map.as_flattened()[context as usize & 63] as usize;
        self.slots[table * SLOTS + (word as usize & (SLOTS - 1))]
    }

    fn is_whole(&self) -> bool {
        self.map.as_flattened().iter().all(|&t| (t as usize + 1) * SLOTS <= self.slots.len())
    }
}

/// Entry of a residual alone.
fn entry(len: u32, raw_bits: u32, first: u32) -> u32 {
    len | raw_bits << 4 | level(first & 0xFFFF) << 8 | first << 13
}

/// Buffers of the decoder.
#[derive(Default)]
pub(crate) struct Reader {
    pairs: bool,
    steady: Steady,
    /// The codes, and the ones of the steady columns.
    tables: [Tables; 2],
    /// The streams, then the bytes that a line may read past their end.
    bytes: Vec<u8>,
    /// First byte and end of every stream.
    first: [u32; STRIPS],
    end: [u32; STRIPS],
    /// Next bit of every stream.
    at: [u32; STRIPS],
    /// For residuals alone.
    steps: context::Steps,
    /// For pairs: bit lengths of the line before, step after step.
    up: Vec<u8>,
}

/// Most bytes that a line of a stream takes, and a last read.
fn padding(strips: &Strips) -> usize {
    strips.width * 6 + 16
}

impl Reader {
    /// Reads the codes, and finds the streams.
    pub(crate) fn begin(&mut self, r: &mut Bytes, strips: &Strips, steady: Steady) -> Result<(), Error> {
        let [tables, steady_tables] = &mut self.tables;
        self.steady = steady;
        match r.u8()? {
            1 => {
                self.pairs = false;
                if steady.period() != 1 {
                    tables.build::<CONTEXTS, CLASSES>(r, |s, len| entry(len, model::raw_bits(s), model::base(s)))?;
                }
                if !steady.is_none() {
                    steady_tables.build::<CONTEXTS, STEADY_CLASSES>(r, |s, len| {
                        entry(len, model::steady_raw_bits(s), model::steady_base(s))
                    })?;
                }
            }
            2 if steady.is_none() => {
                self.pairs = true;
                tables.build::<PAIR_SUMS, PAIR_SYMBOLS>(r, |s, len| {
                    let ((ka, a), (kb, b)) = (PAIR_CLASSES[s >> 4], PAIR_CLASSES[s & 15]);
                    len | ka << 4 | kb << 9 | a << 14 | b << 21
                })?;
            }
            _ => return Err(Error::Corrupt("residuals per symbol")),
        }
        let lens = strips::read_lengths(r)?;
        self.bytes.clear();
        for (i, len) in lens.into_iter().enumerate() {
            let stream = r.take(len)?;
            self.first[i] = self.bytes.len() as u32;
            self.bytes.extend_from_slice(stream);
            // the vector kernel has signed 32-bit positions
            if self.bytes.len() > i32::MAX as usize - padding(strips) || len > i32::MAX as usize / 8 - padding(strips) {
                return Err(STREAMS);
            }
            self.end[i] = self.bytes.len() as u32;
        }
        self.bytes.resize(self.bytes.len() + padding(strips), 0);
        self.at = [0; STRIPS];
        self.steps.begin(strips.width);
        self.up.clear();
        self.up.resize(strips.width * STRIPS, 0);
        Ok(())
    }

    /// Decodes the residuals of `rows` lines into `out`: step after step,
    /// column j of the 32 strips together, anything for a strip that has no
    /// column j. The residual of a steady column is 4 times its steps, plus the
    /// difference of the low bits.
    #[inline(always)]
    pub(crate) fn decode<K: Isa>(&mut self, rows: usize, strips: &Strips, out: &mut [i16]) -> Result<(), Error> {
        let per_line = strips.width * STRIPS;
        assert!(out.len() == rows * per_line && self.up.len() == per_line);
        assert!(self.steps.contexts.len() == strips.width && self.steps.levels.len() == strips.width);
        // one of the two may have no slots: the steps do not use it
        assert!(self.steady.period() == 1 || self.tables[0].is_whole());
        assert!(self.steady.is_none() || self.tables[1].is_whole());
        for line in out.chunks_exact_mut(per_line) {
            if self.pairs {
                for first in (0..STRIPS).step_by(LANES) {
                    self.pairs(first, strips, line);
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if K::AVX2 {
                    // SAFETY: `K::AVX2`; the size of `line`, `steps` and `slots`
                    // was checked above. At the start of a line every stream
                    // is inside its bytes, and `padding` bytes follow.
                    unsafe { avx2::line(self, strips, line) };
                }
                if !K::AVX2 {
                    self.singles(strips, line);
                }
                self.steps.next(strips.skipped);
            }
            // Checked after every line: the reads rely on it.
            let inside = |i: usize| self.at[i] as usize <= 8 * (self.end[i] - self.first[i]) as usize;
            if !(0..STRIPS).all(inside) {
                return Err(STREAMS);
            }
        }
        let finished = |i: usize| {
            let (first, end) = (self.first[i] as usize, self.end[i] as usize);
            huffman::finished(&self.bytes[first..], self.at[i] as usize, end - first)
        };
        if (0..STRIPS).all(finished) { Ok(()) } else { Err(STREAMS) }
    }

    /// The next 57 bits or more of a stream.
    #[inline(always)]
    fn word(&self, strip: usize) -> u64 {
        let at = self.at[strip];
        let byte = (self.first[strip] + at / 8) as usize;
        u64::from_le_bytes(*self.bytes[byte..].first_chunk().unwrap()) >> (at % 8)
    }

    fn singles(&mut self, strips: &Strips, out: &mut [i16]) {
        for i in 0..STRIPS {
            for j in strips.steps(i).start..strips.width {
                if j >= strips.steps(i).end {
                    self.steps.levels[j][i] = self.steps.levels[j.saturating_sub(1)][i];
                    continue;
                }
                let steady = self.steady.has_step(j);
                let word = self.word(i);
                let e = self.tables[steady as usize].entry(self.steps.contexts[j][i], word);
                let (len, k) = (e & 15, e >> 4 & 15);
                let raw = (word >> len) as u32 & ((1 << k) - 1);
                let u = (e >> 13) + (raw << (2 * steady as u32));
                self.at[i] += len + k;
                self.steps.levels[j][i] = (e >> 8 & 31) as u8;
                out[j * STRIPS + i] = if steady { unzigzag(u >> 2) << 2 | (u & 3) as i16 } else { unzigzag(u) };
            }
        }
    }

    /// One line of 8 strips from number `first`, two columns at a time.
    #[inline(always)]
    fn pairs(&mut self, first: usize, strips: &Strips, out: &mut [i16]) {
        let width = strips.width;
        let columns: [usize; LANES] = std::array::from_fn(|l| strips.columns(first + l).len());
        let mut left: [u8; LANES] = std::array::from_fn(|l| self.up[first + l]);
        let mut at: [u32; LANES] = std::array::from_fn(|l| self.at[first + l]);
        for j in (0..width).step_by(2) {
            let o = j * STRIPS + first;
            // the second column of the pair, if the line has one
            let split = if j + 1 < width { STRIPS } else { width * STRIPS - o };
            let (up, up_next) = self.up[o..].split_at_mut(split);
            let (now, next) = out[o..].split_at_mut(split);
            for l in 0..LANES {
                if j >= columns[l] {
                    (up[l], now[l]) = (0, 0);
                    continue;
                }
                let above = up[l] + up_next.get(l).copied().unwrap_or(0);
                let byte = (self.first[first + l] + at[l] / 8) as usize;
                let word = u64::from_le_bytes(*self.bytes[byte..].first_chunk().unwrap()) >> (at[l] % 8);
                let e = self.tables[0].entry(above + left[l], word);
                let (len, ka, kb) = (e & 15, e >> 4 & 31, e >> 9 & 31);
                let raw = word >> len;
                let a = (e >> 14 & 127) + (raw as u32 & ((1 << ka) - 1));
                let b = (e >> 21) + ((raw >> ka) as u32 & ((1 << kb) - 1));
                at[l] += len + ka + kb;
                (up[l], now[l]) = (bit_length(a) as u8, unzigzag(a));
                left[l] = bit_length(b) as u8;
                if let (Some(up), Some(out)) = (up_next.get_mut(l), next.get_mut(l)) {
                    (*up, *out) = (left[l], unzigzag(b));
                }
            }
        }
        self.at[first..first + LANES].copy_from_slice(&at);
    }
}

#[inline(always)]
fn unzigzag(u: u32) -> i16 {
    ((u >> 1) as i32 ^ -((u & 1) as i32)) as i16
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::huffman::avx2::put8;
    use crate::strips::FIRST_LANES;
    use core::arch::x86_64::*;

    /// Appends the symbols of a line of a strip, by 8.
    ///
    /// # Safety
    /// The keys are below the length of `codes`, and `out` has ROOM bytes after
    /// the last one that the symbols fill.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline]
    pub(super) unsafe fn write(symbols: &[u32], codes: &[u32], bits: &mut Bits, out: &mut [u8]) {
        for symbols in symbols.chunks(8) {
            // SAFETY: the mask leaves out what is past the end of `symbols`,
            // where the key is then 0; the keys are inside `codes`.
            let (v, code, lanes) = unsafe {
                let lanes = _mm256_loadu_si256(FIRST_LANES[symbols.len()].as_ptr().cast());
                let v = _mm256_maskload_epi32(symbols.as_ptr().cast(), lanes);
                (v, _mm256_i32gather_epi32::<4>(codes.as_ptr().cast(), _mm256_srli_epi32(v, KEY_SHIFT as i32)), lanes)
            };
            let code = _mm256_and_si256(code, lanes);
            let len = _mm256_and_si256(_mm256_srli_epi32(code, 16), _mm256_set1_epi32(15));
            let raw = _mm256_sllv_epi32(_mm256_and_si256(v, _mm256_set1_epi32((1 << KEY_SHIFT) - 1)), len);
            let word = _mm256_or_si256(_mm256_blend_epi16(code, _mm256_setzero_si256(), 0b1010_1010), raw);
            // SAFETY: the caller's; a symbol takes at most 24 bits.
            unsafe { put8(bits, word, _mm256_srli_epi32(code, 24), out) };
        }
    }

    struct Codes {
        slots: *const i32,
        map: [__m256i; 2],
    }

    struct Group {
        /// First byte of the streams, next bit, levels on the left.
        first: __m256i,
        at: __m256i,
        level: __m256i,
        /// Steps at which the strips have a column: the one before the first,
        /// and the end.
        before: __m256i,
        end: __m256i,
    }

    /// The low halves of the lanes, as 8 words.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn low_halves(x: __m256i) -> __m128i {
        let pick = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, //
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_shuffle_epi8(x, pick), 0b1000))
    }

    /// Column `j` of 8 strips; `SOME` if not all of them may have it.
    ///
    /// # Safety
    /// `table`, `levels` and `out` point to 8 values; 4 bytes can be read at the position
    /// of every stream; the slots cover every code of the map.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn step<const SOME: bool, const STEADY: bool>(
        group: &mut Group,
        slots: *const i32,
        bytes: *const i32,
        j: usize,
        table: *const u8,
        levels: *mut u8,
        out: *mut i16,
    ) {
        // SAFETY: 8 bytes at `table`.
        let table = _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(table.cast()) });
        let byte = _mm256_add_epi32(group.first, _mm256_srli_epi32(group.at, 3));
        // SAFETY: the caller's.
        let word = unsafe { _mm256_i32gather_epi32::<1>(bytes, byte) };
        // 25 bits or more, where a symbol takes at most 24
        let word = _mm256_srlv_epi32(word, _mm256_and_si256(group.at, _mm256_set1_epi32(7)));
        let slot = _mm256_and_si256(word, _mm256_set1_epi32(SLOTS as i32 - 1));
        let index = _mm256_or_si256(_mm256_slli_epi32(table, huffman::MAX_CODE as i32), slot);
        // SAFETY: the number of the code is one of the map.
        let e = unsafe { _mm256_i32gather_epi32::<4>(slots, index) };
        let fifteen = _mm256_set1_epi32(15);
        let len = _mm256_and_si256(e, fifteen);
        let k = _mm256_and_si256(_mm256_srli_epi32(e, 4), fifteen);
        let mut level = _mm256_and_si256(_mm256_srli_epi32(e, 8), _mm256_set1_epi32(31));
        let raw = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), k), _mm256_srlv_epi32(word, len));
        let raw = if STEADY { _mm256_slli_epi32(raw, 2) } else { raw };
        let u = _mm256_add_epi32(_mm256_srli_epi32(e, 13), raw);
        let mut total = _mm256_add_epi32(len, k);
        if SOME {
            let step = _mm256_set1_epi32(j as i32);
            let lanes = _mm256_and_si256(_mm256_cmpgt_epi32(group.end, step), _mm256_cmpgt_epi32(step, group.before));
            level = _mm256_blendv_epi8(group.level, level, lanes);
            total = _mm256_and_si256(total, lanes);
        }
        group.at = _mm256_add_epi32(group.at, total);
        group.level = level;
        let residual = if STEADY {
            // the sign is bit 2: `u` is 4 times a zig-zag, plus two bits
            let sign = _mm256_srai_epi32(_mm256_slli_epi32(u, 29), 31);
            let steps = _mm256_xor_si256(_mm256_srli_epi32(u, 1), sign);
            let three = _mm256_set1_epi32(3);
            _mm256_or_si256(_mm256_andnot_si256(three, steps), _mm256_and_si256(three, u))
        } else {
            let sign = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_and_si256(u, _mm256_set1_epi32(1)));
            _mm256_xor_si256(_mm256_srli_epi32(u, 1), sign)
        };
        // SAFETY: 8 values at `out` and at `levels`.
        unsafe {
            _mm_storeu_si128(out.cast(), low_halves(residual));
            _mm_storel_epi64(levels.cast(), _mm_packus_epi16(low_halves(level), _mm_setzero_si128()));
        }
    }

    /// One line of all strips.
    ///
    /// # Safety
    /// `out` and `r.steps` have 32 values per step; every stream is inside its
    /// bytes, with `padding` bytes after the last one; the slots cover every
    /// code of the map.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn line(r: &mut Reader, strips: &Strips, out: &mut [i16]) {
        const GROUPS: usize = STRIPS / LANES;
        // SAFETY: a part of the map has 16 bytes, and 8 strips 32.
        let (codes, mut groups) = unsafe {
            let codes = |t: &super::Tables| Codes {
                slots: t.slots.as_ptr().cast(),
                map: std::array::from_fn(|i| _mm256_broadcastsi128_si256(_mm_loadu_si128(t.map[i].as_ptr().cast()))),
            };
            let group = |g: usize| {
                let steps = |l: usize| strips.steps(g * LANES + l);
                let before: [i32; LANES] = std::array::from_fn(|l| steps(l).start as i32 - 1);
                let end: [i32; LANES] = std::array::from_fn(|l| steps(l).end as i32);
                Group {
                    first: _mm256_loadu_si256(r.first.as_ptr().add(g * LANES).cast()),
                    at: _mm256_loadu_si256(r.at.as_ptr().add(g * LANES).cast()),
                    level: _mm256_setzero_si256(),
                    before: _mm256_loadu_si256(before.as_ptr().cast()),
                    end: _mm256_loadu_si256(end.as_ptr().cast()),
                }
            };
            ([codes(&r.tables[0]), codes(&r.tables[1])], [group(0), group(1), group(2), group(3)])
        };
        let steady = r.steady;
        let bytes = r.bytes.as_ptr().cast();
        let (contexts, levels) = (&r.steps.contexts, r.steps.levels.as_mut_ptr().cast::<u8>());
        let out = out.as_mut_ptr();
        macro_rules! step {
            ($some:literal, $j:expr) => {
                if steady.has_step($j) {
                    step!($some, true, &codes[1], $j);
                } else {
                    step!($some, false, &codes[0], $j);
                }
            };
            ($some:literal, $steady:literal, $codes:expr, $j:expr) => {
                let Codes { slots, map } = $codes;
                let mut tables = [0; STRIPS];
                // SAFETY: 32 bytes each.
                unsafe {
                    let context = _mm256_loadu_si256(contexts[$j].as_ptr().cast());
                    // A shuffle reads 16 bytes of the map, and gives 0 where the
                    // index has its high bit set.
                    let low = _mm256_shuffle_epi8(map[0], _mm256_add_epi8(context, _mm256_set1_epi8(0x70)));
                    let high = _mm256_shuffle_epi8(map[1], _mm256_sub_epi8(context, _mm256_set1_epi8(16)));
                    _mm256_storeu_si256(tables.as_mut_ptr().cast(), _mm256_or_si256(low, high));
                }
                for (g, group) in groups.iter_mut().enumerate() {
                    let o = ($j * GROUPS + g) * LANES;
                    // SAFETY: `o + 8` is at most `width` * 32, and a line takes
                    // at most 3 bytes per step from a stream.
                    unsafe {
                        let table = tables.as_ptr().add(g * LANES);
                        step::<$some, $steady>(group, *slots, bytes, $j, table, levels.add(o), out.add(o))
                    };
                }
            };
        }
        let common = strips.common();
        for j in 0..common.start {
            step!(true, j);
        }
        for j in common.clone() {
            step!(false, j);
        }
        for j in common.end..strips.width {
            step!(true, j);
        }
        for (g, group) in groups.iter().enumerate() {
            // SAFETY: 8 strips are 32 bytes.
            unsafe { _mm256_storeu_si256(r.at.as_mut_ptr().add(g * LANES).cast(), group.at) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Portable;
    use crate::raw::predict::symbols;

    /// Codes residuals and decodes them, and returns how many go in a symbol.
    fn round_trip<K: Isa>(u: &[u16], rows: usize, cols: usize, steady: Steady) -> (u8, Vec<u8>) {
        let strips = steady.strips(cols).unwrap();
        let mut coded = vec![0; u.len()];
        let mut columns = context::Columns::default();
        columns.begin(cols);
        let mut counts = vec![0u32; KEYS];
        for (u, out) in u.chunks(cols).zip(coded.chunks_mut(cols)) {
            symbols::<K>(u, &columns.contexts, steady, &mut columns.levels, out);
            columns.next(&strips);
            for s in out {
                counts[(*s >> KEY_SHIFT) as usize] += 1;
            }
        }
        let mut out = Vec::new();
        if !Writer::default().write::<K>(&coded, &counts, rows, &strips, steady, &mut out) {
            assert!(!steady.is_none() && out.is_empty());
            return (0, out);
        }
        let mut reader = Reader::default();
        let mut r = Bytes::new(&out);
        reader.begin(&mut r, &strips, steady).unwrap();
        assert!(r.is_empty());
        let mut back = vec![-1; rows * strips.width * STRIPS];
        reader.decode::<K>(rows, &strips, &mut back).unwrap();
        for (t, line) in back.chunks(strips.width * STRIPS).enumerate() {
            for i in 0..STRIPS {
                for (j, d) in strips.steps(i).zip(strips.columns(i)) {
                    let u = u[t * cols + d] as u32;
                    let r = if steady.has(d) { unzigzag(u >> 2) << 2 | (u & 3) as i16 } else { unzigzag(u) };
                    assert_eq!(line[j * STRIPS + i], r, "{rows} x {cols}, line {t}, strip {i}, step {j}");
                    assert_eq!(steady.has(d), steady.has_step(j));
                }
            }
        }
        (out[0], out)
    }

    /// Residuals below 2^k, k drawn up to `bits`, and now and then any.
    fn residuals(n: usize, bits: u32, seed: u32) -> Vec<u16> {
        let mut r = seed;
        let mut next = || {
            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (r >> 16) as u16
        };
        (0..n)
            .map(|_| {
                let k = next() as u32 % (bits + 1);
                if next() % 97 == 0 { next() } else { next() & ((1u32 << k) - 1) as u16 }
            })
            .collect()
    }

    #[test]
    fn every_width_of_strip_alone_and_by_pairs() {
        for steady in (0..8).map(|byte| Steady::from_byte(byte).unwrap()) {
            let mut seen = [0; 3];
            for cols in (1..170).chain([255, 256, 257, 1000]).filter(|&n| steady.strips(n).is_some()) {
                for bits in [0, 1, 2, 5, 16] {
                    let u = residuals(23 * cols, bits, cols as u32);
                    let (per_symbol, out) = round_trip::<Portable>(&u, 23, cols, steady);
                    seen[per_symbol as usize] += 1;
                    #[cfg(target_arch = "x86_64")]
                    if crate::Kernel::detected() == crate::Kernel::Avx2 {
                        assert!(round_trip::<crate::kernel::WithAvx2>(&u, 23, cols, steady) == (per_symbol, out));
                    }
                }
            }
            assert!(seen[1] > 40 && (seen[2] > 100) == steady.is_none(), "{steady:?}: {seen:?}");
        }
    }
}
