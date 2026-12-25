//! Entropy coding of the residuals: static Huffman codes, one bit stream for
//! each of 32 strips of columns.
//!
//! The streams are independent of each other. In a stream, a symbol is its
//! code then its raw bits, at most 24 bits for a residual alone and 43 for a
//! pair: one read gives both, and the next symbol starts right after them.
//! The decoder advances the 32 strips side by side.

use super::model::{self, CLASSES, PAIR_CLASSES, PAIR_SUMS, PAIR_SYMBOLS, SUMS, bit_length};
use crate::Error;
use crate::bits::Bytes;
use crate::codes::Codes;
use crate::huffman::{self, Bits, SLOTS};
use crate::kernel::Isa;

pub(crate) const STRIPS: usize = 32;
/// Strips the vector kernel decodes in one vector.
const LANES: usize = 8;

const STREAMS: Error = Error::Corrupt("bit streams");

/// The strips of a line of `n` columns.
pub(crate) struct Strips {
    /// First column of every strip, then `n`.
    pub start: [usize; STRIPS + 1],
    /// Columns of the widest strips; the others have one less.
    pub width: usize,
}

impl Strips {
    pub(crate) fn new(n: usize) -> Strips {
        Strips { start: std::array::from_fn(|i| i * n / STRIPS), width: n.div_ceil(STRIPS) }
    }

    fn columns(&self, strip: usize) -> std::ops::Range<usize> {
        self.start[strip]..self.start[strip + 1]
    }
}

/// What the encoder does for a residual: raw bits (15), their number (4) and
/// the key (sum x CLASSES + class), from the low bits up.
pub(crate) const RAW_COUNT_SHIFT: u32 = 15;
pub(crate) const KEY_SHIFT: u32 = 19;
pub(crate) const KEYS: usize = SUMS * CLASSES;

/// The residual of a symbol.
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
    /// of which `counts` has the number of each key.
    #[inline(always)]
    pub(crate) fn write<K: Isa>(
        &mut self,
        symbols: &[u32],
        counts: &[[u32; CLASSES]],
        rows: usize,
        strips: &Strips,
        out: &mut Vec<u8>,
    ) {
        assert!(symbols.len() == rows * strips.start[STRIPS] && counts.len() == SUMS);
        let codes = Codes::<SUMS, CLASSES>::new(counts);
        let raw =
            |c: &[u32; CLASSES]| c.iter().enumerate().map(|(s, &c)| model::raw_bits(s) as u64 * c as u64).sum::<u64>();
        let bits = codes.bits + counts.iter().map(raw).sum::<u64>();
        // 3 bytes a residual, and room for the last write
        let room = rows * strips.width * 3 + 16;
        let mut streams = [Bits::default(); STRIPS];
        if bits < TRY_PAIRS * symbols.len() as u64 {
            let (pairs, raw) = self.pair(symbols, rows, strips);
            if pairs.bits + raw < bits {
                out.push(2);
                pairs.write(out);
                pairs.expand(&mut self.codes);
                // at most 43 bits for two residuals, or for one that is alone
                let room = rows * strips.width.div_ceil(2) * 6 + 16;
                self.streams.resize(room * STRIPS, 0);
                let mut pairs = self.pairs.iter();
                for _ in 0..rows {
                    for (i, (stream, bits)) in self.streams.chunks_exact_mut(room).zip(&mut streams).enumerate() {
                        let half = strips.columns(i).len().div_ceil(2);
                        for p in pairs.by_ref().take(half) {
                            let code = self.codes[p.key as usize];
                            let len = code >> 16;
                            bits.put((code & 0xFFFF) as u64 | (p.raw as u64) << len, len + p.count as u32, stream);
                        }
                    }
                }
                self.finish(&streams, room, out);
                return;
            }
        }
        out.push(1);
        codes.write(out);
        codes.expand(&mut self.codes);
        self.streams.resize(room * STRIPS, 0);
        for line in symbols.chunks_exact(strips.start[STRIPS]) {
            for (i, (stream, bits)) in self.streams.chunks_exact_mut(room).zip(&mut streams).enumerate() {
                let symbols = &line[strips.columns(i)];
                #[cfg(target_arch = "x86_64")]
                if K::AVX2 {
                    assert!(self.codes.len() == KEYS);
                    // SAFETY: `K::AVX2`; the keys were counted, so they are
                    // below KEYS, the length of `codes`.
                    unsafe { avx2::write(symbols, &self.codes, bits, stream) };
                    continue;
                }
                for &v in symbols {
                    let code = self.codes[(v >> KEY_SHIFT) as usize];
                    let len = code >> 16;
                    let word = code & 0xFFFF | (v & 0x7FFF) << len;
                    bits.put(word as u64, len + (v >> RAW_COUNT_SHIFT & 15), stream);
                }
            }
        }
        self.finish(&streams, room, out);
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
    fn finish(&self, streams: &[Bits; STRIPS], room: usize, out: &mut Vec<u8>) {
        for s in streams {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        }
        for (s, bytes) in streams.iter().zip(self.streams.chunks_exact(room)) {
            out.extend_from_slice(&bytes[..s.len()]);
        }
    }
}

/// Buffers of the decoder.
#[derive(Default)]
pub(crate) struct Reader {
    pairs: bool,
    /// Per code and next 11 bits. Alone: length of the code (4 bits), number
    /// of raw bits (4), bit length of the residual (5), its first value.
    /// Pairs: length of the code (4 bits), numbers of raw bits (5 each), first
    /// values (7 each).
    slots: Vec<u32>,
    /// Code of every sum, for the vector kernel by 16.
    map: [[u8; 16]; 4],
    /// The streams, then the bytes that a line may read past their end.
    bytes: Vec<u8>,
    /// First byte and end of every stream.
    first: [u32; STRIPS],
    end: [u32; STRIPS],
    /// Next bit of every stream.
    at: [u32; STRIPS],
    /// Bit lengths of the line before, step after step.
    up: Vec<u8>,
}

/// Most bytes that a line of a stream takes, and a last read.
fn padding(strips: &Strips) -> usize {
    strips.width * 6 + 16
}

impl Reader {
    /// Reads the codes, and finds the streams.
    pub(crate) fn begin(&mut self, r: &mut Bytes, strips: &Strips) -> Result<(), Error> {
        self.slots.clear();
        match r.u8()? {
            1 => {
                self.pairs = false;
                let (map, codes) = Codes::<SUMS, CLASSES>::read(r)?;
                self.build(&map, &codes, |s, len| {
                    let first = model::base(s);
                    len | model::raw_bits(s) << 4 | bit_length(first) << 8 | first << 13
                });
            }
            2 => {
                self.pairs = true;
                let (map, codes) = Codes::<PAIR_SUMS, PAIR_SYMBOLS>::read(r)?;
                self.build(&map, &codes, |s, len| {
                    let ((ka, a), (kb, b)) = (PAIR_CLASSES[s >> 4], PAIR_CLASSES[s & 15]);
                    len | ka << 4 | kb << 9 | a << 14 | b << 21
                });
            }
            _ => return Err(Error::Corrupt("residuals per symbol")),
        }
        let mut lens = [0; STRIPS];
        for len in &mut lens {
            *len = r.u32()? as usize;
        }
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
        self.up.clear();
        self.up.resize(strips.width * STRIPS, 0);
        Ok(())
    }

    fn build<const S: usize, const N: usize>(
        &mut self,
        map: &[u8; S],
        codes: &[Option<[Option<u8>; N]>],
        entry: impl Fn(usize, u32) -> u32,
    ) {
        self.map.as_flattened_mut()[..S].copy_from_slice(map);
        self.map.as_flattened_mut()[S..].fill(0);
        // a code without symbols decodes as anything: no valid chunk uses it
        self.slots.resize(codes.len() * SLOTS, 0);
        for (slots, lengths) in self.slots.as_chunks_mut::<SLOTS>().0.iter_mut().zip(codes) {
            if let Some(lengths) = lengths {
                huffman::fill(slots, lengths, &entry);
            }
        }
    }

    /// Decodes the residuals of `rows` lines into `out`: step after step,
    /// column j of the 32 strips together, 0 for a strip that has no column j.
    #[inline(always)]
    pub(crate) fn decode<K: Isa>(&mut self, rows: usize, strips: &Strips, out: &mut [i16]) -> Result<(), Error> {
        let per_line = strips.width * STRIPS;
        assert!(out.len() == rows * per_line && self.up.len() == per_line);
        assert!(self.map.as_flattened().iter().all(|&t| (t as usize + 1) * SLOTS <= self.slots.len()));
        for line in out.chunks_exact_mut(per_line) {
            if self.pairs {
                for first in (0..STRIPS).step_by(LANES) {
                    self.pairs(first, strips, line);
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if K::AVX2 {
                    // SAFETY: `K::AVX2`; the size of `line`, `up` and `slots`
                    // was checked above. At the start of a line every stream
                    // is inside its bytes, and `padding` bytes follow.
                    unsafe { avx2::line(self, strips, line) };
                }
                if !K::AVX2 {
                    self.singles(strips, line);
                }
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
            let mut left = self.up[i];
            for j in 0..strips.width {
                let o = j * STRIPS + i;
                if j >= strips.columns(i).len() {
                    (self.up[o], out[o]) = (0, 0);
                    continue;
                }
                let table = self.map.as_flattened()[(self.up[o] + left) as usize] as usize;
                let word = self.word(i);
                let e = self.slots[table * SLOTS + (word as usize & (SLOTS - 1))];
                let (len, k) = (e & 15, e >> 4 & 15);
                let u = (e >> 13) + ((word >> len) as u32 & ((1 << k) - 1));
                self.at[i] += len + k;
                left = (e >> 8 & 31) as u8;
                self.up[o] = left;
                out[o] = unzigzag(u);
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
                let table = self.map.as_flattened()[(above + left[l]) as usize & 63] as usize;
                let byte = (self.first[first + l] + at[l] / 8) as usize;
                let word = u64::from_le_bytes(*self.bytes[byte..].first_chunk().unwrap()) >> (at[l] % 8);
                let e = self.slots[table * SLOTS + (word as usize & (SLOTS - 1))];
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
    use core::arch::x86_64::*;

    /// For each number of columns up to 8, a mask of as many lanes.
    static FIRST: [[i32; 8]; 9] = {
        let mut t = [[0; 8]; 9];
        let mut n = 0;
        while n <= 8 {
            let mut l = 0;
            while l < n {
                t[n][l] = -1;
                l += 1;
            }
            n += 1;
        }
        t
    };

    /// Appends the symbols of a line of a strip, by 8.
    ///
    /// # Safety
    /// The keys are below the length of `codes`.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline]
    pub(super) unsafe fn write(symbols: &[u32], codes: &[u32], bits: &mut Bits, out: &mut [u8]) {
        for symbols in symbols.chunks(8) {
            // SAFETY: the mask leaves out what is past the end of `symbols`,
            // where the key is then 0; the keys are inside `codes`.
            let (v, code, lanes) = unsafe {
                let lanes = _mm256_loadu_si256(FIRST[symbols.len()].as_ptr().cast());
                let v = _mm256_maskload_epi32(symbols.as_ptr().cast(), lanes);
                (v, _mm256_i32gather_epi32::<4>(codes.as_ptr().cast(), _mm256_srli_epi32(v, KEY_SHIFT as i32)), lanes)
            };
            let code = _mm256_and_si256(code, lanes);
            let len = _mm256_srli_epi32(code, 16);
            let raw = _mm256_sllv_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7FFF)), len);
            let word = _mm256_or_si256(_mm256_and_si256(code, _mm256_set1_epi32(0xFFFF)), raw);
            let count = _mm256_and_si256(_mm256_srli_epi32(v, RAW_COUNT_SHIFT as i32), _mm256_set1_epi32(15));
            let total = _mm256_add_epi32(len, count);
            // two symbols, of 48 bits at most
            let low = _mm256_set1_epi64x(0xFFFF_FFFF);
            let first = _mm256_and_si256(total, low);
            let pairs =
                _mm256_or_si256(_mm256_and_si256(word, low), _mm256_sllv_epi64(_mm256_srli_epi64(word, 32), first));
            let lens = _mm256_add_epi64(first, _mm256_srli_epi64(total, 32));
            // four, unless they take more than 56
            let fours = _mm256_add_epi64(lens, _mm256_unpackhi_epi64(lens, lens));
            let long = _mm256_cmpgt_epi64(_mm256_unpacklo_epi64(fours, fours), _mm256_set1_epi64x(56));
            let (mut p, mut l) = ([0u64; 4], [0u64; 4]);
            if _mm256_testz_si256(long, long) == 1 {
                let both = _mm256_or_si256(pairs, _mm256_sllv_epi64(_mm256_unpackhi_epi64(pairs, pairs), lens));
                // SAFETY: both arrays are 32 bytes long.
                unsafe {
                    _mm256_storeu_si256(p.as_mut_ptr().cast(), both);
                    _mm256_storeu_si256(l.as_mut_ptr().cast(), fours);
                }
                bits.put(p[0], l[0] as u32, out);
                bits.put(p[2], l[2] as u32, out);
            } else {
                // SAFETY: as above.
                unsafe {
                    _mm256_storeu_si256(p.as_mut_ptr().cast(), pairs);
                    _mm256_storeu_si256(l.as_mut_ptr().cast(), lens);
                }
                for (&p, &l) in p.iter().zip(&l) {
                    bits.put(p, l as u32, out);
                }
            }
        }
    }

    struct Tables {
        slots: *const i32,
        bytes: *const i32,
        map: [__m256i; 3],
    }

    struct Group {
        /// First byte of the streams, next bit, bit lengths on the left.
        first: __m256i,
        at: __m256i,
        left: __m256i,
        /// Strips that have the last column.
        lanes: __m256i,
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

    /// One column of 8 strips.
    ///
    /// # Safety
    /// `up` and `out` point to 8 values; 4 bytes can be read at the position
    /// of every stream; the slots cover every code of the map.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn step<const FIRST: bool, const LAST: bool>(group: &mut Group, t: &Tables, up: *mut u8, out: *mut i16) {
        // SAFETY: 8 bytes at `up`.
        let above = _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(up.cast()) });
        let sum = _mm256_add_epi32(above, if FIRST { above } else { group.left });
        // The map has 48 entries of one byte. A shuffle reads 16 of them, and
        // gives 0 where the index has its high bit set.
        let i0 = _mm256_add_epi8(sum, _mm256_set1_epi32(0x8080_8070_u32 as i32));
        let i1 =
            _mm256_adds_epu8(_mm256_sub_epi8(sum, _mm256_set1_epi32(16)), _mm256_set1_epi32(0x8080_8070_u32 as i32));
        let i2 = _mm256_add_epi8(sum, _mm256_set1_epi32(0x8080_80E0_u32 as i32));
        let table = _mm256_or_si256(
            _mm256_or_si256(_mm256_shuffle_epi8(t.map[0], i0), _mm256_shuffle_epi8(t.map[1], i1)),
            _mm256_shuffle_epi8(t.map[2], i2),
        );
        let byte = _mm256_add_epi32(group.first, _mm256_srli_epi32(group.at, 3));
        // SAFETY: the caller's.
        let word = unsafe { _mm256_i32gather_epi32::<1>(t.bytes, byte) };
        // 25 bits or more, where a symbol takes at most 24
        let word = _mm256_srlv_epi32(word, _mm256_and_si256(group.at, _mm256_set1_epi32(7)));
        let slot = _mm256_and_si256(word, _mm256_set1_epi32(SLOTS as i32 - 1));
        let index = _mm256_or_si256(_mm256_slli_epi32(table, huffman::MAX_CODE as i32), slot);
        // SAFETY: the number of the code is one of the map.
        let e = unsafe { _mm256_i32gather_epi32::<4>(t.slots, index) };
        let fifteen = _mm256_set1_epi32(15);
        let len = _mm256_and_si256(e, fifteen);
        let k = _mm256_and_si256(_mm256_srli_epi32(e, 4), fifteen);
        let mut length = _mm256_and_si256(_mm256_srli_epi32(e, 8), _mm256_set1_epi32(31));
        let raw = _mm256_andnot_si256(_mm256_sllv_epi32(_mm256_set1_epi32(-1), k), _mm256_srlv_epi32(word, len));
        let mut u = _mm256_add_epi32(_mm256_srli_epi32(e, 13), raw);
        let mut total = _mm256_add_epi32(len, k);
        if LAST {
            u = _mm256_and_si256(u, group.lanes);
            length = _mm256_and_si256(length, group.lanes);
            total = _mm256_and_si256(total, group.lanes);
        }
        group.at = _mm256_add_epi32(group.at, total);
        group.left = length;
        let sign = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_and_si256(u, _mm256_set1_epi32(1)));
        let residual = _mm256_xor_si256(_mm256_srli_epi32(u, 1), sign);
        // SAFETY: 8 values at `out` and at `up`.
        unsafe {
            _mm_storeu_si128(out.cast(), low_halves(residual));
            _mm_storel_epi64(up.cast(), _mm_packus_epi16(low_halves(length), _mm_setzero_si128()));
        }
    }

    /// One line of all strips.
    ///
    /// # Safety
    /// `out` and `r.up` have 32 values per step; every stream is inside its
    /// bytes, with `padding` bytes after the last one; the slots cover every
    /// code of the map.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn line(r: &mut Reader, strips: &Strips, out: &mut [i16]) {
        const GROUPS: usize = STRIPS / LANES;
        let w = strips.width;
        // SAFETY: a part of the map has 16 bytes, and 8 strips 32.
        let (map, mut groups) = unsafe {
            let part = |i: usize| _mm256_broadcastsi128_si256(_mm_loadu_si128(r.map[i].as_ptr().cast()));
            let group = |g: usize| {
                let full: [i32; LANES] =
                    std::array::from_fn(|l| if strips.columns(g * LANES + l).len() == w { -1 } else { 0 });
                Group {
                    first: _mm256_loadu_si256(r.first.as_ptr().add(g * LANES).cast()),
                    at: _mm256_loadu_si256(r.at.as_ptr().add(g * LANES).cast()),
                    left: _mm256_setzero_si256(),
                    lanes: _mm256_loadu_si256(full.as_ptr().cast()),
                }
            };
            ([part(0), part(1), part(2)], [group(0), group(1), group(2), group(3)])
        };
        let tables = Tables { slots: r.slots.as_ptr().cast(), bytes: r.bytes.as_ptr().cast(), map };
        let (up, out) = (r.up.as_mut_ptr(), out.as_mut_ptr());
        macro_rules! step {
            ($first:literal, $last:literal, $j:expr) => {
                for (g, group) in groups.iter_mut().enumerate() {
                    let o = ($j * GROUPS + g) * LANES;
                    // SAFETY: `o + 8` is at most w * 32, and a line takes at
                    // most 3 bytes per step from a stream.
                    unsafe { step::<$first, $last>(group, &tables, up.add(o), out.add(o)) };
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Portable;
    use crate::raw::predict::symbols;

    /// Codes residuals and decodes them, and returns how many go in a symbol.
    fn round_trip<K: Isa>(u: &[u32], rows: usize, cols: usize) -> (u8, Vec<u8>) {
        let strips = Strips::new(cols);
        let mut coded = vec![0; u.len()];
        let (mut up, mut lengths) = (vec![0u8; cols], vec![0u8; cols]);
        let mut counts = vec![[0u32; CLASSES]; SUMS];
        for (u, out) in u.chunks(cols).zip(coded.chunks_mut(cols)) {
            symbols::<K>(u, &up, &strips, &mut lengths, out);
            std::mem::swap(&mut up, &mut lengths);
            for s in out {
                counts[(*s >> KEY_SHIFT) as usize / CLASSES][(*s >> KEY_SHIFT) as usize % CLASSES] += 1;
            }
        }
        let mut out = Vec::new();
        Writer::default().write::<K>(&coded, &counts, rows, &strips, &mut out);
        let mut reader = Reader::default();
        let mut r = Bytes::new(&out);
        reader.begin(&mut r, &strips).unwrap();
        assert!(r.is_empty());
        let mut back = vec![-1; rows * strips.width * STRIPS];
        reader.decode::<K>(rows, &strips, &mut back).unwrap();
        for (t, line) in back.chunks(strips.width * STRIPS).enumerate() {
            for i in 0..STRIPS {
                for j in 0..strips.width {
                    let d = strips.start[i] + j;
                    let expected = if d < strips.start[i + 1] { unzigzag(u[t * cols + d]) } else { 0 };
                    assert_eq!(line[j * STRIPS + i], expected, "{rows} x {cols}, line {t}, strip {i}, column {j}");
                }
            }
        }
        (out[0], out)
    }

    /// Residuals below 2^k, k drawn up to `bits`, and now and then any.
    fn residuals(n: usize, bits: u32, seed: u32) -> Vec<u32> {
        let mut r = seed;
        let mut next = || {
            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            r >> 16
        };
        (0..n)
            .map(|_| {
                let k = next() % (bits + 1);
                if next() % 97 == 0 { next() } else { next() & ((1 << k) - 1) }
            })
            .collect()
    }

    #[test]
    fn every_width_of_strip_alone_and_by_pairs() {
        let mut seen = [0; 3];
        for cols in (1..140).chain([255, 256, 257, 1000]) {
            for bits in [0, 1, 2, 5, 16] {
                let u = residuals(23 * cols, bits, cols as u32);
                let (per_symbol, out) = round_trip::<Portable>(&u, 23, cols);
                seen[per_symbol as usize] += 1;
                #[cfg(target_arch = "x86_64")]
                if crate::Kernel::detected() == crate::Kernel::Avx2 {
                    assert!(round_trip::<crate::kernel::WithAvx2>(&u, 23, cols) == (per_symbol, out));
                }
            }
        }
        assert!(seen[1] > 100 && seen[2] > 100, "{seen:?}");
    }
}
