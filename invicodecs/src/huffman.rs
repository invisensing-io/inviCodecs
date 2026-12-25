//! Length-limited canonical Huffman codes, and bit streams, for both codecs.

use crate::bits::{BitReader, BitWriter};

/// Longest code.
pub(crate) const MAX_CODE: u32 = 11;
/// Entries of a decoding table.
pub(crate) const SLOTS: usize = 1 << MAX_CODE;
/// Most symbols of an alphabet.
const MAX_SYMBOLS: usize = 256;

/// Lengths of a Huffman code for `counts`, at most [`MAX_CODE`] bits. A
/// symbol that does not occur has no length, and a symbol alone in its
/// context has length 0.
pub(crate) fn code_lengths<const N: usize>(counts: &[u32; N]) -> [Option<u8>; N] {
    const { assert!(N <= MAX_SYMBOLS) };
    let mut lengths = [None; N];
    // (count, symbol) in one number, in order
    let mut leaves = [0u64; N];
    let mut m = 0;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            leaves[m] = (c as u64) << 16 | s as u64;
            m += 1;
        }
    }
    let symbol = |leaf: u64| leaf as usize & 0xFFFF;
    if m <= 1 {
        if m == 1 {
            lengths[symbol(leaves[0])] = Some(0);
        }
        return lengths;
    }
    leaves[..m].sort_unstable();
    let mut weight = [0u64; 2 * MAX_SYMBOLS];
    let mut parent = [0u16; 2 * MAX_SYMBOLS];
    let mut depth = [0u16; 2 * MAX_SYMBOLS];
    for (w, l) in weight.iter_mut().zip(&leaves[..m]) {
        *w = l >> 16;
    }
    loop {
        // The two lightest nodes merge, from two queues already in order: the
        // leaves, and the merged nodes.
        let (mut leaf, mut merged) = (0, m);
        for next in m..2 * m - 1 {
            let mut total = 0;
            for _ in 0..2 {
                let take_leaf = leaf < m && (merged >= next || weight[leaf] <= weight[merged]);
                let node = if take_leaf { &mut leaf } else { &mut merged };
                total += weight[*node];
                parent[*node] = next as u16;
                *node += 1;
            }
            weight[next] = total;
        }
        depth[2 * m - 2] = 0;
        for i in (0..2 * m - 2).rev() {
            depth[i] = depth[parent[i] as usize] + 1;
        }
        if depth[..m].iter().all(|&d| d as u32 <= MAX_CODE) {
            for (&d, &l) in depth.iter().zip(&leaves[..m]) {
                lengths[symbol(l)] = Some(d as u8);
            }
            return lengths;
        }
        // Too deep: flatten the counts (their order does not change).
        for w in &mut weight[..m] {
            *w = (*w >> 1).max(1);
        }
    }
}

/// Canonical codes: shorter first, then by symbol. Their bits are reversed,
/// since the streams start with the least significant bit.
pub(crate) fn canonical_codes<const N: usize>(lengths: &[Option<u8>; N]) -> [u16; N] {
    let mut count = [0u16; MAX_CODE as usize + 1];
    for l in lengths.iter().flatten() {
        count[*l as usize] += 1;
    }
    // the next code of every length, not reversed
    let mut next = [0u16; MAX_CODE as usize + 1];
    for l in 2..next.len() {
        next[l] = (next[l - 1] + count[l - 1]) << 1;
    }
    std::array::from_fn(|s| match lengths[s] {
        Some(l @ 1..) => {
            let code = next[l as usize];
            next[l as usize] += 1;
            code.reverse_bits() >> (16 - l)
        }
        _ => 0,
    })
}

/// Bits of the number of a symbol.
const fn width(symbols: usize) -> u32 {
    if symbols <= 64 { 6 } else { 8 }
}

/// Writes the lengths of a code: one bit, 0 if no symbol occurs; then the
/// first and the last symbols that do, and 4 bits for each from the one to
/// the other.
pub(crate) fn write_lengths<const N: usize>(lengths: &[Option<u8>; N], w: &mut BitWriter) {
    let Some(first) = lengths.iter().position(|l| l.is_some()) else {
        w.put(0, 1);
        return;
    };
    let last = lengths.iter().rposition(|l| l.is_some()).unwrap_or(first);
    w.put(1, 1);
    w.put(first as u32, width(N));
    w.put(last as u32, width(N));
    for l in &lengths[first..=last] {
        w.put(l.map_or(0, |l| l as u32 + 1), 4);
    }
}

/// Reads what [`write_lengths`] wrote: a code without any symbol, or one whose
/// slots fill a decoding table exactly. `None` if it is neither.
#[allow(clippy::type_complexity)]
pub(crate) fn read_lengths<const N: usize>(bits: &mut BitReader) -> Option<Option<[Option<u8>; N]>> {
    if bits.get(1)? == 0 {
        return Some(None);
    }
    let first = bits.get(width(N))? as usize;
    let last = bits.get(width(N))? as usize;
    if first > last || last >= N {
        return None;
    }
    let mut lengths = [None; N];
    for l in &mut lengths[first..=last] {
        *l = (bits.get(4)? as u8).checked_sub(1);
    }
    // A code of length l has 2^(11 - l) slots. An exact fill also refuses a
    // length 0 among others.
    let mut filled = 0;
    for l in lengths.iter().flatten() {
        if *l as u32 > MAX_CODE {
            return None;
        }
        filled += SLOTS >> l;
    }
    (filled == SLOTS).then_some(Some(lengths))
}

/// Fills the slots of a decoding table: `entry(symbol, length of its code)` in
/// every slot that starts with the code.
pub(crate) fn fill<T: Copy, const N: usize>(
    slots: &mut [T; SLOTS],
    lengths: &[Option<u8>; N],
    entry: impl Fn(usize, u32) -> T,
) {
    const { assert!(N <= MAX_SYMBOLS) };
    // the symbols by increasing length
    let mut end = [0usize; MAX_CODE as usize + 1];
    for l in lengths.iter().flatten() {
        end[*l as usize] += 1;
    }
    let mut total = 0;
    for end in &mut end {
        (*end, total) = (total, total + *end);
    }
    let mut order = [0u8; MAX_SYMBOLS];
    for (s, l) in lengths.iter().enumerate() {
        if let Some(l) = l {
            order[end[*l as usize]] = s as u8;
            end[*l as usize] += 1;
        }
    }
    // The table of the codes of l bits at most has 2^l slots; the next one is
    // two copies of it, with the codes of l + 1 bits written over.
    let (mut code, mut done) = (0u32, 0);
    for (l, &end) in end.iter().enumerate() {
        if l > 0 {
            slots.copy_within(..1 << (l - 1), 1 << (l - 1));
            code <<= 1;
        }
        for &s in &order[done..end] {
            slots[((code << 1).reverse_bits() >> (31 - l)) as usize & (SLOTS - 1)] = entry(s as usize, l as u32);
            code += 1;
        }
        done = end;
    }
}

/// A bit stream being written: every write puts 8 or 16 whole bytes at the
/// current position, so its buffer needs [`ROOM`] bytes more than its content.
#[derive(Clone, Copy, Default)]
pub(crate) struct Bits {
    /// Bits written.
    at: usize,
    /// Those of the last byte, if it is not full.
    last: u64,
}

pub(crate) const ROOM: usize = 16;

impl Bits {
    /// Appends the `len` (at most 56) bits of `word`.
    #[inline(always)]
    pub(crate) fn put(&mut self, word: u64, len: u32, out: &mut [u8]) {
        debug_assert!(len <= 56 && word >> len == 0);
        let word = self.last | word << (self.at % 8);
        let byte = self.at / 8;
        out[byte..byte + 8].copy_from_slice(&word.to_le_bytes());
        self.at += len as usize;
        self.last = word >> (8 * (self.at / 8 - byte));
    }

    /// Bytes written, the last one filled with zero bits.
    pub(crate) fn len(&self) -> usize {
        self.at.div_ceil(8)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    /// Appends 8 words of `lens` bits each, at most [`MAX_WORD`], four at a
    /// time. Nothing is set above these bits.
    ///
    /// # Safety
    /// `out` has [`ROOM`] bytes after the last one that the words fill.
    #[target_feature(enable = "avx2,bmi2")]
    #[inline]
    pub(crate) unsafe fn put8(bits: &mut Bits, words: __m256i, lens: __m256i, out: &mut [u8]) {
        let zero = _mm256_setzero_si256();
        // two words in 64 bits, then four in 128
        let first = _mm256_blend_epi32(lens, zero, 0b1010_1010);
        let pairs = _mm256_or_si256(
            _mm256_blend_epi32(words, zero, 0b1010_1010),
            _mm256_sllv_epi64(_mm256_srli_epi64(words, 32), first),
        );
        let lens = _mm256_add_epi64(first, _mm256_srli_epi64(lens, 32));
        // a shift of 64 gives 0
        let second = _mm256_unpackhi_epi64(pairs, pairs);
        let low = _mm256_or_si256(pairs, _mm256_sllv_epi64(second, lens));
        let high = _mm256_srlv_epi64(second, _mm256_sub_epi64(_mm256_set1_epi64x(64), lens));
        let fours = _mm256_unpacklo_epi64(low, high);
        let lens = _mm256_add_epi64(lens, _mm256_unpackhi_epi64(lens, lens));
        for (four, len) in [
            (_mm256_castsi256_si128(fours), _mm256_castsi256_si128(lens)),
            (_mm256_extracti128_si256(fours, 1), _mm256_extracti128_si256(lens, 1)),
        ] {
            let word = _mm_cvtsi128_si64(four) as u64 as u128 | (_mm_extract_epi64(four, 1) as u64 as u128) << 64;
            // at most 4 x 30 bits after 7
            let word = word << (bits.at % 8) | bits.last as u128;
            debug_assert!(bits.at / 8 + ROOM <= out.len());
            // SAFETY: inside `out`, by the condition of this function. The byte
            // read is one of those written: the words have 120 bits at most.
            unsafe {
                out.as_mut_ptr().add(bits.at / 8).cast::<u128>().write_unaligned(word.to_le());
                bits.at += _mm_cvtsi128_si64(len) as usize;
                bits.last = *out.as_ptr().add(bits.at / 8) as u64;
            }
        }
    }

    /// Longest word of [`put8`].
    pub(crate) const MAX_WORD: i32 = 30;
}

/// Whether a stream that ends at byte `end` of `bytes` was read to its end,
/// up to bit `at`, but for the zero bits that fill its last byte.
pub(crate) fn finished(bytes: &[u8], at: usize, end: usize) -> bool {
    at.div_ceil(8) == end && (at.is_multiple_of(8) || bytes[at / 8] >> (at % 8) == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const N: usize>(counts: &[u32; N]) {
        let used = counts.iter().filter(|&&c| c > 0).count();
        let lengths = code_lengths(counts);
        assert!(lengths.iter().zip(counts).all(|(l, &c)| l.is_some() == (c > 0)));
        let filled: usize = lengths.iter().flatten().map(|&l| SLOTS >> l).sum();
        assert!(lengths.iter().flatten().all(|&l| l as u32 <= MAX_CODE));
        assert_eq!(filled, if used == 0 { 0 } else { SLOTS });
        let mut out = Vec::new();
        let mut w = BitWriter::new(&mut out);
        write_lengths(&lengths, &mut w);
        w.finish();
        let mut r = BitReader::new(&out);
        assert_eq!(read_lengths(&mut r), Some((used > 0).then_some(lengths)));
        assert_eq!(r.finish(), Some(out.len()));
    }

    #[test]
    fn codes_are_complete_and_short_enough() {
        let mut seed = 7u32;
        for round in 0..3000u32 {
            let mut counts = [0u32; 256];
            for (s, c) in counts.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *c = match round % 4 {
                    // halves each time: as deep as the counts allow
                    0 => 1 << (31 - s.min(31)),
                    1 => seed >> (seed >> 27),
                    2 => u32::from(seed >> 28 == 0) * (1 + (seed & 0xFF)),
                    _ => 1,
                };
            }
            check(&counts);
            check::<33>(counts.first_chunk().unwrap());
            check::<64>(counts.first_chunk().unwrap());
        }
    }

    #[test]
    fn a_huffman_code_is_as_short_as_the_textbook_one() {
        // counts of a known optimal code: total length 224 (Cormen et al.)
        let mut counts = [0u32; 33];
        counts[..6].copy_from_slice(&[45, 13, 12, 16, 9, 5]);
        let cost: u32 = code_lengths(&counts).iter().zip(&counts).map(|(l, &c)| l.unwrap_or(0) as u32 * c).sum();
        assert_eq!(cost, 224);
    }
}
