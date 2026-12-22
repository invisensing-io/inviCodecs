//! Length-limited canonical Huffman codes, and bit streams, for both codecs.

use crate::Error;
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
    let mut leaves = [(0u64, 0usize); N];
    let mut m = 0;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            leaves[m] = (c as u64, s);
            m += 1;
        }
    }
    if m <= 1 {
        if m == 1 {
            lengths[leaves[0].1] = Some(0);
        }
        return lengths;
    }
    leaves[..m].sort_unstable();
    loop {
        // The two lightest nodes merge, from two queues already in order: the
        // leaves, and the merged nodes.
        let mut weight = [0u64; 2 * MAX_SYMBOLS];
        let mut parent = [0usize; 2 * MAX_SYMBOLS];
        for (w, l) in weight.iter_mut().zip(&leaves[..m]) {
            *w = l.0;
        }
        let (mut leaf, mut merged) = (0, m);
        for next in m..2 * m - 1 {
            for _ in 0..2 {
                let take_leaf = leaf < m && (merged >= next || weight[leaf] <= weight[merged]);
                let node = if take_leaf { &mut leaf } else { &mut merged };
                weight[next] += weight[*node];
                parent[*node] = next;
                *node += 1;
            }
        }
        let mut depth = [0u32; 2 * MAX_SYMBOLS];
        for i in (0..2 * m - 2).rev() {
            depth[i] = depth[parent[i]] + 1;
        }
        if depth[..m].iter().all(|&d| d <= MAX_CODE) {
            for (&d, l) in depth.iter().zip(&leaves[..m]) {
                lengths[l.1] = Some(d as u8);
            }
            return lengths;
        }
        // Too deep: flatten the counts (their order does not change).
        for l in &mut leaves[..m] {
            l.0 = (l.0 >> 1).max(1);
        }
    }
}

/// Canonical codes: shorter first, then by symbol. Their bits are reversed,
/// since the streams start with the least significant bit.
pub(crate) fn canonical_codes<const N: usize>(lengths: &[Option<u8>; N]) -> [u16; N] {
    let mut codes = [0u16; N];
    let mut next = 0u32;
    for l in 1..=MAX_CODE {
        next <<= 1;
        for (code, _) in codes.iter_mut().zip(lengths).filter(|(_, x)| **x == Some(l as u8)) {
            *code = (next.reverse_bits() >> (32 - l)) as u16;
            next += 1;
        }
    }
    codes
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
/// slots fill a decoding table exactly.
pub(crate) fn read_lengths<const N: usize>(bits: &mut BitReader) -> Result<Option<[Option<u8>; N]>, Error> {
    const BAD: Error = Error::Corrupt("code lengths");
    if bits.get(1).ok_or(BAD)? == 0 {
        return Ok(None);
    }
    let first = bits.get(width(N)).ok_or(BAD)? as usize;
    let last = bits.get(width(N)).ok_or(BAD)? as usize;
    if first > last || last >= N {
        return Err(BAD);
    }
    let mut lengths = [None; N];
    for l in &mut lengths[first..=last] {
        *l = (bits.get(4).ok_or(BAD)? as u8).checked_sub(1);
    }
    // A code of length l has 2^(11 - l) slots. An exact fill also refuses a
    // length 0 among others.
    let mut filled = 0;
    for l in lengths.iter().flatten() {
        if *l as u32 > MAX_CODE {
            return Err(BAD);
        }
        filled += SLOTS >> l;
    }
    if filled == SLOTS { Ok(Some(lengths)) } else { Err(BAD) }
}

/// Fills the slots of a decoding table: `entry(symbol, length of its code)` in
/// every slot that starts with the code.
pub(crate) fn fill<T: Copy, const N: usize>(
    slots: &mut [T],
    lengths: &[Option<u8>; N],
    entry: impl Fn(usize, u32) -> T,
) {
    let codes = canonical_codes(lengths);
    for (s, l) in lengths.iter().enumerate() {
        let Some(l) = *l else { continue };
        let e = entry(s, l as u32);
        for slot in slots[codes[s] as usize..].iter_mut().step_by(1 << l) {
            *slot = e;
        }
    }
}

/// A bit stream being written.
#[derive(Clone, Copy, Default)]
pub(crate) struct Bits {
    acc: u64,
    /// Bits of `acc`, below 8 between two calls.
    pending: u32,
    at: usize,
}

impl Bits {
    /// Appends the `len` (at most 56) bits of `word`. The 8 bytes at the
    /// current position are written over: `out` needs that much room.
    #[inline(always)]
    pub(crate) fn put(&mut self, word: u64, len: u32, out: &mut [u8]) {
        debug_assert!(len <= 56);
        self.acc |= word << self.pending;
        self.pending += len;
        out[self.at..self.at + 8].copy_from_slice(&self.acc.to_le_bytes());
        self.at += (self.pending / 8) as usize;
        self.acc >>= self.pending & !7;
        self.pending &= 7;
    }

    /// Bytes written, the last one filled with zero bits.
    pub(crate) fn len(&self) -> usize {
        self.at + usize::from(self.pending > 0)
    }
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
        assert_eq!(read_lengths(&mut r), Ok((used > 0).then_some(lengths)));
        assert!(r.is_finished());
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
