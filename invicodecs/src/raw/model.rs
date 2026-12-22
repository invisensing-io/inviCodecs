//! Symbols of the residuals, and the codes of a chunk.
//!
//! A zig-zagged residual u, below 2^16, is a class and raw bits. Below 16, u
//! is its own class. Above, with s = bit length of u (5 to 16), the class is
//! 16 + 4 (s - 5) + (the two bits under the leading one), and the s - 3 bits
//! below follow raw.
//!
//! A chunk codes its residuals one by one, or by pairs of columns when they
//! are so small that a code of a whole number of bits would waste some of
//! them. A pair has coarser classes, of which it takes one symbol.
//!
//! The code of a symbol depends on the sum of the bit lengths of the
//! residuals next to it, one line up and one column left.

use crate::Error;
use crate::bits::{BitReader, BitWriter, Bytes};
use crate::huffman;

/// Most codes of a chunk.
pub(crate) const MAX_TABLES: usize = 16;

pub(crate) const fn bit_length(u: u32) -> u32 {
    32 - u.leading_zeros()
}

/// Residuals one by one.
pub(crate) const CLASSES: usize = 64;
/// Values of the sum of two bit lengths (0 to 16 each).
pub(crate) const SUMS: usize = 33;

/// Raw bits that follow a class.
pub(crate) const fn raw_bits(class: usize) -> u32 {
    if class < 16 { 0 } else { (class as u32 - 16) / 4 + 2 }
}

/// The residual of a class whose raw bits are all zero.
pub(crate) const fn base(class: usize) -> u32 {
    if class < 16 { class as u32 } else { (4 | (class as u32 & 3)) << raw_bits(class) }
}

/// Residuals by pairs: 16 classes each.
pub(crate) const PAIR_SYMBOLS: usize = 256;
/// Values of the sum of three bit lengths: above the pair, and on its left.
pub(crate) const PAIR_SUMS: usize = 49;

/// Class of a residual of a pair, and its number of raw bits.
#[inline(always)]
pub(crate) const fn pair_class(u: u32) -> (u32, u32) {
    if u < 128 { SMALL[u as usize] } else { (15, 16) }
}

const SMALL: [(u32, u32); 128] = {
    let mut t = [(14, 6); 128];
    let mut u = 0;
    while u < 64 {
        let s = bit_length(u);
        t[u as usize] = if u < 8 { (u, 0) } else { (2 * s + (u >> (s - 2) & 1), s - 2) };
        u += 1;
    }
    t
};

/// Raw bits and first residual of a class of [`pair_class`].
pub(crate) const PAIR_CLASSES: [(u32, u32); 16] = {
    let mut t = [(0, 0); 16];
    let mut c = 0;
    while c < 16 {
        t[c] = match c as u32 {
            c @ 0..8 => (0, c),
            c @ 8..14 => (c / 2 - 2, (2 | (c & 1)) << (c / 2 - 2)),
            14 => (6, 64),
            _ => (16, 0),
        };
        c += 1;
    }
    t
};

/// Which code a symbol takes, for each sum of the neighbours' bit lengths:
/// neighbouring sums share a code, so that the codes see about as many
/// symbols each. Returns the map and the number of codes.
pub(crate) fn assign_tables<const N: usize>(symbols: &[u64; N]) -> ([u8; N], usize) {
    let target = (symbols.iter().sum::<u64>() / MAX_TABLES as u64).max(1);
    let last = symbols.iter().rposition(|&c| c > 0).unwrap_or(0);
    let mut map = [0u8; N];
    let (mut table, mut acc) = (0, 0);
    for s in 0..N {
        map[s] = table as u8;
        acc += symbols[s];
        if acc >= target && table + 1 < MAX_TABLES && s < last {
            table += 1;
            acc = 0;
        }
    }
    (map, table + 1)
}

/// The codes of a chunk, from the counts of each sum (`N` symbols each).
pub(crate) struct Codes<const SUMS: usize, const N: usize> {
    map: [u8; SUMS],
    lengths: Vec<[Option<u8>; N]>,
    /// Bits of all codes, without the raw bits.
    pub(crate) bits: u64,
}

impl<const SUMS: usize, const N: usize> Codes<SUMS, N> {
    pub(crate) fn new(counts: &[[u32; N]]) -> Self {
        let by_sum: [u64; SUMS] = std::array::from_fn(|s| counts[s].iter().map(|&c| c as u64).sum());
        let (map, tables) = assign_tables(&by_sum);
        let mut merged = vec![[0u32; N]; tables];
        for (&table, counts) in map.iter().zip(counts) {
            for (m, c) in merged[table as usize].iter_mut().zip(counts) {
                *m += c;
            }
        }
        let lengths: Vec<_> = merged.iter().map(huffman::code_lengths).collect();
        let cost = |(l, &c): (&Option<u8>, &u32)| l.unwrap_or(0) as u64 * c as u64;
        let bits = lengths.iter().flatten().zip(merged.iter().flatten()).map(cost).sum();
        Self { map, lengths, bits }
    }

    /// Writes the number of codes, the map and the lengths.
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        out.push(self.lengths.len() as u8);
        out.extend_from_slice(&self.map);
        let at = out.len();
        out.extend_from_slice(&[0; 4]);
        let mut w = BitWriter::new(out);
        for l in &self.lengths {
            huffman::write_lengths(l, &mut w);
        }
        w.finish();
        let len = (out.len() - at - 4) as u32;
        out[at..at + 4].copy_from_slice(&len.to_le_bytes());
    }

    /// Reads what [`write`](Self::write) wrote: the map names only codes that
    /// exist. A code without any symbol is `None`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn read(r: &mut Bytes) -> Result<([u8; SUMS], Vec<Option<[Option<u8>; N]>>), Error> {
        const BAD: Error = Error::Corrupt("codes");
        let n = r.u8()? as usize;
        let map: [u8; SUMS] = r.array()?;
        if !(1..=MAX_TABLES).contains(&n) || map.iter().any(|&t| t as usize >= n) {
            return Err(BAD);
        }
        let len = r.u32()? as usize;
        let mut bits = BitReader::new(r.take(len)?);
        let lengths = (0..n).map(|_| huffman::read_lengths(&mut bits)).collect::<Result<_, _>>()?;
        if bits.is_finished() { Ok((map, lengths)) } else { Err(BAD) }
    }

    /// The code of every (sum, symbol), and its length from bit 16 up.
    pub(crate) fn expand(&self, out: &mut Vec<u32>) {
        let codes: Vec<[u32; N]> = self
            .lengths
            .iter()
            .map(|lengths| {
                let codes = huffman::canonical_codes(lengths);
                std::array::from_fn(|s| codes[s] as u32 | (lengths[s].unwrap_or(0) as u32) << 16)
            })
            .collect();
        out.clear();
        for &table in &self.map {
            out.extend_from_slice(&codes[table as usize]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_class_and_its_raw_bits_cover_every_residual() {
        let mut next = 0u32;
        for c in 0..CLASSES {
            assert_eq!(base(c), next, "class {c}");
            next += 1 << raw_bits(c);
        }
        assert_eq!(next, 1 << 16);
        for u in 0..1 << 16 {
            let (c, k) = pair_class(u);
            let (raw, first) = PAIR_CLASSES[c as usize];
            assert_eq!(raw, k);
            assert_eq!(first + (u & ((1 << k) - 1)), u);
        }
    }

    #[test]
    fn codes_round_trip() {
        let mut counts = vec![[0u32; CLASSES]; SUMS];
        counts[3][7] = 5;
        counts[20][0] = 1;
        counts[20][63] = 1_000_000;
        counts[21][5] = 7;
        let codes = Codes::<SUMS, CLASSES>::new(&counts);
        let mut out = Vec::new();
        codes.write(&mut out);
        let mut r = Bytes::new(&out);
        let (map, lengths) = Codes::<SUMS, CLASSES>::read(&mut r).unwrap();
        assert!(r.is_empty() && map == codes.map);
        for (read, written) in lengths.iter().zip(&codes.lengths) {
            assert_eq!(read.unwrap_or([None; CLASSES]), *written);
        }
        for cut in 0..out.len() {
            assert!(Codes::<SUMS, CLASSES>::read(&mut Bytes::new(&out[..cut])).is_err());
        }
    }
}
