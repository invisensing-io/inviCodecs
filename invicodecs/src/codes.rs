//! The Huffman codes of a chunk, for both codecs.
//!
//! The code of a symbol depends on its context, a number that the decoder
//! knows before it reads the symbol: the larger, the larger the residuals
//! around it. Contexts next to each other share a code when their symbols are
//! alike, or few.

use crate::Error;
use crate::bits::{BitWriter, Bytes};
use crate::huffman;

/// Most codes of a chunk.
pub(crate) const MAX_TABLES: usize = 16;

/// About x log2(x); 0 for 0 and 1.
#[inline(always)]
fn x_log2_x(x: u32) -> f32 {
    let bits = (x.max(1) as f32).to_bits();
    let m = f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000);
    let log2 = (bits >> 23) as f32 - 127.0 + (m - 1.0) * (1.0 + (2.0 - m) * (0.426_96 + (m - 1.0) * -0.17));
    x as f32 * log2
}

/// Bits that the symbols of a context take with a code of their own, and the
/// table of that code: near enough to tell which contexts to merge.
fn cost<const N: usize>(a: &[u32; N], b: &[u32; N]) -> f32 {
    const LANES: usize = 8;
    const { assert!(N.is_multiple_of(LANES)) };
    let (mut total, mut own, mut used) = ([0u32; LANES], [0f32; LANES], [0u32; LANES]);
    for (a, b) in a.as_chunks::<LANES>().0.iter().zip(b.as_chunks::<LANES>().0) {
        for l in 0..LANES {
            let count = a[l] + b[l];
            total[l] += count;
            own[l] += x_log2_x(count);
            used[l] += u32::from(count > 0);
        }
    }
    let used: u32 = used.iter().sum();
    if used == 0 {
        return 0.0;
    }
    // 4 bits for each length, and the first and the last symbols
    x_log2_x(total.iter().sum()) - own.iter().sum::<f32>() + (4 * used + 13) as f32
}

/// Gives a code to every context: contexts next to each other share one as
/// long as it saves bits, or there are too many. Returns the map, and the
/// counts of each code.
fn merge<const CONTEXTS: usize, const N: usize>(counts: &[[u32; N]]) -> ([u8; CONTEXTS], Vec<[u32; N]>) {
    struct Group<const N: usize> {
        counts: [u32; N],
        /// First context.
        first: usize,
        cost: f32,
        /// What merging it with the next one costs.
        with_next: f32,
    }
    let none = [0; N];
    let mut groups: Vec<Group<N>> = Vec::with_capacity(CONTEXTS);
    for (first, counts) in counts.iter().enumerate() {
        if counts.iter().any(|&c| c > 0) {
            groups.push(Group { counts: *counts, first, cost: cost(counts, &none), with_next: f32::INFINITY });
        }
    }
    let with_next = |groups: &[Group<N>], i: usize| match &groups[i..] {
        [a, b, ..] => cost(&a.counts, &b.counts) - a.cost - b.cost,
        _ => f32::INFINITY,
    };
    for i in 0..groups.len() {
        groups[i].with_next = with_next(&groups, i);
    }
    while groups.len() > 1 {
        let (mut i, mut least) = (0, f32::INFINITY);
        for (g, group) in groups.iter().enumerate() {
            if group.with_next < least {
                (i, least) = (g, group.with_next);
            }
        }
        if groups.len() <= MAX_TABLES && least >= 0.0 {
            break;
        }
        let next = groups.remove(i + 1);
        groups[i].cost += next.cost + least;
        for (a, b) in groups[i].counts.iter_mut().zip(&next.counts) {
            *a += b;
        }
        groups[i].with_next = with_next(&groups, i);
        if i > 0 {
            groups[i - 1].with_next = with_next(&groups, i - 1);
        }
    }
    // an unused context takes the code of the one before
    let mut map = [0; CONTEXTS];
    for (table, group) in groups.iter().enumerate().skip(1) {
        map[group.first..].fill(table as u8);
    }
    if groups.is_empty() {
        return (map, vec![none]);
    }
    (map, groups.into_iter().map(|g| g.counts).collect())
}

/// The codes of a chunk, from the counts of each context (`N` symbols each).
pub(crate) struct Codes<const CONTEXTS: usize, const N: usize> {
    map: [u8; CONTEXTS],
    lengths: Vec<[Option<u8>; N]>,
    /// Bits of all codes, without the raw bits.
    pub(crate) bits: u64,
}

impl<const CONTEXTS: usize, const N: usize> Codes<CONTEXTS, N> {
    pub(crate) fn new(counts: &[[u32; N]]) -> Self {
        let (map, merged) = merge(counts);
        let lengths: Vec<_> = merged.iter().map(huffman::code_lengths).collect();
        let cost = |(l, &c): (&Option<u8>, &u32)| l.unwrap_or(0) as u64 * c as u64;
        let bits = lengths.iter().flatten().zip(merged.iter().flatten()).map(cost).sum();
        Self { map, lengths, bits }
    }

    /// Writes the number of codes, and for each its lengths after the number of
    /// contexts that take it: those that follow the contexts of the one before.
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        const { assert!(MAX_TABLES == 1 << 4 && CONTEXTS <= 1 << 6) };
        let mut w = BitWriter::new(out);
        w.put(self.lengths.len() as u32 - 1, 4);
        for (table, lengths) in self.lengths.iter().enumerate() {
            // the last code takes the rest
            if table + 1 < self.lengths.len() {
                let contexts = self.map.iter().filter(|&&t| t as usize == table).count();
                w.put(contexts as u32 - 1, 6);
            }
            huffman::write_lengths(lengths, &mut w);
        }
        w.finish();
    }

    /// Reads what [`write`](Self::write) wrote. A code without any symbol is
    /// `None`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn read(r: &mut Bytes) -> Result<([u8; CONTEXTS], Vec<Option<[Option<u8>; N]>>), Error> {
        r.bits(|bits| {
            let n = bits.get(4)? as usize + 1;
            let mut map = [0; CONTEXTS];
            let mut lengths = Vec::with_capacity(n);
            let mut next = 0;
            for table in 0..n {
                let end = if table + 1 < n { next + bits.get(6)? as usize + 1 } else { CONTEXTS };
                if next >= end || end > CONTEXTS {
                    return None;
                }
                map[next..end].fill(table as u8);
                next = end;
                lengths.push(huffman::read_lengths(bits)?);
            }
            Some((map, lengths))
        })
        .ok_or(Error::Corrupt("codes"))
    }

    /// For every (context, symbol): the code, its length from bit 16 up, and
    /// from bit 24 up that length and the number of raw bits of the symbol.
    pub(crate) fn expand(&self, raw_bits: impl Fn(u32) -> u32, out: &mut Vec<u32>) {
        let codes: Vec<[u32; N]> = self
            .lengths
            .iter()
            .map(|lengths| {
                let codes = huffman::canonical_codes(lengths);
                std::array::from_fn(|s| {
                    let len = lengths[s].unwrap_or(0) as u32;
                    codes[s] as u32 | len << 16 | (len + raw_bits(s as u32)) << 24
                })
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

    const CONTEXTS: usize = 33;
    const N: usize = 64;

    #[test]
    fn codes_round_trip() {
        let mut counts = vec![[0u32; N]; CONTEXTS];
        counts[3][7] = 5;
        counts[20][0] = 1;
        counts[20][63] = 1_000_000;
        counts[21][5] = 7;
        let codes = Codes::<CONTEXTS, N>::new(&counts);
        let mut out = Vec::new();
        codes.write(&mut out);
        let mut r = Bytes::new(&out);
        let (map, lengths) = Codes::<CONTEXTS, N>::read(&mut r).unwrap();
        assert!(r.is_empty() && map == codes.map);
        for (read, written) in lengths.iter().zip(&codes.lengths) {
            assert_eq!(read.unwrap_or([None; N]), *written);
        }
        for cut in 0..out.len() {
            assert!(Codes::<CONTEXTS, N>::read(&mut Bytes::new(&out[..cut])).is_err());
        }
    }

    #[test]
    fn x_log2_x_is_close() {
        for x in (0..2000).chain((11..32).map(|i| (1u32 << i) - 7)) {
            let exact = if x == 0 { 0.0 } else { x as f64 * (x as f64).log2() };
            assert!((x_log2_x(x) as f64 - exact).abs() <= 0.01 * x as f64, "{x}");
        }
    }

    #[test]
    fn contexts_that_are_alike_share_a_code() {
        let shape =
            |peak: usize, total: u32| -> [u32; N] { std::array::from_fn(|s| total >> (2 * s.abs_diff(peak)).min(31)) };
        // four kinds of contexts, of eight each
        let mut counts = vec![[0; N]; CONTEXTS];
        for (i, c) in counts.iter_mut().enumerate().take(32) {
            *c = shape(5 + 10 * (i / 8), 1000 + i as u32);
        }
        let (map, merged) = merge::<CONTEXTS, N>(&counts);
        assert_eq!(merged.len(), 4);
        assert!(map.iter().enumerate().take(32).all(|(i, &t)| t as usize == i / 8));
        // all different: as many codes as allowed
        for (i, c) in counts.iter_mut().enumerate() {
            *c = shape(2 * i, 100_000);
        }
        let (map, merged) = merge::<CONTEXTS, N>(&counts);
        assert_eq!(merged.len(), MAX_TABLES);
        assert!(map.is_sorted() && map[CONTEXTS - 1] as usize == MAX_TABLES - 1);
        let total: u32 = merged.iter().flatten().sum();
        assert_eq!(total, counts.iter().flatten().sum());
        // none at all
        let (map, merged) = merge::<CONTEXTS, N>(&vec![[0; N]; CONTEXTS]);
        assert!(map == [0; CONTEXTS] && merged == [[0; N]]);
    }
}
