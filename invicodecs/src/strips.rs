//! The strips of columns of a chunk: each has its own bit stream, in both
//! codecs, so that a decoder can read the streams side by side.

use crate::Error;
use crate::bits::{BitWriter, Bytes};

pub(crate) const STRIPS: usize = 32;
/// Strips the vector kernels decode in one vector.
pub(crate) const LANES: usize = 8;

/// The strips of a line of `n` columns. A decoder reads column j of the 32
/// strips together, at step j; the first strip may start a few steps later.
pub(crate) struct Strips {
    /// First column of every strip, then `n`.
    pub start: [usize; STRIPS + 1],
    /// Steps of a line: columns of the last strip that has columns, which no
    /// other exceeds.
    pub width: usize,
    /// Steps before the first column of the first strip.
    pub skipped: usize,
}

impl Strips {
    pub(crate) fn new(n: usize) -> Strips {
        Strips::aligned(n, 1, 0)
    }

    /// Strips that start at `first`, or a multiple of `unit` after it, but for
    /// the first strip, which has the `first` columns before too. The columns
    /// after the last multiple go to the last strip.
    pub(crate) fn aligned(n: usize, unit: usize, first: usize) -> Strips {
        let skipped = (unit - first) % unit;
        let units = (n + skipped) / unit;
        let mut start: [usize; STRIPS + 1] =
            std::array::from_fn(|i| (i * units / STRIPS * unit).saturating_sub(skipped));
        start[STRIPS] = n;
        // with a first column that is not 0, no strip is empty
        debug_assert!(skipped == 0 || units >= STRIPS);
        Strips { start, width: n - start[STRIPS - 1], skipped }
    }

    /// The steps at which a strip has a column.
    pub(crate) fn steps(&self, strip: usize) -> std::ops::Range<usize> {
        let first = if strip == 0 { self.skipped } else { 0 };
        first..first + self.columns(strip).len()
    }

    /// The steps at which every strip has a column.
    pub(crate) fn common(&self) -> std::ops::Range<usize> {
        self.skipped..(0..STRIPS).map(|i| self.steps(i).end).min().unwrap_or(0).max(self.skipped)
    }

    /// Where step 0 of a strip is, in a line that starts with the skipped steps.
    pub(crate) fn position(&self, strip: usize) -> usize {
        if strip == 0 { 0 } else { self.start[strip] + self.skipped }
    }

    pub(crate) fn columns(&self, strip: usize) -> std::ops::Range<usize> {
        self.start[strip]..self.start[strip + 1]
    }

    /// First column and end of every strip that has columns.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        self.start.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| a < b)
    }
}

/// Writes the lengths of the streams in bytes: the width of the largest, then
/// all of them on as many bits.
pub(crate) fn write_lengths(lengths: &[usize; STRIPS], out: &mut Vec<u8>) {
    let width = lengths.iter().map(|&l| usize::BITS - l.leading_zeros()).max().unwrap_or(0);
    debug_assert!(width <= 32);
    let mut w = BitWriter::new(out);
    w.put(width, 6);
    for &l in lengths {
        w.put(l as u32, width);
    }
    w.finish();
}

/// Reads what [`write_lengths`] wrote.
pub(crate) fn read_lengths(r: &mut Bytes) -> Result<[usize; STRIPS], Error> {
    r.bits(|bits| {
        let width = bits.get(6).filter(|&w| w <= 32)?;
        let mut lengths = [0; STRIPS];
        for l in &mut lengths {
            *l = bits.get(width)? as usize;
        }
        Some(lengths)
    })
    .ok_or(Error::Corrupt("lengths of the streams"))
}

/// For each number of lanes up to 8, a mask of as many.
#[cfg(target_arch = "x86_64")]
pub(crate) static FIRST_LANES: [[i32; LANES]; LANES + 1] = {
    let mut t = [[0; LANES]; LANES + 1];
    let mut n = 0;
    while n <= LANES {
        let mut l = 0;
        while l < n {
            t[n][l] = -1;
            l += 1;
        }
        n += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_round_trip() {
        for largest in [0, 1, 255, 256, 70_000, u32::MAX as usize] {
            let lengths: [usize; STRIPS] = std::array::from_fn(|i| largest / (i * i + 1));
            let mut out = Vec::new();
            write_lengths(&lengths, &mut out);
            let mut r = Bytes::new(&out);
            assert_eq!(read_lengths(&mut r), Ok(lengths));
            assert!(r.is_empty());
            for cut in 0..out.len() {
                assert!(read_lengths(&mut Bytes::new(&out[..cut])).is_err());
            }
        }
        // 33 bits each
        assert!(read_lengths(&mut Bytes::new(&[33; 200])).is_err());
    }
}
