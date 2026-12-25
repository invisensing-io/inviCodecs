//! Bit streams of the model tables, least significant bit first.

pub(crate) struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    acc: u64,
    n: u32,
}

impl<'a> BitWriter<'a> {
    /// Appends to `out`.
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out, acc: 0, n: 0 }
    }

    /// Writes the `k` (at most 32) low bits of `v`.
    pub(crate) fn put(&mut self, v: u32, k: u32) {
        debug_assert!(k <= 32 && (k == 32 || v >> k == 0));
        self.acc |= (v as u64) << self.n;
        self.n += k;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    /// Fills the last byte with zero bits.
    pub(crate) fn finish(self) {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
    }
}

pub(crate) struct BitReader<'a> {
    buf: &'a [u8],
    /// Position in bits.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// The next `k` (at most 32) bits, or `None` past the end.
    pub(crate) fn get(&mut self, k: u32) -> Option<u32> {
        let end = self.pos + k as usize;
        if end > self.buf.len() * 8 {
            return None;
        }
        let first = self.pos / 8;
        let mut w = [0u8; 8];
        let have = (self.buf.len() - first).min(8);
        w[..have].copy_from_slice(&self.buf[first..first + have]);
        let v = u64::from_le_bytes(w) >> (self.pos % 8);
        self.pos = end;
        Some((v & ((1u64 << k) - 1)) as u32)
    }

    /// Bytes read, or `None` if the bits left in the last one are not all 0.
    pub(crate) fn finish(mut self) -> Option<usize> {
        let left = self.pos.next_multiple_of(8) - self.pos;
        (self.get(left as u32) == Some(0)).then_some(self.pos / 8)
    }
}

/// Bytes of a chunk body, read with bounds checks.
pub(crate) struct Bytes<'a> {
    buf: &'a [u8],
}

impl<'a> Bytes<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], crate::Error> {
        let (head, tail) = self.buf.split_at_checked(n).ok_or(crate::Error::Truncated)?;
        self.buf = tail;
        Ok(head)
    }

    /// Reads bit fields from here on. They end inside a byte whose other bits
    /// are 0, and what follows starts with the next one.
    pub(crate) fn bits<T>(&mut self, read: impl FnOnce(&mut BitReader) -> Option<T>) -> Option<T> {
        let mut bits = BitReader::new(self.buf);
        let value = read(&mut bits)?;
        self.buf = self.buf.get(bits.finish()?..)?;
        Some(value)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N], crate::Error> {
        let (head, tail) = self.buf.split_first_chunk().ok_or(crate::Error::Truncated)?;
        self.buf = tail;
        Ok(*head)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, crate::Error> {
        Ok(self.array::<1>()?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, crate::Error> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, crate::Error> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    /// An unsigned LEB128 number of at most 64 bits.
    pub(crate) fn varint(&mut self) -> Result<u64, crate::Error> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            if shift == 63 && b > 1 {
                break;
            }
            v |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(crate::Error::Corrupt("a number longer than 64 bits"))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

/// Appends `v` as an unsigned LEB128 number.
pub(crate) fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_round_trip_and_never_read_past_the_end() {
        let mut out = Vec::new();
        let mut w = BitWriter::new(&mut out);
        let items = [(5u32, 3u32), (0, 1), (u32::MAX, 32), (1, 1), (0x1234, 13), (0, 0), (77, 7)];
        for (v, k) in items {
            w.put(v, k);
        }
        w.finish();
        let mut r = BitReader::new(&out);
        for (v, k) in items {
            assert_eq!(r.get(k), Some(v));
        }
        assert_eq!(r.get(8), None);
        assert_eq!(r.finish(), Some(out.len()));
        // a bit that is not 0 after the last one
        let mut r = BitReader::new(&[0b1000]);
        assert_eq!(r.get(3), Some(0));
        assert_eq!(r.finish(), None);
    }

    #[test]
    fn varints_round_trip_and_overlong_ones_are_refused() {
        for v in [0, 1, 127, 128, 300, u32::MAX as u64, u64::MAX - 1, u64::MAX] {
            let mut out = Vec::new();
            put_varint(&mut out, v);
            let mut b = Bytes::new(&out);
            assert_eq!(b.varint(), Ok(v));
            assert!(b.is_empty());
            assert!(Bytes::new(&out[..out.len() - 1]).varint().is_err());
        }
        assert!(Bytes::new(&[0xFF; 12]).varint().is_err());
        assert!(Bytes::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 2]).varint().is_err());
    }
}
