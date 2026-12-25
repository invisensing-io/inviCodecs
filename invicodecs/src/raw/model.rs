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
//! The code of a pair depends on the sum of the bit lengths of the residuals
//! next to it, one line up and one column left; `context.rs` says what the one
//! of a residual alone depends on.

pub(crate) const fn bit_length(u: u32) -> u32 {
    32 - u.leading_zeros()
}

/// Residuals one by one.
pub(crate) const CLASSES: usize = 64;

/// Size of a residual to half an octave: 0, 1, then 2 for 2, 3 for 3, 4 for 4
/// and 5, 5 for 6 and 7... 31 at most.
#[inline(always)]
pub(crate) const fn level(u: u32) -> u32 {
    if u < 2 {
        u
    } else {
        let s = bit_length(u);
        2 * (s - 1) + (u >> (s - 2) & 1)
    }
}

/// Raw bits that follow a class.
pub(crate) const fn raw_bits(class: usize) -> u32 {
    if class < 16 { 0 } else { (class as u32 - 16) / 4 + 2 }
}

/// The residual of a class whose raw bits are all zero.
pub(crate) const fn base(class: usize) -> u32 {
    if class < 16 { class as u32 } else { (4 | (class as u32 & 3)) << raw_bits(class) }
}

/// Residuals of the columns whose two low bits are steady: 4 times the class of
/// the bits above them, plus these two. With 14 bits above, 56 classes.
pub(crate) const STEADY_CLASSES: usize = 224;

/// Raw bits that follow such a class; the two low bits are not among them.
pub(crate) const fn steady_raw_bits(class: usize) -> u32 {
    raw_bits(class >> 2)
}

/// The residual of such a class whose raw bits are all zero.
pub(crate) const fn steady_base(class: usize) -> u32 {
    base(class >> 2) << 2 | (class as u32 & 3)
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
        assert!((1..1 << 16).all(|u| level(u) - level(u - 1) <= 1) && level(0xFFFF) == 31);
        for u in 0..1 << 16 {
            let class = (0..STEADY_CLASSES).rev().find(|&c| c as u32 & 3 == u & 3 && steady_base(c) <= u).unwrap();
            assert!((u - steady_base(class)) >> 2 < 1 << steady_raw_bits(class));
        }
        for u in 0..1 << 16 {
            let (c, k) = pair_class(u);
            let (raw, first) = PAIR_CLASSES[c as usize];
            assert_eq!(raw, k);
            assert_eq!(first + (u & ((1 << k) - 1)), u);
        }
    }
}
