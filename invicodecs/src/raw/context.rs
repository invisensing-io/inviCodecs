//! The context of a residual coded alone: how large the residuals have been
//! lately in its column and in the two next to it.
//!
//! Every column has a running average of the levels of its residuals. The
//! context comes from the lines before only, so a decoder has the contexts of
//! a whole line before it reads the first bit of it.

use crate::strips::{STRIPS, Strips};

/// Values of a context. A level is at most 31.
pub(crate) const CONTEXTS: usize = 32;

/// The average after a residual of this level, in 1/16 level.
#[inline(always)]
fn next(average: u16, level: u8, first_line: bool) -> u16 {
    if first_line { 16 * level as u16 } else { average - (average >> 3) + 2 * level as u16 }
}

/// The context of a column, from the averages of its neighbours and its own.
#[inline(always)]
fn context(left: u16, own: u16, right: u16) -> u8 {
    // at most 16 x 31 + 7 each
    ((left + 2 * own + right) >> 6) as u8
}

/// The averages, in the encoder: column after column.
#[derive(Default)]
pub(crate) struct Columns {
    averages: Vec<u16>,
    /// For the line to come.
    pub contexts: Vec<u8>,
    /// Of the line that was coded.
    pub levels: Vec<u8>,
    first_line: bool,
}

impl Columns {
    pub(crate) fn begin(&mut self, cols: usize) {
        self.averages.clear();
        self.averages.resize(cols, 0);
        self.contexts.clear();
        self.contexts.resize(cols, 0);
        self.levels.resize(cols, 0);
        self.first_line = true;
    }

    /// Takes the levels of a line, and gives the contexts of the next one.
    #[inline(always)]
    pub(crate) fn next(&mut self, strips: &Strips) {
        for (a, &l) in self.averages.iter_mut().zip(&self.levels) {
            *a = next(*a, l, self.first_line);
        }
        self.first_line = false;
        let a = &self.averages;
        if a.len() > 2 {
            let inside = &mut self.contexts[1..a.len() - 1];
            for (((c, &l), &own), &r) in inside.iter_mut().zip(a).zip(&a[1..]).zip(&a[2..]) {
                *c = context(l, own, r);
            }
        }
        // the neighbours are those of the strip
        for (from, to) in strips.iter() {
            let last = to - 1;
            self.contexts[from] = context(a[from], a[from], a[(from + 1).min(last)]);
            self.contexts[last] = context(a[last.saturating_sub(1).max(from)], a[last], a[last]);
        }
    }
}

/// The averages, in the decoder: step after step, column j of the 32 strips
/// together. A strip that has no column j repeats its last one.
#[derive(Default)]
pub(crate) struct Steps {
    /// The first and the last steps are there twice.
    averages: Vec<[u16; STRIPS]>,
    /// For the line to come.
    pub contexts: Vec<[u8; STRIPS]>,
    /// Of the line that was decoded.
    pub levels: Vec<[u8; STRIPS]>,
    first_line: bool,
}

impl Steps {
    pub(crate) fn begin(&mut self, width: usize) {
        self.averages.clear();
        self.averages.resize(width + 2, [0; STRIPS]);
        self.contexts.clear();
        self.contexts.resize(width, [0; STRIPS]);
        self.levels.resize(width, [0; STRIPS]);
        self.first_line = true;
    }

    /// Takes the levels of a line, and gives the contexts of the next one.
    #[inline(always)]
    pub(crate) fn next(&mut self) {
        let width = self.levels.len();
        for (a, l) in self.averages[1..=width].iter_mut().zip(&self.levels) {
            for (a, &l) in a.iter_mut().zip(l) {
                *a = next(*a, l, self.first_line);
            }
        }
        self.first_line = false;
        self.averages[0] = self.averages[1];
        self.averages[width + 1] = self.averages[width];
        for (c, a) in self.contexts.iter_mut().zip(self.averages.windows(3)) {
            for i in 0..STRIPS {
                c[i] = context(a[0][i], a[1][i], a[2][i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::model::level;

    #[test]
    fn both_give_the_same_contexts() {
        for (cols, unit) in [(1, 1), (5, 1), (32, 1), (33, 1), (100, 1), (64, 1), (7, 4), (309, 4), (1000, 1)] {
            let strips = Strips::aligned(cols, unit);
            let (mut columns, mut steps) = (Columns::default(), Steps::default());
            columns.begin(cols);
            steps.begin(strips.width);
            let mut seed = 1u32;
            for _ in 0..50 {
                for l in &mut columns.levels {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *l = level(seed >> 16 & (0xFFFF >> (seed >> 8 & 15))) as u8;
                }
                for (i, (from, to)) in strips.start.iter().zip(&strips.start[1..]).enumerate() {
                    for j in (0..strips.width).filter(|_| from < to) {
                        steps.levels[j][i] = columns.levels[(from + j).min(to - 1)];
                    }
                }
                columns.next(&strips);
                steps.next();
                for (i, from) in strips.start[..STRIPS].iter().enumerate() {
                    for (j, d) in strips.columns(i).enumerate() {
                        assert_eq!(steps.contexts[j][i], columns.contexts[d], "column {from} + {j} of {cols}");
                        assert!((steps.contexts[j][i] as usize) < CONTEXTS);
                    }
                }
            }
        }
    }

    #[test]
    fn the_largest_levels_stay_in_range() {
        let mut a = next(0, 31, true);
        for _ in 0..100 {
            a = next(a, 31, false);
            assert!((context(a, a, a) as usize) < CONTEXTS);
        }
    }
}
