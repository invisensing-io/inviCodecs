//! Chunks made by hand: valid, but no encoder writes them. Their integers go
//! past every width where FORMAT.md says that the arithmetic wraps, which the
//! chunks of an encoder hardly ever do.
//!
//! The samples come from the formulas of FORMAT.md, sections 5 and 6, written
//! here one sample at a time, without anything from the library.

use super::Random;

pub struct Crafted {
    pub name: &'static str,
    pub chunk: Vec<u8>,
    /// The decoded samples, little-endian.
    pub decoded: Vec<u8>,
    /// How often each kind of overflow or clamp happened.
    pub events: Vec<(&'static str, usize)>,
}

pub fn crafted() -> Vec<Crafted> {
    vec![
        raw("raw-overflow", 0, false, (0, 0), 101),
        raw("raw-overflow-pairs-low-bits", 5, true, (0, 0), 102),
        raw("raw-overflow-steady", 0, false, (1, 0), 107),
        raw("raw-overflow-steady-1-in-4-low-bits", 2, false, (4, 3), 108),
        phase("phase-overflow", false, 0, 103),
        phase("phase-overflow-rebased", true, 0, 104),
        phase("phase-overflow-zero", false, 1, 105),
        phase("phase-overflow-rebased-zero", true, 1, 106),
    ]
}

/// Bits, least significant first.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    used: u32,
}

impl Bits {
    fn put(&mut self, value: u64, n: u32) {
        for i in 0..n {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << (self.used % 8);
            self.used += 1;
        }
    }
}

/// 32 streams, after their lengths on 16 bits each.
fn join(streams: Vec<Vec<u8>>) -> Vec<u8> {
    let mut lengths = Bits::default();
    lengths.put(16, 6);
    for s in &streams {
        lengths.put(s.len() as u64, 16);
    }
    lengths.bytes.into_iter().chain(streams.into_iter().flatten()).collect()
}

/// A canonical code for the symbols 0.. of these lengths.
struct Code {
    lengths: Vec<u32>,
    codes: Vec<u32>,
}

impl Code {
    fn new(lengths: Vec<u32>) -> Self {
        assert_eq!(lengths.iter().map(|&n| 1 << (11 - n)).sum::<u32>(), 2048);
        let mut order: Vec<usize> = (0..lengths.len()).collect();
        order.sort_by_key(|&s| (lengths[s], s));
        let mut codes = vec![0; lengths.len()];
        for w in order.windows(2) {
            codes[w[1]] = (codes[w[0]] + 1) << (lengths[w[1]] - lengths[w[0]]);
        }
        Code { lengths, codes }
    }

    /// The table of a chunk that has no other code; `n` bits for a symbol.
    fn alone(&self, n: u32) -> Vec<u8> {
        let mut bits = Bits::default();
        bits.put(0, 4);
        bits.put(1, 1);
        bits.put(0, n);
        bits.put(self.lengths.len() as u64 - 1, n);
        for &length in &self.lengths {
            bits.put(length as u64 + 1, 4);
        }
        bits.bytes
    }

    fn put(&self, symbol: usize, bits: &mut Bits) {
        for i in (0..self.lengths[symbol]).rev() {
            bits.put((self.codes[symbol] >> i & 1) as u64, 1);
        }
    }
}

fn bit_length(u: u32) -> u32 {
    32 - u.leading_zeros()
}

fn unzigzag(u: u32) -> i32 {
    (u >> 1) as i32 ^ -((u & 1) as i32)
}

/// Of any size, each about as frequent.
fn any_size(r: &mut Random, bits: u64) -> u32 {
    (r.next() >> (64 - bits) >> r.below(bits + 1)) as u32
}

/// The checksum of section 2, bit by bit.
fn crc32c(parts: [&[u8]; 3]) -> u32 {
    let mut crc = !0u32;
    for &b in parts.into_iter().flatten() {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 == 1 { crc >> 1 ^ 0x82F6_3B78 } else { crc >> 1 };
        }
    }
    !crc
}

fn seal(codec: u8, mode: u8, rows: usize, cols: usize, body: &[u8], decoded: &[u8]) -> Vec<u8> {
    let mut chunk = vec![0x69, 0x56, 0x43, 1, codec, 2, 0, mode];
    chunk.extend((rows as u32).to_le_bytes());
    chunk.extend((cols as u32).to_le_bytes());
    let crc = crc32c([decoded, &chunk, body]);
    chunk.extend(crc.to_le_bytes());
    chunk.extend(body);
    chunk
}

struct Predictor {
    shift: u32,
    bias: i32,
    a: Vec<i16>,
    b: Vec<i16>,
}

fn raw(name: &'static str, low_bits: u32, pairs: bool, (period, first): (usize, usize), seed: u64) -> Crafted {
    const ORDER: usize = 3;
    const RADIUS: usize = 1;
    const SEGMENT: usize = 32;
    let (rows, cols) = (37usize, if period > 1 { 135usize } else { 77 });
    let mut r = Random::new(seed);
    let mut body = vec![ORDER as u8, RADIUS as u8 + 1];
    body.extend((SEGMENT as u16).to_le_bytes());
    body.push((period + first) as u8);
    let steady = |d: usize| period > 0 && d % period == first;
    let mut predictors = Vec::new();
    for _ in 0..cols.div_ceil(SEGMENT) {
        for taps in [0, 2 * RADIUS + 1] {
            // Large shifts, so that the predictions are not all clamped.
            let shift = 14 - r.below(3) as u32;
            let mut some = |n: usize| (0..n).map(|_| r.next() as i16).collect::<Vec<i16>>();
            let (a, b) = (some(ORDER), some(taps));
            let bias = r.next() as i32;
            body.push(shift as u8);
            body.extend(bias.to_le_bytes());
            body.extend(a.iter().chain(&b).flat_map(|v| v.to_le_bytes()));
            predictors.push(Predictor { shift, bias, a, b });
        }
    }

    // One code for all contexts, where all symbols are as long, or nearly.
    body.push(1 + pairs as u8);
    let (code, width) = if pairs { (Code::new(vec![8; 256]), 8) } else { (Code::new(vec![6; 64]), 6) };
    let steady_code = Code::new((0..224).map(|k| if k < 192 { 8 } else { 7 }).collect());
    if period != 1 {
        body.extend(code.alone(width));
    }
    if period != 0 {
        body.extend(steady_code.alone(8));
    }

    let u: Vec<u32> = (0..rows * cols).map(|_| any_size(&mut r, 16)).collect();
    let mut streams = Vec::new();
    for i in 0..32 {
        // section 5.1
        let (unit, before) = if first > 0 { (period, period - first) } else { (period.max(1), 0) };
        let start = |i: usize| if i == 0 { 0 } else { i * ((cols + before) / unit) / 32 * unit - before };
        let (from, to) = (start(i), if i == 31 { cols } else { start(i + 1) });
        let mut bits = Bits::default();
        for t in 0..rows {
            let line = &u[t * cols + from..t * cols + to];
            if pairs {
                for pair in line.chunks(2) {
                    let (k1, n1, w1) = pair_class(pair[0]);
                    let (k2, n2, w2) = pair_class(pair.get(1).copied().unwrap_or(0));
                    code.put(16 * k1 + k2, &mut bits);
                    bits.put(w1 as u64, n1);
                    bits.put(w2 as u64, n2);
                }
            } else {
                for (d, &u) in (from..).zip(line) {
                    let (k, n, w) = class(if steady(d) { u >> 2 } else { u });
                    if steady(d) {
                        steady_code.put(4 * k + (u % 4) as usize, &mut bits);
                    } else {
                        code.put(k, &mut bits);
                    }
                    bits.put(w as u64, n);
                }
            }
        }
        streams.push(bits.bytes);
    }
    body.extend(join(streams));

    // section 5.3
    let (low, high) = (-32768i64 >> low_bits, 32767i64 >> low_bits);
    let starts: Vec<usize> = (0..16).map(|b| b * (rows / 16) + b.min(rows % 16)).collect();
    let (mut sums, mut clamps, mut values, mut jumps) = (0, 0, 0, 0);
    let mut v = vec![0i64; rows * cols];
    for t in 0..rows {
        let start = starts.contains(&t);
        for d in 0..cols {
            let at = t * cols + d;
            let prediction = if d >= ORDER {
                let p = &predictors[2 * (d / SEGMENT) + !start as usize];
                let mut sum = p.bias as i64;
                for (i, &a) in p.a.iter().enumerate() {
                    sum += a as i64 * v[at - 1 - i];
                }
                for (i, &b) in p.b.iter().enumerate() {
                    let column = d + i;
                    if (RADIUS..cols + RADIUS).contains(&column) {
                        sum += b as i64 * v[at + i - RADIUS - cols];
                    }
                }
                sums += (sum != sum as i32 as i64) as usize;
                let shifted = (sum as i32 >> p.shift) as i64;
                clamps += !(low..=high).contains(&shifted) as usize;
                shifted.clamp(low, high)
            } else if d > 0 {
                v[at - 1]
            } else if start {
                0
            } else {
                v[at - cols]
            };
            let value = if steady(d) {
                let left = if d >= period { v[at - period] } else { 0 };
                let above = if start { 0 } else { v[at - cols] };
                let low_two = (left & 1 | above & 2) ^ (u[at] % 4) as i64;
                // the number the nearest to the prediction with these two bits
                let nearest = (prediction - 1..prediction + 3).find(|v| v & 3 == low_two).unwrap();
                jumps += (nearest > high) as usize;
                nearest + 4 * unzigzag(u[at] >> 2) as i64
            } else {
                prediction + unzigzag(u[at]) as i16 as i64
            };
            values += (value != value as i16 as i64) as usize;
            v[at] = value as i16 as i64;
        }
    }
    let decoded: Vec<u8> = v.iter().flat_map(|&v| ((v << low_bits) as i16).to_le_bytes()).collect();
    Crafted {
        name,
        chunk: seal(1, (low_bits << 4) as u8, rows, cols, &body, &decoded),
        decoded,
        events: [("sum", sums), ("clamp", clamps), ("value", values), ("nearest number", jumps)]
            .into_iter()
            .take(if period > 0 { 4 } else { 3 })
            .collect(),
    }
}

/// Class, number of raw bits and raw bits of a residual alone.
fn class(u: u32) -> (usize, u32, u32) {
    if u < 16 {
        return (u as usize, 0, 0);
    }
    let n = bit_length(u) - 3;
    ((4 * n + 4 + (u >> n)) as usize, n, u & ((1 << n) - 1))
}

/// Class, number of raw bits and raw bits of a residual in a pair.
fn pair_class(u: u32) -> (usize, u32, u32) {
    match u {
        0..8 => (u as usize, 0, 0),
        8..64 => {
            let n = bit_length(u) - 2;
            ((2 * n + 4 + (u >> n & 1)) as usize, n, u & ((1 << n) - 1))
        }
        64..128 => (14, 6, u - 64),
        _ => (15, 16, u),
    }
}

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 128 {
        out.push(v as u8 | 128);
        v >>= 7;
    }
    out.push(v as u8);
}

fn phase(name: &'static str, rebased: bool, extrapolation: u8, seed: u64) -> Crafted {
    let (rows, cols) = (33usize, 205usize);
    let mut r = Random::new(seed);
    let mut body = Vec::new();
    let mut bases = vec![0i64; cols];
    let mut base_sums = 0;
    let zero_bits = if rebased { 21 } else { 0 };
    if rebased {
        body.push(zero_bits as u8);
        let mut base = 0i64;
        for b in &mut bases {
            let zigzag = r.next() >> r.below(40);
            varint(zigzag, &mut body);
            let delta = (zigzag >> 1) as i64 ^ -((zigzag & 1) as i64);
            base_sums += base.checked_add(delta).is_none() as usize;
            base = base.wrapping_add(delta);
            *b = base;
        }
    }
    let c: [f32; 11] = std::array::from_fn(|i| (r.below(3001) as f32 - 1500.0) / if i < 5 { 4096.0 } else { 1024.0 });
    body.extend(c.iter().flat_map(|c| c.to_le_bytes()));
    // two exceptions: a negative zero, then an exact sample
    varint(2, &mut body);
    varint(2 * 777, &mut body);
    varint(2 * 1000 + 1, &mut body);
    body.extend(f32::NEG_INFINITY.to_le_bytes());

    // one code for all contexts, where all symbols are as long
    let code = Code::new(vec![6; 64]);
    body.extend(code.alone(6));

    let u: Vec<u32> = (0..rows * cols).map(|_| any_size(&mut r, 32)).collect();
    let mut streams = Vec::new();
    for i in 0..32 {
        let (from, to) = (i * cols / 32, (i + 1) * cols / 32);
        let mut bits = Bits::default();
        for t in 0..rows {
            for &u in &u[t * cols + from..t * cols + to] {
                if u < 2 {
                    code.put(u as usize, &mut bits);
                } else {
                    let n = bit_length(u) - 2;
                    code.put((2 * (n + 1) + (u >> n & 1)) as usize, &mut bits);
                    bits.put((u & ((1 << n) - 1)) as u64, n);
                }
            }
        }
        streams.push(bits.bytes);
    }
    body.extend(join(streams));

    // section 6.5
    let (mut errors, mut corrections, mut sums, mut values) = (0, 0, 0, 0);
    let wrap = |v: i64, count: &mut usize| {
        *count += (v != v as i32 as i64) as usize;
        v as i32
    };
    let mut k = vec![0i32; rows * cols];
    let mut e = vec![0f32; rows * cols];
    for t in 0..rows {
        for d in 0..cols {
            let at = t * cols + d;
            let p = match extrapolation {
                0 if t >= 1 => Some(k[at - cols]),
                0 => None,
                _ => Some(0),
            };
            let prediction = match t {
                0 if d == 0 => 0,
                0 => k[at - 1],
                _ => {
                    let before = |back: usize, ok: bool| if ok { e[at - back] } else { 0.0 };
                    let mut s = c[5] * e[at - cols] + c[6] * before(cols + 1, d > 0);
                    s += c[7] * before(cols - 1, d + 1 < cols);
                    s += c[8] * before(cols + 2, d > 1);
                    s += c[9] * before(cols - 2, d + 2 < cols);
                    s += c[10] * before(2 * cols, t >= 2);
                    for i in (0..5).rev() {
                        s += c[i] * before(i + 1, d > i);
                    }
                    let limit = 2_147_483_648.0;
                    let fits = (-limit..limit).contains(&s);
                    corrections += !fits as usize;
                    let correction = if fits { s.round_ties_even() as i64 } else { -limit as i64 };
                    wrap(p.unwrap() as i64 + correction, &mut sums)
                }
            };
            k[at] = wrap(prediction as i64 + unzigzag(u[at]) as i64, &mut values);
            if let Some(p) = p {
                e[at] = wrap(k[at] as i64 - p as i64, &mut errors) as f32;
            }
        }
    }
    let mut x: Vec<f32> = k
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let k = if rebased { bases[i % cols].wrapping_add(k as i64) << zero_bits } else { k as i64 };
            k as f32 / 8192.0
        })
        .collect();
    x[777] = -0.0;
    x[777 + 1 + 1000] = f32::NEG_INFINITY;
    let decoded: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut events = vec![("correction", corrections), ("value", values)];
    // From zero, neither the error nor the sum can leave 32 bits.
    if extrapolation == 0 {
        events.extend([("error", errors), ("sum", sums)]);
    }
    if rebased {
        events.push(("base", base_sums));
    }
    Crafted { name, chunk: seal(2, extrapolation << 4 | rebased as u8, rows, cols, &body, &decoded), decoded, events }
}
