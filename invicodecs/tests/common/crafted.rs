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
        raw("raw-overflow", 0, false, 101),
        raw("raw-overflow-pairs-low-bits", 5, true, 102),
        phase("phase-overflow", false, 0, 103),
        phase("phase-overflow-hold", false, 1, 104),
        phase("phase-overflow-rebased-zero", true, 2, 105),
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

    /// The bytes, after their number.
    fn finish(self) -> Vec<u8> {
        let mut out = (self.bytes.len() as u32).to_le_bytes().to_vec();
        out.extend(self.bytes);
        out
    }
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

    /// The table of the code; `n` bits for a symbol.
    fn describe(&self, bits: &mut Bits, n: u32) {
        bits.put(1, 1);
        bits.put(0, n);
        bits.put(self.lengths.len() as u64 - 1, n);
        for &length in &self.lengths {
            bits.put(length as u64 + 1, 4);
        }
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
    let mut chunk = vec![0x69, 0x56, 0x43, 1, codec, 1, 0, mode];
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

fn raw(name: &'static str, low_bits: u32, pairs: bool, seed: u64) -> Crafted {
    const ORDER: usize = 3;
    const RADIUS: usize = 1;
    const SEGMENT: usize = 32;
    let (rows, cols) = (37usize, 77usize);
    let mut r = Random::new(seed);
    let mut body = vec![ORDER as u8, RADIUS as u8 + 1];
    body.extend((SEGMENT as u16).to_le_bytes());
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

    // One code for all contexts, where all symbols are as long.
    body.push(1 + pairs as u8);
    let (contexts, code, width) =
        if pairs { (49, Code::new(vec![8; 256]), 8) } else { (33, Code::new(vec![6; 64]), 6) };
    body.push(1);
    body.extend(vec![0; contexts]);
    let mut table = Bits::default();
    code.describe(&mut table, width);
    body.extend(table.finish());

    let u: Vec<u32> = (0..rows * cols).map(|_| any_size(&mut r, 16)).collect();
    let (mut lengths, mut streams) = (Vec::<u8>::new(), Vec::<u8>::new());
    for i in 0..32 {
        let (from, to) = (i * cols / 32, (i + 1) * cols / 32);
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
                for &u in line {
                    if u < 16 {
                        code.put(u as usize, &mut bits);
                    } else {
                        let s = bit_length(u);
                        code.put((16 + 4 * (s - 5) + (u >> (s - 3) & 3)) as usize, &mut bits);
                        bits.put((u & ((1 << (s - 3)) - 1)) as u64, s - 3);
                    }
                }
            }
        }
        let stream = bits.finish();
        lengths.extend(&stream[..4]);
        streams.extend(&stream[4..]);
    }
    body.extend(lengths);
    body.extend(streams);

    // section 5.3
    let (low, high) = (-32768i64 >> low_bits, 32767i64 >> low_bits);
    let starts: Vec<usize> = (0..16).map(|b| b * (rows / 16) + b.min(rows % 16)).collect();
    let (mut sums, mut clamps, mut values) = (0, 0, 0);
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
            let value = prediction + unzigzag(u[at]) as i16 as i64;
            values += (value != value as i16 as i64) as usize;
            v[at] = value as i16 as i64;
        }
    }
    let decoded: Vec<u8> = v.iter().flat_map(|&v| ((v << low_bits) as i16).to_le_bytes()).collect();
    Crafted {
        name,
        chunk: seal(1, (low_bits << 4) as u8, rows, cols, &body, &decoded),
        decoded,
        events: vec![("sum", sums), ("clamp", clamps), ("value", values)],
    }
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
    let c: [f32; 6] = std::array::from_fn(|i| (r.below(3001) as f32 - 1500.0) / if i < 2 { 2048.0 } else { 1024.0 });
    body.extend(c.iter().flat_map(|c| c.to_le_bytes()));
    // two exceptions: a negative zero, then an exact sample
    varint(2, &mut body);
    varint(2 * 777, &mut body);
    varint(2 * 1000 + 1, &mut body);
    body.extend(f32::NEG_INFINITY.to_le_bytes());

    // the same code in every context
    let code = Code::new((0..33).map(|s| if s < 31 { 5 } else { 6 }).collect());
    let mut table = Bits::default();
    for _ in 0..65 {
        code.describe(&mut table, 6);
    }
    body.extend(table.finish());

    let u: Vec<u32> = (0..rows * cols).map(|_| any_size(&mut r, 32)).collect();
    let strips = (cols / 96).clamp(1, 8);
    let mut first = vec![0; cols];
    for i in 0..strips {
        let (from, to) = (i * cols / strips, (i + 1) * cols / strips);
        first[from..to].fill(from);
        let mut bits = Bits::default();
        for t in 0..rows {
            for &u in &u[t * cols + from..t * cols + to] {
                let s = bit_length(u);
                code.put(s as usize, &mut bits);
                if s >= 2 {
                    bits.put((u & ((1 << (s - 1)) - 1)) as u64, s - 1);
                }
            }
        }
        body.extend(bits.finish());
    }

    // section 6.5
    let (mut extrapolations, mut errors, mut corrections, mut sums, mut clamps, mut values) = (0, 0, 0, 0, 0, 0);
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
                0 if t >= 2 => Some(wrap(2 * k[at - cols] as i64 - k[at - 2 * cols] as i64, &mut extrapolations)),
                1 if t >= 1 => Some(k[at - cols]),
                2 => Some(0),
                _ => None,
            };
            let prediction = match t {
                0 if d == first[d] => 0,
                0 => k[at - 1],
                1 => k[at - cols],
                _ => {
                    let before = |back: usize, ok: bool| if ok { e[at - back] } else { 0.0 };
                    let mut s = c[2] * e[at - cols] + c[3] * before(cols + 1, d > 0);
                    s += c[4] * before(cols - 1, d + 1 < cols);
                    s += c[5] * e[at - 2 * cols];
                    s += c[1] * before(2, d >= first[d] + 2);
                    s += c[0] * before(1, d > first[d]);
                    let limit = 1_073_741_824.0;
                    corrections += (s.abs() > limit) as usize;
                    let correction = s.clamp(-limit, limit).round_ties_even() as i64;
                    let sum = wrap(p.unwrap() as i64 + correction, &mut sums);
                    clamps += (sum.unsigned_abs() > 1 << 29) as usize;
                    sum.clamp(-(1 << 29), 1 << 29)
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
    let mut events = vec![("correction", corrections), ("clamp", clamps), ("value", values)];
    // From zero, neither the error nor the sum can leave 32 bits.
    if extrapolation < 2 {
        events.extend([("error", errors), ("sum", sums)]);
    }
    if extrapolation == 0 {
        events.push(("extrapolation", extrapolations));
    }
    if rebased {
        events.push(("base", base_sums));
    }
    Crafted { name, chunk: seal(2, extrapolation << 4 | rebased as u8, rows, cols, &body, &decoded), decoded, events }
}
