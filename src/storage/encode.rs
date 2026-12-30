//! Size blocks before allocating a resident column. Each worker writes directly
//! into a disjoint interval of the final bitstream.
use super::*;

fn describe(xs: &[i64], delta: bool) -> (Header, (i64, i64)) {
    let first = xs[0];
    // Validate regular clocks in a single vectorizable pass. Comparing
    // endpoints alone would miss resets or reversals inside a block.
    if delta && xs.len() == BLOCK && first.checked_add(BLOCK as i64 - 1) == Some(xs[BLOCK - 1]) {
        let mut mismatch = 0;
        for (i, &v) in xs.iter().enumerate() {
            mismatch |= v ^ first.wrapping_add(i as i64);
        }
        if mismatch == 0 {
            return (
                Header {
                    first,
                    base: 0,
                    width: 1,
                    offset: 0,
                },
                (first, xs[BLOCK - 1]),
            );
        }
    }
    let (mut lo, mut hi) = if delta { (0, 0) } else { (first, first) };
    if delta {
        for pair in xs.windows(2) {
            let x = pair[1].wrapping_sub(pair[0]);
            lo = lo.min(x);
            hi = hi.max(x);
        }
    } else {
        for &x in xs {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    let extrema = if delta {
        xs.iter()
            .fold((first, first), |(a, b), &v| (a.min(v), b.max(v)))
    } else {
        (lo, hi)
    };
    (
        Header {
            first,
            base: lo,
            width: 64 - (hi.wrapping_sub(lo) as u64).leading_zeros(),
            offset: 0,
        },
        extrema,
    )
}

// Each group packs four consecutive offsets. The bit reservoir joins the
// groups in order and resets at each 64-row boundary, even for odd widths.
#[inline]
fn flush(groups: [u64; 16], width: u32, dst: &mut [u64]) {
    // Specialize the reservoir so LLVM can fold shifts and stores. Each
    // complete 64-value group occupies exactly width words.
    macro_rules! dispatch {
        ($($bits:literal),*) => {
            match width {
                $($bits => flush_fixed::<$bits>(groups, &mut dst[..$bits]),)*
                _ => flush_dynamic(groups, width, dst),
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
}

#[inline(always)]
fn flush_fixed<const W: usize>(groups: [u64; 16], dst: &mut [u64]) {
    // Shifts and destination indices are constants for each lane.
    macro_rules! append {
        ($i:literal) => {{
            let j = $i * 4 * W / 64;
            let shift = $i * 4 * W % 64;
            let low = groups[$i] << shift;
            if shift == 0 {
                dst[j] = low;
            } else {
                dst[j] |= low;
            }
            if shift + 4 * W > 64 {
                dst[j + 1] = groups[$i].wrapping_shr((64 - shift) as u32);
            }
        }};
    }
    macro_rules! lanes {
        ($($i:literal),*) => {$(append!($i);)*};
    }
    lanes!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

fn flush_dynamic(groups: [u64; 16], width: u32, dst: &mut [u64]) {
    let mut acc = 0u128;
    let mut used = 0;
    let mut j = 0;
    for bits in groups {
        acc |= (bits as u128) << used;
        used += 4 * width;
        if used >= 64 {
            dst[j] = acc as u64;
            acc >>= 64;
            used -= 64;
            j += 1;
        }
    }
}
fn scalar64(xs: &[i64; 64], h: Header) -> ([u64; 16], u64) {
    let mut sum = 0;
    let mut groups = [0; 16];
    for (out, vs) in groups.iter_mut().zip(xs.as_chunks::<4>().0) {
        for (k, &v) in vs.iter().enumerate() {
            let offset = v.wrapping_sub(h.base) as u64;
            *out |= offset << (k as u32 * h.width);
            sum += offset;
        }
    }
    (groups, sum)
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon64(xs: &[i64; 64], h: Header) -> ([u64; 16], u64) {
    use std::arch::aarch64::*;
    let base = vdupq_n_s64(h.base);
    let w = vdupq_n_s64(h.width as i64);
    let mut sum = vdupq_n_u64(0);
    let mut groups = [0; 16];
    for (dst, x) in groups
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(xs.as_chunks::<8>().0)
    {
        // SAFETY: the interleaved load consumes exactly eight i64 values.
        let a = unsafe { vld4q_s64(x.as_ptr()) };
        let v0 = vreinterpretq_u64_s64(vsubq_s64(a.0, base));
        let v1 = vreinterpretq_u64_s64(vsubq_s64(a.1, base));
        let v2 = vreinterpretq_u64_s64(vsubq_s64(a.2, base));
        let v3 = vreinterpretq_u64_s64(vsubq_s64(a.3, base));
        sum = vaddq_u64(sum, vaddq_u64(vaddq_u64(v0, v1), vaddq_u64(v2, v3)));
        let lo = vorrq_u64(v0, vshlq_u64(v1, w));
        let hi = vorrq_u64(v2, vshlq_u64(v3, w));
        let packed = vorrq_u64(lo, vshlq_u64(hi, vaddq_s64(w, w)));
        // SAFETY: dst is a pair of u64 values.
        unsafe { vst1q_u64(dst.as_mut_ptr(), packed) };
    }
    (groups, vaddvq_u64(sum))
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx64(xs: &[i64; 64], h: Header) -> ([u64; 16], u64) {
    use std::arch::x86_64::*;
    let w = h.width as i64;
    let shifts = _mm256_set_epi64x(3 * w, 2 * w, w, 0);
    let base = _mm256_set1_epi64x(h.base);
    let mut groups = [0; 16];
    let mut sum = _mm256_setzero_si256();
    for (dst, x) in groups.iter_mut().zip(xs.as_chunks::<4>().0) {
        // SAFETY: the unaligned load spans exactly four i64 values.
        let v = _mm256_sub_epi64(unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }, base);
        sum = _mm256_add_epi64(sum, v);
        let bits = _mm256_sllv_epi64(v, shifts);
        let pair = _mm_or_si128(
            _mm256_castsi256_si128(bits),
            _mm256_extracti128_si256::<1>(bits),
        );
        *dst = (_mm_cvtsi128_si64(pair) | _mm_extract_epi64::<1>(pair)) as u64;
    }
    let pair = _mm_add_epi64(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256::<1>(sum),
    );
    (
        groups,
        (_mm_cvtsi128_si64(pair) + _mm_extract_epi64::<1>(pair)) as u64,
    )
}

fn pack64(xs: &[i64; 64], h: Header) -> ([u64; 16], u64) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime feature check above and fixed-size input.
        return unsafe { neon64(xs, h) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature check above and fixed-size input.
        return unsafe { avx64(xs, h) };
    }
    scalar64(xs, h)
}

fn encode(xs: &[i64], h: Header, delta: bool, dst: &mut [u64]) -> i128 {
    if h.width == 0 {
        return h.first as i128 * xs.len() as i128;
    }
    // For unit-step clocks, encode 64 one-bit deltas per store. Check the
    // progression including the endpoints before using its closed-form sum.
    if delta && h.width == 1 && xs.len() == BLOCK {
        let step = if h.base == 0 { 1i128 } else { -1i128 };
        let last = h.first as i128 + step * (BLOCK - 1) as i128;
        if xs[BLOCK - 1] as i128 == last {
            // A width-one delta containing zero can only have steps {0,1}
            // or {-1,0}. Reaching the endpoint forces every step to match.
            dst[..BLOCK / 64].fill(if step == 1 { u64::MAX } else { 0 });
            dst[0] ^= 1;
            return (h.first as i128 + last) * (BLOCK / 2) as i128;
        }
    }
    // Four narrow offsets always fit into one word. Accumulate offsets
    // rather than absolute values to keep the inner loop in 64-bit lanes.
    if !delta && h.width <= 16 && xs.len() == BLOCK {
        let mut offsets = 0u64;
        for (i, chunk) in xs.as_chunks::<64>().0.iter().enumerate() {
            let (groups, sum) = pack64(chunk, h);
            flush(groups, h.width, &mut dst[i * h.width as usize..]);
            offsets += sum;
        }
        return h.base as i128 * BLOCK as i128 + offsets as i128;
    }
    let mut sum = 0i128;
    let mut previous = h.first;
    let mut pending = 0u128;
    let mut used = 0;
    let mut j = 0;
    for &v in xs {
        sum += v as i128;
        let x = if delta { v.wrapping_sub(previous) } else { v };
        previous = v;
        pending |= ((x.wrapping_sub(h.base) as u64) as u128) << used;
        used += h.width;
        if used >= 64 {
            dst[j] = pending as u64;
            j += 1;
            used -= 64;
            pending >>= 64;
        }
    }
    if used != 0 {
        dst[j] = pending as u64
    }
    sum
}

fn write(xs: &[i64], headers: &[Header], delta: bool, words: &mut [u64]) -> i128 {
    if headers.is_empty() {
        return 0;
    }
    let origin = headers[0].offset;
    if headers.len() > 32 && (headers.len() > 256 || rayon::current_thread_index().is_none()) {
        let mid = headers.len() / 2;
        let (a, b) = words.split_at_mut(headers[mid].offset - origin);
        let (s, t) = rayon::join(
            || write(&xs[..mid * BLOCK], &headers[..mid], delta, a),
            || write(&xs[mid * BLOCK..], &headers[mid..], delta, b),
        );
        return s + t;
    }
    xs.chunks(BLOCK)
        .zip(headers)
        .map(|(chunk, &h)| encode(chunk, h, delta, &mut words[h.offset - origin..]))
        .sum()
}

impl Packed {
    pub(super) fn extend_input(&mut self, xs: &[i64]) {
        debug_assert_eq!(self.len % BLOCK, 0);
        if xs.is_empty() {
            return;
        }
        let merge = |(a, b): (i64, i64), (c, d): (i64, i64)| (a.min(c), b.max(d));
        let base = self.headers.len();
        let first = self.words.len();
        let delta = self.delta;
        self.headers
            .resize(base + xs.len().div_ceil(BLOCK), Header::default());
        let headers = &mut self.headers[base..];
        let inspect = |(h, x): (&mut Header, &[i64])| {
            let (desc, bounds) = describe(x, delta);
            *h = desc;
            bounds
        };
        let identity = (i64::MAX, i64::MIN);
        let pair = if xs.len() >= 131072 {
            headers
                .par_iter_mut()
                .with_min_len(64)
                .zip(xs.par_chunks(BLOCK))
                .map(inspect)
                .reduce(|| identity, merge)
        } else {
            headers
                .iter_mut()
                .zip(xs.chunks(BLOCK))
                .map(inspect)
                .fold(identity, merge)
        };
        self.extrema = Some(self.extrema.map_or(pair, |old| merge(old, pair)));
        let mut end = first;
        for (h, x) in headers.iter_mut().zip(xs.chunks(BLOCK)) {
            h.offset = end;
            end += (h.width as usize * x.len()).div_ceil(64);
        }
        if first == 0
            && xs.len() == arena::ROWS
            && let Some(words) = arena::recycled(end)
        {
            self.words = words;
        }
        self.words.resize(end, 0);
        let sum = write(xs, headers, delta, &mut self.words[first..]);
        if let Some(total) = self.input_sum.as_mut() {
            *total += sum;
        }
        self.len += xs.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_encoding_matches_scalar_for_every_width() {
        for delta in [false, true] {
            let mut xs = Vec::new();
            for width in 0..=64 {
                let mask = ((1u128 << width) - 1) as u64;
                for i in 0..BLOCK {
                    let value = match i {
                        0 => 0,
                        1 => mask,
                        _ => (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask,
                    };
                    xs.push((value as i64).wrapping_add(i64::MIN));
                }
            }
            xs.extend([i64::MIN, 0, i64::MAX]);
            let mut scalar = Packed {
                delta,
                ..Packed::default()
            };
            for block in xs.chunks(BLOCK) {
                scalar.append(block)
            }
            let mut parallel = Packed {
                delta,
                input_sum: Some(0),
                ..Packed::default()
            };
            parallel.extend_input(&xs);
            assert_eq!(scalar.words, parallel.words);
            assert_eq!(
                parallel.totals(),
                (xs.iter().map(|&x| x as i128).sum(), xs.len())
            );
            assert!(parallel.iter().eq(xs.into_iter().map(Some)));
        }
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[test]
    fn packed_groups_match_portable_implementation() {
        for width in 1..=16 {
            let h = Header {
                base: i64::MIN,
                width,
                ..Header::default()
            };
            let xs = std::array::from_fn(|i| {
                let mask = (1u64 << width) - 1;
                h.base.wrapping_add(((i as u64 * 257) & mask) as i64)
            });
            assert_eq!(pack64(&xs, h), scalar64(&xs, h));
        }
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    #[test]
    fn randomized_roundtrips_at_block_edges() {
        // A reproducible corpus, including partial SIMD groups and unaligned starts.
        let mut state = 0x427c_3712_d992_1855_u64;
        for round in 0..512 {
            let n = [1, 63, 64, 65, 127, 128, 255, 256, 257, 513][round % 10];
            let offset = round % 4;
            let width = round % 65;
            let mask = ((1u128 << width) - 1) as u64;
            let base = state;
            let data: Vec<i64> = (0..n + offset)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    base.wrapping_add(state & mask) as i64
                })
                .collect();
            let values = &data[offset..];
            for delta in [false, true] {
                let mut packed = Packed {
                    delta,
                    input_sum: Some(0),
                    ..Packed::default()
                };
                packed.extend_input(values);
                assert!(
                    packed.iter().eq(values.iter().copied().map(Some)),
                    "round {round}"
                );
                assert_eq!(
                    packed.totals(),
                    (values.iter().map(|&v| i128::from(v)).sum(), n)
                );
            }
        }
    }
}
