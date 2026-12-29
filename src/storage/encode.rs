//! Size blocks before allocating a resident column. Each worker writes directly
//! into a disjoint interval of the final bitstream.
use super::*;

fn describe(xs: &[i64], delta: bool) -> Header {
    let first = xs[0];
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
    Header {
        first,
        base: lo,
        width: 64 - (hi.wrapping_sub(lo) as u64).leading_zeros(),
        offset: 0,
    }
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
        let mut acc = 0u128;
        let mut used = 0;
        let mut j = 0;
        for a in xs.chunks_exact(4) {
            let mut bits = 0u64;
            for k in 0..4 {
                let v = a[k].wrapping_sub(h.base) as u64;
                offsets += v;
                bits |= v << (k as u32 * h.width);
            }
            acc |= (bits as u128) << used;
            used += 4 * h.width;
            if used >= 64 {
                dst[j] = acc as u64;
                acc >>= 64;
                used -= 64;
                j += 1;
            }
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
    if headers.len() > 32 {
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
        let base = self.headers.len();
        let first = self.words.len();
        let delta = self.delta;
        self.headers
            .resize(base + xs.len().div_ceil(BLOCK), Header::default());
        let headers = &mut self.headers[base..];
        if xs.len() >= 131072 {
            headers
                .par_iter_mut()
                .with_min_len(64)
                .zip(xs.par_chunks(BLOCK))
                .for_each(|(h, x)| *h = describe(x, delta));
        } else {
            for (h, x) in headers.iter_mut().zip(xs.chunks(BLOCK)) {
                *h = describe(x, delta);
            }
        }
        let mut end = first;
        for (h, x) in headers.iter_mut().zip(xs.chunks(BLOCK)) {
            h.offset = end;
            end += (h.width as usize * x.len()).div_ceil(64);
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
