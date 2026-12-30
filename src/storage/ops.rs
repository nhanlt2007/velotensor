use super::*;
use std::collections::{HashMap, VecDeque};

fn invalid(s: &str) -> PyErr {
    PyValueError::new_err(s.to_owned())
}

impl Packed {
    pub(super) fn grouped(
        &self,
        key: &Self,
        op: &str,
    ) -> PyResult<(Vec<i64>, Vec<i128>, Vec<usize>)> {
        if self.len != key.len {
            return Err(invalid("different column lengths"));
        }
        if !matches!(op, "sum" | "mean" | "count" | "min" | "max") {
            return Err(invalid("unknown aggregation"));
        }
        let combine = |a: &mut (i128, usize), (v, n): (i128, usize)| {
            if n == 0 {
                return;
            }
            a.0 = match op {
                "min" if a.1 != 0 => a.0.min(v),
                "max" if a.1 != 0 => a.0.max(v),
                "min" | "max" => v,
                _ => a.0 + v,
            };
            a.1 += n;
        };
        // A shared bitmap gives the original row for both columns at once.
        // Keep the dense accumulator bounded and retain the general hash path
        // for nulls, sparse domains, delta coding and independent masks.
        if let (Some((keys, mask)), Some((values, selected))) = (&key.view, &self.view)
            && Arc::ptr_eq(mask, selected)
            && !keys.delta
            && !values.delta
            && keys.nulls.is_empty()
            && values.nulls.is_empty()
            && let Some((lo, hi)) = keys.extrema
            && hi.abs_diff(lo) < 8192
            && self.len >= 16384
        {
            let width = hi.abs_diff(lo) as usize + 1;
            let empty = || vec![(0i128, 0usize); width];
            let groups = mask
                .bits
                .par_chunks(4)
                .enumerate()
                .with_min_len(1024)
                .fold(empty, |mut bins, (block, words)| {
                    let (k, kb) = keys.segment(block);
                    let (v, vb) = values.segment(block);
                    let kh = k.headers[kb];
                    let vh = v.headers[vb];
                    for (j, &word) in words.iter().enumerate() {
                        let mut rest = word;
                        while rest != 0 {
                            let i = 64 * j + rest.trailing_zeros() as usize;
                            rest &= rest - 1;
                            let index = (k.code(kh, i) - lo) as usize;
                            combine(&mut bins[index], (v.code(vh, i) as i128, 1));
                        }
                    }
                    bins
                })
                .reduce(empty, |mut bins, other| {
                    for (a, b) in bins.iter_mut().zip(other) {
                        combine(a, b);
                    }
                    bins
                });
            let (keys, (totals, counts)) = groups
                .into_iter()
                .enumerate()
                .filter(|(_, (_, n))| *n > 0)
                .map(|(i, pair)| (lo + i as i64, pair))
                .unzip();
            return Ok((keys, totals, counts));
        }
        let groups = (0..self.blocks())
            .into_par_iter()
            .with_min_len(1024)
            .fold(HashMap::<i64, (i128, usize)>::new, |mut map, b| {
                for (k, v) in key.block(b).zip(self.block(b)) {
                    if let Some(k) = k {
                        let a = map.entry(k).or_default();
                        if let Some(x) = v {
                            combine(a, (x as i128, 1))
                        }
                    }
                }
                map
            })
            .reduce(HashMap::new, |mut a, b| {
                for (k, v) in b {
                    combine(a.entry(k).or_default(), v)
                }
                a
            });
        let mut rows: Vec<_> = groups.into_iter().collect();
        rows.sort_unstable_by_key(|r| r.0);
        let (keys, (values, counts)) = rows.into_iter().unzip();
        Ok((keys, values, counts))
    }

    pub(super) fn rolling(&self, w: usize, std: bool, ddof: usize) -> Vec<f64> {
        if w > self.len || (std && ddof >= w) {
            return vec![f64::NAN; self.len];
        }
        // Each partition reads a left halo of w-1 rows directly from packed blocks.
        let mut out = vec![f64::NAN; self.len];
        let chunk = 131072.max(w.saturating_mul(8));
        out.par_chunks_mut(chunk).enumerate().for_each(|(i, dest)| {
            let start = i * chunk;
            let begin = start.saturating_sub(w - 1);
            let mut ring = VecDeque::with_capacity(w);
            let (mut s, mut sq, mut count) = (0i128, 0i128, 0usize);
            // Bound the centered values so w*sum(x*x) and sum(x)^2 fit in i128.
            let limit = (1i128 << 62) / w as i128;
            let mut origin = None;
            let mut large = 0usize;
            let input = (begin / BLOCK..self.blocks())
                .flat_map(|b| self.block(b))
                .skip(begin % BLOCK)
                .take(start - begin + dest.len());
            for (offset, x) in input.enumerate() {
                let origin = *origin.get_or_insert_with(|| i128::from(x.unwrap_or_default()));
                if ring.len() == w
                    && let Some(Some(old)) = ring.pop_front()
                {
                    s -= old;
                    count -= 1;
                    if std {
                        let y: i128 = old - origin;
                        if y.abs() > limit {
                            large -= 1
                        } else {
                            sq -= y * y
                        }
                    }
                }
                let val = x.map(i128::from);
                ring.push_back(val);
                if let Some(v) = val {
                    count += 1;
                    s += v;
                    if std {
                        let y = v - origin;
                        if y.abs() > limit {
                            large += 1
                        } else {
                            sq += y * y
                        }
                    }
                }
                let result = if count != w {
                    f64::NAN
                } else if !std {
                    s as f64 / w as f64
                } else if large == 0 {
                    let centered = s - origin * w as i128;
                    let num = sq * w as i128 - centered * centered;
                    (num as f64 / (w as f64 * (w - ddof) as f64)).sqrt()
                } else {
                    // Very wide integer ranges need a two-pass floating-point fallback.
                    let anchor = ring.front().copied().flatten().unwrap_or_default();
                    let avg = (s - anchor * w as i128) as f64 / w as f64;
                    let m2: f64 = ring
                        .iter()
                        .flatten()
                        .map(|&v| ((v - anchor) as f64 - avg).powi(2))
                        .sum();
                    (m2 / (w - ddof) as f64).sqrt()
                };
                if begin + offset >= start {
                    dest[begin + offset - start] = result;
                }
            }
        });
        out
    }
}

// A SwissTable-backed multimap. Process matches in left block order so duplicate
// keys expand in stable order without materializing two full row-index arrays.
#[pyfunction]
pub fn join_columns(
    left: Vec<PyRef<'_, Column>>,
    right: Vec<PyRef<'_, Column>>,
    lk: &Column,
    rk: &Column,
    keep: bool,
) -> PyResult<Vec<Column>> {
    if left.iter().any(|c| c.0.len != lk.0.len) || right.iter().any(|c| c.0.len != rk.0.len) {
        return Err(invalid("different column lengths"));
    }
    let mut index = HashMap::<i64, Vec<usize>>::new();
    for (i, k) in rk.0.iter().enumerate() {
        if let Some(k) = k {
            index.entry(k).or_default().push(i)
        }
    }
    if rk.0.len <= 262144
        && let Some(dense) = Dense::new(&index)
    {
        let mask = (!keep).then(|| {
            Selection::build(&lk.0, |k| {
                dense
                    .slots
                    .get(dense.lookup(k))
                    .is_some_and(|&i| i != usize::MAX)
            })
        });
        let select = |col: &Column| match &mask {
            None => col.clone(),
            Some(m) => col.selected(m),
        };
        let mut cols: Vec<_> = left.iter().map(|c| select(c)).collect();
        for attr in &right {
            let projected = dense.project(&lk.0, &attr.0);
            cols.push(select(&projected));
        }
        return Ok(cols);
    }
    let reuse = keep && index.values().all(|v| v.len() == 1);
    let mut output: Vec<_> = left
        .iter()
        .chain(&right)
        .map(|c| Builder::new(c.0.delta))
        .collect();
    let mut matches = [&[][..]; BLOCK];
    for b in 0..lk.0.blocks() {
        let n = BLOCK.min(lk.0.len - b * BLOCK);
        for (slot, k) in matches.iter_mut().zip(lk.0.block(b)) {
            *slot = k.and_then(|v| index.get(&v)).map_or(&[], Vec::as_slice);
        }
        if !reuse {
            for (col, dst) in left.iter().zip(&mut output) {
                for (x, ids) in col.0.block(b).zip(&matches) {
                    for _ in 0..ids.len().max(keep as usize) {
                        dst.push(x)
                    }
                }
            }
        }
        for (col, dst) in right.iter().zip(&mut output[left.len()..]) {
            for ids in &matches[..n] {
                if keep && ids.is_empty() {
                    dst.push(None)
                }
                for &i in *ids {
                    dst.push(col.0.get(i))
                }
            }
        }
    }
    let mut cols: Vec<_> = output.into_iter().map(Builder::finish).collect();
    if reuse {
        for (dst, src) in cols.iter_mut().zip(left) {
            *dst = Column(src.0.clone())
        }
    }
    Ok(cols)
}

// For small unique integer dimensions a direct address table avoids hashing
// every fact row. Missing keys and nullable attributes are distinct.
struct Dense {
    lo: i64,
    slots: Vec<usize>,
}
impl Dense {
    fn new(index: &HashMap<i64, Vec<usize>>) -> Option<Self> {
        if index.len() > 262144 || index.values().any(|v| v.len() != 1) {
            return None;
        }
        let lo = *index.keys().min()?;
        let hi = *index.keys().max()?;
        let span = hi.checked_sub(lo)? as usize;
        if span >= index.len() * 4 {
            return None;
        }
        let mut slots = vec![usize::MAX; span + 1];
        for (&k, rows) in index {
            slots[(k - lo) as usize] = rows[0];
        }
        Some(Self { lo, slots })
    }
    fn lookup(&self, x: i64) -> usize {
        x.wrapping_sub(self.lo) as usize
    }

    fn project(&self, keys: &Packed, attr: &Packed) -> Column {
        let values: Vec<_> = attr.iter().collect();
        let table: Vec<_> = self
            .slots
            .iter()
            .map(|&i| values.get(i).copied().flatten())
            .collect();
        // Extend the table to cover the representable range of narrow key
        // blocks so an out-of-domain key maps to a null without a branch.
        let mut table = table;
        let limit = table.len().next_power_of_two().max(256);
        table.resize(limit, None);
        let table: Vec<_> = table
            .into_iter()
            .map(|x| (x.unwrap_or_default(), x.is_none() as u64))
            .collect();
        const GROUP: usize = 256;
        let parts: Vec<_> = (0..keys.blocks().div_ceil(GROUP))
            .into_par_iter()
            .map(|part| {
                let mut p = Packed {
                    delta: attr.delta,
                    ..Packed::default()
                };
                let mut buf = [0; BLOCK];
                for b in part * GROUP..keys.blocks().min((part + 1) * GROUP) {
                    let mut missing = [0u64; BLOCK / 64];
                    let n = BLOCK.min(keys.len - b * BLOCK);
                    if !keys.delta && keys.view.is_none() && keys.nulls.is_empty() {
                        let (part, local) = keys.segment(b);
                        let h = part.headers[local];
                        for i in 0..n {
                            let slot = self.lookup(part.code(h, i));
                            let (v, null) = table.get(slot).copied().unwrap_or((0, 1));
                            buf[i] = v;
                            missing[i / 64] |= null << (i % 64);
                        }
                    } else {
                        for (i, k) in keys.block(b).enumerate() {
                            let (v, null) = k
                                .and_then(|x| table.get(self.lookup(x)).copied())
                                .unwrap_or((0, 1));
                            buf[i] = v;
                            missing[i / 64] |= null << (i % 64);
                        }
                    }

                    p.nulls.extend_from_slice(&missing[..n.div_ceil(64)]);
                    p.append(&buf[..n]);
                }
                p
            })
            .collect();
        let mut out = Packed {
            delta: attr.delta,
            len: keys.len,
            headers: Vec::with_capacity(keys.blocks()),
            words: Vec::with_capacity(parts.iter().map(|p| p.words.len()).sum()),
            nulls: Vec::with_capacity(keys.len.div_ceil(64)),
            ..Packed::default()
        };
        for part in parts {
            let base = out.words.len();
            out.headers.extend(part.headers.into_iter().map(|mut h| {
                h.offset += base;
                h
            }));
            out.words.extend(part.words);
            out.nulls.extend(part.nulls);
        }
        if out.nulls.iter().all(|&v| v == 0) {
            out.nulls = Vec::new();
        }
        Column(Arc::new(out))
    }
}

#[cfg(any(test, fuzzing))]
pub(crate) mod oracle;
