use super::*;

// Store one bitmap per frame. A checkpoint at every logical block lets parallel
// readers seek directly to the first selected row without scanning earlier blocks.
pub(super) struct Selection {
    pub(super) bits: Vec<u64>,
    starts: Vec<(usize, u64)>,
    len: usize,
}
impl Selection {
    pub(super) fn build(key: &Packed, test: impl Fn(i64) -> bool + Sync) -> Arc<Self> {
        let mut bits = vec![0u64; key.len.div_ceil(64)];
        bits.par_chunks_mut(4)
            .enumerate()
            .with_min_len(64)
            .for_each(|(b, words)| {
                if !key.delta && key.view.is_none() && key.nulls.is_empty() {
                    let (part, block) = key.segment(b);
                    let h = part.headers[block];
                    for (j, word) in words.iter_mut().enumerate() {
                        let end = 64.min(key.len - b * BLOCK - j * 64);
                        if end == 64 && h.width > 0 && h.width <= 16 {
                            // Four offsets fit in at most 64 bits. Read two adjacent
                            // words at a time rather than branching on every bit boundary.
                            let start = h.offset + j * h.width as usize;
                            let codes = &part.words[start..start + h.width as usize];
                            let mut mask = 0u64;
                            let max = (1u64 << h.width) - 1;
                            for group in 0..16 {
                                let pos = group * 4 * h.width as usize;
                                let a = codes[pos / 64];
                                let z = codes.get(pos / 64 + 1).copied().unwrap_or_default();
                                let bits = (((z as u128) << 64 | a as u128) >> (pos % 64)) as u64;
                                let mut nibble = 0;
                                for lane in 0..4 {
                                    let v = h
                                        .base
                                        .wrapping_add(((bits >> (lane * h.width)) & max) as i64);
                                    nibble |= (test(v) as u64) << lane;
                                }
                                mask |= nibble << (group * 4);
                            }
                            *word = mask;
                            continue;
                        }
                        let mut mask = 0;
                        for i in 0..end {
                            mask |= (test(part.code(h, 64 * j + i)) as u64) << i;
                        }
                        *word = mask;
                    }
                } else {
                    for (i, x) in key.block(b).enumerate() {
                        if x.is_some_and(&test) {
                            words[i / 64] |= 1 << (i % 64);
                        }
                    }
                }
            });
        Self::from_bits(bits)
    }
    fn from_bits(bits: Vec<u64>) -> Arc<Self> {
        let mut starts = Vec::with_capacity(bits.len() / 4 + 1);
        let mut len = 0usize;
        for (j, &word) in bits.iter().enumerate() {
            let next = len + word.count_ones() as usize;
            let checkpoint = len.next_multiple_of(BLOCK);
            if checkpoint < next {
                let mut rest = word;
                for _ in len..checkpoint {
                    rest &= rest - 1;
                }
                starts.push((j, rest));
            }
            len = next;
        }
        Arc::new(Self { bits, starts, len })
    }
    fn rows(&self, b: usize) -> impl Iterator<Item = usize> + '_ {
        let (mut j, mut rest) = self.starts[b];
        std::iter::from_fn(move || {
            while rest == 0 {
                j += 1;
                rest = *self.bits.get(j)?;
            }
            let row = j * 64 + rest.trailing_zeros() as usize;
            rest &= rest - 1;
            Some(row)
        })
        .take(BLOCK)
    }
    pub(super) fn bytes(&self) -> usize {
        self.bits.len() * 8 + self.starts.len() * size_of::<(usize, u64)>()
    }
}

impl Column {
    pub(super) fn selected(&self, selection: &Arc<Selection>) -> Self {
        let mut data = Packed {
            delta: self.0.delta,
            len: selection.len,
            versions: Some(crate::guard::Versions::next(
                self.0.versions.as_deref(),
                None,
            )),
            ..Packed::default()
        };
        if selection.len != 0 {
            // Flatten chained masks to avoid recursive random access through views.
            data.view = Some(if let Some((base, prior)) = &self.0.view {
                let mut bits = vec![0; prior.bits.len()];
                for b in 0..self.0.blocks() {
                    for (j, row) in prior.rows(b).enumerate() {
                        let k = b * BLOCK + j;
                        if selection.bits[k / 64] & (1 << (k % 64)) != 0 {
                            bits[row / 64] |= 1 << (row % 64);
                        }
                    }
                }
                (base.clone(), Selection::from_bits(bits))
            } else {
                (self.0.clone(), selection.clone())
            });
        }
        Self(Arc::new(data))
    }
}
impl Packed {
    pub(super) fn blocks(&self) -> usize {
        self.len.div_ceil(BLOCK)
    }
    pub(super) fn block(&self, b: usize) -> impl Iterator<Item = Option<i64>> + '_ {
        // Keep the contiguous decoder on the hot path. A selected view uses
        // rank checkpoints and decodes source rows in increasing order.
        let mut rows = self.view.as_ref().map(|(_, mask)| mask.rows(b));
        let (part, block) = self.segment(b);
        let h = part.headers.get(block).copied().unwrap_or_default();
        let mut prev = h.first;
        let mut last = None;
        (0..BLOCK.min(self.len - b * BLOCK)).map(move |i| {
            if let (Some((src, _)), Some(iter)) = (&self.view, &mut rows) {
                let row = iter.next()?;
                if !src.delta {
                    return src.get(row);
                }
                let (source, local) = src.segment(row / BLOCK);
                let head = source.headers[local];
                let start = match last {
                    Some(k) if k / BLOCK == row / BLOCK => k + 1,
                    _ => {
                        prev = head.first;
                        row / BLOCK * BLOCK + 1
                    }
                };
                for k in start..=row {
                    prev = prev.wrapping_add(source.code(head, k % BLOCK));
                }
                last = Some(row);
                return (!src.missing(row)).then_some(prev);
            }
            let x = part.code(h, i);
            prev = if self.delta { prev.wrapping_add(x) } else { x };
            (!self.missing(b * BLOCK + i)).then_some(prev)
        })
    }
}

#[pyfunction]
pub fn filter_columns(
    columns: Vec<PyRef<'_, Column>>,
    key: &Column,
    op: &str,
    rhs: i64,
) -> PyResult<Vec<Column>> {
    if columns.iter().any(|c| c.0.len != key.0.len) {
        return Err(PyValueError::new_err("different column lengths"));
    }
    let mask = match op {
        ">" => Selection::build(&key.0, |v| v > rhs),
        ">=" => Selection::build(&key.0, |v| v >= rhs),
        "<" => Selection::build(&key.0, |v| v < rhs),
        "<=" => Selection::build(&key.0, |v| v <= rhs),
        "==" => Selection::build(&key.0, |v| v == rhs),
        "!=" => Selection::build(&key.0, |v| v != rhs),
        _ => return Err(PyValueError::new_err("unknown comparison")),
    };
    Ok(columns.iter().map(|c| c.selected(&mask)).collect())
}
