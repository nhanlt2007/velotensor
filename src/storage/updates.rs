use super::*;
use crate::guard::{Summary, Versions};

impl Packed {
    pub(super) fn summary(&self, scan: bool) -> Summary {
        if !scan {
            if let Some(sum) = self.input_sum {
                return Summary {
                    sum,
                    count: self.len,
                    bounds: self.extrema,
                };
            }
            if let Some(summary) = self.versions.as_ref().and_then(|v| v.refreshed.get()) {
                return *summary;
            }
        }
        let summary = (0..self.blocks())
            .into_par_iter()
            .with_min_len(128)
            .fold(Summary::default, |mut acc, b| {
                for x in self.block(b).flatten() {
                    acc.sum += i128::from(x);
                    acc.count += 1;
                    acc.bounds = Some(acc.bounds.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
                }
                acc
            })
            .reduce(Summary::default, Summary::merge);
        // Views and nullable columns deliberately never publish metadata.
        if self.view.is_none()
            && !self.chunks.is_empty()
            && self.nulls.is_empty()
            && let Some(v) = &self.versions
        {
            let _ = v.refreshed.set(summary);
        }
        summary
    }

    pub(super) fn edited(&self, index: usize, value: Option<i64>) -> Self {
        let len = self.len + usize::from(index == self.len);
        let mut out = Self {
            len,
            delta: self.delta,
            versions: Some(Versions::next(
                self.versions.as_deref(),
                Some(index / BLOCK),
            )),
            ..Self::default()
        };
        if self.view.is_none() {
            out.nulls.clone_from(&self.nulls);
        }
        // Keep existing compressed segments shared. A flat column or selected
        // view is segmented on its first write, with one scratch segment.
        for start in (0..len).step_by(arena::ROWS) {
            let stop = len.min(start + arena::ROWS);
            if !(start..stop).contains(&index)
                && let Some(part) = self.chunks.get(start / arena::ROWS)
            {
                out.chunks.push(part.clone());
                continue;
            }
            let mut values = Vec::with_capacity(stop - start);
            for b in start / BLOCK..stop.min(self.len).div_ceil(BLOCK) {
                for v in self.block(b) {
                    let i = start + values.len();
                    if v.is_none() && self.view.is_some() {
                        out.set_missing(i, true);
                    }
                    values.push(v.unwrap_or_default());
                }
            }
            if (start..stop).contains(&index) {
                if index == self.len {
                    values.push(0);
                }
                values[index - start] = value.unwrap_or_default();
                out.set_missing(index, value.is_none());
            }
            let mut part = Self {
                delta: self.delta,
                ..Self::default()
            };
            part.extend_input(&values);
            out.chunks.push(Arc::new(arena::CompressedChunk(part)));
        }
        if out.nulls.iter().all(|&v| v == 0) {
            out.nulls.clear();
        }
        out
    }
    fn set_missing(&mut self, i: usize, missing: bool) {
        let bit = 1u64 << (i % 64);
        if missing {
            if self.nulls.len() <= i / 64 {
                self.nulls.resize(i / 64 + 1, 0);
            }
            self.nulls[i / 64] |= bit;
        } else if let Some(word) = self.nulls.get_mut(i / 64) {
            *word &= !bit;
        }
    }
}
