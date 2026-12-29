//! Sparse versions belong to immutable snapshots. A filter changes the
//! logical identity of every block. A write changes only its own block.
use std::collections::BTreeMap;
use std::sync::OnceLock;
#[derive(Default, Clone, Copy)]
pub(crate) struct Summary {
    pub sum: i128,
    pub count: usize,
    pub bounds: Option<(i64, i64)>,
}
impl Summary {
    pub fn merge(mut self, other: Self) -> Self {
        self.sum += other.sum;
        self.count += other.count;
        if let Some((lo, hi)) = other.bounds {
            self.bounds = Some(
                self.bounds
                    .map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))),
            );
        }
        self
    }
}
#[derive(Default)]
pub(crate) struct Versions {
    pub generation: u64,
    base: u64,
    changed: BTreeMap<usize, u64>,
    pub refreshed: OnceLock<Summary>,
}
impl Versions {
    pub fn next(prior: Option<&Self>, block: Option<usize>) -> Box<Self> {
        let old = prior.map_or(0, |p| p.generation);
        let generation = old.saturating_add(1);
        let mut new = Self {
            generation,
            base: generation,
            ..Self::default()
        };
        if let Some(b) = block {
            new.base = prior.map_or(0, |p| p.base);
            if let Some(p) = prior {
                new.changed.clone_from(&p.changed);
            }
            new.changed.insert(b, generation);
        }
        Box::new(new)
    }
    pub fn block(&self, index: usize) -> u64 {
        self.changed.get(&index).copied().unwrap_or(self.base)
    }
}
