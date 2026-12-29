//! Stable compressed segments. Only the final segment can be incomplete.
use super::*;
pub(super) const ROWS: usize = 65_536;
const BLOCKS: usize = ROWS / BLOCK;

pub(super) struct CompressedChunk(pub(super) Packed);

// Reuse only released full segments. Exact width classes avoid growing
// undersized buffers or retaining oversized vectors for narrow columns.
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering::Relaxed},
};
const WORDS_PER_BIT: usize = ROWS / 64;
const LIMIT: usize = 32 * 1024 * 1024 / size_of::<u64>();
static CACHED: AtomicUsize = AtomicUsize::new(0);
static FREE: [Mutex<Vec<Vec<u64>>>; 16] = [const { Mutex::new(Vec::new()) }; 16];

fn bucket(words: usize) -> Option<&'static Mutex<Vec<Vec<u64>>>> {
    if !words.is_multiple_of(WORDS_PER_BIT) {
        return None;
    }
    FREE.get((words / WORDS_PER_BIT).checked_sub(1)?)
}
pub(super) fn recycled(words: usize) -> Option<Vec<u64>> {
    let buffer = bucket(words)?.lock().ok()?.pop()?;
    CACHED.fetch_sub(buffer.capacity(), Relaxed);
    Some(buffer)
}

impl Drop for CompressedChunk {
    fn drop(&mut self) {
        let n = self.0.words.capacity();
        if self.0.len == ROWS
            && let Some(slot) = bucket(n)
            && let Ok(mut free) = slot.lock()
            && CACHED
                .try_update(Relaxed, Relaxed, |v| (v + n <= LIMIT).then_some(v + n))
                .is_ok()
        {
            self.0.words.clear();
            free.push(std::mem::take(&mut self.0.words));
        }
    }
}
pub(crate) fn clear_cache() {
    for slot in &FREE {
        if let Ok(mut free) = slot.lock() {
            for buf in free.drain(..) {
                CACHED.fetch_sub(buf.capacity(), Relaxed);
            }
        }
    }
}

impl Packed {
    #[inline]
    pub(super) fn segment(&self, b: usize) -> (&Self, usize) {
        if self.chunks.is_empty() {
            (self, b)
        } else {
            (&self.chunks[b / BLOCKS].0, b % BLOCKS)
        }
    }
    pub(super) fn payload(&self) -> usize {
        (self.words.len() + self.nulls.len()) * 8
            + self.headers.len() * size_of::<Header>()
            + self.chunks.iter().map(|c| c.0.payload()).sum::<usize>()
    }
    fn add_segment(&mut self, xs: &[i64]) {
        let mut part = Packed {
            delta: self.delta,
            input_sum: Some(0),
            ..Self::default()
        };
        part.extend_input(xs);
        self.push_part(part);
    }
    pub(super) fn push_part(&mut self, part: Packed) {
        if let Some(sum) = &mut self.input_sum {
            *sum += part.input_sum.unwrap_or_default();
        }
        if let Some((lo, hi)) = part.extrema {
            self.extrema = Some(
                self.extrema
                    .map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))),
            );
        }
        self.len += part.len;
        self.chunks.push(Arc::new(CompressedChunk(part)));
    }
}

pub(super) struct Stream {
    pub(super) data: Packed,
    pending: Vec<i64>,
}

impl Stream {
    pub(super) fn new(delta: bool, rows: usize) -> Self {
        Self {
            data: Packed {
                input_sum: Some(0),
                delta,
                chunks: Vec::with_capacity(rows.div_ceil(ROWS).min(4096)),
                ..Packed::default()
            },
            pending: Vec::new(),
        }
    }
    pub(super) fn extend(&mut self, mut xs: &[i64]) {
        // A partial batch may end between blocks. Retain at most one segment
        // of values. Full aligned batches are borrowed directly.
        if !self.pending.is_empty() {
            let n = (ROWS - self.pending.len()).min(xs.len());
            self.pending.extend_from_slice(&xs[..n]);
            xs = &xs[n..];
            if self.pending.len() == ROWS {
                self.data.add_segment(&self.pending);
                self.pending.clear();
            }
        }
        let (whole, tail) = xs.as_chunks::<ROWS>();
        for chunk in whole {
            self.data.add_segment(chunk)
        }
        self.pending.extend_from_slice(tail);
    }
    pub(super) fn finish(mut self) -> Column {
        if !self.pending.is_empty() {
            self.data.add_segment(&self.pending)
        }
        Column(Arc::new(self.data))
    }
}

// Keep the legacy entry point on the same bounded reader as from_batches.
#[pyfunction]
pub fn read_columns(
    paths: Vec<(std::path::PathBuf, bool)>,
    rows_hint: usize,
) -> PyResult<Vec<Column>> {
    let (files, flags) = paths
        .into_iter()
        .enumerate()
        .map(|(i, (path, delta))| ((i.to_string(), path), delta))
        .unzip();
    reader::FileBatches::new(files)?.compress(flags, rows_hint)
}
