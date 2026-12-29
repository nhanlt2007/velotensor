//! Stable compressed segments. Only the final segment can be incomplete.
use super::*;
pub(super) const ROWS: usize = 65_536;
const BLOCKS: usize = ROWS / BLOCK;

pub(super) struct CompressedChunk(pub(super) Packed);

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
    fn push_part(&mut self, part: Packed) {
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
        self.chunks.push(CompressedChunk(part));
    }
}

pub(super) struct Stream {
    data: Packed,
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

// Independent seek cursors keep file reads and packing bounded by worker count.
// No input mapping survives the call. Metadata is used only to partition reads.
#[pyfunction]
pub fn read_columns(
    paths: Vec<(std::path::PathBuf, bool)>,
    rows_hint: usize,
) -> PyResult<Vec<Column>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut rows = None;
    for (path, _) in &paths {
        let size = std::fs::metadata(path)?.len();
        if size % 8 != 0 || rows.is_some_and(|r| r != size / 8) {
            return Err(PyValueError::new_err("expected equal-length int64 files"));
        }
        rows = Some(size / 8);
    }
    let n = rows.unwrap_or_default() as usize;
    let blocks = n.div_ceil(ROWS);
    let tasks = paths.len() * blocks;
    let step = tasks.div_ceil(rayon::current_num_threads().min(8)).max(1);
    let segments: Vec<_> = (0..tasks.div_ceil(step))
        .into_par_iter()
        .map(|job| -> std::io::Result<Vec<Packed>> {
            let mut start = job * step;
            let stop = tasks.min(start + step);
            let mut buffer = vec![0i64; ROWS];
            let mut parts = Vec::with_capacity(stop - start);
            while start < stop {
                let col = start / blocks;
                let mut file = std::fs::File::open(&paths[col].0)?;
                file.seek(SeekFrom::Start(((start % blocks) * ROWS * 8) as u64))?;
                while start < stop.min((col + 1) * blocks) {
                    let count = ROWS.min(n - (start % blocks) * ROWS);
                    let xs = &mut buffer[..count];
                    file.read_exact(bytemuck::cast_slice_mut(xs))?;
                    let mut part = Packed {
                        delta: paths[col].1,
                        input_sum: Some(0),
                        ..Packed::default()
                    };
                    part.extend_input(xs);
                    parts.push(part);
                    start += 1;
                }
            }
            Ok(parts)
        })
        .collect();
    let mut streams: Vec<_> = paths
        .iter()
        .map(|(_, d)| Stream::new(*d, rows_hint))
        .collect();
    let mut index = 0;
    for group in segments {
        for part in group? {
            streams[index / blocks].data.push_part(part);
            index += 1;
        }
    }
    Ok(streams.into_iter().map(Stream::finish).collect())
}
