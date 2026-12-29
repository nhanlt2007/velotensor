//! Ordered parallel iterator over equal-length native-endian i64 files.
//! Both Python iteration and the frame builder pull the same raw batches.
use super::*;
use arena::ROWS;
use numpy::ndarray::Array1;
use pyo3::types::PyDict;
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::{
    Mutex,
    mpsc::{self, Receiver},
};

const WINDOW: usize = 16;
type Raw = Vec<Array1<i64>>;
// Retain only scratch arrays, never file handles or exposed Python views.
static SPARE: Mutex<Vec<Array1<i64>>> = Mutex::new(Vec::new());
pub(crate) fn clear_cache() {
    if let Ok(mut free) = SPARE.lock() {
        free.clear();
    }
}
type Pending<T> = Receiver<io::Result<T>>;

struct Source {
    files: Vec<File>,
    rows: usize,
}

#[derive(Default)]
#[pyclass(frozen)]
struct Batch {
    columns: Raw,
}
impl Drop for Batch {
    fn drop(&mut self) {
        if let Ok(mut free) = SPARE.lock() {
            for array in self.columns.drain(..) {
                if free.len() < 48 && array.len() == ROWS {
                    free.push(array);
                }
            }
        }
    }
}

#[cfg(unix)]
fn read(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(bytes, offset)
}
#[cfg(windows)]
fn read(file: &File, mut bytes: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        let count = file.seek_read(bytes, offset)?;
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        offset += count as u64;
        bytes = &mut bytes[count..];
    }
    Ok(())
}
impl Source {
    // Each consumer receives the same ordered column slices. A consumer
    // that retains a buffer takes ownership. Otherwise reuse it immediately.
    fn load<T: Default>(
        &self,
        start: usize,
        map: impl Fn(&mut T, usize, &mut Array1<i64>) -> io::Result<()>,
    ) -> io::Result<T> {
        let len = ROWS.min(self.rows - start);
        let mut output = T::default();
        let mut array = Array1::default(0);
        for (i, file) in self.files.iter().enumerate() {
            if array.is_empty() {
                array = SPARE
                    .lock()
                    .ok()
                    .and_then(|mut spare| spare.pop())
                    .unwrap_or_else(|| Array1::zeros(ROWS));
                if len < ROWS {
                    array.slice_axis_inplace(numpy::ndarray::Axis(0), (..len).into());
                }
            }
            let data = array
                .as_slice_mut()
                .ok_or_else(|| io::Error::other("non-contiguous buffer"))?;
            read(file, bytemuck::cast_slice_mut(data), (start * 8) as u64)?;
            map(&mut output, i, &mut array)?;
        }
        if array.len() == ROWS
            && let Ok(mut spare) = SPARE.lock()
            && spare.len() < 48
        {
            spare.push(array);
        }
        Ok(output)
    }
}

#[pyclass(module = "velotensor._core")]
pub struct FileBatches {
    names: Vec<String>,
    source: Arc<Source>,
    start: usize,
    queue: Mutex<VecDeque<Pending<Batch>>>,
}
fn receive<T>(rx: Pending<T>) -> io::Result<T> {
    rx.recv()
        .map_err(|_| io::Error::other("batch worker disconnected"))?
}
impl FileBatches {
    // All consumers use the same ordered stream. A native consumer can
    // process a batch in the worker which performed the read.
    fn pull_map<T: Default + Send + 'static>(
        &mut self,
        queue: &mut VecDeque<Pending<T>>,
        map: impl Fn(&mut T, usize, &mut Array1<i64>) -> io::Result<()> + Clone + Send + 'static,
    ) -> io::Result<Option<T>> {
        while queue.len() < WINDOW && self.start < self.source.rows {
            let start = self.start;
            self.start += ROWS;
            let source = self.source.clone();
            let (tx, rx) = mpsc::channel();
            let process = map.clone();
            rayon::spawn_fifo(move || {
                let _ = tx.send(source.load(start, process));
            });
            queue.push_back(rx);
        }
        queue.pop_front().map(receive).transpose()
    }
    fn take_buffered(&mut self) -> io::Result<VecDeque<Pending<Batch>>> {
        Ok(std::mem::take(
            self.queue
                .get_mut()
                .map_err(|_| io::Error::other("batch queue poisoned"))?,
        ))
    }
}
#[pymethods]
impl FileBatches {
    #[new]
    pub(super) fn new(paths: Vec<(String, PathBuf)>) -> PyResult<Self> {
        let (names, paths): (Vec<_>, Vec<_>) = paths.into_iter().unzip();
        let files = paths
            .into_iter()
            .map(File::open)
            .collect::<io::Result<Vec<_>>>()?;
        let mut rows = None;
        for file in &files {
            let len = file.metadata()?.len();
            if len % 8 != 0 || rows.is_some_and(|r| r != len / 8) {
                return Err(PyValueError::new_err("expected equal-length int64 files"));
            }
            rows = Some(len / 8);
        }
        Ok(Self {
            names,
            source: Arc::new(Source {
                files,
                rows: rows.unwrap_or_default().try_into()?,
            }),
            start: 0,
            queue: Mutex::new(VecDeque::new()),
        })
    }
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let mut buffered = self.take_buffered()?;
        let next = self.pull_map(&mut buffered, |batch, _, array| {
            batch
                .columns
                .push(std::mem::replace(array, Array1::default(0)));
            Ok(())
        });
        self.queue = Mutex::new(buffered);
        let Some(batch) = next? else {
            return Ok(None);
        };
        let result = PyDict::new(py);
        let owner = Bound::new(py, batch)?;
        for (name, array) in self.names.iter().zip(&owner.borrow().columns) {
            // SAFETY: Every exported array keeps its batch alive. Buffers
            // cannot return to the spare list until all views are gone.
            let view = unsafe { PyArray1::borrow_from_array(array, owner.clone().into_any()) };
            result.set_item(name, view)?;
        }
        Ok(Some(result))
    }
    #[getter]
    fn names(&self) -> Vec<String> {
        self.names.clone()
    }
    pub(super) fn compress(&mut self, delta: Vec<bool>, rows_hint: usize) -> PyResult<Vec<Column>> {
        if delta.len() != self.names.len() {
            return Err(PyValueError::new_err("batch schema changed"));
        }
        let mut streams: Vec<_> = delta
            .iter()
            .map(|&d| arena::Stream::new(d, rows_hint))
            .collect();
        let delta = Arc::new(delta);
        let encode = move |parts: &mut Vec<Packed>, i: usize, xs: &mut Array1<i64>| {
            let mut part = Packed {
                delta: delta[i],
                input_sum: Some(0),
                ..Packed::default()
            };
            part.extend_input(
                xs.as_slice()
                    .ok_or_else(|| io::Error::other("non-contiguous input"))?,
            );
            parts.push(part);
            Ok(())
        };
        let mut append = |parts: Vec<Packed>| {
            for (stream, part) in streams.iter_mut().zip(parts) {
                stream.data.push_part(part);
            }
        };
        // A caller may have consumed a prefix via Python __next__.
        for rx in self.take_buffered()? {
            let mut batch = receive(rx)?;
            let mut parts = Vec::new();
            for (i, xs) in batch.columns.iter_mut().enumerate() {
                encode(&mut parts, i, xs)?;
            }
            append(parts);
        }
        // The encoded destination is required in full. Collect indexed
        // segments in order, letting workers steal batches without waiting
        // for an earlier read. Only one raw column per worker is live.
        let start = self.start;
        self.start = self.source.rows;
        let jobs = (self.source.rows.saturating_sub(start)).div_ceil(ROWS);
        let parts: Vec<_> = (0..jobs)
            .into_par_iter()
            .map(|job| self.source.load(start + job * ROWS, &encode))
            .collect();
        for row in parts {
            append(row?);
        }
        Ok(streams.into_iter().map(arena::Stream::finish).collect())
    }
}
