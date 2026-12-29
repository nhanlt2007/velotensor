//! Integer blocks are independently decodable. Nulls use a separate sparse-in-length bitmap.
mod encode;
mod ops;
mod selection;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
pub use ops::join_columns;
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use selection::Selection;
pub use selection::filter_columns;
use std::sync::Arc;

const BLOCK: usize = 256;

#[derive(Clone, Copy, Default)]
struct Header {
    offset: usize,
    base: i64,
    first: i64,
    width: u32,
}

#[derive(Default)]
struct Packed {
    // Valid only for immutable, unfiltered input columns with no nulls.
    input_sum: Option<i128>,
    view: Option<(Arc<Packed>, Arc<Selection>)>,
    delta: bool,
    len: usize,
    headers: Vec<Header>,
    words: Vec<u64>,
    nulls: Vec<u64>,
}

impl Packed {
    fn totals(&self) -> (i128, usize) {
        if let Some(total) = self.input_sum {
            return (total, self.len);
        }
        (0..self.blocks())
            .into_par_iter()
            .with_min_len(128)
            .map(|b| {
                self.block(b)
                    .flatten()
                    .fold((0i128, 0usize), |(s, n), x| (s + x as i128, n + 1))
            })
            .reduce(|| (0, 0), |(s, n), (t, m)| (s + t, n + m))
    }

    fn append(&mut self, values: &[i64]) {
        if let Some(sum) = self.input_sum.as_mut() {
            *sum += values.iter().map(|&x| x as i128).sum::<i128>()
        }
        let mut diffs = [0i64; BLOCK];
        let first = values[0];
        let codes = if self.delta {
            for (i, p) in values.windows(2).enumerate() {
                diffs[i + 1] = p[1].wrapping_sub(p[0]);
            }
            &diffs[..values.len()]
        } else {
            values
        };
        let (mut lo, mut hi) = (codes[0], codes[0]);
        for &v in codes {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let width = 64 - hi.wrapping_sub(lo).cast_unsigned().leading_zeros();
        let offset = self.words.len();
        self.headers.push(Header {
            offset,
            base: lo,
            first,
            width,
        });
        self.len += values.len();
        if width == 0 {
            return;
        }
        self.words
            .resize(offset + (width as usize * codes.len()).div_ceil(64), 0);
        for (i, &x) in codes.iter().enumerate() {
            let bits = x.wrapping_sub(lo) as u64;
            let pos = i * width as usize;
            let j = offset + pos / 64;
            let shift = pos % 64;
            self.words[j] |= bits << shift;
            if shift + width as usize > 64 {
                self.words[j + 1] |= bits >> (64 - shift);
            }
        }
    }
    #[inline]
    fn code(&self, h: Header, i: usize) -> i64 {
        if h.width == 0 {
            return h.base;
        }
        let pos = i * h.width as usize;
        let j = h.offset + pos / 64;
        let shift = pos % 64;
        let mut bits = self.words[j] >> shift;
        if shift + h.width as usize > 64 {
            bits |= self.words[j + 1] << (64 - shift);
        }
        h.base
            .wrapping_add((bits & (u64::MAX >> (64 - h.width))) as i64)
    }
    fn missing(&self, i: usize) -> bool {
        self.nulls
            .get(i / 64)
            .is_some_and(|w| w & (1 << (i % 64)) != 0)
    }
    fn get(&self, i: usize) -> Option<i64> {
        if self.view.is_some() {
            return self.block(i / BLOCK).nth(i % BLOCK).flatten();
        }
        if self.missing(i) {
            return None;
        }
        let h = self.headers[i / BLOCK];
        let k = i % BLOCK;
        Some(if self.delta {
            (1..=k).fold(h.first, |v, j| v.wrapping_add(self.code(h, j)))
        } else {
            self.code(h, k)
        })
    }
    fn iter(&self) -> impl Iterator<Item = Option<i64>> + '_ {
        (0..self.blocks()).flat_map(|b| self.block(b))
    }
}

struct Builder {
    data: Packed,
    buf: [i64; BLOCK],
    used: usize,
}
impl Builder {
    fn new(delta: bool) -> Self {
        Self {
            data: Packed {
                delta,
                ..Packed::default()
            },
            buf: [0; BLOCK],
            used: 0,
        }
    }
    fn push(&mut self, x: Option<i64>) {
        let i = self.data.len + self.used;
        if x.is_none() {
            self.data.nulls.resize(i / 64 + 1, 0);
            self.data.nulls[i / 64] |= 1 << (i % 64);
        }
        self.buf[self.used] = x.unwrap_or_default();
        self.used += 1;
        if self.used == BLOCK {
            self.data.append(&self.buf);
            self.used = 0;
        }
    }
    fn finish(mut self) -> Column {
        if self.used > 0 {
            self.data.append(&self.buf[..self.used]);
        }
        Column(Arc::new(self.data))
    }
}

#[pyclass(frozen, module = "velotensor._core")]
#[derive(Clone)]
pub struct Column(Arc<Packed>);

#[pyfunction]
pub fn frame_bytes(cols: Vec<PyRef<'_, Column>>) -> usize {
    let mut seen = std::collections::HashSet::new();
    cols.iter()
        .map(|c| {
            let mut size = c.nbytes();
            if let Some((_, mask)) = &c.0.view
                && !seen.insert(Arc::as_ptr(mask))
            {
                size -= mask.bytes()
            }
            size
        })
        .sum()
}

#[pymethods]
impl Column {
    #[new]
    fn new(input: PyReadonlyArray1<'_, i64>, delta: bool) -> PyResult<Self> {
        let xs = input
            .as_slice()
            .map_err(|_| PyValueError::new_err("expected contiguous int64"))?;
        let mut data = Packed {
            delta,
            ..Packed::default()
        };
        data.input_sum = Some(0);
        data.extend_input(xs);
        Ok(Self(Arc::new(data)))
    }
    fn __len__(&self) -> usize {
        self.0.len
    }
    #[getter]
    fn nbytes(&self) -> usize {
        let mut p = &self.0;
        let mut bytes = 0;
        while let Some((src, mask)) = &p.view {
            bytes += mask.bytes();
            p = src;
        }
        bytes + (p.words.len() + p.nulls.len()) * 8 + p.headers.len() * size_of::<Header>()
    }
    #[getter]
    fn encoding(&self) -> &str {
        if self.0.delta { "delta" } else { "packed" }
    }
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let mut out = vec![0; self.0.len];
        out.par_chunks_mut(BLOCK)
            .enumerate()
            .with_min_len(64)
            .for_each(|(b, dst)| {
                for (x, v) in dst.iter_mut().zip(self.0.block(b)) {
                    *x = v.unwrap_or_default();
                }
            });
        out.into_pyarray(py)
    }
    fn null_mask<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<bool>>> {
        let mut src = &self.0;
        while let Some((p, _)) = &src.view {
            src = p;
        }
        if src.nulls.is_empty() {
            return None;
        }
        let mut out = vec![false; self.0.len];
        out.par_chunks_mut(BLOCK)
            .enumerate()
            .with_min_len(64)
            .for_each(|(b, dst)| {
                if self.0.view.is_none() {
                    for (i, x) in dst.iter_mut().enumerate() {
                        *x = src.missing(b * BLOCK + i);
                    }
                } else {
                    for (x, v) in dst.iter_mut().zip(self.0.block(b)) {
                        *x = v.is_none();
                    }
                }
            });
        out.iter().any(|&x| x).then(|| out.into_pyarray(py))
    }
    fn sum(&self) -> i128 {
        self.0.totals().0
    }
    fn mean(&self) -> f64 {
        let (s, n) = self.0.totals();
        s as f64 / n as f64
    }
    fn rolling<'py>(
        &self,
        py: Python<'py>,
        window: usize,
        std: bool,
        ddof: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if window == 0 {
            return Err(PyValueError::new_err("window must be positive"));
        }
        Ok(self.0.rolling(window, std, ddof).into_pyarray(py))
    }
    fn grouped(&self, key: &Self, op: &str) -> PyResult<(Vec<i64>, Vec<i128>, Vec<usize>)> {
        self.0.grouped(&key.0, op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_bit_widths() {
        for width in 0..=64 {
            let mut p = Packed::default();
            let v: Vec<_> = (0..BLOCK)
                .map(|i| {
                    if i % 2 == 0 {
                        i64::MIN
                    } else {
                        i64::MIN.wrapping_add(((1u128 << width) - 1) as i64)
                    }
                })
                .collect();
            p.append(&v);
            assert_eq!(p.headers[0].width, width);
            assert!(p.iter().eq(v.into_iter().map(Some)));
        }
    }
    #[test]
    fn delta_nulls_and_extremes() {
        let mut b = Builder::new(true);
        let xs: Vec<_> = [Some(i64::MAX), None, Some(i64::MIN), Some(-5)]
            .into_iter()
            .cycle()
            .take(519)
            .collect();
        for &x in &xs {
            b.push(x)
        }
        let c = b.finish();
        assert!(c.0.iter().eq(xs.iter().copied()));
        for (i, x) in xs.into_iter().enumerate() {
            assert_eq!(c.0.get(i), x)
        }
    }
}

#[pyclass(module = "velotensor._core")]
pub struct ColumnBuilder(Option<Builder>, usize);

#[pymethods]
impl ColumnBuilder {
    #[new]
    #[pyo3(signature=(delta, rows=0))]
    fn new(delta: bool, rows: usize) -> Self {
        let mut b = Builder::new(delta);
        b.data.input_sum = Some(0);
        Self(Some(b), rows.min(100_000_000))
    }
    fn finish(&mut self) -> PyResult<Column> {
        self.0
            .take()
            .map(Builder::finish)
            .ok_or_else(|| PyValueError::new_err("builder closed"))
    }
}

impl ColumnBuilder {
    fn push_batch(b: &mut Builder, hint: &mut usize, mut xs: &[i64]) {
        while b.used > 0 && !xs.is_empty() {
            b.push(Some(xs[0]));
            xs = &xs[1..];
        }
        let boundary = xs.len() / BLOCK * BLOCK;
        if boundary != 0 {
            b.data.extend_input(&xs[..boundary]);
            // Estimate capacity once from observed bits per row. A wrong hint
            // affects allocation only, never the number of rows consumed.
            if *hint > b.data.len {
                let extra = *hint - b.data.len;
                b.data.headers.reserve_exact(extra.div_ceil(BLOCK));
                b.data
                    .words
                    .reserve_exact((extra * b.data.words.len() / b.data.len).min(16_777_216));
                *hint = 0;
            }
        }
        for &x in &xs[boundary..] {
            b.push(Some(x));
        }
    }
}

#[pyfunction]
pub fn extend_batch(
    mut columns: Vec<PyRefMut<'_, ColumnBuilder>>,
    inputs: Vec<PyReadonlyArray1<'_, i64>>,
) -> PyResult<()> {
    if columns.len() != inputs.len() {
        return Err(PyValueError::new_err("batch schema changed"));
    }
    let mut work = Vec::with_capacity(columns.len());
    for (column, input) in columns.iter_mut().zip(&inputs) {
        let ColumnBuilder(state, hint) = &mut **column;
        let b = state
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("builder closed"))?;
        let xs = input
            .as_slice()
            .map_err(|_| PyValueError::new_err("expected contiguous int64"))?;
        work.push((b, hint, xs));
    }
    let rows = work.first().map_or(0, |(_, _, x)| x.len());
    if rows >= 16384 && work.len() > 1 {
        work.into_par_iter()
            .for_each(|(b, hint, x)| ColumnBuilder::push_batch(b, hint, x));
    } else {
        for (b, hint, x) in work {
            ColumnBuilder::push_batch(b, hint, x)
        }
    }
    Ok(())
}
