use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
#[derive(Debug, thiserror::Error)]
enum Invalid {
    #[error("expected C-contiguous aligned float64 input")]
    Layout,
    #[error("incompatible inner dimensions {0} and {1}")]
    Shape(usize, usize),
    #[error("matrix output too large")]
    Size,
}
impl From<Invalid> for PyErr {
    fn from(value: Invalid) -> Self {
        PyValueError::new_err(value.to_string())
    }
}
#[pyfunction]
pub fn norm(x: PyReadonlyArrayDyn<'_, f64>) -> PyResult<f64> {
    if !x.is_c_contiguous() {
        return Err(Invalid::Layout.into());
    }
    let xs = x.as_slice().map_err(|_| Invalid::Layout)?;
    let scale = xs
        .par_chunks(32768)
        .map(|chunk| {
            chunk.iter().fold(0f64, |m, x| {
                if x.is_nan() || m.is_nan() {
                    f64::NAN
                } else {
                    m.max(x.abs())
                }
            })
        })
        .reduce(
            || 0.,
            |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.max(b)
                }
            },
        );
    if !scale.is_finite() || scale == 0. {
        return Ok(scale);
    }
    let squares: f64 = xs
        .par_chunks(4096)
        .map(|chunk| {
            chunk
                .iter()
                .map(|&v| {
                    let z = v / scale;
                    z * z
                })
                .sum::<f64>()
        })
        .sum();
    Ok(scale * squares.sqrt())
}
#[pyfunction]
pub fn matmul<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(Invalid::Layout.into());
    }
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    if k != b.shape()[0] {
        return Err(Invalid::Shape(k, b.shape()[0]).into());
    }
    let left = a.as_slice().map_err(|_| Invalid::Layout)?;
    let right = b.as_slice().map_err(|_| Invalid::Layout)?;
    let len = m.checked_mul(n).ok_or(Invalid::Size)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Invalid::Size)?;
    data.resize(len, 0.);
    if n > 0 && k > 0 {
        data.par_chunks_mut(n)
            .zip(left.par_chunks(k))
            .for_each(|(out, row)| {
                for (tile, part) in out.chunks_mut(128).enumerate() {
                    let j = tile * 128;
                    for (&x, r) in row.iter().zip(right.chunks_exact(n)) {
                        for (dest, &y) in part.iter_mut().zip(&r[j..]) {
                            *dest += x * y;
                        }
                    }
                }
            });
    }
    Ok(Array2::from_shape_vec((m, n), data)
        .map_err(|_| Invalid::Size)?
        .into_pyarray(py))
}
