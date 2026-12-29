//! Recycle at most one large output per process, only after every consumer
//! has released it. Never retain inputs or skip evaluation.
use numpy::{PyArray1, ndarray::Array1};
use pyo3::prelude::*;
use std::sync::Mutex;

static SLOT: Mutex<Vec<f64>> = Mutex::new(Vec::new());

pub fn buffer(n: usize) -> Vec<f64> {
    if let Ok(mut slot) = SLOT.lock()
        && slot.len() == n
    {
        return std::mem::take(&mut *slot);
    }
    vec![0.; n]
}

#[pyclass(frozen)]
struct Owner(Array1<f64>);
impl Drop for Owner {
    fn drop(&mut self) {
        if (131072..=33554432).contains(&self.0.len())
            && let Ok(mut slot) = SLOT.lock()
        {
            *slot = std::mem::take(&mut self.0).into_raw_vec_and_offset().0;
        }
    }
}

#[pyfunction]
pub fn clear_output_cache() {
    crate::storage::arena::clear_cache();
    crate::storage::reader::clear_cache();
    if let Ok(mut slot) = SLOT.lock() {
        *slot = Vec::new();
    }
}

pub fn export(py: Python<'_>, data: Vec<f64>) -> PyResult<Bound<'_, PyArray1<f64>>> {
    let owner = Bound::new(py, Owner(Array1::from_vec(data)))?;
    let array = &owner.borrow().0;
    // SAFETY: Owner is the NumPy base, exposes no resizing operations and
    // can recycle the allocation only after the last view releases it.
    Ok(unsafe { PyArray1::borrow_from_array(array, owner.into_any()) })
}
