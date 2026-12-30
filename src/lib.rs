#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

#[cfg(fuzzing)]
pub use storage::check_packed;
#[cfg(feature = "allocation-audit")]
mod audit;
mod fusion;
mod guard;
mod linalg;
mod output;
mod storage;
use fusion::{Binary, Kernel, Plan, Reduction, TensorExpr, Unary};
use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error("expected at least one array")]
    Missing,
    #[error("all arrays must have identical shapes")]
    Shape,
    #[error("input is mutably borrowed or has an unaligned buffer")]
    Buffer,
    #[error("input dtype changed after expression construction")]
    Dtype,
    #[error("unknown operation: {0}")]
    Operation(String),
}
impl From<Error> for PyErr {
    fn from(e: Error) -> Self {
        PyValueError::new_err(e.to_string())
    }
}

type Array = PyArrayDyn<f64>;
#[pyclass(frozen, module = "velotensor._core")]
struct Expr(Arc<TensorExpr<Py<Array>>>);
impl Expr {
    fn run<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(Kernel<'_>) -> T,
    ) -> Result<(T, Vec<usize>), Error> {
        let (plan, inputs) = Plan::compile(&self.0);
        let shape = inputs
            .first()
            .ok_or(Error::Missing)?
            .bind(py)
            .shape()
            .to_vec();
        let guards = inputs
            .iter()
            .map(|x| {
                let a = x
                    .bind(py)
                    .as_any()
                    .cast::<Array>()
                    .map_err(|_| Error::Dtype)?;
                if a.shape() != shape {
                    return Err(Error::Shape);
                }
                if !a.data().is_aligned() || a.strides().iter().any(|s| s % 8 != 0) {
                    return Err(Error::Buffer);
                }
                a.try_readonly().map_err(|_| Error::Buffer)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let views = guards.iter().map(|x| x.as_array()).collect::<Vec<_>>();
        Ok((f(Kernel::new(&plan, &views)), shape))
    }
}
#[pymethods]
impl Expr {
    #[new]
    fn new(x: Py<Array>) -> Self {
        Self(Arc::new(TensorExpr::Input(x)))
    }
    #[staticmethod]
    fn scalar(x: f64) -> Self {
        Self(Arc::new(TensorExpr::Scalar(x)))
    }
    fn unary(&self, op: &str) -> PyResult<Self> {
        let f = match op {
            "sqrt" => Unary::Sqrt,
            "abs" => Unary::Abs,
            "exp" => Unary::Exp,
            "log" => Unary::Log,
            _ => return Err(Error::Operation(op.into()).into()),
        };
        Ok(Self(Arc::new(TensorExpr::One(f, self.0.clone()))))
    }
    fn binary(&self, op: &str, rhs: &Self) -> PyResult<Self> {
        let f = match op {
            "+" => Binary::Add,
            "-" => Binary::Sub,
            "*" => Binary::Mul,
            "/" => Binary::Div,
            _ => return Err(Error::Operation(op.into()).into()),
        };
        Ok(Self(Arc::new(TensorExpr::Two(
            f,
            self.0.clone(),
            rhs.0.clone(),
        ))))
    }
    fn input<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, Array>>> {
        match self.0.as_ref() {
            TensorExpr::Input(a) => Ok(Some(
                a.bind(py)
                    .as_any()
                    .cast::<Array>()
                    .map_err(|_| Error::Dtype)?
                    .clone(),
            )),
            _ => Ok(None),
        }
    }
    fn eval<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Array>> {
        let (data, shape) = self.run(py, |k| k.eval())?;
        output::export(py, data)?.reshape(numpy::IxDyn(&shape))
    }
    #[pyo3(signature=(op,high_precision=true))]
    fn reduce(&self, py: Python<'_>, op: &str, high_precision: bool) -> PyResult<f64> {
        let kind = match op {
            "sum" => Reduction::Sum,
            "mean" => Reduction::Mean,
            "var" => Reduction::Var,
            "precise_sum" => Reduction::Precise,
            _ => return Err(Error::Operation(op.into()).into()),
        };
        Ok(self.run(py, |k| k.reduce(kind, high_precision))?.0)
    }
}
#[pymodule(gil_used = true)]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(storage::frame_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(storage::arena::read_columns, module)?)?;
    module.add_class::<storage::Column>()?;
    module.add_class::<storage::reader::FileBatches>()?;
    module.add_function(wrap_pyfunction!(storage::extend_batch, module)?)?;
    module.add_class::<storage::ColumnBuilder>()?;
    module.add_function(wrap_pyfunction!(storage::join_columns, module)?)?;
    module.add_function(wrap_pyfunction!(storage::filter_columns, module)?)?;
    module.add_function(wrap_pyfunction!(output::clear_output_cache, module)?)?;
    #[cfg(feature = "allocation-audit")]
    module.add_function(wrap_pyfunction!(audit::count_allocations, module)?)?;
    module.add_function(wrap_pyfunction!(linalg::norm, module)?)?;
    module.add_function(wrap_pyfunction!(linalg::matmul, module)?)?;
    module.add_class::<Expr>()
}

#[cfg(fuzzing)]
pub use storage::check_pipeline;
