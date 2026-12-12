//! Row-major [`f32`] and [`f64`] matrices for rumpy.
//!
//! [`matmul`] multiplies with Strassen's algorithm on one thread. A square
//! and an [`f32`] product pad to the next power of two, then
//! [`strassen_matmul`] recurses until the block fits in `leaf_size`. A
//! serial [`f64`] rectangle uses one fused level or one classical GEMM and
//! is not padded to a square. An [`f64`] leaf calls [`matrixmultiply::dgemm`].
//! An [`f64`] square with exactly one Strassen level left packs each quadrant
//! sum into reused kernel panels and runs one pre-packed GEMM per product
//! (`prepacked-gemm`, on by default). An [`f32`] leaf calls [`blocked_matmul`].
//! A `leaf_size` of zero skips Strassen and calls [`naive_matmul`]. The
//! triple-loop kernels use [`simd_matmul`] (`wide::f64x4` or `wide::f32x4`,
//! four columns at a time) when the row is at least four columns wide, and
//! [`scalar_matmul`] otherwise. [`matmul_parallel`] forks the seven quadrant
//! multiplies with rayon while the side is at least [`PARALLEL_CUTOFF`].
//! A rectangle there still uses the square pad.
//! [`matmul_batch`] multiplies a batch by calling [`matmul`] on each pair.
//! [`matpow`] raises a square [`f64`] matrix to a non-negative integer power by
//! exponentiation by squaring. [`matpow_parallel`] uses the parallel product.
//! [`trace`] sums the main diagonal. [`norm`] is the Frobenius norm. Powers,
//! trace, and the norm stay [`f64`]. [`auto_leaf_size`] returns a leaf chosen
//! for this process by a short [`f64`] benchmark of classical GEMM against one
//! and two Strassen levels. [`matmul_default`] is the product used when the
//! caller omits that cutoff: one fused level when the longest side is even
//! and at least [`fused_threshold`], and one classical GEMM otherwise.
//! A rectangle also needs every side to be at least 8.
//! [`fused_threshold`] is a stored calibration or [`FUSED_AUTO_THRESHOLD`].
//! `NRUMPY_FORCE` overrides the choice. An explicit [`matmul`] leaf is unchanged.
//!
//! `cargo test` builds the `rlib` with the default features, so PyO3 is not
//! compiled and Python is not required. The `extension-module` feature turns
//! on PyO3's `extension-module` and exports `rumpy_core.matmul`,
//! `rumpy_core.matmul_f32`, `rumpy_core.matmul_batch`,
//! `rumpy_core.matmul_batch_f32`, `rumpy_core.matpow`, `rumpy_core.trace`,
//! `rumpy_core.norm`, `rumpy_core.calibrate_leaf_size`, `rumpy_core.auto_leaf_size`,
//! `rumpy_core.cached_leaf_size`, `rumpy_core.set_leaf_size`,
//! `rumpy_core.clear_leaf_size`, `rumpy_core.calibrate_fused_threshold`,
//! `rumpy_core.fused_threshold`, `rumpy_core.cached_fused_threshold`,
//! `rumpy_core.set_fused_threshold`, and `rumpy_core.clear_fused_threshold`
//! for maturin. `matmul_default`,
//! `matmul_f32_default`, `matmul_batch_default`, `matmul_batch_f32_default`,
//! and `matpow_default` apply that automatic choice.

#![warn(missing_docs)]

mod batch;
mod dispatch;
mod error;
mod fused;
mod gemm;
mod matrix;
pub mod naive;
mod pow;
mod scalar;
pub mod strassen;
mod tune;

pub use batch::{matmul_batch, matmul_batch_with_force};
pub use dispatch::{
    cached_fused_threshold, calibrate_fused_threshold, choose_path, clear_fused_threshold,
    force_from_env, fused_threshold, matmul_default, matmul_with_force, parse_force,
    set_fused_threshold, Force, ProductPath, FUSED_AUTO_THRESHOLD,
};
pub use error::Error;
pub use matrix::{norm, trace, Matrix};
pub use naive::{blocked_matmul, naive_matmul, scalar_matmul, simd_matmul};
pub use pow::{matpow, matpow_parallel, matpow_with_force};
pub use scalar::Scalar;
pub use strassen::{strassen_matmul, strassen_matmul_parallel, PARALLEL_CUTOFF};
pub use tune::{
    auto_leaf_size, cached_leaf_size, calibrate_leaf_size, clear_leaf_size, set_leaf_size,
};

/// Product `a * b` by Strassen's algorithm.
///
/// `a` is `m×k` and `b` is `k×n`. The result is `m×n`.
///
/// # Padding
///
/// Strassen splits a square into four equal quadrants, so every recursive
/// step needs an even side. Repeating that split down to `1×1` needs a power
/// of two. A square, an [`f32`] product, and [`matmul_parallel`] build that
/// square before calling [`strassen_matmul`].
///
/// A serial [`f64`] product that is not square skips that pad. When every
/// side is at least 8 and one fused level fits in `leaf_size`, the seven
/// products run on the real quadrants. An odd side grows by one zero row or
/// column and the extra entry is cropped off. Any other rectangle is one
/// classical GEMM on the original shape. `matmul_parallel` still pads.
///
/// Let `s` be the next power of two of `max(m, k, n)`. `s` is at least the
/// longest side and less than twice that side. Each input is copied into the
/// top-left corner of an `s×s` matrix of zeros:
///
/// - `a` fills rows `0..m` and columns `0..k`
/// - `b` fills rows `0..k` and columns `0..n`
///
/// The extra rows and columns are zero, so they add nothing to the product.
/// [`strassen_matmul`] multiplies the two `s×s` squares. The returned matrix
/// is the top-left `m×n` block, which is exactly `a * b`.
///
/// A square whose side is already a power of two is copied as itself, and the
/// crop is the full product. An [`f32`] `2×3` times a `3×1` pads to `4×4`
/// because `3` rounds up to `4`, then the result is cropped to `2×1`. The
/// same [`f64`] product is one GEMM, because each side is below 8. A
/// `1000×1000` square pads to `1024×1024`.
///
/// Two cases skip the pad and call [`naive_matmul`] on the original shapes:
///
/// - `leaf_size == 0`, which means "use the plain triple loop for everything"
/// - any of `m`, `k`, or `n` is zero. `next_power_of_two(0)` is `1`, so
///   padding an empty axis would invent a `1×1` factor.
///
/// # Leaf size
///
/// `leaf_size` is forwarded unchanged. On a square, `1` recurses until the
/// quadrants are `1×1`, and a leaf greater than or equal to `s` is one GEMM:
/// [`matrixmultiply::dgemm`] for [`f64`], [`blocked_matmul`] for [`f32`]. On
/// a serial [`f64`] rectangle, one fused level runs when every side is at
/// least 8 and `leaf_size` covers each half after an odd side grows by one.
/// A shorter side, a leaf that already covers `m`, `k`, and `n`, and a half
/// that is still larger than `leaf_size` are one GEMM. There is no second
/// level on a rectangle. This function does
/// not read `NRUMPY_FORCE`. [`matmul_default`] is the omitted-cutoff path.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`] when `a`'s column count differs from `b`'s
///   row count.
/// - [`Error::DimensionOverflow`] when the padded side, or the `s×s`
///   allocation, does not fit in `usize`.
///
/// # Examples
///
/// ```
/// use rumpy_core::{matmul, Matrix};
///
/// let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
/// let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
/// let c = matmul(&a, &b, 1)?;
/// assert_eq!(c.get(0, 0), 19.0);
/// assert_eq!(c.get(1, 1), 50.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn matmul<T: Scalar>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    leaf_size: usize,
) -> Result<Matrix<T>, Error> {
    strassen::padded_matmul(a, b, leaf_size, false)
}

/// Parallel [`matmul`].
///
/// A rectangle uses the square pad, including a serial [`f64`] shape that
/// [`matmul`] would keep rectangular. `leaf_size == 0` and a zero side still
/// call [`naive_matmul`]. On the padded square the seven Strassen products
/// run through [`rayon::join`] while the side is at least
/// [`PARALLEL_CUTOFF`]. Smaller blocks stay on the thread that created them.
///
/// # Errors
///
/// Same as [`matmul`].
pub fn matmul_parallel<T: Scalar>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    leaf_size: usize,
) -> Result<Matrix<T>, Error> {
    strassen::padded_matmul(a, b, leaf_size, true)
}

#[cfg(any(test, feature = "extension-module"))]
use thiserror::Error;

/// A nested `Vec<Vec<f64>>` that cannot be multiplied.
#[cfg(any(test, feature = "extension-module"))]
#[derive(Debug, Error, PartialEq, Eq)]
enum NestedMatrixError {
    /// One row is a different length from the first row.
    #[error(
        "{label} is not a rectangular matrix: row {row} has {actual} elements, expected {expected}"
    )]
    Jagged {
        /// `"a"` or `"b"`.
        label: &'static str,
        /// Index of the mismatched row.
        row: usize,
        /// Length of the first row.
        expected: usize,
        /// Length of this row.
        actual: usize,
    },
    /// Inner dimensions differ.
    #[error("dimension mismatch: {rows}×{cols} is not compatible with {other_rows}×{other_cols}")]
    Incompatible {
        /// Row count of the left matrix.
        rows: usize,
        /// Column count of the left matrix.
        cols: usize,
        /// Row count of the right matrix.
        other_rows: usize,
        /// Column count of the right matrix.
        other_cols: usize,
    },
    /// The row-major buffer does not fit in `usize`.
    #[error("dimensions {rows}×{cols} do not fit in memory")]
    Overflow {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
    },
    /// An integer power was requested for a matrix that is not square.
    #[error("matrix is not square: {rows}×{cols}")]
    NotSquare {
        /// Row count of the matrix.
        rows: usize,
        /// Column count of the matrix.
        cols: usize,
    },
    /// Batch lengths disagree, and neither batch has length 1.
    #[error("batch mismatch: {left} and {right}")]
    BatchMismatch {
        /// Number of matrices in the left batch.
        left: usize,
        /// Number of matrices in the right batch.
        right: usize,
    },
    /// A kernel error other than shape or overflow.
    #[error("{0}")]
    Other(String),
}

#[cfg(any(test, feature = "extension-module"))]
impl From<Error> for NestedMatrixError {
    fn from(err: Error) -> Self {
        match err {
            Error::DimensionMismatch {
                rows,
                cols,
                other_rows,
                other_cols,
            } => Self::Incompatible {
                rows,
                cols,
                other_rows,
                other_cols,
            },
            Error::DimensionOverflow { rows, cols } => Self::Overflow { rows, cols },
            Error::NotSquare { rows, cols } => Self::NotSquare { rows, cols },
            Error::BatchMismatch { left, right } => Self::BatchMismatch { left, right },
            other => Self::Other(other.to_string()),
        }
    }
}

/// An empty list is `0×0`. A list of empty rows is `rows×0`.
#[cfg(any(test, feature = "extension-module"))]
fn matrix_from_rows<T: Scalar>(
    label: &'static str,
    nested: Vec<Vec<T>>,
) -> Result<Matrix<T>, NestedMatrixError> {
    let rows = nested.len();
    let cols = nested.first().map(Vec::len).unwrap_or(0);
    let Some(len) = rows.checked_mul(cols) else {
        return Err(NestedMatrixError::Overflow { rows, cols });
    };
    let mut data = Vec::with_capacity(len);
    for (row, line) in nested.into_iter().enumerate() {
        if line.len() != cols {
            return Err(NestedMatrixError::Jagged {
                label,
                row,
                expected: cols,
                actual: line.len(),
            });
        }
        data.extend(line);
    }
    Matrix::<T>::from_vec(rows, cols, data).map_err(NestedMatrixError::from)
}

#[cfg(any(test, feature = "extension-module"))]
fn rows_from_matrix<T: Scalar>(matrix: &Matrix<T>) -> Vec<Vec<T>> {
    let (rows, cols) = matrix.shape();
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut line = Vec::with_capacity(cols);
        for col in 0..cols {
            line.push(matrix.get(row, col));
        }
        out.push(line);
    }
    out
}

#[cfg(any(test, feature = "extension-module"))]
fn multiply_rows<T: Scalar>(
    a: Vec<Vec<T>>,
    b: Vec<Vec<T>>,
    leaf_size: usize,
) -> Result<Vec<Vec<T>>, NestedMatrixError> {
    let a = matrix_from_rows("a", a)?;
    let b = matrix_from_rows("b", b)?;
    let product = matmul(&a, &b, leaf_size)?;
    Ok(rows_from_matrix(&product))
}

#[cfg(any(test, feature = "extension-module"))]
fn multiply_batch<T: Scalar>(
    a: Vec<Vec<Vec<T>>>,
    b: Vec<Vec<Vec<T>>>,
    leaf_size: usize,
) -> Result<Vec<Vec<Vec<T>>>, NestedMatrixError> {
    let left = a
        .into_iter()
        .map(|rows| matrix_from_rows("a", rows))
        .collect::<Result<Vec<_>, _>>()?;
    let right = b
        .into_iter()
        .map(|rows| matrix_from_rows("b", rows))
        .collect::<Result<Vec<_>, _>>()?;
    let products = matmul_batch(&left, &right, leaf_size)?;
    Ok(products.iter().map(rows_from_matrix).collect())
}

#[cfg(any(test, feature = "extension-module"))]
fn power_rows(
    a: Vec<Vec<f64>>,
    exponent: u64,
    leaf_size: usize,
) -> Result<Vec<Vec<f64>>, NestedMatrixError> {
    let a = matrix_from_rows("a", a)?;
    let powered = matpow(&a, exponent, leaf_size)?;
    Ok(rows_from_matrix(&powered))
}

#[cfg(feature = "extension-module")]
fn force_mode(force: Option<String>) -> Result<Force, NestedMatrixError> {
    match force.as_deref() {
        None => Ok(force_from_env()),
        Some(text) => parse_force(text).ok_or_else(|| {
            NestedMatrixError::Other("force must be fused, classical, or auto".to_string())
        }),
    }
}

#[cfg(feature = "extension-module")]
fn multiply_rows_default<T: Scalar>(
    a: Vec<Vec<T>>,
    b: Vec<Vec<T>>,
    force: Option<String>,
) -> Result<Vec<Vec<T>>, NestedMatrixError> {
    let mode = force_mode(force)?;
    let a = matrix_from_rows("a", a)?;
    let b = matrix_from_rows("b", b)?;
    let product = matmul_with_force(&a, &b, mode)?;
    Ok(rows_from_matrix(&product))
}

#[cfg(feature = "extension-module")]
fn multiply_batch_default<T: Scalar>(
    a: Vec<Vec<Vec<T>>>,
    b: Vec<Vec<Vec<T>>>,
    force: Option<String>,
) -> Result<Vec<Vec<Vec<T>>>, NestedMatrixError> {
    let mode = force_mode(force)?;
    let left = a
        .into_iter()
        .map(|rows| matrix_from_rows("a", rows))
        .collect::<Result<Vec<_>, _>>()?;
    let right = b
        .into_iter()
        .map(|rows| matrix_from_rows("b", rows))
        .collect::<Result<Vec<_>, _>>()?;
    let products = matmul_batch_with_force(&left, &right, mode)?;
    Ok(products.iter().map(rows_from_matrix).collect())
}

#[cfg(feature = "extension-module")]
fn power_rows_default(
    a: Vec<Vec<f64>>,
    exponent: u64,
    force: Option<String>,
) -> Result<Vec<Vec<f64>>, NestedMatrixError> {
    let mode = force_mode(force)?;
    let a = matrix_from_rows("a", a)?;
    let powered = matpow_with_force(&a, exponent, mode)?;
    Ok(rows_from_matrix(&powered))
}

#[cfg(any(test, feature = "extension-module"))]
fn trace_rows(a: Vec<Vec<f64>>) -> Result<f64, NestedMatrixError> {
    let matrix = matrix_from_rows("a", a)?;
    Ok(trace(&matrix))
}

#[cfg(any(test, feature = "extension-module"))]
fn norm_rows(a: Vec<Vec<f64>>) -> Result<f64, NestedMatrixError> {
    let matrix = matrix_from_rows("a", a)?;
    Ok(norm(&matrix))
}

#[cfg(feature = "extension-module")]
use pyo3::exceptions::{PyTypeError, PyValueError};
#[cfg(feature = "extension-module")]
use pyo3::prelude::*;

#[cfg(feature = "extension-module")]
fn nested_to_py(err: NestedMatrixError) -> PyErr {
    let message = err.to_string();
    match err {
        NestedMatrixError::Jagged { .. } => PyTypeError::new_err(message),
        NestedMatrixError::Incompatible { .. }
        | NestedMatrixError::Overflow { .. }
        | NestedMatrixError::NotSquare { .. }
        | NestedMatrixError::BatchMismatch { .. }
        | NestedMatrixError::Other(_) => PyValueError::new_err(message),
    }
}

/// Product of two matrices given as lists of rows.
///
/// `a` is `m×k` and `b` is `k×n`. Each row of a matrix must have the same
/// length. An empty list is a `0×0` matrix, because a nested list with no
/// rows has no column count to read. `leaf_size` defaults to 64. Pass `0`
/// to use the plain triple loop.
///
/// A jagged matrix raises `TypeError`. Incompatible shapes, and a product
/// that does not fit in memory, raise `ValueError`. Values that are not
/// lists of floats fail while PyO3 extracts the arguments, which also raises
/// `TypeError`.
///
/// The conversion and the product run without the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul", signature = (a, b, leaf_size = 64))]
fn py_matmul(
    py: Python<'_>,
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    leaf_size: usize,
) -> PyResult<Vec<Vec<f64>>> {
    // `Python::detach` is PyO3 0.30's name for `allow_threads`.
    py.detach(move || multiply_rows(a, b, leaf_size))
        .map_err(nested_to_py)
}

/// Product of two [`f32`] matrices given as lists of rows.
///
/// Shapes, jagged rows, and `leaf_size` match `matmul`. Values are single
/// precision inside the kernel. Python floats are cast to [`f32`] while PyO3
/// extracts the arguments.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_f32", signature = (a, b, leaf_size = 64))]
fn py_matmul_f32(
    py: Python<'_>,
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    leaf_size: usize,
) -> PyResult<Vec<Vec<f32>>> {
    py.detach(move || multiply_rows(a, b, leaf_size))
        .map_err(nested_to_py)
}

/// Batched [`f64`] product.
///
/// `a` and `b` are lists of matrices. Equal lengths multiply pair with pair.
/// A list of one matrix is reused for every matrix on the other side. The
/// conversion and the products run without the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_batch", signature = (a, b, leaf_size = 64))]
fn py_matmul_batch(
    py: Python<'_>,
    a: Vec<Vec<Vec<f64>>>,
    b: Vec<Vec<Vec<f64>>>,
    leaf_size: usize,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    py.detach(move || multiply_batch(a, b, leaf_size))
        .map_err(nested_to_py)
}

/// Batched [`f32`] product.
///
/// Shapes and broadcasting match `matmul_batch`. Each pair uses the
/// single-precision kernel.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_batch_f32", signature = (a, b, leaf_size = 64))]
fn py_matmul_batch_f32(
    py: Python<'_>,
    a: Vec<Vec<Vec<f32>>>,
    b: Vec<Vec<Vec<f32>>>,
    leaf_size: usize,
) -> PyResult<Vec<Vec<Vec<f32>>>> {
    py.detach(move || multiply_batch(a, b, leaf_size))
        .map_err(nested_to_py)
}

/// Product chosen from the longest side, or from `force`.
///
/// `force` is `fused`, `classical`, or `auto`. `None` reads `NRUMPY_FORCE`
/// and treats a missing or unknown value as `auto`. An even longest side of
/// at least [`fused_threshold`] uses one fused level when `auto` is selected
/// and `prepacked-gemm` is on. Otherwise this is one classical GEMM.
/// [`fused_threshold`] is [`FUSED_AUTO_THRESHOLD`] until a calibration, an
/// environment value, or a cache file replaces it.
///
/// A jagged matrix raises `TypeError`. An unknown `force`, incompatible
/// shapes, and a product that does not fit in memory raise `ValueError`.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_default", signature = (a, b, force = None))]
fn py_matmul_default(
    py: Python<'_>,
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    force: Option<String>,
) -> PyResult<Vec<Vec<f64>>> {
    py.detach(move || multiply_rows_default(a, b, force))
        .map_err(nested_to_py)
}

/// [`f32`] product on the classical leaf.
///
/// `float32` does not fuse. `force` is accepted and ignored when it would
/// have selected a fused level, so the call still matches one blocked GEMM
/// on the padded square. `None` reads `NRUMPY_FORCE`.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_f32_default", signature = (a, b, force = None))]
fn py_matmul_f32_default(
    py: Python<'_>,
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    force: Option<String>,
) -> PyResult<Vec<Vec<f32>>> {
    py.detach(move || multiply_rows_default(a, b, force))
        .map_err(nested_to_py)
}

/// Batched product using [`matmul_with_force`] for each pair.
///
/// `force` matches `matmul_default`. A list of one matrix is reused.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_batch_default", signature = (a, b, force = None))]
fn py_matmul_batch_default(
    py: Python<'_>,
    a: Vec<Vec<Vec<f64>>>,
    b: Vec<Vec<Vec<f64>>>,
    force: Option<String>,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    py.detach(move || multiply_batch_default(a, b, force))
        .map_err(nested_to_py)
}

/// Batched [`f32`] product on the classical leaf.
///
/// Shapes match `matmul_batch_default`. `float32` does not fuse.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matmul_batch_f32_default", signature = (a, b, force = None))]
fn py_matmul_batch_f32_default(
    py: Python<'_>,
    a: Vec<Vec<Vec<f32>>>,
    b: Vec<Vec<Vec<f32>>>,
    force: Option<String>,
) -> PyResult<Vec<Vec<Vec<f32>>>> {
    py.detach(move || multiply_batch_default(a, b, force))
        .map_err(nested_to_py)
}

/// Integer power whose products use [`matpow_with_force`].
///
/// `force` matches `matmul_default`. `None` reads `NRUMPY_FORCE`.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matpow_default", signature = (a, n, force = None))]
fn py_matpow_default(
    py: Python<'_>,
    a: Vec<Vec<f64>>,
    n: u64,
    force: Option<String>,
) -> PyResult<Vec<Vec<f64>>> {
    py.detach(move || power_rows_default(a, n, force))
        .map_err(nested_to_py)
}

/// Non-negative integer power of a square matrix given as a list of rows.
///
/// `n == 0` returns the identity. `n == 1` returns a copy of `a`. Larger
/// exponents use exponentiation by squaring. `leaf_size` defaults to 64.
/// Pass `0` to use the plain triple loop for every product.
///
/// A jagged matrix raises `TypeError`. A matrix that is not square, and a
/// power that does not fit in memory, raise `ValueError`.
///
/// The conversion and the products run without the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "matpow", signature = (a, n, leaf_size = 64))]
fn py_matpow(
    py: Python<'_>,
    a: Vec<Vec<f64>>,
    n: u64,
    leaf_size: usize,
) -> PyResult<Vec<Vec<f64>>> {
    py.detach(move || power_rows(a, n, leaf_size))
        .map_err(nested_to_py)
}

/// Sum of the main diagonal of a matrix given as a list of rows.
///
/// Rectangular matrices use the overlapping diagonal. A jagged matrix raises
/// `TypeError`. The conversion and the sum run without the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "trace")]
fn py_trace(py: Python<'_>, a: Vec<Vec<f64>>) -> PyResult<f64> {
    py.detach(move || trace_rows(a)).map_err(nested_to_py)
}

/// Frobenius norm of a matrix given as a list of rows.
///
/// A jagged matrix raises `TypeError`. The conversion and the norm run
/// without the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "norm")]
fn py_norm(py: Python<'_>, a: Vec<Vec<f64>>) -> PyResult<f64> {
    py.detach(move || norm_rows(a)).map_err(nested_to_py)
}

/// Strassen matrix product for Python.
///
/// `matmul(a, b, leaf_size=64)` multiplies lists of [`f64`] rows and releases
/// the GIL around the Rust kernel. `matmul_f32` is the same product in
/// [`f32`]. `matmul_batch` and `matmul_batch_f32` multiply a batch of
/// matrices. `matpow(a, n, leaf_size=64)` raises a square [`f64`] matrix to a
/// non-negative integer power. `trace` sums the main diagonal. `norm` is the
/// Frobenius norm. `calibrate_leaf_size` times the f64 crossover and
/// `auto_leaf_size` returns the stored leaf. `calibrate_fused_threshold`
/// times one fused level against classical GEMM. `fused_threshold` returns
/// that stored cutoff, or 2048 when nothing is stored.
#[cfg(feature = "extension-module")]
#[pymodule]
fn rumpy_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_f32, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_batch_f32, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_default, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_f32_default, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_batch_default, m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_batch_f32_default, m)?)?;
    m.add_function(wrap_pyfunction!(py_matpow, m)?)?;
    m.add_function(wrap_pyfunction!(py_matpow_default, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace, m)?)?;
    m.add_function(wrap_pyfunction!(py_norm, m)?)?;
    m.add_function(wrap_pyfunction!(py_calibrate_leaf_size, m)?)?;
    m.add_function(wrap_pyfunction!(py_auto_leaf_size, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_leaf_size, m)?)?;
    m.add_function(wrap_pyfunction!(py_set_leaf_size, m)?)?;
    m.add_function(wrap_pyfunction!(py_clear_leaf_size, m)?)?;
    m.add_function(wrap_pyfunction!(py_calibrate_fused_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(py_fused_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_fused_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(py_set_fused_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(py_clear_fused_threshold, m)?)?;
    Ok(())
}

/// Re-time the f64 Strassen crossover and store it. Releases the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "calibrate_leaf_size")]
fn py_calibrate_leaf_size(py: Python<'_>) -> usize {
    py.detach(calibrate_leaf_size)
}

/// Cached leaf, or the environment value, or a fresh measurement.
///
/// Releases the GIL while a measurement runs.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "auto_leaf_size")]
fn py_auto_leaf_size(py: Python<'_>) -> usize {
    py.detach(auto_leaf_size)
}

/// Stored leaf, or `None` when this process has not chosen one.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "cached_leaf_size")]
fn py_cached_leaf_size() -> Option<usize> {
    cached_leaf_size()
}

/// Store `leaf_size` without timing.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "set_leaf_size")]
fn py_set_leaf_size(leaf_size: usize) {
    set_leaf_size(leaf_size);
}

/// Drop the stored leaf.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "clear_leaf_size")]
fn py_clear_leaf_size() {
    clear_leaf_size();
}

/// Re-time the fused-or-classical crossover and store it. Releases the GIL.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "calibrate_fused_threshold")]
fn py_calibrate_fused_threshold(py: Python<'_>) -> usize {
    py.detach(calibrate_fused_threshold)
}

/// Stored fused threshold, or the environment, the cache file, or 2048.
///
/// Does not measure. Releases the GIL while a cache file is read.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "fused_threshold")]
fn py_fused_threshold(py: Python<'_>) -> usize {
    py.detach(fused_threshold)
}

/// Stored fused threshold, or `None` when this process has not chosen one.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "cached_fused_threshold")]
fn py_cached_fused_threshold() -> Option<usize> {
    cached_fused_threshold()
}

/// Store `threshold` without timing and without writing the cache file.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "set_fused_threshold")]
fn py_set_fused_threshold(threshold: usize) {
    set_fused_threshold(threshold);
}

/// Drop the stored fused threshold.
#[cfg(feature = "extension-module")]
#[pyfunction(name = "clear_fused_threshold")]
fn py_clear_fused_threshold() {
    clear_fused_threshold();
}

#[cfg(test)]
mod nested_row_tests {
    use super::*;

    #[test]
    fn two_by_two_matches_the_hand_product() {
        let product = multiply_rows(
            vec![vec![1.0, 2.0], vec![3.0, 4.0]],
            vec![vec![5.0, 6.0], vec![7.0, 8.0]],
            64,
        )
        .unwrap();
        assert_eq!(product, vec![vec![19.0, 22.0], vec![43.0, 50.0]]);
    }

    #[test]
    fn rectangular_rows_match_naive_for_both_leaves() {
        let a = vec![
            vec![1.0, 2.0, 3.0],
            vec![0.0, 1.0, 4.0],
            vec![5.0, 6.0, 0.0],
        ];
        let b = vec![
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
            vec![3.0, 0.0, 1.0],
        ];
        let expected = vec![
            vec![10.0, 4.0, 8.0],
            vec![12.0, 1.0, 6.0],
            vec![5.0, 16.0, 17.0],
        ];
        assert_eq!(multiply_rows(a.clone(), b.clone(), 64).unwrap(), expected);
        assert_eq!(multiply_rows(a, b, 1).unwrap(), expected);
    }

    #[test]
    fn f32_rows_match_the_hand_product() {
        let product = multiply_rows(
            vec![vec![1.0f32, 2.0], vec![3.0, 4.0]],
            vec![vec![5.0f32, 6.0], vec![7.0, 8.0]],
            1,
        )
        .unwrap();
        assert_eq!(product, vec![vec![19.0, 22.0], vec![43.0, 50.0]]);
    }

    #[test]
    fn batched_rows_broadcast_and_reject_a_length_mismatch() {
        let left = vec![
            vec![vec![1.0, 2.0], vec![3.0, 4.0]],
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        ];
        let right = vec![vec![vec![5.0, 6.0], vec![7.0, 8.0]]];
        let product = multiply_batch(left.clone(), right, 64).unwrap();
        assert_eq!(product[0], vec![vec![19.0, 22.0], vec![43.0, 50.0]]);
        assert_eq!(product[1], vec![vec![5.0, 6.0], vec![7.0, 8.0]]);

        let err = multiply_batch(
            left,
            vec![vec![vec![1.0]], vec![vec![1.0]], vec![vec![1.0]]],
            0,
        )
        .unwrap_err();
        assert_eq!(err, NestedMatrixError::BatchMismatch { left: 2, right: 3 });
    }

    #[test]
    fn fibonacci_power_matches_the_closed_entries() {
        let a = vec![vec![1.0, 1.0], vec![1.0, 0.0]];
        let fifth = power_rows(a, 5, 64).unwrap();
        assert_eq!(fifth, vec![vec![8.0, 5.0], vec![5.0, 3.0]]);
    }

    #[test]
    fn a_wide_matrix_cannot_be_raised() {
        let err = power_rows(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]], 2, 64).unwrap_err();
        assert_eq!(err, NestedMatrixError::NotSquare { rows: 2, cols: 3 });
    }

    #[test]
    fn trace_and_norm_read_nested_rows() {
        let wide = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        assert_eq!(trace_rows(wide).unwrap(), 6.0);
        let triple = vec![vec![3.0, -4.0]];
        assert_eq!(trace_rows(triple.clone()).unwrap(), 3.0);
        assert_eq!(norm_rows(triple).unwrap(), 5.0);
    }

    #[test]
    fn jagged_rows_and_incompatible_shapes_are_distinct_errors() {
        let jagged = multiply_rows(
            vec![vec![1.0, 2.0], vec![3.0]],
            vec![vec![1.0], vec![1.0]],
            64,
        )
        .unwrap_err();
        assert_eq!(
            jagged,
            NestedMatrixError::Jagged {
                label: "a",
                row: 1,
                expected: 2,
                actual: 1,
            }
        );

        let mismatch =
            multiply_rows(vec![vec![1.0, 2.0, 3.0]], vec![vec![1.0], vec![2.0]], 64).unwrap_err();
        assert_eq!(
            mismatch,
            NestedMatrixError::Incompatible {
                rows: 1,
                cols: 3,
                other_rows: 2,
                other_cols: 1,
            }
        );
    }
}
