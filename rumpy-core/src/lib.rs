//! Row-major [`f64`] matrices for rumpy.
//!
//! [`matmul`] multiplies with Strassen's algorithm on one thread. It pads to
//! the next power of two, then [`strassen_matmul`] recurses until the block
//! fits in `leaf_size` and finishes with [`blocked_matmul`]. A `leaf_size` of
//! zero skips Strassen and calls [`naive_matmul`]. Both leaves use
//! [`simd_matmul`] (`wide::f64x4`, four columns at a time) when the row is at
//! least four columns wide, and [`scalar_matmul`] otherwise.
//! [`matmul_parallel`] is the same product; it forks the seven quadrant
//! multiplies with rayon while the side is at least [`PARALLEL_CUTOFF`].
//! [`matpow`] raises a square matrix to a non-negative integer power by
//! exponentiation by squaring. [`matpow_parallel`] uses the parallel product.
//! [`trace`] sums the main diagonal. [`norm`] is the Frobenius norm.
//!
//! `cargo test` builds the `rlib` with the default features, so PyO3 is not
//! compiled and Python is not required. The `extension-module` feature turns
//! on PyO3's `extension-module` and exports `rumpy_core.matmul`,
//! `rumpy_core.matpow`, `rumpy_core.trace`, and `rumpy_core.norm` for maturin.

#![warn(missing_docs)]

mod error;
mod matrix;
pub mod naive;
mod pow;
pub mod strassen;

pub use error::Error;
pub use matrix::{norm, trace, Matrix};
pub use naive::{blocked_matmul, naive_matmul, scalar_matmul, simd_matmul};
pub use pow::{matpow, matpow_parallel};
pub use strassen::{strassen_matmul, strassen_matmul_parallel, PARALLEL_CUTOFF};

/// Product `a * b` by Strassen's algorithm.
///
/// `a` is `m×k` and `b` is `k×n`. The result is `m×n`.
///
/// # Padding
///
/// Strassen splits a square into four equal quadrants, so every recursive
/// step needs an even side. Repeating that split down to `1×1` needs a power
/// of two. This function accepts any compatible shapes and builds that square
/// before calling [`strassen_matmul`].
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
/// crop is the full product. A `2×3` times a `3×1` pads to `4×4` because `3`
/// rounds up to `4`, then the result is cropped to `2×1`. A `2×1000` times a
/// `1000×3` pads to `1024×1024`.
///
/// Two cases skip the pad and call [`naive_matmul`] on the original shapes:
///
/// - `leaf_size == 0`, which means "use the plain triple loop for everything"
/// - any of `m`, `k`, or `n` is zero. `next_power_of_two(0)` is `1`, so
///   padding an empty axis would invent a `1×1` factor.
///
/// # Leaf size
///
/// `leaf_size` is forwarded unchanged. `1` recurses until the quadrants are
/// `1×1`. `2` stops at `2×2`. A leaf greater than or equal to `s` multiplies
/// the padded squares with one [`blocked_matmul`] call.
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
pub fn matmul(a: &Matrix, b: &Matrix, leaf_size: usize) -> Result<Matrix, Error> {
    strassen::padded_matmul(a, b, leaf_size, false)
}

/// Parallel [`matmul`].
///
/// Padding, cropping, and the `leaf_size == 0` fast path match [`matmul`].
/// On the padded square the seven Strassen products run through
/// [`rayon::join`] while the side is at least [`PARALLEL_CUTOFF`]. Smaller
/// blocks stay on the thread that created them.
///
/// # Errors
///
/// Same as [`matmul`].
pub fn matmul_parallel(a: &Matrix, b: &Matrix, leaf_size: usize) -> Result<Matrix, Error> {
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
            other => Self::Other(other.to_string()),
        }
    }
}

/// An empty list is `0×0`. A list of empty rows is `rows×0`.
#[cfg(any(test, feature = "extension-module"))]
fn matrix_from_rows(
    label: &'static str,
    nested: Vec<Vec<f64>>,
) -> Result<Matrix, NestedMatrixError> {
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
    Matrix::from_vec(rows, cols, data).map_err(NestedMatrixError::from)
}

#[cfg(any(test, feature = "extension-module"))]
fn rows_from_matrix(matrix: &Matrix) -> Vec<Vec<f64>> {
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
fn multiply_rows(
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    leaf_size: usize,
) -> Result<Vec<Vec<f64>>, NestedMatrixError> {
    let a = matrix_from_rows("a", a)?;
    let b = matrix_from_rows("b", b)?;
    let product = matmul(&a, &b, leaf_size)?;
    Ok(rows_from_matrix(&product))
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
/// `matmul(a, b, leaf_size=64)` multiplies lists of rows and releases the
/// GIL around the Rust kernel. `matpow(a, n, leaf_size=64)` raises a square
/// matrix to a non-negative integer power. `trace` sums the main diagonal.
/// `norm` is the Frobenius norm.
#[cfg(feature = "extension-module")]
#[pymodule]
fn rumpy_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(py_matpow, m)?)?;
    m.add_function(wrap_pyfunction!(py_trace, m)?)?;
    m.add_function(wrap_pyfunction!(py_norm, m)?)?;
    Ok(())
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
