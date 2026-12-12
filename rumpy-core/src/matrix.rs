//! Dense row-major matrix.
//!
//! Element `(row, col)` is stored at index `row * cols + col`. The buffer
//! length is always `rows * cols`. Fields stay private so callers cannot
//! break that length. The default element type is [`f64`]. [`f32`] uses the
//! same layout.

use crate::error::Error;
use crate::scalar::Scalar;
use std::fmt;

/// Dense matrix of [`Scalar`] values in row-major order.
///
/// The default scalar is [`f64`], so existing `Matrix` signatures stay
/// `Matrix<f64>`. [`f32`] selects the single-precision kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<T: Scalar = f64> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: Scalar> Matrix<T> {
    /// `rows × cols` matrix filled with [`Scalar::ZERO`].
    ///
    /// # Panics
    ///
    /// Panics if `rows * cols` overflows `usize`. [`Matrix::from_vec`] returns
    /// [`Error::DimensionOverflow`] for the same condition instead of panicking.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let len = rows.checked_mul(cols).unwrap_or_else(|| {
            panic!("dimensions {rows}×{cols} do not fit in memory");
        });
        Self {
            rows,
            cols,
            data: vec![T::ZERO; len],
        }
    }

    /// Builds a matrix from a row-major buffer.
    ///
    /// # Errors
    ///
    /// - [`Error::DimensionOverflow`] if `rows * cols` overflows `usize`.
    /// - [`Error::InvalidData`] if `data.len()` is not `rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self, Error> {
        let Some(expected) = rows.checked_mul(cols) else {
            return Err(Error::DimensionOverflow { rows, cols });
        };
        if data.len() != expected {
            return Err(Error::InvalidData {
                rows,
                cols,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// `(rows, cols)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Both dimensions are non-zero powers of two.
    ///
    /// Strassen's quadrant split needs this. `0` is not a power of two, and
    /// `1` is (`2^0`).
    #[inline]
    pub fn is_power_of_two_dims(&self) -> bool {
        self.rows.is_power_of_two() && self.cols.is_power_of_two()
    }

    /// Value at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if the index is outside the shape. In debug builds the
    /// row-major helper checks the index before the buffer is touched.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> T {
        self.data[self.offset(row, col)]
    }

    /// Writes `value` at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if the index is outside the shape.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: T) {
        let offset = self.offset(row, col);
        self.data[offset] = value;
    }

    /// Full row-major buffer, length `rows * cols`.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable row-major buffer, length `rows * cols`.
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Borrows row `row` as a contiguous slice of length `cols`.
    ///
    /// # Panics
    ///
    /// Panics if `row` is outside the matrix. Debug builds check the row
    /// before the slice is formed.
    #[inline]
    pub(crate) fn row(&self, row: usize) -> &[T] {
        debug_assert!(
            row < self.rows,
            "row {row} out of bounds for a {}×{} matrix",
            self.rows,
            self.cols,
        );
        let start = row * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Borrows row `row` mutably as a contiguous slice of length `cols`.
    ///
    /// # Panics
    ///
    /// Panics if `row` is outside the matrix. Debug builds check the row
    /// before the slice is formed.
    #[inline]
    pub(crate) fn row_mut(&mut self, row: usize) -> &mut [T] {
        debug_assert!(
            row < self.rows,
            "row {row} out of bounds for a {}×{} matrix",
            self.rows,
            self.cols,
        );
        let start = row * self.cols;
        let cols = self.cols;
        &mut self.data[start..start + cols]
    }

    /// Element-wise sum.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionMismatch`] when the shapes differ.
    pub fn add(&self, other: &Self) -> Result<Self, Error> {
        self.elementwise(other, |left, right| left + right)
    }

    /// Element-wise difference, `self - other`.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionMismatch`] when the shapes differ.
    pub fn sub(&self, other: &Self) -> Result<Self, Error> {
        self.elementwise(other, |left, right| left - right)
    }

    /// Splits an even square into `(A11, A12, A21, A22)`.
    ///
    /// `A11` is the top-left quadrant. Each piece is `(n/2)×(n/2)`.
    ///
    /// # Panics
    ///
    /// Panics unless the matrix is a non-empty square with an even side.
    /// [`crate::matmul`] pads to a power of two before Strassen splits.
    pub fn split_quadrants(&self) -> (Self, Self, Self, Self) {
        assert!(
            self.rows == self.cols && self.rows > 0 && self.rows % 2 == 0,
            "split_quadrants requires a non-empty even square, got {}×{}",
            self.rows,
            self.cols,
        );
        let half = self.rows / 2;
        let mut top_left = Self::zeros(half, half);
        let mut top_right = Self::zeros(half, half);
        let mut bottom_left = Self::zeros(half, half);
        let mut bottom_right = Self::zeros(half, half);
        for row in 0..half {
            for col in 0..half {
                top_left.set(row, col, self.get(row, col));
                top_right.set(row, col, self.get(row, col + half));
                bottom_left.set(row, col, self.get(row + half, col));
                bottom_right.set(row, col, self.get(row + half, col + half));
            }
        }
        (top_left, top_right, bottom_left, bottom_right)
    }

    /// Builds a matrix from four equal blocks `(C11, C12, C21, C22)`.
    ///
    /// The result has twice as many rows and twice as many columns as one
    /// block. `C11` is the top-left block.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionMismatch`] when the four blocks do not share a shape.
    pub fn combine_quadrants(
        top_left: &Self,
        top_right: &Self,
        bottom_left: &Self,
        bottom_right: &Self,
    ) -> Result<Self, Error> {
        let shape = top_left.shape();
        for block in [top_right, bottom_left, bottom_right] {
            if block.shape() != shape {
                return Err(Error::DimensionMismatch {
                    rows: shape.0,
                    cols: shape.1,
                    other_rows: block.rows,
                    other_cols: block.cols,
                });
            }
        }
        let (half_rows, half_cols) = shape;
        let mut out = Self::zeros(half_rows * 2, half_cols * 2);
        for row in 0..half_rows {
            for col in 0..half_cols {
                out.set(row, col, top_left.get(row, col));
                out.set(row, col + half_cols, top_right.get(row, col));
                out.set(row + half_rows, col, bottom_left.get(row, col));
                out.set(row + half_rows, col + half_cols, bottom_right.get(row, col));
            }
        }
        Ok(out)
    }

    fn elementwise(&self, other: &Self, op: impl Fn(T, T) -> T) -> Result<Self, Error> {
        if self.shape() != other.shape() {
            let (other_rows, other_cols) = other.shape();
            return Err(Error::DimensionMismatch {
                rows: self.rows,
                cols: self.cols,
                other_rows,
                other_cols,
            });
        }
        let mut out = Self::zeros(self.rows, self.cols);
        for row in 0..self.rows {
            for col in 0..self.cols {
                out.set(row, col, op(self.get(row, col), other.get(row, col)));
            }
        }
        Ok(out)
    }

    /// Returns a new matrix with rows and columns swapped.
    ///
    /// The result is also row-major: output `(col, row)` is input `(row, col)`.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut data = vec![T::ZERO; self.data.len()];
        for row in 0..self.rows {
            for col in 0..self.cols {
                data[col * self.rows + row] = self.data[self.offset(row, col)];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    /// Row-major index of `(row, col)`.
    ///
    /// `debug_assert` fires in debug builds when the index is outside the
    /// shape. Release builds still panic, because the buffer index is
    /// bounds-checked.
    #[inline]
    fn offset(&self, row: usize, col: usize) -> usize {
        debug_assert!(
            row < self.rows && col < self.cols,
            "index ({row}, {col}) out of bounds for a {}×{} matrix",
            self.rows,
            self.cols,
        );
        row * self.cols + col
    }
}

/// Sum of the main diagonal.
///
/// For an `m×n` matrix the sum is `a[i, i]` for `i` in `0..min(m, n)`. A
/// matrix with a zero side has trace `0.0`.
///
/// # Examples
///
/// ```
/// use rumpy_core::{trace, Matrix};
///
/// let matrix = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// assert_eq!(trace(&matrix), 6.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn trace(matrix: &Matrix) -> f64 {
    let diagonal = matrix.rows.min(matrix.cols);
    let mut sum = 0.0;
    for index in 0..diagonal {
        sum += matrix.data[index * matrix.cols + index];
    }
    sum
}

/// Frobenius norm, the square root of the sum of squares of every entry.
///
/// Entries are accumulated with a scaled sum of squares, so a matrix whose
/// entries are large stays finite when the mathematical norm is finite. An
/// empty matrix has norm `0.0`. A `NaN` entry makes the norm `NaN`. An
/// infinite entry makes the norm infinite when no entry is `NaN`.
///
/// # Examples
///
/// ```
/// use rumpy_core::{norm, Matrix};
///
/// let matrix = Matrix::from_vec(1, 2, vec![3.0, 4.0])?;
/// assert_eq!(norm(&matrix), 5.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn norm(matrix: &Matrix) -> f64 {
    let mut scale = 0.0;
    let mut sum_squares = 0.0;
    let mut seen_infinity = false;
    for &value in &matrix.data {
        if value.is_nan() {
            return f64::NAN;
        }
        if value == 0.0 {
            continue;
        }
        let magnitude = value.abs();
        if magnitude.is_infinite() {
            seen_infinity = true;
            continue;
        }
        if scale < magnitude {
            let ratio = scale / magnitude;
            sum_squares = 1.0 + sum_squares * ratio * ratio;
            scale = magnitude;
        } else {
            let ratio = magnitude / scale;
            sum_squares += ratio * ratio;
        }
    }
    if seen_infinity {
        return f64::INFINITY;
    }
    scale * sum_squares.sqrt()
}

impl<T: Scalar> fmt::Display for Matrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}×{}", self.rows, self.cols)?;
        for row in 0..self.rows {
            write!(f, "[")?;
            for col in 0..self.cols {
                if col > 0 {
                    write!(f, " ")?;
                }
                write!(f, "{}", self.get(row, col))?;
            }
            write!(f, "]")?;
            if row + 1 != self.rows {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_and_from_vec_agree_on_shape_and_row_major_order() {
        let zeros = Matrix::<f64>::zeros(2, 3);
        assert_eq!(zeros.shape(), (2, 3));
        assert_eq!(zeros.get(0, 0), 0.0);
        assert_eq!(zeros.get(1, 2), 0.0);

        let mut matrix = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(matrix.shape(), (2, 3));
        // Row 1 starts at index 3: [4, 5, 6].
        assert_eq!(matrix.get(1, 0), 4.0);
        assert_eq!(matrix.get(1, 2), 6.0);
        matrix.set(0, 2, 9.5);
        assert_eq!(matrix.get(0, 2), 9.5);
        assert_eq!(matrix.get(0, 1), 2.0);
    }

    #[test]
    fn from_vec_rejects_a_buffer_whose_length_does_not_match() {
        let err = Matrix::from_vec(2, 2, vec![1.0, 2.0]).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidData {
                rows: 2,
                cols: 2,
                expected: 4,
                actual: 2,
            }
        );

        let dim = 1usize << (usize::BITS / 2);
        assert!(matches!(
            Matrix::from_vec(dim, dim, Vec::<f64>::new()),
            Err(Error::DimensionOverflow { rows, cols }) if rows == dim && cols == dim
        ));
    }

    #[test]
    fn power_of_two_transpose_and_display() {
        let square = Matrix::from_vec(2, 4, vec![1.0; 8]).unwrap();
        assert!(square.is_power_of_two_dims());

        let rectangular = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert!(!rectangular.is_power_of_two_dims());
        assert!(!Matrix::<f64>::zeros(0, 4).is_power_of_two_dims());
        assert!(Matrix::<f64>::zeros(1, 1).is_power_of_two_dims());

        let transposed = rectangular.transpose();
        assert_eq!(transposed.shape(), (3, 2));
        assert_eq!(transposed.get(0, 0), 1.0);
        assert_eq!(transposed.get(0, 1), 4.0);
        assert_eq!(transposed.get(2, 0), 3.0);
        assert_eq!(transposed.get(2, 1), 6.0);
        assert_eq!(transposed.transpose(), rectangular);

        assert_eq!(rectangular.to_string(), "2×3\n[1 2 3]\n[4 5 6]");
        assert_eq!(Matrix::<f64>::zeros(0, 3).to_string(), "0×3\n");
    }

    #[test]
    fn add_sub_and_quadrant_roundtrip() {
        let left = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Matrix::from_vec(2, 2, vec![5.0, -1.0, 0.0, 4.0]).unwrap();
        assert_eq!(
            left.add(&right).unwrap(),
            Matrix::from_vec(2, 2, vec![6.0, 1.0, 3.0, 8.0]).unwrap()
        );
        assert_eq!(
            left.sub(&right).unwrap(),
            Matrix::from_vec(2, 2, vec![-4.0, 3.0, 3.0, 0.0]).unwrap()
        );
        assert!(matches!(
            left.add(&Matrix::<f64>::zeros(2, 1)),
            Err(Error::DimensionMismatch { .. })
        ));

        let square = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let (a11, a12, a21, a22) = square.split_quadrants();
        assert_eq!(a11.get(0, 0), 1.0);
        assert_eq!(a12.get(0, 0), 2.0);
        assert_eq!(a21.get(0, 0), 3.0);
        assert_eq!(a22.get(0, 0), 4.0);
        let restored = Matrix::combine_quadrants(&a11, &a12, &a21, &a22).unwrap();
        assert_eq!(restored, square);
    }

    #[test]
    fn trace_sums_the_overlapping_diagonal() {
        let square = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(trace(&square), 5.0);

        let wide = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(trace(&wide), 6.0);
        assert_eq!(trace(&wide.transpose()), 6.0);

        assert_eq!(trace(&Matrix::<f64>::zeros(0, 4)), 0.0);
        assert_eq!(trace(&Matrix::<f64>::zeros(3, 0)), 0.0);

        let off_diagonal_nan = Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 4.0, 2.0]).unwrap();
        assert_eq!(trace(&off_diagonal_nan), 3.0);
        let diagonal_nan = Matrix::from_vec(2, 2, vec![f64::NAN, 0.0, 0.0, 1.0]).unwrap();
        assert!(trace(&diagonal_nan).is_nan());
    }

    #[test]
    fn frobenius_norm_matches_the_square_root_of_the_sum_of_squares() {
        let triple = Matrix::from_vec(1, 2, vec![3.0, -4.0]).unwrap();
        assert_eq!(norm(&triple), 5.0);
        assert_eq!(norm(&Matrix::<f64>::zeros(0, 0)), 0.0);
        assert_eq!(norm(&Matrix::<f64>::zeros(2, 3)), 0.0);

        let identity = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(norm(&identity), 2.0_f64.sqrt());

        let huge = Matrix::from_vec(1, 2, vec![1e200, 1e200]).unwrap();
        assert_eq!(norm(&huge), 1e200 * 2.0_f64.sqrt());

        assert!(norm(&Matrix::from_vec(1, 1, vec![f64::NAN]).unwrap()).is_nan());
        assert_eq!(
            norm(&Matrix::from_vec(1, 2, vec![1.0, f64::INFINITY]).unwrap()),
            f64::INFINITY
        );
        assert!(norm(&Matrix::from_vec(1, 2, vec![f64::INFINITY, f64::NAN]).unwrap()).is_nan());
    }
}
