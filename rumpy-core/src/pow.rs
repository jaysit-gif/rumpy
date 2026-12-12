//! Integer matrix powers.
//!
//! [`matpow`] computes `a` to a non-negative integer power by exponentiation
//! by squaring. Each product goes through [`crate::matmul`], so padding,
//! `leaf_size`, and the SIMD leaf match ordinary multiplication.
//! [`matpow_parallel`] is the same recurrence with [`crate::matmul_parallel`].

use crate::dispatch::{matmul_with_force, Force};
use crate::error::Error;
use crate::matrix::Matrix;
use crate::{matmul, matmul_parallel};

/// `a` raised to `exponent`.
///
/// `a` is `n×n`. `exponent == 0` returns the `n×n` identity. `exponent == 1`
/// returns a copy of `a`. Larger exponents use exponentiation by squaring, so
/// the number of products is proportional to the number of bits in
/// `exponent`. Every product uses [`matmul`] with `leaf_size`.
///
/// # Errors
///
/// - [`Error::NotSquare`] when `a` is not square, including `exponent == 0`.
/// - Any error [`matmul`] returns while forming a product.
///
/// # Examples
///
/// ```
/// use rumpy_core::{matpow, Matrix};
///
/// let a = Matrix::from_vec(2, 2, vec![1.0, 1.0, 1.0, 0.0])?;
/// let a5 = matpow(&a, 5, 64)?;
/// assert_eq!(a5.get(0, 0), 8.0);
/// assert_eq!(a5.get(0, 1), 5.0);
/// assert_eq!(a5.get(1, 0), 5.0);
/// assert_eq!(a5.get(1, 1), 3.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn matpow(a: &Matrix, exponent: u64, leaf_size: usize) -> Result<Matrix, Error> {
    power(a, exponent, leaf_size, false)
}

/// Parallel [`matpow`].
///
/// The sequence of squares and products matches [`matpow`]. Each product uses
/// [`matmul_parallel`].
///
/// # Errors
///
/// Same as [`matpow`].
pub fn matpow_parallel(a: &Matrix, exponent: u64, leaf_size: usize) -> Result<Matrix, Error> {
    power(a, exponent, leaf_size, true)
}

/// [`matpow`] using [`matmul_with_force`] for every product.
///
/// The side does not change, so [`Force::Auto`] picks one path for the whole
/// power. An explicit `leaf_size` stays on [`matpow`].
///
/// # Errors
///
/// Same as [`matpow`].
pub fn matpow_with_force(a: &Matrix, exponent: u64, mode: Force) -> Result<Matrix, Error> {
    power_by(a, exponent, |left, right| {
        matmul_with_force(left, right, mode)
    })
}

fn power(a: &Matrix, exponent: u64, leaf_size: usize, parallel: bool) -> Result<Matrix, Error> {
    let multiply: fn(&Matrix, &Matrix, usize) -> Result<Matrix, Error> =
        if parallel { matmul_parallel } else { matmul };
    power_by(a, exponent, |left, right| multiply(left, right, leaf_size))
}

fn power_by(
    a: &Matrix,
    exponent: u64,
    mut multiply: impl FnMut(&Matrix, &Matrix) -> Result<Matrix, Error>,
) -> Result<Matrix, Error> {
    let (rows, cols) = a.shape();
    if rows != cols {
        return Err(Error::NotSquare { rows, cols });
    }
    if exponent == 0 {
        return Ok(identity(rows));
    }

    // The highest set bit contributes one copy of `a`. Each lower bit squares
    // the running power and, when that bit is set, multiplies by `a` again.
    let highest_bit = u64::BITS - 1 - exponent.leading_zeros();
    let mut result = a.clone();
    for shift in (0..highest_bit).rev() {
        result = multiply(&result, &result)?;
        if (exponent >> shift) & 1 == 1 {
            result = multiply(&result, a)?;
        }
    }
    Ok(result)
}

fn identity(side: usize) -> Matrix {
    let mut matrix = Matrix::<f64>::zeros(side, side);
    for index in 0..side {
        matrix.set(index, index, 1.0);
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::naive_matmul;

    fn repeated(a: &Matrix, exponent: u64) -> Matrix {
        let (side, _) = a.shape();
        if exponent == 0 {
            return identity(side);
        }
        let mut acc = a.clone();
        for _ in 1..exponent {
            acc = naive_matmul(&acc, a).unwrap();
        }
        acc
    }

    #[test]
    fn powers_match_repeated_naive_products() {
        let samples = [
            Matrix::from_vec(1, 1, vec![2.0]).unwrap(),
            Matrix::from_vec(2, 2, vec![1.0, 1.0, 1.0, 0.0]).unwrap(),
            Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0]).unwrap(),
        ];
        for matrix in samples {
            for exponent in [0, 1, 2, 3, 5, 6, 8] {
                let expected = repeated(&matrix, exponent);
                for leaf in [0, 1, 64] {
                    let got = matpow(&matrix, exponent, leaf).unwrap();
                    assert_eq!(got, expected, "leaf {leaf} exponent {exponent}");
                    let parallel = matpow_parallel(&matrix, exponent, leaf).unwrap();
                    assert_eq!(
                        parallel, expected,
                        "parallel leaf {leaf} exponent {exponent}"
                    );
                }
            }
        }
    }

    #[test]
    fn zero_by_zero_powers_stay_empty() {
        let empty = Matrix::<f64>::zeros(0, 0);
        for exponent in [0, 1, 4] {
            let got = matpow(&empty, exponent, 0).unwrap();
            assert_eq!(got.shape(), (0, 0));
            assert_eq!(got, empty);
        }
    }

    #[test]
    fn a_non_square_matrix_is_rejected_for_every_exponent() {
        let wide = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        for exponent in [0, 1, 2] {
            let err = matpow(&wide, exponent, 64).unwrap_err();
            assert_eq!(err, Error::NotSquare { rows: 2, cols: 3 });
        }
    }

    #[test]
    fn exponent_one_is_a_copy() {
        let matrix = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let got = matpow(&matrix, 1, 0).unwrap();
        assert_eq!(got, matrix);
    }
}
