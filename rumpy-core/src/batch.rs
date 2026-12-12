//! Batched matrix products.
//!
//! Each pair goes through [`crate::matmul`], so padding, `leaf_size`, and the
//! SIMD leaf match a single product. The batch loop stays in Rust.

use crate::dispatch::{matmul_with_force, Force};
use crate::error::Error;
use crate::matmul;
use crate::matrix::Matrix;
use crate::scalar::Scalar;

/// Product of two batches of matrices.
///
/// `left[i]` is `m×k` and `right[i]` is `k×n`. The result at `i` is `m×n`.
/// Equal lengths multiply pair with pair. A batch of length 1 is reused for
/// every matrix on the other side, including when that side is empty: the
/// result is then empty. Two empty batches return an empty result.
///
/// # Errors
///
/// - [`Error::BatchMismatch`] when the lengths differ and neither length is 1.
/// - Any error [`crate::matmul`] returns for a pair. A later pair is not
///   started after an earlier pair fails.
///
/// # Examples
///
/// ```
/// use rumpy_core::{matmul_batch, Matrix};
///
/// let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
/// let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
/// let batch = matmul_batch(&[a], &[b.clone(), b], 64)?;
/// assert_eq!(batch.len(), 2);
/// assert_eq!(batch[0].get(0, 0), 19.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn matmul_batch<T: Scalar>(
    left: &[Matrix<T>],
    right: &[Matrix<T>],
    leaf_size: usize,
) -> Result<Vec<Matrix<T>>, Error> {
    let count = batch_count(left.len(), right.len())?;
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let a = if left.len() == 1 {
            &left[0]
        } else {
            &left[index]
        };
        let b = if right.len() == 1 {
            &right[0]
        } else {
            &right[index]
        };
        out.push(matmul(a, b, leaf_size)?);
    }
    Ok(out)
}

/// [`matmul_batch`] using [`matmul_with_force`] for each pair.
///
/// The same [`Force`] is applied to every pair. [`Force::Auto`] still looks
/// at that pair's longest side, so a batch can mix a fused square with a
/// classical one. An explicit `leaf_size` stays on [`matmul_batch`].
///
/// # Errors
///
/// Same as [`matmul_batch`].
pub fn matmul_batch_with_force<T: Scalar>(
    left: &[Matrix<T>],
    right: &[Matrix<T>],
    mode: Force,
) -> Result<Vec<Matrix<T>>, Error> {
    let count = batch_count(left.len(), right.len())?;
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let a = if left.len() == 1 {
            &left[0]
        } else {
            &left[index]
        };
        let b = if right.len() == 1 {
            &right[0]
        } else {
            &right[index]
        };
        out.push(matmul_with_force(a, b, mode)?);
    }
    Ok(out)
}

/// Shared length after broadcasting a batch of length 1.
///
/// `(0, 0)`, `(0, 1)`, and `(1, 0)` all produce an empty result. `(0, 2)` does
/// not: an empty batch only broadcasts against length 0 or 1.
fn batch_count(left: usize, right: usize) -> Result<usize, Error> {
    if left == right || right == 1 {
        return Ok(left);
    }
    if left == 1 {
        return Ok(right);
    }
    Err(Error::BatchMismatch { left, right })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(values: [f64; 4]) -> Matrix {
        Matrix::from_vec(2, 2, values.to_vec()).unwrap()
    }

    #[test]
    fn equal_lengths_and_unit_batches_match_single_products() {
        let left = square([1.0, 2.0, 3.0, 4.0]);
        let other = square([1.0, 0.0, 0.0, 1.0]);
        let right = square([5.0, 6.0, 7.0, 8.0]);
        let pairs = matmul_batch(
            &[left.clone(), other.clone()],
            &[right.clone(), right.clone()],
            64,
        )
        .unwrap();
        assert_eq!(pairs[0], matmul(&left, &right, 64).unwrap());
        assert_eq!(pairs[1], matmul(&other, &right, 64).unwrap());

        let rights = [right.clone(), right.clone()];
        let broadcast = matmul_batch(std::slice::from_ref(&left), &rights, 1).unwrap();
        assert_eq!(broadcast.len(), 2);
        assert_eq!(broadcast[0], matmul(&left, &right, 1).unwrap());
        assert_eq!(broadcast[1], broadcast[0]);

        let lefts = [left.clone(), left.clone()];
        let left_broadcast = matmul_batch(&lefts, std::slice::from_ref(&right), 0).unwrap();
        assert_eq!(left_broadcast[0], matmul(&left, &right, 0).unwrap());
    }

    #[test]
    fn mismatched_and_empty_batches() {
        let matrix = square([1.0, 0.0, 0.0, 1.0]);
        let err = matmul_batch(
            &[matrix.clone(), matrix.clone()],
            &[matrix.clone(), matrix.clone(), matrix.clone()],
            0,
        )
        .unwrap_err();
        assert_eq!(err, Error::BatchMismatch { left: 2, right: 3 });

        let empty: Vec<Matrix> = Vec::new();
        assert!(matmul_batch(&empty, &empty, 64).unwrap().is_empty());
        assert!(matmul_batch(&empty, std::slice::from_ref(&matrix), 64)
            .unwrap()
            .is_empty());
        assert!(matmul_batch(std::slice::from_ref(&matrix), &empty, 64)
            .unwrap()
            .is_empty());
        assert_eq!(
            matmul_batch(&[matrix.clone(), matrix.clone()], &empty, 64).unwrap_err(),
            Error::BatchMismatch { left: 2, right: 0 }
        );
    }

    #[test]
    fn f32_batch_matches_the_hand_product() {
        let left = Matrix::<f32>::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Matrix::<f32>::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let rights = [right.clone(), right.clone()];
        let got = matmul_batch(std::slice::from_ref(&left), &rights, 1).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].get(0, 0), 19.0);
        assert_eq!(got[0].get(1, 1), 50.0);
        assert_eq!(got[0], matmul(&left, &right, 1).unwrap());
        assert_eq!(got[1], got[0]);
    }

    #[test]
    fn a_pair_with_incompatible_shapes_reports_dimension_mismatch() {
        let left = Matrix::from_vec(2, 2, vec![1.0; 4]).unwrap();
        let right = Matrix::from_vec(3, 1, vec![1.0; 3]).unwrap();
        let err = matmul_batch(&[left], &[right], 0).unwrap_err();
        assert_eq!(
            err,
            Error::DimensionMismatch {
                rows: 2,
                cols: 2,
                other_rows: 3,
                other_cols: 1,
            }
        );
    }
}
