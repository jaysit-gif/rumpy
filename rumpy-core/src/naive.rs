//! Classical matrix product.
//!
//! [`naive_matmul`] is the `i, k, j` product. It uses [`simd_matmul`] when the
//! output row is at least four columns wide, and [`scalar_matmul`] for narrower
//! rows. [`blocked_matmul`] is the same product with loop tiling, and it is
//! the default leaf of Strassen's algorithm:
//! [`crate::strassen_matmul`] stops recursing at the leaf size and calls
//! [`blocked_matmul`] on that block. Tiles at least four columns wide use the
//! same four-wide kernel.

use wide::f64x4;

use crate::error::Error;
use crate::matrix::Matrix;

/// Columns handled together by [`simd_matmul`].
const SIMD_WIDTH: usize = 4;

/// Product `a * b`.
///
/// `a` is `m×k` and `b` is `k×n`. The result is `m×n`. The inner loop walks
/// `j`, which is contiguous for both `b` and the output in row-major storage.
/// `a[(i, k)]` is loaded once and reused across that row.
///
/// Rows with at least four columns go through [`simd_matmul`]. Narrower
/// products stay on [`scalar_matmul`].
///
/// # Errors
///
/// [`Error::DimensionMismatch`] when `a`'s column count differs from `b`'s
/// row count.
pub fn naive_matmul(a: &Matrix, b: &Matrix) -> Result<Matrix, Error> {
    let (m, k, n) = checked_shape(a, b)?;
    if n < SIMD_WIDTH {
        Ok(scalar_product(a, b, m, k, n))
    } else {
        Ok(simd_product(a, b, m, k, n))
    }
}

/// Product `a * b` with the plain scalar `i, k, j` triple loop.
///
/// This is the kernel [`naive_matmul`] uses when the output has fewer than
/// four columns. Each output element is `sum_k a[(i, k)] * b[(k, j)]`,
/// accumulated as `k` increases.
///
/// # Errors
///
/// [`Error::DimensionMismatch`] when `a`'s column count differs from `b`'s
/// row count.
pub fn scalar_matmul(a: &Matrix, b: &Matrix) -> Result<Matrix, Error> {
    let (m, k, n) = checked_shape(a, b)?;
    Ok(scalar_product(a, b, m, k, n))
}

/// Product `a * b` with [`f64x4`] along each output row.
///
/// The loops are `i`, then `k`, then `j` in groups of four. `a[(i, k)]` is
/// broadcast with [`f64x4::splat`]. Each group is loaded from `b`, multiplied,
/// and added into the running output group. Columns past the last multiple of
/// four use a scalar loop. A row shorter than four columns is entirely scalar.
///
/// The `k` order of each output element matches [`scalar_matmul`].
///
/// # Errors
///
/// [`Error::DimensionMismatch`] when `a`'s column count differs from `b`'s
/// row count.
pub fn simd_matmul(a: &Matrix, b: &Matrix) -> Result<Matrix, Error> {
    let (m, k, n) = checked_shape(a, b)?;
    Ok(simd_product(a, b, m, k, n))
}

/// Cache-blocked product `a * b`.
///
/// This is the default leaf for Strassen. A Strassen implementation should
/// stop recursing at its leaf size and call this function on that block.
/// Pass the leaf edge as `block_size`.
///
/// Tiles walk `i`, then `j`, then `k`, so one block of the output stays in
/// cache while the inner dimension advances. Inside a tile the loops are
/// still `i, k, j`, matching [`naive_matmul`]. A tile at least four columns
/// wide updates those columns with [`f64x4`]. A narrower tile stays scalar.
/// `block_size` does not have to divide the dimensions. The last tile on each
/// axis is shorter.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`] when the inner dimensions differ.
/// - [`Error::InvalidBlockSize`] when `block_size` is zero.
pub fn blocked_matmul(a: &Matrix, b: &Matrix, block_size: usize) -> Result<Matrix, Error> {
    if block_size == 0 {
        return Err(Error::InvalidBlockSize { block_size });
    }
    let (m, k, n) = checked_shape(a, b)?;
    let mut c = Matrix::zeros(m, n);
    for i0 in (0..m).step_by(block_size) {
        let i1 = (i0 + block_size).min(m);
        for j0 in (0..n).step_by(block_size) {
            let j1 = (j0 + block_size).min(n);
            for t0 in (0..k).step_by(block_size) {
                let t1 = (t0 + block_size).min(k);
                for i in i0..i1 {
                    for t in t0..t1 {
                        let a_it = a.get(i, t);
                        // A tile narrower than four columns takes the scalar
                        // path inside `scale_add_row`.
                        scale_add_row(a_it, &b.row(t)[j0..j1], &mut c.row_mut(i)[j0..j1]);
                    }
                }
            }
        }
    }
    Ok(c)
}

fn checked_shape(a: &Matrix, b: &Matrix) -> Result<(usize, usize, usize), Error> {
    let (rows, cols) = a.shape();
    let (other_rows, other_cols) = b.shape();
    if cols != other_rows {
        return Err(Error::DimensionMismatch {
            rows,
            cols,
            other_rows,
            other_cols,
        });
    }
    Ok((rows, cols, other_cols))
}

fn scalar_product(a: &Matrix, b: &Matrix, m: usize, k: usize, n: usize) -> Matrix {
    let mut c = Matrix::zeros(m, n);
    for i in 0..m {
        for t in 0..k {
            let a_it = a.get(i, t);
            for j in 0..n {
                c.set(i, j, c.get(i, j) + a_it * b.get(t, j));
            }
        }
    }
    c
}

fn simd_product(a: &Matrix, b: &Matrix, m: usize, k: usize, n: usize) -> Matrix {
    let mut c = Matrix::zeros(m, n);
    for i in 0..m {
        for t in 0..k {
            let a_it = a.get(i, t);
            scale_add_row(a_it, b.row(t), c.row_mut(i));
        }
    }
    c
}

/// Adds `scale * source` into `dest`.
///
/// `source` and `dest` are the same row span of `b` and the output. Groups of
/// four use [`f64x4`]. A span shorter than four, and any trailing columns, use
/// a scalar loop.
fn scale_add_row(scale: f64, source: &[f64], dest: &mut [f64]) {
    debug_assert_eq!(source.len(), dest.len());
    if dest.len() < SIMD_WIDTH {
        scale_add_scalar(scale, source, dest);
        return;
    }

    let scale_vec = f64x4::splat(scale);
    let mut source_chunks = source.chunks_exact(SIMD_WIDTH);
    let mut dest_chunks = dest.chunks_exact_mut(SIMD_WIDTH);
    for (src, dst) in source_chunks.by_ref().zip(dest_chunks.by_ref()) {
        let b_vec = f64x4::new([src[0], src[1], src[2], src[3]]);
        let sum = f64x4::new([dst[0], dst[1], dst[2], dst[3]]) + scale_vec * b_vec;
        dst.copy_from_slice(&sum.to_array());
    }
    scale_add_scalar(
        scale,
        source_chunks.remainder(),
        dest_chunks.into_remainder(),
    );
}

fn scale_add_scalar(scale: f64, source: &[f64], dest: &mut [f64]) {
    for (dst, src) in dest.iter_mut().zip(source) {
        *dst += scale * src;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize, values: &[f64]) -> Matrix {
        Matrix::from_vec(rows, cols, values.to_vec()).unwrap()
    }

    /// Independent `i, j, k` product. Deliberately not the `i, k, j` kernel.
    fn reference(a: &Matrix, b: &Matrix) -> Matrix {
        let (m, k) = a.shape();
        let n = b.shape().1;
        let mut c = Matrix::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for t in 0..k {
                    acc += a.get(i, t) * b.get(t, j);
                }
                c.set(i, j, acc);
            }
        }
        c
    }

    #[test]
    fn two_by_two_matches_the_hand_product() {
        // |1 2|   |5 6|   |19 22|
        // |3 4| * |7 8| = |43 50|
        let a = matrix(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = matrix(2, 2, &[5.0, 6.0, 7.0, 8.0]);
        let expected = matrix(2, 2, &[19.0, 22.0, 43.0, 50.0]);
        assert_eq!(naive_matmul(&a, &b).unwrap(), expected);
        assert_eq!(blocked_matmul(&a, &b, 1).unwrap(), expected);
        assert_eq!(blocked_matmul(&a, &b, 2).unwrap(), expected);
    }

    #[test]
    fn three_by_three_matches_the_hand_product() {
        // |1 2 3|   |1 2 1|   |10  4  8|
        // |0 1 4| * |0 1 2| = |12  1  6|
        // |5 6 0|   |3 0 1|   | 5 16 17|
        let a = matrix(3, 3, &[1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0]);
        let b = matrix(3, 3, &[1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0]);
        let expected = matrix(3, 3, &[10.0, 4.0, 8.0, 12.0, 1.0, 6.0, 5.0, 16.0, 17.0]);
        assert_eq!(naive_matmul(&a, &b).unwrap(), expected);
        // Block size 2 does not divide 3, so the edge tile is partial.
        assert_eq!(blocked_matmul(&a, &b, 2).unwrap(), expected);
        assert_eq!(blocked_matmul(&a, &b, 3).unwrap(), expected);
    }

    #[test]
    fn both_kernels_match_an_independent_reference() {
        let shapes = [(1, 1, 1), (2, 3, 4), (3, 1, 5), (4, 4, 4), (5, 2, 3)];
        let blocks = [1usize, 2, 3, 8];
        for (m, k, n) in shapes {
            let a = Matrix::from_vec(
                m,
                k,
                (0..m * k).map(|i| ((i as i32) % 5 - 2) as f64).collect(),
            )
            .unwrap();
            let b = Matrix::from_vec(
                k,
                n,
                (0..k * n)
                    .map(|i| ((i as i32 + 3) % 5 - 1) as f64)
                    .collect(),
            )
            .unwrap();
            let expected = reference(&a, &b);
            assert_eq!(naive_matmul(&a, &b).unwrap(), expected, "{m}×{k}×{n}");
            for block in blocks {
                assert_eq!(
                    blocked_matmul(&a, &b, block).unwrap(),
                    expected,
                    "{m}×{k}×{n} block {block}"
                );
            }
        }

        let empty = Matrix::zeros(0, 2);
        let right = Matrix::zeros(2, 3);
        let product = naive_matmul(&empty, &right).unwrap();
        assert_eq!(product.shape(), (0, 3));
        assert_eq!(blocked_matmul(&empty, &right, 4).unwrap().shape(), (0, 3));
    }

    #[test]
    fn rejects_incompatible_shapes_and_a_zero_block() {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(4, 2);
        let expected = Error::DimensionMismatch {
            rows: 2,
            cols: 3,
            other_rows: 4,
            other_cols: 2,
        };
        assert_eq!(naive_matmul(&a, &b).unwrap_err(), expected);
        assert_eq!(blocked_matmul(&a, &b, 2).unwrap_err(), expected);
        assert_eq!(
            blocked_matmul(&a, &a, 0).unwrap_err(),
            Error::InvalidBlockSize { block_size: 0 }
        );
    }

    fn filled(rows: usize, cols: usize, salt: i32) -> Matrix {
        Matrix::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| ((i as i32 * 3 + salt) % 11 - 5) as f64)
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn simd_matches_scalar_for_aligned_and_ragged_sizes() {
        // `(m, k, n)`. 4×4 and 8×8 fill whole `f64x4` groups. 5×7 and 13×11
        // leave a scalar tail. The last shape is narrower than one group, so
        // `simd_matmul` takes its scalar remainder path.
        let shapes = [
            (4, 4, 4),
            (8, 8, 8),
            (5, 7, 7),
            (5, 7, 11),
            (13, 11, 11),
            (13, 11, 7),
            (3, 5, 2),
        ];
        let blocks = [1usize, 3, 4, 5, 8];
        for (m, k, n) in shapes {
            let a = filled(m, k, 1);
            let b = filled(k, n, 4);
            let expected = scalar_matmul(&a, &b).unwrap();
            assert_eq!(simd_matmul(&a, &b).unwrap(), expected, "simd {m}×{k}×{n}");
            assert_eq!(naive_matmul(&a, &b).unwrap(), expected, "naive {m}×{k}×{n}");
            for block in blocks {
                assert_eq!(
                    blocked_matmul(&a, &b, block).unwrap(),
                    expected,
                    "blocked {m}×{k}×{n} block {block}"
                );
            }
        }
    }
}
