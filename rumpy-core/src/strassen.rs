//! Strassen matrix product.
//!
//! [`strassen_matmul`] multiplies two equal squares on one thread. It splits
//! each matrix into four quadrants, forms the seven classical products, and
//! recurses until the side fits in `leaf_size`. [`strassen_matmul_parallel`]
//! is the same recurrence, but the seven products are independent, so sides
//! of at least [`PARALLEL_CUTOFF`] evaluate them with [`rayon::join`].
//! [`crate::matmul`] and [`crate::matmul_parallel`] pad non-square and
//! non-power-of-two shapes, then crop the result.

use crate::error::Error;
use crate::matrix::Matrix;
use crate::naive::{blocked_matmul, naive_matmul};

/// Smallest side at which [`strassen_matmul_parallel`] forks the seven products.
///
/// Each recursive call halves the side, so a `1024` product forks at `1024`,
/// `512`, and `256`, then stays on the calling thread. Below this size a
/// [`rayon::join`] costs more than the quadrant products it would overlap.
pub const PARALLEL_CUTOFF: usize = 256;

/// Square product `a * b` by Strassen's algorithm.
///
/// Both matrices are `n×n`. The seven recursive products are
///
/// ```text
/// M1 = (A11 + A22) (B11 + B22)
/// M2 = (A21 + A22) B11
/// M3 = A11 (B12 - B22)
/// M4 = A22 (B21 - B11)
/// M5 = (A11 + A12) B22
/// M6 = (A21 - A11) (B11 + B12)
/// M7 = (A12 - A22) (B21 + B22)
/// ```
///
/// and the quadrants of the product are
///
/// ```text
/// C11 = M1 + M4 - M5 + M7
/// C12 = M3 + M5
/// C21 = M2 + M4
/// C22 = M1 - M2 + M3 + M6
/// ```
///
/// Each product recurses with the same `leaf_size`. Quadrants are owned
/// copies from [`Matrix::split_quadrants`], and the four blocks are joined
/// with [`Matrix::combine_quadrants`].
///
/// `leaf_size == 0` multiplies with [`naive_matmul`] and does not recurse.
/// When `n <= leaf_size`, the call stops and uses [`blocked_matmul`]. The
/// block edge is `min(leaf_size, n)` and at least 1, so a leaf larger than
/// `n` is a single tile and a huge `leaf_size` cannot overflow the tile step.
///
/// This function does not pad. Non-square inputs and odd sides belong to
/// [`crate::matmul`], which pads to the next power of two and then calls
/// here. An odd `n` greater than `leaf_size` returns [`Error::OddDimension`].
///
/// The products run on the calling thread. [`strassen_matmul_parallel`] sets
/// the parallel flag and forks them with [`rayon::join`] while `n` is at
/// least [`PARALLEL_CUTOFF`].
///
/// # Errors
///
/// - [`Error::DimensionMismatch`] when either matrix is not square, or the
///   two squares differ in size.
/// - [`Error::OddDimension`] when `n` is odd and greater than `leaf_size`.
pub fn strassen_matmul(a: &Matrix, b: &Matrix, leaf_size: usize) -> Result<Matrix, Error> {
    strassen_rec(a, b, leaf_size, false, PARALLEL_CUTOFF)
}

/// Parallel [`strassen_matmul`].
///
/// The seven quadrant products do not depend on each other. This function
/// sets the parallel flag. While the side is at least [`PARALLEL_CUTOFF`],
/// those products are scheduled with a balanced [`rayon::join`] tree. Each
/// recursive call still receives the flag, and the threshold is checked
/// again on the half-size blocks, so only the top levels of a large product
/// leave the calling thread. A `64` or `128` square still runs single-threaded.
///
/// `leaf_size == 0` and the blocked leaf are unchanged: both stay on the
/// thread that reached them.
///
/// # Errors
///
/// Same as [`strassen_matmul`].
pub fn strassen_matmul_parallel(a: &Matrix, b: &Matrix, leaf_size: usize) -> Result<Matrix, Error> {
    strassen_rec(a, b, leaf_size, true, PARALLEL_CUTOFF)
}

fn strassen_rec(
    a: &Matrix,
    b: &Matrix,
    leaf_size: usize,
    parallel: bool,
    parallel_cutoff: usize,
) -> Result<Matrix, Error> {
    let (rows, cols) = a.shape();
    let (other_rows, other_cols) = b.shape();
    if rows != cols || other_rows != other_cols || rows != other_rows {
        return Err(Error::DimensionMismatch {
            rows,
            cols,
            other_rows,
            other_cols,
        });
    }
    let dim = rows;
    if leaf_size == 0 {
        return naive_matmul(a, b);
    }
    if dim <= leaf_size {
        let block = leaf_size.min(dim).max(1);
        return blocked_matmul(a, b, block);
    }
    if dim % 2 != 0 {
        return Err(Error::OddDimension { dim });
    }

    let (a11, a12, a21, a22) = a.split_quadrants();
    let (b11, b12, b21, b22) = b.split_quadrants();
    // One copy of the seven formulas. `fork` only chooses who runs them.
    let m1 = || -> Result<Matrix, Error> {
        strassen_rec(
            &(a11.add(&a22)?),
            &(b11.add(&b22)?),
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };
    let m2 = || -> Result<Matrix, Error> {
        strassen_rec(
            &(a21.add(&a22)?),
            &b11,
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };
    let m3 = || -> Result<Matrix, Error> {
        strassen_rec(
            &a11,
            &(b12.sub(&b22)?),
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };
    let m4 = || -> Result<Matrix, Error> {
        strassen_rec(
            &a22,
            &(b21.sub(&b11)?),
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };
    let m5 = || -> Result<Matrix, Error> {
        strassen_rec(
            &(a11.add(&a12)?),
            &b22,
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };
    let m6 = || -> Result<Matrix, Error> {
        strassen_rec(
            &(a21.sub(&a11)?),
            &(b11.add(&b12)?),
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };
    let m7 = || -> Result<Matrix, Error> {
        strassen_rec(
            &(a12.sub(&a22)?),
            &(b21.add(&b22)?),
            leaf_size,
            parallel,
            parallel_cutoff,
        )
    };

    let fork = parallel && dim >= parallel_cutoff;
    let [m1, m2, m3, m4, m5, m6, m7] = if fork {
        join_seven((m1, m2, m3, m4, m5, m6, m7))?
    } else {
        [m1()?, m2()?, m3()?, m4()?, m5()?, m6()?, m7()?]
    };

    let c11 = m1.add(&m4)?.sub(&m5)?.add(&m7)?;
    let c12 = m3.add(&m5)?;
    let c21 = m2.add(&m4)?;
    let c22 = m1.sub(&m2)?.add(&m3)?.add(&m6)?;
    Matrix::combine_quadrants(&c11, &c12, &c21, &c22)
}

/// Balanced [`rayon::join`] tree over the seven independent products.
///
/// The outer join splits the work into groups of four and three. Each group
/// splits again, so every product is in the tree before any of them is
/// waited on. [`rayon::join`] runs one side inline and offers the other to
/// the pool, and it borrows the quadrant matrices for the duration of the
/// call.
fn join_seven<A, B, C, D, E, F, G>(work: (A, B, C, D, E, F, G)) -> Result<[Matrix; 7], Error>
where
    A: FnOnce() -> Result<Matrix, Error> + Send,
    B: FnOnce() -> Result<Matrix, Error> + Send,
    C: FnOnce() -> Result<Matrix, Error> + Send,
    D: FnOnce() -> Result<Matrix, Error> + Send,
    E: FnOnce() -> Result<Matrix, Error> + Send,
    F: FnOnce() -> Result<Matrix, Error> + Send,
    G: FnOnce() -> Result<Matrix, Error> + Send,
{
    let (m1, m2, m3, m4, m5, m6, m7) = work;
    let ((m1, m2, m3, m4), (m5, m6, m7)) = rayon::join(
        || {
            let ((m1, m2), (m3, m4)) = rayon::join(|| rayon::join(m1, m2), || rayon::join(m3, m4));
            (m1, m2, m3, m4)
        },
        || {
            let ((m5, m6), m7) = rayon::join(|| rayon::join(m5, m6), m7);
            (m5, m6, m7)
        },
    );
    Ok([m1?, m2?, m3?, m4?, m5?, m6?, m7?])
}

/// Public padding path used by [`crate::matmul`] and [`crate::matmul_parallel`].
///
/// `a` is `m×k` and `b` is `k×n`. See [`crate::matmul`] for why the pad size
/// is the next power of two of `max(m, k, n)`, and why a zero side or a
/// `leaf_size` of zero skips that pad. `parallel` selects
/// [`strassen_matmul_parallel`]'s flag on the padded squares.
pub(crate) fn padded_matmul(
    a: &Matrix,
    b: &Matrix,
    leaf_size: usize,
    parallel: bool,
) -> Result<Matrix, Error> {
    let (m, k) = a.shape();
    let (inner, n) = b.shape();
    if k != inner {
        return Err(Error::DimensionMismatch {
            rows: m,
            cols: k,
            other_rows: inner,
            other_cols: n,
        });
    }
    // `leaf_size == 0` selects the plain triple loop on the original shapes.
    // A zero side takes the same path. Padding would call
    // `next_power_of_two(0)`, which is 1, and turn an empty product into a 1×1.
    if leaf_size == 0 || m == 0 || k == 0 || n == 0 {
        return naive_matmul(a, b);
    }
    let longest = m.max(k).max(n);
    let Some(side) = longest.checked_next_power_of_two() else {
        return Err(Error::DimensionOverflow {
            rows: longest,
            cols: longest,
        });
    };
    if side.checked_mul(side).is_none() {
        return Err(Error::DimensionOverflow {
            rows: side,
            cols: side,
        });
    }
    let product = strassen_rec(
        &embed(a, side),
        &embed(b, side),
        leaf_size,
        parallel,
        PARALLEL_CUTOFF,
    )?;
    Ok(crop(&product, m, n))
}

/// Copies `source` into the top-left of an `side×side` zero matrix.
///
/// Rows and columns past `source` stay zero. Those zeros do not contribute
/// to the top-left block of a product.
fn embed(source: &Matrix, side: usize) -> Matrix {
    let (rows, cols) = source.shape();
    debug_assert!(rows <= side && cols <= side);
    let mut padded = Matrix::zeros(side, side);
    for row in 0..rows {
        for col in 0..cols {
            padded.set(row, col, source.get(row, col));
        }
    }
    padded
}

/// Top-left `rows×cols` block of `source`.
fn crop(source: &Matrix, rows: usize, cols: usize) -> Matrix {
    let mut out = Matrix::zeros(rows, cols);
    for row in 0..rows {
        for col in 0..cols {
            out.set(row, col, source.get(row, col));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::naive_matmul;

    fn matrix(rows: usize, cols: usize, values: &[f64]) -> Matrix {
        Matrix::from_vec(rows, cols, values.to_vec()).unwrap()
    }

    /// Small integers so Strassen and the triple loop stay bit-exact.
    fn patterned(rows: usize, cols: usize, salt: i32) -> Matrix {
        Matrix::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| (((i as i32) * 3 + salt) % 7 - 3) as f64)
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn power_of_two_squares_match_naive() {
        for dim in [4usize, 8] {
            let a = patterned(dim, dim, 1);
            let b = patterned(dim, dim, 4);
            let expected = naive_matmul(&a, &b).unwrap();
            // 0 is the all-naive path. 1 and 2 recurse. `dim` and `dim * 4`
            // are leaves at least as large as the matrix, so Strassen stops
            // on the first call and uses the blocked kernel.
            for leaf in [0usize, 1, 2, dim, dim * 4] {
                assert_eq!(
                    strassen_matmul(&a, &b, leaf).unwrap(),
                    expected,
                    "strassen {dim} leaf {leaf}"
                );
                assert_eq!(
                    crate::matmul(&a, &b, leaf).unwrap(),
                    expected,
                    "matmul {dim} leaf {leaf}"
                );
            }
        }
    }

    #[test]
    fn odd_square_is_rejected_until_matmul_pads() {
        let a = patterned(3, 3, 0);
        let b = patterned(3, 3, 2);
        let expected = naive_matmul(&a, &b).unwrap();
        assert_eq!(
            strassen_matmul(&a, &b, 1).unwrap_err(),
            Error::OddDimension { dim: 3 }
        );
        // Leaf 0 never tries to split, even when the side is odd.
        assert_eq!(strassen_matmul(&a, &b, 0).unwrap(), expected);
        // `matmul` pads 3 up to 4, multiplies, and crops back to 3×3.
        assert_eq!(crate::matmul(&a, &b, 1).unwrap(), expected);
        assert_eq!(crate::matmul(&a, &b, 8).unwrap(), expected);
    }

    #[test]
    fn non_square_is_padded_then_cropped() {
        // |1 2 3|   |1|   | 6|
        // |4 5 6| * |1| = |15|
        //           |1|
        // The longest side is 3, so the pad is 4×4 and the crop is 2×1.
        let a = matrix(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = matrix(3, 1, &[1.0, 1.0, 1.0]);
        assert_eq!(
            crate::matmul(&a, &b, 1).unwrap(),
            matrix(2, 1, &[6.0, 15.0])
        );

        let wide = patterned(2, 3, 1);
        let tall = patterned(3, 2, -2);
        assert_eq!(
            crate::matmul(&wide, &tall, 2).unwrap(),
            naive_matmul(&wide, &tall).unwrap()
        );
    }

    #[test]
    fn zero_rows_skip_padding() {
        let a = Matrix::zeros(0, 2);
        let b = Matrix::zeros(2, 3);
        assert_eq!(crate::matmul(&a, &b, 1).unwrap().shape(), (0, 3));
    }

    #[test]
    fn rejects_incompatible_shapes() {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(4, 2);
        let expected = Error::DimensionMismatch {
            rows: 2,
            cols: 3,
            other_rows: 4,
            other_cols: 2,
        };
        assert_eq!(strassen_matmul(&a, &b, 1).unwrap_err(), expected);
        assert_eq!(crate::matmul(&a, &b, 1).unwrap_err(), expected);
        assert_eq!(strassen_matmul_parallel(&a, &b, 1).unwrap_err(), expected);
        assert_eq!(crate::matmul_parallel(&a, &b, 1).unwrap_err(), expected);
    }

    #[test]
    fn parallel_flag_matches_naive() {
        for dim in [4usize, 8] {
            let a = patterned(dim, dim, 1);
            let b = patterned(dim, dim, 4);
            let expected = naive_matmul(&a, &b).unwrap();
            // The public cutoff is 256, so these sizes never call `rayon::join`.
            // A cutoff of 2 forces the join tree at every split above the leaf.
            for leaf in [1usize, 2, dim * 4] {
                assert_eq!(
                    strassen_rec(&a, &b, leaf, true, 2).unwrap(),
                    expected,
                    "join {dim} leaf {leaf}"
                );
                assert_eq!(
                    strassen_matmul_parallel(&a, &b, leaf).unwrap(),
                    expected,
                    "public parallel {dim} leaf {leaf}"
                );
                assert_eq!(
                    crate::matmul_parallel(&a, &b, leaf).unwrap(),
                    expected,
                    "matmul_parallel {dim} leaf {leaf}"
                );
            }
        }

        let a = patterned(3, 3, 0);
        let b = patterned(3, 3, 2);
        assert_eq!(
            strassen_matmul_parallel(&a, &b, 1).unwrap_err(),
            Error::OddDimension { dim: 3 }
        );
        let wide = matrix(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let tall = matrix(3, 1, &[1.0, 1.0, 1.0]);
        assert_eq!(
            crate::matmul_parallel(&wide, &tall, 1).unwrap(),
            matrix(2, 1, &[6.0, 15.0])
        );
    }
}
