//! Strassen leaf kernels.
//!
//! [`f64`] stops at `leaf_size` and calls [`matrixmultiply::dgemm`] on the
//! row-major product, square or rectangular. The one-level fused path, when
//! `prepacked-gemm` is off, calls `f64_gemm_into` on the packed quadrant
//! blocks. With that feature the fused path calls
//! [`matrixmultiply::dgemm_packed`] from the fused module instead.
//! [`f32`] keeps [`crate::blocked_matmul`]. `leaf_size == 0` never reaches
//! this module; that path stays on [`crate::naive_matmul`].

use crate::error::Error;
use crate::matrix::Matrix;
use crate::naive::blocked_matmul;

/// `f64` leaf. Row-major `C = A B` through [`matrixmultiply::dgemm`].
///
/// A stride that does not fit in `isize`, or a zero side, does not call the
/// GEMM. A zero side returns zeros. An oversized stride falls back to
/// [`blocked_matmul`], which is the previous leaf.
pub(crate) fn f64_leaf(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<Matrix<f64>, Error> {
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
    if m == 0 || k == 0 || n == 0 {
        return Ok(Matrix::<f64>::zeros(m, n));
    }
    let (Some(rsa), Some(rsb)) = (isize::try_from(k).ok(), isize::try_from(n).ok()) else {
        return blocked_matmul(a, b, k.max(n).max(1));
    };
    let mut c = Matrix::<f64>::zeros(m, n);
    // SAFETY:
    // `a` is a contiguous row-major m×k matrix, so element (i, j) is at
    // index i*k + j. `rsa` is k and the column stride is 1.
    // `b` is a contiguous row-major k×n matrix. `rsb` is n and the column
    // stride is 1.
    // `c` is a fresh contiguous row-major m×n matrix. Its row stride is n
    // and its column stride is 1, so no two C indexes name the same element.
    // `c` does not alias `a` or `b`. Every dimension is non-zero, and each
    // pointer addresses `rows * cols` live elements of that matrix. `beta`
    // is 0.
    unsafe {
        matrixmultiply::dgemm(
            m,
            k,
            n,
            1.0,
            a.as_slice().as_ptr(),
            rsa,
            1,
            b.as_slice().as_ptr(),
            rsb,
            1,
            0.0,
            c.as_mut_slice().as_mut_ptr(),
            rsb,
            1,
        );
    }
    Ok(c)
}

/// Product of two packed row-major buffers, `C = A B`, written into `c`.
///
/// `a` holds `m×k` with row stride `k`, `b` holds `k×n` with row stride `n`,
/// and `c` holds `m×n` with row stride `n`. The call overwrites `c`. Fused
/// Strassen packs a quadrant sum into `a` and `b`, then scatters `c` into
/// the real output with the product's scale.
///
/// # Panics
///
/// Panics if a side is zero, a buffer is shorter than the matrix, or a
/// stride does not fit in `isize`.
#[cfg(not(feature = "prepacked-gemm"))]
pub(crate) fn f64_gemm_into(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    assert!(m > 0 && k > 0 && n > 0, "gemm needs a positive shape");
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let lda = isize::try_from(k).expect("gemm stride fits in isize");
    let ldb = isize::try_from(n).expect("gemm stride fits in isize");
    let ldc = ldb;
    // SAFETY:
    // `a` is row-major m×k packed by the fused packer, so element (i, j) is
    // at i*k + j. `lda` is k and the column stride is 1.
    // `b` is row-major k×n. `ldb` is n and the column stride is 1.
    // `c` is row-major m×n and is overwritten (`beta` is 0). Its row stride
    // is n and its column stride is 1, so the m×n prefix has no aliasing
    // indexes. `a`, `b`, and `c` are distinct buffers. Every side is
    // non-zero and each pointer addresses at least `rows * cols` live
    // elements.
    unsafe {
        matrixmultiply::dgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            lda,
            1,
            b.as_ptr(),
            ldb,
            1,
            0.0,
            c.as_mut_ptr(),
            ldc,
            1,
        );
    }
}

/// `f32` leaf. One blocked product of the square that reached the cutoff.
///
/// The caller has already required `dim <= leaf_size`, so the old tile edge
/// `min(leaf_size, dim).max(1)` is `dim.max(1)`.
pub(crate) fn f32_leaf(a: &Matrix<f32>, b: &Matrix<f32>) -> Result<Matrix<f32>, Error> {
    let dim = a.shape().0.max(1);
    blocked_matmul(a, b, dim)
}
