//! Numeric type stored by [`crate::Matrix`].
//!
//! [`f32`] and [`f64`] are the supported scalars. The four-wide leaf uses
//! `wide::f32x4` or `wide::f64x4`. Each lane multiplies and then adds, so the
//! `k` order matches the scalar triple loop and an [`f64`] product stays
//! bit-exact with [`crate::scalar_matmul`]. The Strassen cutoff is separate:
//! [`f64`] calls a row-major GEMM and [`f32`] keeps the blocked triple loop.

use crate::error::Error;
use crate::matrix::Matrix;
use std::fmt::{Debug, Display};
use std::ops::{Add, Mul, Sub};

/// Columns updated together by [`Scalar::scale_add`].
pub(crate) const SIMD_WIDTH: usize = 4;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A floating-point element type for [`crate::Matrix`].
///
/// Only [`f32`] and [`f64`] implement this trait.
pub trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + PartialEq
    + Debug
    + Display
    + Send
    + Sync
    + sealed::Sealed
    + 'static
{
    /// Additive identity.
    const ZERO: Self;
    /// Multiplicative identity.
    const ONE: Self;

    /// Adds `factor * source` into `dest`.
    ///
    /// `source` and `dest` have the same length. Groups of four columns use a
    /// SIMD vector. A shorter span, and any trailing columns, use a scalar
    /// loop. The product is a separate multiply and add, matching the scalar
    /// `k` order.
    fn scale_add(factor: Self, source: &[Self], dest: &mut [Self]);

    /// Product used when Strassen stops because `n <= leaf_size`.
    ///
    /// [`f64`] calls `matrixmultiply::dgemm` on the row-major buffers.
    /// [`f32`] calls [`crate::blocked_matmul`]. `leaf_size == 0` does not
    /// call this method.
    fn strassen_leaf(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>, Error>;

    /// One-level fused Strassen, or `Ok(None)` to keep the copying recurrence.
    ///
    /// [`f64`] packs the quadrant sums into reused panels when `leaf_size`
    /// leaves exactly one level (`n/2 <= leaf_size < n` and `n` is even).
    /// `prepacked-gemm` writes those panels in the microkernel layout.
    /// [`f32`] always returns `Ok(None)`. Callers use [`crate::strassen_matmul`].
    #[doc(hidden)]
    fn fused_one_level(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        leaf_size: usize,
    ) -> Result<Option<Matrix<Self>>, Error>;

    /// Serial rectangle, or `Ok(None)` to keep the square pad.
    ///
    /// [`f64`] uses one fused level when the halves fit in `leaf_size` and
    /// every side is large enough. Otherwise it multiplies the original
    /// shape with one classical GEMM. [`f32`] always returns `Ok(None)`.
    #[doc(hidden)]
    fn rectangular_product(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        leaf_size: usize,
    ) -> Result<Option<Matrix<Self>>, Error>;
}

/// [`f32`] has no fused packing path.
fn skip_fused_one_level<T: Scalar>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    leaf_size: usize,
) -> Result<Option<Matrix<T>>, Error> {
    let _ = (a, b, leaf_size);
    Ok(None)
}

fn skip_rectangular<T: Scalar>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    leaf_size: usize,
) -> Result<Option<Matrix<T>>, Error> {
    let _ = (a, b, leaf_size);
    Ok(None)
}

fn scale_add_scalar<T>(factor: T, source: &[T], dest: &mut [T])
where
    T: Copy + Add<Output = T> + Mul<Output = T>,
{
    for (slot, &value) in dest.iter_mut().zip(source) {
        *slot = *slot + factor * value;
    }
}

macro_rules! impl_scalar {
    ($ty:ty, $vec:ty, $zero:expr, $one:expr, $leaf:path, $fused:path, $rect:path) => {
        impl Scalar for $ty {
            const ZERO: Self = $zero;
            const ONE: Self = $one;

            #[inline]
            fn strassen_leaf(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>, Error> {
                $leaf(a, b)
            }

            #[inline]
            fn fused_one_level(
                a: &Matrix<Self>,
                b: &Matrix<Self>,
                leaf_size: usize,
            ) -> Result<Option<Matrix<Self>>, Error> {
                $fused(a, b, leaf_size)
            }

            #[inline]
            fn rectangular_product(
                a: &Matrix<Self>,
                b: &Matrix<Self>,
                leaf_size: usize,
            ) -> Result<Option<Matrix<Self>>, Error> {
                $rect(a, b, leaf_size)
            }

            #[inline]
            fn scale_add(factor: Self, source: &[Self], dest: &mut [Self]) {
                debug_assert_eq!(source.len(), dest.len());
                if dest.len() < SIMD_WIDTH {
                    scale_add_scalar(factor, source, dest);
                    return;
                }

                let scale_vec = <$vec>::splat(factor);
                let mut source_chunks = source.chunks_exact(SIMD_WIDTH);
                let mut dest_chunks = dest.chunks_exact_mut(SIMD_WIDTH);
                for (src, dst) in source_chunks.by_ref().zip(dest_chunks.by_ref()) {
                    let b_vec = <$vec>::new([src[0], src[1], src[2], src[3]]);
                    let sum = <$vec>::new([dst[0], dst[1], dst[2], dst[3]]) + scale_vec * b_vec;
                    dst.copy_from_slice(&sum.to_array());
                }
                scale_add_scalar(
                    factor,
                    source_chunks.remainder(),
                    dest_chunks.into_remainder(),
                );
            }
        }
    };
}

impl_scalar!(
    f64,
    wide::f64x4,
    0.0,
    1.0,
    crate::gemm::f64_leaf,
    crate::fused::fused_if_one_level,
    crate::fused::rectangular_f64
);
impl_scalar!(
    f32,
    wide::f32x4,
    0.0,
    1.0,
    crate::gemm::f32_leaf,
    skip_fused_one_level,
    skip_rectangular
);
