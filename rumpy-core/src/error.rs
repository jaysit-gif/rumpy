//! Failures from matrix construction, multiplication, and integer powers.

use thiserror::Error;

/// Errors returned by [`crate::Matrix`] and the multiplication kernels.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Error {
    /// `data.len()` was not `rows * cols`.
    #[error("expected {expected} elements for a {rows}×{cols} matrix, got {actual}")]
    InvalidData {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
        /// `rows * cols`, when that product fits in `usize`.
        expected: usize,
        /// Length of the buffer that was supplied.
        actual: usize,
    },

    /// Two matrices cannot be combined because their shapes disagree.
    ///
    /// Multiplication returns this when the inner dimensions differ.
    #[error("dimension mismatch: {rows}×{cols} is not compatible with {other_rows}×{other_cols}")]
    DimensionMismatch {
        /// Row count of the left matrix.
        rows: usize,
        /// Column count of the left matrix.
        cols: usize,
        /// Row count of the right matrix.
        other_rows: usize,
        /// Column count of the right matrix.
        other_cols: usize,
    },

    /// `rows * cols` does not fit in `usize`, so the buffer cannot be allocated.
    #[error("dimensions {rows}×{cols} do not fit in memory")]
    DimensionOverflow {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
    },

    /// A tiled kernel was given a block edge of zero.
    ///
    /// [`crate::blocked_matmul`] steps by this value, so zero would panic.
    #[error("block size must be at least 1, got {block_size}")]
    InvalidBlockSize {
        /// The rejected block edge.
        block_size: usize,
    },

    /// An integer power was requested for a matrix that is not square.
    ///
    /// [`crate::matpow`] requires equal dimensions for every exponent,
    /// including zero.
    #[error("matrix is not square: {rows}×{cols}")]
    NotSquare {
        /// Row count of the matrix.
        rows: usize,
        /// Column count of the matrix.
        cols: usize,
    },

    /// Two batches cannot be multiplied because their lengths disagree.
    ///
    /// A length of 1 broadcasts across the other batch. Any other pair of
    /// lengths, including an empty batch beside a batch longer than 1, returns
    /// this error.
    #[error("batch mismatch: {left} and {right}")]
    BatchMismatch {
        /// Number of matrices in the left batch.
        left: usize,
        /// Number of matrices in the right batch.
        right: usize,
    },

    /// Strassen was asked to split a square whose side is odd.
    ///
    /// A square [`crate::matmul`] pads to the next power of two before calling
    /// [`crate::strassen_matmul`]. A direct call on an odd square larger than
    /// the leaf returns this error. A serial [`f64`] rectangle does not reach
    /// this split.
    #[error("cannot split an odd {dim}×{dim} matrix into equal quadrants")]
    OddDimension {
        /// The odd side length.
        dim: usize,
    },
}
