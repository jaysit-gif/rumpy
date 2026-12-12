"""Type signatures for the public rumpy API."""

from typing import Literal, TypeAlias, Union, overload

import numpy as np

Matrix: TypeAlias = Union[np.ndarray, list[list[float]]]
"""A 2-D NumPy array or a nested list of floats.

``matmul`` returns an array when the left operand is an array, and a nested
list when the left operand is a list. ``matpow`` uses the same rule for its
single matrix operand. A batch is a 3-D array or a list of matrices.
"""

DTypeLike: TypeAlias = Union[str, type, np.dtype]
"""``"float32"``, ``"float64"``, ``numpy.float32``, or ``numpy.float64``."""

LeafSize: TypeAlias = Union[int, Literal["auto"]]
"""Strassen cutoff. An integer ``>= 0``, or ``"auto"`` for the cached leaf."""

ForceMode: TypeAlias = Literal["auto", "fused", "classical"]
"""Override for the automatic product. ``"auto"`` applies the size threshold."""

_ArrayLike: TypeAlias = Union[Matrix, np.ndarray, list[list[list[float]]]]

__version__: str

class RumpyError(Exception):
    """Base class for errors raised by nrumpy."""

class DimensionMismatchError(RumpyError):
    """Shapes cannot be multiplied, or a power was asked of a non-square matrix."""

class InvalidInputError(RumpyError):
    """An argument is outside the matrices or options rumpy accepts."""

class CoreError(RumpyError):
    """An unexpected failure from the Rust extension."""

@overload
def matmul(
    a: np.ndarray,
    b: _ArrayLike,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    dtype: Union[DTypeLike, None] = None,
    out: None = None,
) -> np.ndarray: ...
@overload
def matmul(
    a: list[list[list[float]]],
    b: _ArrayLike,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    dtype: Union[DTypeLike, None] = None,
    out: None = None,
) -> list[list[list[float]]]: ...
@overload
def matmul(
    a: list[list[float]],
    b: Union[np.ndarray, list[list[list[float]]]],
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    dtype: Union[DTypeLike, None] = None,
    out: None = None,
) -> list[list[list[float]]]: ...
@overload
def matmul(
    a: list[list[float]],
    b: Matrix,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    dtype: Union[DTypeLike, None] = None,
    out: None = None,
) -> list[list[float]]: ...
@overload
def matmul(
    a: _ArrayLike,
    b: _ArrayLike,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    dtype: Union[DTypeLike, None] = None,
    out: np.ndarray,
) -> np.ndarray: ...
def matmul(
    a: _ArrayLike,
    b: _ArrayLike,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    dtype: Union[DTypeLike, None] = None,
    out: Union[np.ndarray, None] = None,
) -> Union[Matrix, list[list[list[float]]]]:
    """Return the product of ``a`` and ``b``.

    Args:
        a: Left matrix of shape ``(m, k)``, or a batch of shape ``(B, m, k)``.
            A NumPy array returns an array. A list returns a list.
        b: Right matrix of shape ``(k, n)``, or a batch of shape ``(B, k, n)``.
        leaf_size: Strassen cutoff when passed. ``0`` selects the plain
            triple loop. ``"auto"`` uses the cached machine leaf. Omit it
            for the automatic fused-or-classical choice.
        dtype: ``"float32"``, ``"float64"``, ``numpy.float32``, or
            ``numpy.float64``. ``None`` follows the left operand.
        out: Optional C-contiguous, writeable array of the product shape and
            the computation dtype.
        force: ``"fused"``, ``"classical"``, or ``"auto"``.

    Returns:
        The product. A 2-D product has shape ``(m, n)``. A batch product has
        shape ``(B, m, n)``. The overloads narrow the container: a NumPy
        ``a`` returns ``numpy.ndarray``, and a list ``a`` returns a nested
        list. When ``out`` is given, that array is returned.

    Raises:
        DimensionMismatchError: The inner dimensions differ, or the batch
            lengths differ and neither length is 1.
        InvalidInputError: An operand, ``dtype``, ``leaf_size``, or ``force``
            cannot be used, or ``out`` is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous array of the product shape
            and dtype.
        CoreError: The Rust core fails unexpectedly.
    """

def matmul_into(
    a: _ArrayLike,
    b: _ArrayLike,
    out: np.ndarray,
    leaf_size: LeafSize = ...,
    *,
    dtype: Union[DTypeLike, None] = None,
    force: Union[ForceMode, None] = None,
) -> np.ndarray:
    """Multiply ``a`` and ``b`` and store the product in ``out``.

    Args:
        a: Left matrix of shape ``(m, k)``, or a batch of shape ``(B, m, k)``.
        b: Right matrix of shape ``(k, n)``, or a batch of shape ``(B, k, n)``.
        out: C-contiguous, writeable array of the product shape and dtype.
        leaf_size: Strassen cutoff when passed. Omit it for the automatic
            fused-or-classical choice.
        dtype: ``"float32"``, ``"float64"``, ``numpy.float32``, or
            ``numpy.float64``. ``None`` follows the left operand.
        force: ``"fused"``, ``"classical"``, or ``"auto"``.

    Returns:
        ``out``, filled with the product.
    """

@overload
def matpow(
    a: np.ndarray,
    n: int,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    out: None = None,
) -> np.ndarray: ...
@overload
def matpow(
    a: list[list[float]],
    n: int,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    out: None = None,
) -> list[list[float]]: ...
@overload
def matpow(
    a: Matrix,
    n: int,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    out: np.ndarray,
) -> np.ndarray: ...
def matpow(
    a: Matrix,
    n: int,
    *,
    leaf_size: LeafSize = ...,
    force: Union[ForceMode, None] = None,
    out: Union[np.ndarray, None] = None,
) -> Matrix:
    """Return ``a`` raised to the non-negative integer power ``n``.

    Args:
        a: Square matrix of shape ``(m, m)``. A NumPy array returns an array.
            A list returns a list.
        n: Exponent, an integer greater than or equal to zero.
        leaf_size: Strassen cutoff when passed. Omit it for the automatic
            fused-or-classical choice.
        out: Optional C-contiguous, writeable ``float64`` array of shape
            ``(m, m)``.
        force: ``"fused"``, ``"classical"``, or ``"auto"``.

    Returns:
        The power. The overloads narrow this ``Matrix`` union: a NumPy ``a``
        returns ``numpy.ndarray``, and a list ``a`` returns
        ``list[list[float]]``. When ``out`` is given, that array is returned.

    Raises:
        DimensionMismatchError: ``a`` is not square.
        InvalidInputError: ``a``, ``n``, ``leaf_size``, or ``force`` cannot
            be used, or ``out`` is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous ``float64`` array of shape
            ``(m, m)``.
        CoreError: The Rust core fails unexpectedly.
    """

def matpow_into(
    a: Matrix,
    n: int,
    out: np.ndarray,
    leaf_size: LeafSize = ...,
    *,
    force: Union[ForceMode, None] = None,
) -> np.ndarray:
    """Raise ``a`` to ``n`` and store the power in ``out``.

    Args:
        a: Square matrix of shape ``(m, m)``.
        n: Exponent, an integer greater than or equal to zero.
        out: C-contiguous, writeable ``float64`` array of shape ``(m, m)``.
        leaf_size: Strassen cutoff when passed. Omit it for the automatic
            fused-or-classical choice.
        force: ``"fused"``, ``"classical"``, or ``"auto"``.

    Returns:
        ``out``, filled with the power.
    """

def calibrate_leaf_size() -> int:
    """Time the f64 crossover again and store the leaf for this process.

    Returns:
        ``128``, ``256``, ``512``, or ``1024``.
    """

def auto_leaf_size() -> int:
    """Return the leaf ``"auto"`` would use, measuring on the first call."""

def cached_leaf_size() -> Union[int, None]:
    """Return the stored leaf, or ``None`` when this process has not chosen one."""

def set_leaf_size(leaf_size: int) -> None:
    """Store ``leaf_size`` without timing.

    Args:
        leaf_size: Integer greater than or equal to zero.

    Raises:
        InvalidInputError: ``leaf_size`` is not an integer in range.
    """

def clear_leaf_size() -> None:
    """Drop the stored leaf. The next ``"auto"`` call measures or reads the environment."""

def calibrate_fused_threshold() -> int:
    """Time classical GEMM against one fused level and store the crossover.

    A release build probes ``1024``, ``2048``, and ``4096`` and writes the
    cache file. A debug build probes ``32`` and ``64`` and does not write it.
    """

def fused_threshold() -> int:
    """Return the automatic cutoff: cache, environment, file, or 2048.

    This does not measure.
    """

def cached_fused_threshold() -> Union[int, None]:
    """Return the stored threshold, or ``None`` when this process has not chosen one."""

def set_fused_threshold(threshold: int) -> None:
    """Store ``threshold`` without timing and without writing the cache file.

    Args:
        threshold: Integer greater than or equal to zero.

    Raises:
        InvalidInputError: ``threshold`` is not an integer in range.
    """

def clear_fused_threshold() -> None:
    """Drop the stored threshold. The next read uses the environment, the file, or 2048."""

def trace(a: Matrix) -> float:
    """Return the sum of the main diagonal of ``a``.

    Args:
        a: Matrix of shape ``(m, n)``. The sum uses ``min(m, n)`` diagonal
            entries.

    Returns:
        The diagonal sum as a Python ``float``.

    Raises:
        InvalidInputError: ``a`` cannot be used.
        CoreError: The Rust core fails unexpectedly.
    """

def norm(a: Matrix) -> float:
    """Return the Frobenius norm of ``a``.

    Args:
        a: Matrix of shape ``(m, n)``.

    Returns:
        The square root of the sum of squares, as a Python ``float``.

    Raises:
        InvalidInputError: ``a`` cannot be used.
        CoreError: The Rust core fails unexpectedly.
    """

__all__ = [
    "CoreError",
    "DimensionMismatchError",
    "InvalidInputError",
    "Matrix",
    "RumpyError",
    "__version__",
    "auto_leaf_size",
    "cached_fused_threshold",
    "cached_leaf_size",
    "calibrate_fused_threshold",
    "calibrate_leaf_size",
    "clear_fused_threshold",
    "clear_leaf_size",
    "fused_threshold",
    "matmul",
    "matmul_into",
    "matpow",
    "matpow_into",
    "norm",
    "set_fused_threshold",
    "set_leaf_size",
    "trace",
]
