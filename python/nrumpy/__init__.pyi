"""Type signatures for the public rumpy API."""

from typing import TypeAlias, Union, overload

import numpy as np

Matrix: TypeAlias = Union[np.ndarray, list[list[float]]]
"""A 2-D NumPy array or a nested list of floats.

``matmul`` returns an array when the left operand is an array, and a nested
list when the left operand is a list. ``matpow`` uses the same rule for its
single matrix operand.
"""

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
    b: Matrix,
    *,
    leaf_size: int = 64,
    out: None = None,
) -> np.ndarray: ...
@overload
def matmul(
    a: list[list[float]],
    b: Matrix,
    *,
    leaf_size: int = 64,
    out: None = None,
) -> list[list[float]]: ...
@overload
def matmul(
    a: Matrix,
    b: Matrix,
    *,
    leaf_size: int = 64,
    out: np.ndarray,
) -> np.ndarray: ...
def matmul(
    a: Matrix,
    b: Matrix,
    *,
    leaf_size: int = 64,
    out: Union[np.ndarray, None] = None,
) -> Matrix:
    """Return the product of ``a`` and ``b``.

    Args:
        a: Left matrix of shape ``(m, k)``. A NumPy array returns an array.
            A list returns a list.
        b: Right matrix of shape ``(k, n)``.
        leaf_size: Strassen cutoff. ``0`` selects the plain triple loop.
        out: Optional C-contiguous, writeable ``float64`` array of shape
            ``(m, n)``.

    Returns:
        The ``(m, n)`` product. The overloads narrow this ``Matrix`` union:
        a NumPy ``a`` returns ``numpy.ndarray``, and a list ``a`` returns
        ``list[list[float]]``. When ``out`` is given, that array is returned.

    Raises:
        DimensionMismatchError: The column count of ``a`` differs from the
            row count of ``b``.
        InvalidInputError: An operand or ``leaf_size`` cannot be used, or
            ``out`` is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous ``float64`` array of shape
            ``(m, n)``.
        CoreError: The Rust core fails unexpectedly.
    """

def matmul_into(
    a: Matrix,
    b: Matrix,
    out: np.ndarray,
    leaf_size: int = 64,
) -> np.ndarray:
    """Multiply ``a`` and ``b`` and store the product in ``out``.

    Args:
        a: Left matrix of shape ``(m, k)``.
        b: Right matrix of shape ``(k, n)``.
        out: C-contiguous, writeable ``float64`` array of shape ``(m, n)``.
        leaf_size: Strassen cutoff. ``0`` uses the plain triple loop.

    Returns:
        ``out``, filled with the product.
    """

@overload
def matpow(
    a: np.ndarray,
    n: int,
    *,
    leaf_size: int = 64,
    out: None = None,
) -> np.ndarray: ...
@overload
def matpow(
    a: list[list[float]],
    n: int,
    *,
    leaf_size: int = 64,
    out: None = None,
) -> list[list[float]]: ...
@overload
def matpow(
    a: Matrix,
    n: int,
    *,
    leaf_size: int = 64,
    out: np.ndarray,
) -> np.ndarray: ...
def matpow(
    a: Matrix,
    n: int,
    *,
    leaf_size: int = 64,
    out: Union[np.ndarray, None] = None,
) -> Matrix:
    """Return ``a`` raised to the non-negative integer power ``n``.

    Args:
        a: Square matrix of shape ``(m, m)``. A NumPy array returns an array.
            A list returns a list.
        n: Exponent, an integer greater than or equal to zero.
        leaf_size: Strassen cutoff. ``0`` selects the plain triple loop.
        out: Optional C-contiguous, writeable ``float64`` array of shape
            ``(m, m)``.

    Returns:
        The power. The overloads narrow this ``Matrix`` union: a NumPy ``a``
        returns ``numpy.ndarray``, and a list ``a`` returns
        ``list[list[float]]``. When ``out`` is given, that array is returned.

    Raises:
        DimensionMismatchError: ``a`` is not square.
        InvalidInputError: ``a``, ``n``, or ``leaf_size`` cannot be used, or
            ``out`` is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous ``float64`` array of shape
            ``(m, m)``.
        CoreError: The Rust core fails unexpectedly.
    """

def matpow_into(
    a: Matrix,
    n: int,
    out: np.ndarray,
    leaf_size: int = 64,
) -> np.ndarray:
    """Raise ``a`` to ``n`` and store the power in ``out``.

    Args:
        a: Square matrix of shape ``(m, m)``.
        n: Exponent, an integer greater than or equal to zero.
        out: C-contiguous, writeable ``float64`` array of shape ``(m, m)``.
        leaf_size: Strassen cutoff. ``0`` uses the plain triple loop.

    Returns:
        ``out``, filled with the power.
    """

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
    "matmul",
    "matmul_into",
    "matpow",
    "matpow_into",
    "norm",
    "trace",
]
