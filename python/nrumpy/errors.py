"""Exceptions raised by the rumpy Python API."""


class RumpyError(Exception):
    """Base class for errors raised by nrumpy.

    Examples:
        >>> from nrumpy import RumpyError
        >>> issubclass(RumpyError, Exception)
        True
    """


class DimensionMismatchError(RumpyError):
    """The inner dimensions of the two operands disagree.

    ``matmul`` raises this when the inner dimensions differ, and when two
    batch lengths differ and neither length is 1. ``matpow`` raises this
    when its matrix is not square. A typical product message is
    ``shapes (2,3) and (4,5) not aligned: 3 (dim 1) != 4 (dim 0)``.

    Examples:
        >>> from nrumpy import DimensionMismatchError, RumpyError
        >>> issubclass(DimensionMismatchError, RumpyError)
        True
    """


class InvalidInputError(RumpyError):
    """An argument is outside the matrices or options rumpy accepts.

    Ragged rows, booleans, non-numeric values, empty matrices, a negative
    ``leaf_size`` or exponent, a ``leaf_size`` other than an integer or
    ``"auto"``, a ``force`` other than ``"fused"``, ``"classical"``, or
    ``"auto"``, an unsupported ``dtype``, and an ``out`` value that is not a
    NumPy array raise this error. A NumPy ``out`` with
    the wrong shape, dtype, or layout raises ``ValueError``.

    Examples:
        >>> from nrumpy import InvalidInputError, RumpyError
        >>> issubclass(InvalidInputError, RumpyError)
        True
    """


class CoreError(RumpyError):
    """An unexpected failure from the Rust extension.

    The message is the extension's own message. Callers attach the original
    exception with ``raise CoreError(str(exc)) from exc``.

    Examples:
        >>> from nrumpy import CoreError, RumpyError
        >>> issubclass(CoreError, RumpyError)
        True
    """
