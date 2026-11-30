"""User-facing matrix product, integer powers, trace, and Frobenius norm.

``matmul`` checks shapes in Python, then calls ``rumpy_core.matmul``.
``matpow`` checks that its matrix is square, then calls ``rumpy_core.matpow``.
``trace`` and ``norm`` call the matching extension functions. The extension
import is inside the call, so ``import nrumpy`` succeeds before the extension
is built.
"""

import importlib
import struct
import sys

import numpy as np

from nrumpy._convert import from_2d_list, shape_of, to_2d_list
from nrumpy.errors import CoreError, DimensionMismatchError, InvalidInputError

__all__ = ["matmul", "matmul_into", "matpow", "matpow_into", "norm", "trace"]

# PyO3 extracts `leaf_size` as `usize` and a matrix power as `u64`.
_USIZE_MAX = 2 ** (struct.calcsize("N") * 8) - 1
_U64_MAX = 2**64 - 1


def matmul(a, b, *, leaf_size: int = 64, out=None):
    """Return the product of ``a`` and ``b``.

    ``a`` has shape ``(m, k)`` and ``b`` has shape ``(k, n)``. The product
    has shape ``(m, n)``. Nested lists, tuples of rows, and 2-D NumPy arrays
    are accepted.

    ``leaf_size`` is the Strassen cutoff, an integer greater than or equal to
    zero. A block whose side is larger than ``leaf_size`` splits into
    quadrants. ``leaf_size`` of ``0`` skips that split and uses the plain
    triple loop, the same rule as ``rumpy_core``. The default is 64.

    Args:
        a: Left matrix of shape ``(m, k)``.
        b: Right matrix of shape ``(k, n)``.
        leaf_size: Strassen cutoff. ``0`` selects the plain triple loop.
        out: Optional C-contiguous, writeable ``float64`` array of shape
            ``(m, n)``. The product is stored in this array.

    Returns:
        The product. A NumPy ``a`` returns a new ``float64`` array. A list or
        tuple ``a`` returns a nested list. When ``out`` is given, that same
        array is returned.

    Raises:
        DimensionMismatchError: The column count of ``a`` differs from the
            row count of ``b``.
        InvalidInputError: An operand or ``leaf_size`` cannot be used, ``out``
            is not a NumPy array, or the Rust core reports an input failure.
        ValueError: ``out`` is not a C-contiguous ``float64`` array whose
            shape is ``(m, n)``.
        CoreError: The Rust core fails for a reason other than those input
            failures.

    Examples:
        >>> from nrumpy import matmul
        >>> matmul([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
        [[19.0, 22.0], [43.0, 50.0]]
    """
    a_rows = to_2d_list(a)
    b_rows = to_2d_list(b)
    a_shape = shape_of(a_rows)
    b_shape = shape_of(b_rows)
    if a_shape[1] != b_shape[0]:
        raise _mismatch(a_shape, b_shape)

    checked_leaf = _validate_leaf_size(leaf_size)
    if out is not None:
        _validate_out(out, (a_shape[0], b_shape[1]))

    product = _call_core(a_rows, b_rows, checked_leaf)
    if out is not None:
        np.copyto(out, np.asarray(product, dtype=np.float64))
        return out

    like = a if isinstance(a, np.ndarray) else None
    return from_2d_list(product, like=like)


def matmul_into(a, b, out, leaf_size: int = 64):
    """Multiply ``a`` and ``b`` and store the product in ``out``.

    Args:
        a: Left matrix of shape ``(m, k)``.
        b: Right matrix of shape ``(k, n)``.
        out: C-contiguous, writeable ``float64`` array of shape ``(m, n)``.
        leaf_size: Strassen cutoff. ``0`` uses the plain triple loop.

    Returns:
        ``out``, filled with the product.

    Raises:
        InvalidInputError: ``out`` is missing or is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous ``float64`` array of the
            product shape.
        DimensionMismatchError: The inner dimensions of ``a`` and ``b`` differ.
        CoreError: The Rust core fails unexpectedly.

    Examples:
        >>> import numpy as np
        >>> from nrumpy import matmul_into
        >>> buffer = np.zeros((2, 2))
        >>> matmul_into(
        ...     [[1.0, 2.0], [3.0, 4.0]],
        ...     [[5.0, 6.0], [7.0, 8.0]],
        ...     buffer,
        ... ) is buffer
        True
    """
    if out is None:
        raise InvalidInputError("matmul_into requires an output array")
    return matmul(a, b, leaf_size=leaf_size, out=out)


def matpow(a, n, *, leaf_size: int = 64, out=None):
    """Return ``a`` raised to the non-negative integer power ``n``.

    ``a`` is square with shape ``(m, m)``. ``n == 0`` returns the ``m×m``
    identity. ``n == 1`` returns a copy of ``a``. Larger exponents use
    exponentiation by squaring, and each product uses ``matmul`` with the
    same ``leaf_size``.

    Args:
        a: Square matrix of shape ``(m, m)``.
        n: Exponent, an integer greater than or equal to zero.
        leaf_size: Strassen cutoff. ``0`` selects the plain triple loop.
        out: Optional C-contiguous, writeable ``float64`` array of shape
            ``(m, m)``. The power is stored in this array.

    Returns:
        The power. A NumPy ``a`` returns a new ``float64`` array. A list or
        tuple ``a`` returns a nested list. When ``out`` is given, that same
        array is returned.

    Raises:
        DimensionMismatchError: ``a`` is not square.
        InvalidInputError: ``a``, ``n``, or ``leaf_size`` cannot be used,
            ``out`` is not a NumPy array, or the Rust core reports an input
            failure.
        ValueError: ``out`` is not a C-contiguous ``float64`` array whose
            shape is ``(m, m)``.
        CoreError: The Rust core fails for a reason other than those input
            failures.

    Examples:
        >>> from nrumpy import matpow
        >>> matpow([[1.0, 1.0], [1.0, 0.0]], 5)
        [[8.0, 5.0], [5.0, 3.0]]
    """
    rows = to_2d_list(a)
    shape = shape_of(rows)
    if shape[0] != shape[1]:
        raise _not_square(shape)

    checked_n = _validate_exponent(n)
    checked_leaf = _validate_leaf_size(leaf_size)
    if out is not None:
        _validate_out(out, shape)

    powered = _call_pow(rows, checked_n, checked_leaf)
    if out is not None:
        np.copyto(out, np.asarray(powered, dtype=np.float64))
        return out

    like = a if isinstance(a, np.ndarray) else None
    return from_2d_list(powered, like=like)


def matpow_into(a, n, out, leaf_size: int = 64):
    """Raise ``a`` to ``n`` and store the power in ``out``.

    Args:
        a: Square matrix of shape ``(m, m)``.
        n: Exponent, an integer greater than or equal to zero.
        out: C-contiguous, writeable ``float64`` array of shape ``(m, m)``.
        leaf_size: Strassen cutoff. ``0`` uses the plain triple loop.

    Returns:
        ``out``, filled with the power.

    Raises:
        InvalidInputError: ``out`` is missing or is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous ``float64`` array of the
            power's shape.
        DimensionMismatchError: ``a`` is not square.
        CoreError: The Rust core fails unexpectedly.

    Examples:
        >>> import numpy as np
        >>> from nrumpy import matpow_into
        >>> buffer = np.zeros((2, 2))
        >>> matpow_into([[1.0, 1.0], [1.0, 0.0]], 2, buffer) is buffer
        True
    """
    if out is None:
        raise InvalidInputError("matpow_into requires an output array")
    return matpow(a, n, leaf_size=leaf_size, out=out)


def trace(a):
    """Return the sum of the main diagonal of ``a``.

    The sum covers ``a[i, i]`` for every ``i`` below both dimensions. A
    rectangular matrix is accepted. A ``2×3`` matrix sums two diagonal
    entries.

    Args:
        a: Matrix of shape ``(m, n)``.

    Returns:
        The diagonal sum as a Python ``float``.

    Raises:
        InvalidInputError: ``a`` cannot be used, or the Rust core reports an
            input failure.
        CoreError: The Rust core fails unexpectedly.

    Examples:
        >>> from nrumpy import trace
        >>> trace([[1.0, 2.0], [3.0, 4.0]])
        5.0
    """
    rows = to_2d_list(a)
    return float(_invoke(lambda extension: extension.trace(rows)))


def norm(a):
    """Return the Frobenius norm of ``a``.

    The Frobenius norm is the square root of the sum of squares of every
    entry. Any shape is accepted.

    Args:
        a: Matrix of shape ``(m, n)``.

    Returns:
        The norm as a Python ``float``.

    Raises:
        InvalidInputError: ``a`` cannot be used, or the Rust core reports an
            input failure.
        CoreError: The Rust core fails unexpectedly.

    Examples:
        >>> from nrumpy import norm
        >>> norm([[3.0, 4.0]])
        5.0
    """
    rows = to_2d_list(a)
    return float(_invoke(lambda extension: extension.norm(rows)))


def _mismatch(
    a_shape: tuple[int, int], b_shape: tuple[int, int]
) -> DimensionMismatchError:
    a_rows, a_cols = a_shape
    b_rows, b_cols = b_shape
    return DimensionMismatchError(
        f"shapes ({a_rows},{a_cols}) and ({b_rows},{b_cols}) not aligned: "
        f"{a_cols} (dim 1) != {b_rows} (dim 0)"
    )


def _not_square(shape: tuple[int, int]) -> DimensionMismatchError:
    rows, cols = shape
    return DimensionMismatchError(f"matrix is not square: {rows}×{cols}")


def _validate_exponent(exponent: object) -> int:
    value = _non_negative_int(exponent, "exponent")
    if value > _U64_MAX:
        raise InvalidInputError(f"exponent {value} does not fit in u64")
    return value


def _validate_leaf_size(leaf_size: object) -> int:
    value = _non_negative_int(leaf_size, "leaf_size")
    if value > _USIZE_MAX:
        raise InvalidInputError(f"leaf_size {value} does not fit in usize")
    return value


def _non_negative_int(value: object, name: str) -> int:
    # bool subclasses int, and np.bool_ is not a Python bool.
    if isinstance(value, (bool, np.bool_)):
        raise InvalidInputError(f"{name} must be an integer >= 0, got bool")
    if isinstance(value, int):
        number = value
    elif isinstance(value, np.integer):
        number = int(value)
    else:
        raise InvalidInputError(
            f"{name} must be an integer >= 0, got {type(value).__name__}"
        )
    if number < 0:
        raise InvalidInputError(f"{name} must be >= 0, got {number}")
    return number


def _validate_out(out: object, shape: tuple[int, int]) -> None:
    if not isinstance(out, np.ndarray):
        raise InvalidInputError(
            f"out must be a float64 numpy.ndarray, got {type(out).__name__}"
        )
    if out.ndim != 2 or out.shape != shape:
        raise ValueError(
            f"out must be 2-dimensional with shape {shape}, got shape {tuple(out.shape)}"
        )
    if out.dtype != np.float64:
        raise ValueError(f"out dtype must be float64, got {out.dtype}")
    if not out.flags["C_CONTIGUOUS"]:
        raise ValueError("out must be C-contiguous")
    if not out.flags.writeable:
        raise InvalidInputError("out array is not writeable")


def _load_extension():
    """Import the compiled extension.

    Maturin places the mixed-project module at ``nrumpy.rumpy_core``. A
    top-level ``rumpy_core`` is the older layout. ``sys.modules`` is checked
    first so a test can substitute either name.
    """
    last_error: ImportError | None = None
    for name in ("nrumpy.rumpy_core", "rumpy_core"):
        cached = sys.modules.get(name)
        if cached is not None:
            return cached
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            last_error = exc
    raise ImportError(
        "rumpy_core is not built. From the repository root run `maturin develop`."
    ) from last_error


def _call_core(
    a_rows: list[list[float]], b_rows: list[list[float]], leaf_size: int
) -> list[list[float]]:
    return _invoke(lambda extension: extension.matmul(a_rows, b_rows, leaf_size))


def _call_pow(
    a_rows: list[list[float]], exponent: int, leaf_size: int
) -> list[list[float]]:
    return _invoke(lambda extension: extension.matpow(a_rows, exponent, leaf_size))


def _invoke(call) -> list[list[float]]:
    extension = _load_extension()
    try:
        return call(extension)
    except ValueError as exc:
        # Rust reports dimension mismatch, a non-square power, overflow, and
        # other kernel input failures as ValueError. Anything else is an
        # unexpected core failure.
        message = str(exc)
        if message.startswith(("dimension mismatch", "matrix is not square")):
            raise DimensionMismatchError(message) from exc
        raise InvalidInputError(message) from exc
    except Exception as exc:
        raise CoreError(str(exc)) from exc
