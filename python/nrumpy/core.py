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

from nrumpy._convert import from_2d_list, operand_rank, shape_of, to_2d_list, to_batch
from nrumpy.errors import CoreError, DimensionMismatchError, InvalidInputError

__all__ = [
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

# PyO3 extracts `leaf_size` as `usize` and a matrix power as `u64`.
_USIZE_MAX = 2 ** (struct.calcsize("N") * 8) - 1
_U64_MAX = 2**64 - 1
# Distinguishes "argument omitted" from an explicit ``None``.
_OMITTED = object()
_FORCE_NAMES = ("fused", "classical", "auto")


def matmul(
    a,
    b,
    *,
    leaf_size: int | str | None = _OMITTED,
    dtype=None,
    out=None,
    force: str | None = _OMITTED,
):
    """Return the product of ``a`` and ``b``.

    ``a`` has shape ``(m, k)`` and ``b`` has shape ``(k, n)``. The product
    has shape ``(m, n)``. A batch has shape ``(B, m, k)`` on the left and
    ``(B, k, n)`` on the right, and the product has shape ``(B, m, n)``. A
    batch of length 1, or a single matrix beside a batch, is reused for
    every matrix on the other side. Nested lists, tuples of rows, lists of
    matrices, and 2-D or 3-D NumPy arrays are accepted.

    Leave ``leaf_size`` out to choose the product from the longest side.
    An even ``float64`` side at least as large as :func:`fused_threshold`
    uses one fused Strassen level. A rectangle also needs every side to be
    at least 8; a shorter side is one classical GEMM and is not padded to a
    square. That threshold is 2048 until
    :func:`calibrate_fused_threshold` or ``NRUMPY_FUSED_THRESHOLD`` sets
    another value. Every other product uses one classical GEMM. ``force`` is
    ``"fused"``, ``"classical"``, or ``"auto"`` and overrides that choice.
    When ``force`` is omitted, ``NRUMPY_FORCE`` is read the same way.
    An integer ``leaf_size`` is still the Strassen cutoff. ``0`` is the plain
    triple loop. ``"auto"`` is the cached machine leaf from
    :func:`calibrate_leaf_size`, not this automatic choice. Passing
    ``leaf_size`` and ``force`` together is an error. ``None`` is not a
    leaf size.

    ``dtype`` selects ``float32`` or ``float64``. When it is omitted, a
    ``float32`` NumPy left operand selects ``float32`` and every other left
    operand selects ``float64``.

    Args:
        a: Left matrix of shape ``(m, k)``, or a batch of shape ``(B, m, k)``.
        b: Right matrix of shape ``(k, n)``, or a batch of shape ``(B, k, n)``.
        leaf_size: Strassen cutoff when passed. ``0`` selects the plain
            triple loop. ``"auto"`` uses the cached machine leaf. Omit it
            to use :func:`fused_threshold`.
        dtype: ``"float32"``, ``"float64"``, ``numpy.float32``, or
            ``numpy.float64``. ``None`` follows the left operand.
        out: Optional C-contiguous, writeable array of the product shape and
            the dtype used for the product.
        force: ``"fused"``, ``"classical"``, or ``"auto"``. Omit it to read
            ``NRUMPY_FORCE`` when ``leaf_size`` is also omitted.

    Returns:
        The product. A NumPy ``a`` returns an array of the computation
        dtype. A list or tuple ``a`` returns a nested list. When ``out`` is
        given, that same array is returned.

    Raises:
        DimensionMismatchError: The inner dimensions differ, or the batch
            lengths differ and neither length is 1.
        InvalidInputError: An operand, ``dtype``, ``leaf_size``, or ``force``
            cannot be used, ``out`` is not a NumPy array, or the Rust core
            reports an input failure.
        ValueError: ``out`` is not a C-contiguous array of the product shape
            and dtype.
        CoreError: The Rust core fails for a reason other than those input
            failures.

    Examples:
        >>> from nrumpy import matmul
        >>> matmul([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
        [[19.0, 22.0], [43.0, 50.0]]
    """
    resolved = _resolve_dtype(dtype, a)
    plan = _product_plan(leaf_size, force)
    rank_a = operand_rank(a)
    rank_b = operand_rank(b)
    if rank_a <= 2 and rank_b <= 2:
        return _matmul_2d(a, b, resolved, plan, out)
    if rank_a not in (2, 3) or rank_b not in (2, 3):
        if rank_a not in (2, 3):
            raise _bad_rank(a, rank_a)
        raise _bad_rank(b, rank_b)
    return _matmul_batch(a, b, rank_a, rank_b, resolved, plan, out)


def matmul_into(
    a,
    b,
    out,
    leaf_size: int | str | None = _OMITTED,
    *,
    dtype=None,
    force: str | None = _OMITTED,
):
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

    Raises:
        InvalidInputError: ``out`` is missing or is not a NumPy array.
        ValueError: ``out`` is not a C-contiguous array of the product shape
            and dtype.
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
    return matmul(a, b, leaf_size=leaf_size, dtype=dtype, out=out, force=force)


def matpow(
    a,
    n,
    *,
    leaf_size: int | str | None = _OMITTED,
    out=None,
    force: str | None = _OMITTED,
):
    """Return ``a`` raised to the non-negative integer power ``n``.

    ``a`` is square with shape ``(m, m)``. ``n == 0`` returns the ``m×m``
    identity. ``n == 1`` returns a copy of ``a``. Larger exponents use
    exponentiation by squaring. Each product uses the same ``leaf_size`` or
    the same automatic choice as :func:`matmul`.

    Args:
        a: Square matrix of shape ``(m, m)``.
        n: Exponent, an integer greater than or equal to zero.
        leaf_size: Strassen cutoff when passed. Omit it for the automatic
            fused-or-classical choice.
        out: Optional C-contiguous, writeable ``float64`` array of shape
            ``(m, m)``. The power is stored in this array.
        force: ``"fused"``, ``"classical"``, or ``"auto"``.

    Returns:
        The power. A NumPy ``a`` returns a new ``float64`` array. A list or
        tuple ``a`` returns a nested list. When ``out`` is given, that same
        array is returned.

    Raises:
        DimensionMismatchError: ``a`` is not square.
        InvalidInputError: ``a``, ``n``, ``leaf_size``, or ``force`` cannot
            be used, ``out`` is not a NumPy array, or the Rust core reports
            an input failure.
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
    plan = _product_plan(leaf_size, force)
    if out is not None:
        _validate_out(out, shape, np.dtype(np.float64))

    powered = _call_pow(rows, checked_n, plan)
    if out is not None:
        np.copyto(out, np.asarray(powered, dtype=np.float64))
        return out

    like = a if isinstance(a, np.ndarray) else None
    return from_2d_list(powered, like=like)


def matpow_into(
    a,
    n,
    out,
    leaf_size: int | str | None = _OMITTED,
    *,
    force: str | None = _OMITTED,
):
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
    return matpow(a, n, leaf_size=leaf_size, out=out, force=force)


def calibrate_leaf_size() -> int:
    """Time the crossover again and store the leaf for this process.

    The measurement compares a classical ``f64`` GEMM with one and two
    Strassen levels on a ``512×512`` square. When the classical product wins,
    it repeats the comparison at ``1024``. The result is ``128``, ``256``,
    ``512``, or ``1024``. The GIL is released while that runs.

    Returns:
        The stored leaf size.

    Raises:
        CoreError: The extension fails while measuring.
    """
    return _invoke(lambda extension: extension.calibrate_leaf_size())


def auto_leaf_size() -> int:
    """Return the leaf ``"auto"`` would use, measuring on the first call.

    A stored leaf is returned as it is. Otherwise ``NRUMPY_LEAF_SIZE`` is
    used when it parses as an integer greater than or equal to zero. Any
    other value of that variable is ignored and the benchmark in
    :func:`calibrate_leaf_size` runs.

    Returns:
        The leaf size stored for this process.
    """
    return _invoke(lambda extension: extension.auto_leaf_size())


def cached_leaf_size() -> int | None:
    """Return the stored leaf, or ``None`` when this process has not chosen one.

    :func:`clear_leaf_size` makes this return ``None`` again.
    """
    return _invoke(lambda extension: extension.cached_leaf_size())


def set_leaf_size(leaf_size: int) -> None:
    """Store ``leaf_size`` without timing.

    Use this to restore a value saved from :func:`calibrate_leaf_size`.
    ``0`` selects the plain triple loop for later ``"auto"`` calls.

    Args:
        leaf_size: Strassen cutoff, an integer greater than or equal to zero.

    Raises:
        InvalidInputError: ``leaf_size`` is not an integer in range.
    """
    checked = _validate_leaf_size(leaf_size)
    _invoke(lambda extension: extension.set_leaf_size(checked))


def clear_leaf_size() -> None:
    """Drop the stored leaf.

    The next ``"auto"`` call reads ``NRUMPY_LEAF_SIZE`` or measures again.
    """
    _invoke(lambda extension: extension.clear_leaf_size())


def calibrate_fused_threshold() -> int:
    """Time classical GEMM against one fused level and store the crossover.

    A release build probes ``1024``, ``2048``, and ``4096``. Fused has to be
    more than 5% faster. The result is the smallest of those sides at which
    that side and every larger probe still win, or twice the largest probe
    when none do. The value is stored for this process and written to the
    cache file. A debug build probes ``32`` and ``64`` and does not write
    the file. Use ``maturin develop --release`` for a threshold that matches
    this procedure. The run is on the order of half a minute because the
    ``4096`` probe dominates. The GIL is released while it runs.

    This does not run on a normal :func:`matmul`. Call it when you want a
    machine-specific cutoff.

    Returns:
        The stored threshold. An even ``float64`` side at least this large
        uses one fused level when ``leaf_size`` is omitted.

    Raises:
        CoreError: The extension fails while measuring.
    """
    return _invoke(lambda extension: extension.calibrate_fused_threshold())


def fused_threshold() -> int:
    """Return the threshold the automatic product uses.

    A stored value is returned as it is. Otherwise ``NRUMPY_FUSED_THRESHOLD``
    is used when it is an integer greater than or equal to zero, or
    ``default``, which selects 2048 and ignores the cache file. Otherwise
    the cache file is read. Otherwise the result is 2048. This function
    does not measure.

    The file is ``$XDG_CACHE_HOME/nrumpy/fused-threshold``, or
    ``$HOME/.cache/nrumpy/fused-threshold``. ``NRUMPY_FUSED_THRESHOLD_FILE``
    replaces that path. An empty value disables the file.

    Returns:
        The threshold stored for this process.
    """
    return _invoke(lambda extension: extension.fused_threshold())


def cached_fused_threshold() -> int | None:
    """Return the stored threshold, or ``None`` when this process has not chosen one.

    :func:`clear_fused_threshold` makes this return ``None`` again. It does
    not read the environment or the cache file.
    """
    return _invoke(lambda extension: extension.cached_fused_threshold())


def set_fused_threshold(threshold: int) -> None:
    """Store ``threshold`` without timing and without writing the cache file.

    ``0`` fuses every even side on the automatic path. The value is what
    :func:`fused_threshold` returns until :func:`clear_fused_threshold` or
    :func:`calibrate_fused_threshold`.

    Args:
        threshold: Non-negative integer.

    Raises:
        InvalidInputError: ``threshold`` is not an integer in range.
    """
    checked = _non_negative_int(threshold, "threshold")
    if checked > _USIZE_MAX:
        raise InvalidInputError(f"threshold {checked} does not fit in usize")
    _invoke(lambda extension: extension.set_fused_threshold(checked))


def clear_fused_threshold() -> None:
    """Drop the stored threshold.

    The next :func:`fused_threshold` reads ``NRUMPY_FUSED_THRESHOLD``, then
    the cache file, then 2048. The file is left in place. Set
    ``NRUMPY_FUSED_THRESHOLD=default`` or an empty
    ``NRUMPY_FUSED_THRESHOLD_FILE`` to ignore that file.
    """
    _invoke(lambda extension: extension.clear_fused_threshold())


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


def _matmul_2d(a, b, dtype, plan, out):
    a_rows = to_2d_list(a)
    b_rows = to_2d_list(b)
    a_shape = shape_of(a_rows)
    b_shape = shape_of(b_rows)
    if a_shape[1] != b_shape[0]:
        raise _mismatch(a_shape, b_shape)

    if out is not None:
        _validate_out(out, (a_shape[0], b_shape[1]), dtype)

    product = _call_product(a_rows, b_rows, plan, dtype)
    if out is not None:
        np.copyto(out, np.asarray(product, dtype=dtype))
        return out

    like = a if isinstance(a, np.ndarray) else None
    return from_2d_list(product, like=like, dtype=dtype if like is not None else None)


def _matmul_batch(a, b, rank_a, rank_b, dtype, plan, out):
    prepared_a = to_batch(a)
    prepared_b = to_batch(b)
    if prepared_a.cols != prepared_b.rows:
        left_dim = 2 if rank_a == 3 else 1
        right_dim = 1 if rank_b == 3 else 0
        raise DimensionMismatchError(
            f"shapes {_format_shape(rank_a, prepared_a)} and "
            f"{_format_shape(rank_b, prepared_b)} not aligned: "
            f"{prepared_a.cols} (dim {left_dim}) != {prepared_b.rows} (dim {right_dim})"
        )
    count = _broadcast_count(prepared_a.batch, prepared_b.batch)
    if count is None:
        raise DimensionMismatchError(
            f"shapes {_format_shape(rank_a, prepared_a)} and "
            f"{_format_shape(rank_b, prepared_b)} not aligned: "
            f"{prepared_a.batch} (dim 0) != {prepared_b.batch} (dim 0)"
        )

    result_shape = (count, prepared_a.rows, prepared_b.cols)
    if out is not None:
        _validate_out(out, result_shape, dtype)

    if count == 0:
        product = []
    else:
        product = _call_batch(prepared_a.matrices, prepared_b.matrices, plan, dtype)
    if out is not None:
        np.copyto(out, _batch_array(product, result_shape, dtype))
        return out
    if isinstance(a, np.ndarray):
        return _batch_array(product, result_shape, dtype)
    return product


def _format_shape(rank: int, prepared) -> str:
    if rank == 2:
        return f"({prepared.rows},{prepared.cols})"
    return f"({prepared.batch},{prepared.rows},{prepared.cols})"


def _broadcast_count(left: int, right: int) -> int | None:
    if left == right or right == 1:
        return left
    if left == 1:
        return right
    return None


def _batch_array(product, shape: tuple[int, int, int], dtype: np.dtype) -> np.ndarray:
    if shape[0] == 0:
        return np.zeros(shape, dtype=dtype)
    return np.asarray(product, dtype=dtype)


def _bad_rank(obj: object, rank: int) -> InvalidInputError:
    if isinstance(obj, np.ndarray):
        return InvalidInputError(
            "expected a 2-D matrix or a batch of matrices, "
            f"got a {rank}-D array of shape {tuple(obj.shape)}"
        )
    return InvalidInputError(
        f"expected a 2-D matrix or a batch of matrices, got a {rank}-D sequence"
    )


def _resolve_dtype(dtype: object, left: object) -> np.dtype:
    if dtype is not None:
        return _parse_dtype(dtype)
    if isinstance(left, np.ndarray) and left.dtype == np.float32:
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _parse_dtype(dtype: object) -> np.dtype:
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key == "float32":
            return np.dtype(np.float32)
        if key == "float64":
            return np.dtype(np.float64)
        raise InvalidInputError(f"dtype must be float32 or float64, got {dtype!r}")
    try:
        resolved = np.dtype(dtype)
    except TypeError as exc:
        raise InvalidInputError(
            f"dtype must be float32 or float64, got {dtype!r}"
        ) from exc
    if resolved == np.float32 or resolved == np.float64:
        return resolved
    raise InvalidInputError(f"dtype must be float32 or float64, got {resolved.name}")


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


def _product_plan(leaf_size: object, force: object) -> tuple[str, int | str | None]:
    """Return ``("leaf", cutoff)`` or ``("force", mode)``.

    ``mode`` is ``None`` when the caller omitted ``force``, which tells Rust
    to read ``NRUMPY_FORCE``.
    """
    if leaf_size is None:
        _validate_leaf_size(leaf_size)
    leaf_given = leaf_size is not _OMITTED
    force_given = force is not _OMITTED and force is not None
    if leaf_given and force_given:
        raise InvalidInputError("pass leaf_size or force, not both")
    if leaf_given:
        return ("leaf", _resolve_leaf_size(leaf_size))
    if force_given:
        return ("force", _validate_force(force))
    return ("force", None)


def _validate_force(force: object) -> str:
    if not isinstance(force, str):
        raise InvalidInputError(
            f"force must be 'fused', 'classical', or 'auto', got {type(force).__name__}"
        )
    key = force.strip().lower()
    if key not in _FORCE_NAMES:
        raise InvalidInputError(
            f"force must be 'fused', 'classical', or 'auto', got {force!r}"
        )
    return key


def _resolve_leaf_size(leaf_size: object) -> int:
    if isinstance(leaf_size, str) and leaf_size.strip().lower() == "auto":
        return auto_leaf_size()
    return _validate_leaf_size(leaf_size)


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


def _validate_out(out: object, shape: tuple[int, ...], dtype: np.dtype) -> None:
    if not isinstance(out, np.ndarray):
        raise InvalidInputError(
            f"out must be a {dtype.name} numpy.ndarray, got {type(out).__name__}"
        )
    if out.ndim != len(shape) or tuple(out.shape) != tuple(shape):
        raise ValueError(
            f"out must be {len(shape)}-dimensional with shape {tuple(shape)}, "
            f"got shape {tuple(out.shape)}"
        )
    if out.dtype != dtype:
        raise ValueError(f"out dtype must be {dtype.name}, got {out.dtype}")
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


def _call_product(a_rows, b_rows, plan: tuple[str, int | str | None], dtype: np.dtype):
    kind, value = plan
    if kind == "leaf":
        return _call_core(a_rows, b_rows, value, dtype)
    if dtype == np.dtype(np.float32):
        return _invoke(
            lambda extension: extension.matmul_f32_default(a_rows, b_rows, value)
        )
    return _invoke(lambda extension: extension.matmul_default(a_rows, b_rows, value))


def _call_core(a_rows, b_rows, leaf_size: int, dtype: np.dtype):
    if dtype == np.dtype(np.float32):
        return _invoke(
            lambda extension: extension.matmul_f32(a_rows, b_rows, leaf_size)
        )
    return _invoke(lambda extension: extension.matmul(a_rows, b_rows, leaf_size))


def _call_batch(a_rows, b_rows, plan: tuple[str, int | str | None], dtype: np.dtype):
    kind, value = plan
    if kind == "leaf":
        if dtype == np.dtype(np.float32):
            return _invoke(
                lambda extension: extension.matmul_batch_f32(a_rows, b_rows, value)
            )
        return _invoke(lambda extension: extension.matmul_batch(a_rows, b_rows, value))
    if dtype == np.dtype(np.float32):
        return _invoke(
            lambda extension: extension.matmul_batch_f32_default(a_rows, b_rows, value)
        )
    return _invoke(
        lambda extension: extension.matmul_batch_default(a_rows, b_rows, value)
    )


def _call_pow(a_rows: list[list[float]], exponent: int, plan) -> list[list[float]]:
    kind, value = plan
    if kind == "leaf":
        return _invoke(lambda extension: extension.matpow(a_rows, exponent, value))
    return _invoke(lambda extension: extension.matpow_default(a_rows, exponent, value))


def _invoke(call):
    extension = _load_extension()
    try:
        return call(extension)
    except ValueError as exc:
        # Rust reports dimension mismatch, a non-square power, a batch
        # length mismatch, overflow, and other kernel input failures as
        # ValueError. Anything else is an unexpected core failure.
        message = str(exc)
        if message.startswith(
            ("dimension mismatch", "matrix is not square", "batch mismatch")
        ):
            raise DimensionMismatchError(message) from exc
        raise InvalidInputError(message) from exc
    except Exception as exc:
        raise CoreError(str(exc)) from exc
