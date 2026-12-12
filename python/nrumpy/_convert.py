"""Convert matrices to and from nested lists of Python floats.

The Rust core takes ``list[list[float]]``. This module accepts the containers
callers actually pass and rejects values that would not be a rectangular
numeric matrix.
"""

from collections.abc import Sequence
from typing import NamedTuple, TypeGuard

import numpy as np

from nrumpy.errors import InvalidInputError

# ``tolist()`` should yield a list, tuple, or ndarray. A small cap stops a
# converter that returns another converter from recursing forever.
_MAX_TOLIST_HOPS = 8


def to_2d_list(obj: object) -> list[list[float]]:
    """Convert ``obj`` to a rectangular list of Python floats.

    Integers, including NumPy integer scalars and integer arrays, are cast
    to ``float``.

    Args:
        obj: A 2-D NumPy array, a list of rows, a tuple of rows, or an object
            whose ``tolist()`` returns one of those.

    Returns:
        A new list of rows. Each element is a Python ``float``.

    Raises:
        InvalidInputError: ``obj`` is empty, not 2-D, ragged, boolean, or
            contains a non-numeric element.

    Examples:
        >>> from nrumpy._convert import to_2d_list
        >>> to_2d_list(((1, 2), (3, 4)))
        [[1.0, 2.0], [3.0, 4.0]]
    """
    return _to_2d_list(obj, hops=0)


def shape_of(rows: list[list[float]]) -> tuple[int, int]:
    """Return the row and column counts of a rectangular nested list.

    Args:
        rows: Rectangular rows, usually the result of ``to_2d_list``. An
            empty list has no columns to read.

    Returns:
        ``(row count, column count)``. An empty list returns ``(0, 0)``.

    Examples:
        >>> from nrumpy._convert import shape_of
        >>> shape_of([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        (2, 3)
    """
    if not rows:
        return (0, 0)
    return (len(rows), len(rows[0]))


def from_2d_list(
    data: list[list[float]],
    like: object = None,
    dtype: np.dtype | None = None,
) -> list[list[float]] | np.ndarray:
    """Return ``data`` in the same kind of container as ``like``.

    Args:
        data: Nested list of floats, usually a product from the core.
        like: Container that selects the result type. A NumPy array selects
            ``numpy.asarray``. ``None``, a list, and a tuple select the
            nested list.
        dtype: NumPy dtype used when ``like`` is an array. ``None`` keeps
            ``numpy.asarray``'s default, which is ``float64`` for these
            lists.

    Returns:
        ``numpy.asarray(data)`` when ``like`` is a NumPy array, otherwise
        ``data``.

    Examples:
        >>> import numpy as np
        >>> from nrumpy._convert import from_2d_list
        >>> rows = [[1.0, 2.0], [3.0, 4.0]]
        >>> from_2d_list(rows, like=np.zeros((2, 2))).shape
        (2, 2)
        >>> from_2d_list(rows) is rows
        True
    """
    if isinstance(like, np.ndarray):
        if dtype is None:
            return np.asarray(data)
        return np.asarray(data, dtype=dtype)
    return data


class BatchView(NamedTuple):
    """One matrix, or a batch of matrices, as nested Python floats.

    ``batch`` is 1 for a single matrix. ``rows`` and ``cols`` are that
    matrix's shape. Every matrix in ``matrices`` has that shape. An empty
    NumPy batch keeps ``rows`` and ``cols`` and stores no matrices.
    """

    batch: int
    rows: int
    cols: int
    matrices: list[list[list[float]]]


def operand_rank(obj: object) -> int:
    """Return the number of dimensions in ``obj``.

    A NumPy array uses ``ndim``. A list of rows is 2. A list of matrices is
    3. An empty list raises ``InvalidInputError``.

    Args:
        obj: A matrix, a batch of matrices, or an object with ``tolist()``.

    Returns:
        The rank. Callers accept 2 and 3 and reject the rest.

    Raises:
        InvalidInputError: ``obj`` is empty or cannot be read as a matrix.
    """
    return _operand_rank(obj, hops=0)


def to_batch(obj: object) -> BatchView:
    """Convert ``obj`` to a batch of rectangular matrices.

    A 2-D matrix becomes a batch of length 1. A 3-D value is a batch. A
    NumPy batch of length 0 keeps the matrix shape and returns no matrices.

    Args:
        obj: A 2-D or 3-D NumPy array, a nested list or tuple, or an object
            whose ``tolist()`` returns one of those.

    Returns:
        The batch length, the shared matrix shape, and the converted
        matrices.

    Raises:
        InvalidInputError: ``obj`` is not a numeric matrix or batch, a
            matrix is empty, or the matrices in a batch differ in shape.
    """
    return _to_batch(obj, hops=0)


def _to_2d_list(obj: object, hops: int) -> list[list[float]]:
    if isinstance(obj, np.ndarray):
        return _ndarray_to_rows(obj)

    if _is_sequence(obj):
        return _sequence_to_rows(obj)

    return _to_2d_list(_via_tolist(obj, hops), hops + 1)


def _operand_rank(obj: object, hops: int) -> int:
    if isinstance(obj, np.ndarray):
        return int(obj.ndim)
    if _is_sequence(obj):
        return _sequence_rank(obj)
    return _operand_rank(_via_tolist(obj, hops), hops + 1)


def _to_batch(obj: object, hops: int) -> BatchView:
    if isinstance(obj, np.ndarray):
        return _ndarray_to_batch(obj)
    if _is_sequence(obj):
        return _sequence_to_batch(obj)
    return _to_batch(_via_tolist(obj, hops), hops + 1)


def _via_tolist(obj: object, hops: int) -> object:
    tolist = getattr(obj, "tolist", None)
    if not callable(tolist):
        raise InvalidInputError(f"expected a 2-D matrix, got {type(obj).__name__}")
    if hops >= _MAX_TOLIST_HOPS:
        raise InvalidInputError(
            f"tolist() on {type(obj).__name__} did not produce a 2-D matrix"
        )
    try:
        converted = tolist()
    except Exception as exc:
        raise InvalidInputError(
            f"could not convert {type(obj).__name__} with tolist()"
        ) from exc
    if converted is obj:
        raise InvalidInputError(
            f"tolist() on {type(obj).__name__} did not produce a 2-D matrix"
        )
    return converted


def _sequence_rank(obj: Sequence[object]) -> int:
    if len(obj) == 0:
        raise InvalidInputError("expected a non-empty matrix, got 0 rows")
    first = obj[0]
    if isinstance(first, np.ndarray):
        # A list of matrices is a batch. A list of 1-D rows stays rank 2 so
        # the 2-D converter reports it.
        return int(first.ndim) + 1
    if not _is_sequence(first):
        return 1
    if len(first) == 0:
        # ``[[]]`` is a 2-D matrix with no columns.
        return 2
    return 1 + _sequence_rank(first)


def _ndarray_to_batch(array: np.ndarray) -> BatchView:
    if array.ndim == 2:
        rows = _ndarray_to_rows(array)
        height, width = shape_of(rows)
        return BatchView(1, height, width, [rows])
    if array.ndim != 3:
        raise InvalidInputError(
            "expected a 2-D matrix or a batch of matrices, "
            f"got a {array.ndim}-D array of shape {array.shape}"
        )
    batch, height, width = (
        int(array.shape[0]),
        int(array.shape[1]),
        int(array.shape[2]),
    )
    if array.dtype.kind == "b":
        raise InvalidInputError(
            f"boolean arrays are not numeric matrices (dtype {array.dtype})"
        )
    if array.dtype.kind == "O":
        return _sequence_to_batch(array.tolist())
    if array.dtype.kind not in {"i", "u", "f"}:
        raise InvalidInputError(f"expected a numeric array, got dtype {array.dtype}")
    if batch == 0:
        return BatchView(0, height, width, [])
    if height == 0 or width == 0:
        raise InvalidInputError(
            f"expected a non-empty matrix, got shape {height}×{width}"
        )
    converted = np.asarray(array, dtype=np.float64).tolist()
    return BatchView(batch, height, width, converted)


def _sequence_to_batch(obj: Sequence[object]) -> BatchView:
    rank = _sequence_rank(obj)
    if rank == 2:
        rows = _sequence_to_rows(obj)
        height, width = shape_of(rows)
        return BatchView(1, height, width, [rows])
    if rank != 3:
        raise InvalidInputError(
            f"expected a 2-D matrix or a batch of matrices, got a {rank}-D sequence"
        )
    matrices: list[list[list[float]]] = []
    shape: tuple[int, int] | None = None
    for index, item in enumerate(obj):
        try:
            rows = to_2d_list(item)
        except InvalidInputError as exc:
            raise InvalidInputError(f"batch item {index}: {exc}") from exc
        item_shape = shape_of(rows)
        if shape is None:
            shape = item_shape
        elif item_shape != shape:
            raise InvalidInputError(
                f"batch matrices must share a shape, but item {index} is "
                f"{item_shape[0]}×{item_shape[1]}, expected {shape[0]}×{shape[1]}"
            )
        matrices.append(rows)
    if shape is None:
        raise InvalidInputError("expected a non-empty matrix, got 0 rows")
    return BatchView(len(matrices), shape[0], shape[1], matrices)


def _ndarray_to_rows(array: np.ndarray) -> list[list[float]]:
    if array.ndim != 2:
        raise InvalidInputError(
            f"expected a 2-D matrix, got a {array.ndim}-D array of shape {array.shape}"
        )
    row_count, col_count = (int(array.shape[0]), int(array.shape[1]))
    if row_count == 0 or col_count == 0:
        raise InvalidInputError(
            f"expected a non-empty matrix, got shape {row_count}×{col_count}"
        )
    # Boolean arrays cast to 0/1 with astype. Reject them before that cast.
    if array.dtype.kind == "b":
        raise InvalidInputError(
            f"boolean arrays are not numeric matrices (dtype {array.dtype})"
        )
    if array.dtype.kind in {"i", "u", "f"}:
        return np.asarray(array, dtype=np.float64).tolist()
    if array.dtype.kind == "O":
        return _sequence_to_rows(array.tolist())
    raise InvalidInputError(f"expected a numeric array, got dtype {array.dtype}")


def _sequence_to_rows(obj: Sequence[object]) -> list[list[float]]:
    rows = list(obj)
    if len(rows) == 0:
        raise InvalidInputError("expected a non-empty matrix, got 0 rows")

    first = rows[0]
    if not _is_sequence(first):
        raise InvalidInputError(
            f"expected a 2-D matrix, got a 1-D {type(obj).__name__}"
        )

    width = len(first)
    if width == 0:
        raise InvalidInputError("expected a non-empty matrix, got 0 columns")

    converted: list[list[float]] = []
    for index, row in enumerate(rows):
        if not _is_sequence(row):
            raise InvalidInputError(
                f"expected a 2-D matrix, but row {index} is "
                f"{type(row).__name__}, not a row"
            )
        if len(row) != width:
            raise InvalidInputError(
                f"ragged matrix: row {index} has length {len(row)}, expected {width}"
            )
        converted.append(
            [_as_float(value, index, column) for column, value in enumerate(row)]
        )
    return converted


def _as_float(value: object, row: int, column: int) -> float:
    # bool subclasses int, and np.bool_ is not a Python bool. Both would
    # otherwise become 0.0 or 1.0.
    if isinstance(value, (bool, np.bool_)):
        raise InvalidInputError(
            f"boolean value at row {row}, column {column} is not numeric"
        )
    if _is_sequence(value):
        raise InvalidInputError(
            f"expected a 2-D matrix, but row {row}, column {column} "
            "contains a nested sequence"
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return float(value)
        except OverflowError as exc:
            raise InvalidInputError(
                f"value at row {row}, column {column} does not fit in a float"
            ) from exc
    raise InvalidInputError(
        f"non-numeric value {value!r} ({type(value).__name__}) "
        f"at row {row}, column {column}"
    )


def _is_sequence(obj: object) -> TypeGuard[Sequence[object]]:
    """A matrix or a row: a sequence other than ``str`` or ``bytes``."""
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))
