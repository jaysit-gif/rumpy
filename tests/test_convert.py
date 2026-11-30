"""Input conversion for nested float lists."""

import numpy as np
import pytest

from nrumpy._convert import from_2d_list, shape_of, to_2d_list
from nrumpy.errors import InvalidInputError


def _assert_floats(rows):
    assert all(type(value) is float for row in rows for value in row)


def test_numpy_float_array():
    array = np.array([[1.5, 2.0], [3.0, 4.5]], dtype=np.float64)
    rows = to_2d_list(array)
    assert rows == [[1.5, 2.0], [3.0, 4.5]]
    _assert_floats(rows)
    assert shape_of(rows) == (2, 2)
    restored = from_2d_list(rows, like=array)
    assert isinstance(restored, np.ndarray)
    assert restored.dtype == np.float64
    assert restored.shape == (2, 2)
    np.testing.assert_array_equal(restored, array)


def test_numpy_int_array_becomes_python_float():
    array = np.array([[1, 2], [3, 4]], dtype=np.int64)
    rows = to_2d_list(array)
    assert rows == [[1.0, 2.0], [3.0, 4.0]]
    _assert_floats(rows)
    assert shape_of(rows) == (2, 2)
    restored = from_2d_list(rows, like=array)
    assert isinstance(restored, np.ndarray)
    np.testing.assert_array_equal(restored, np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_ragged_list():
    with pytest.raises(InvalidInputError, match="ragged"):
        to_2d_list([[1, 2, 3], [4, 5]])


def test_rejects_3d_array():
    with pytest.raises(InvalidInputError, match="3-D"):
        to_2d_list(np.ones((2, 2, 2)))


@pytest.mark.parametrize(
    "obj",
    [
        [[True, False], [False, True]],
        np.array([[True, False], [False, True]]),
        [[1, np.True_], [0, 1]],
    ],
)
def test_rejects_bool(obj):
    with pytest.raises(InvalidInputError, match="[Bb]ool"):
        to_2d_list(obj)


@pytest.mark.parametrize(
    "obj",
    [
        [],
        [[]],
        [[], []],
        np.zeros((0, 0)),
        np.zeros((0, 3)),
        np.zeros((2, 0)),
    ],
)
def test_rejects_empty(obj):
    with pytest.raises(InvalidInputError, match="empty"):
        to_2d_list(obj)


def test_tuple_input():
    rows = to_2d_list(((1, 2), (3, 4)))
    assert rows == [[1.0, 2.0], [3.0, 4.0]]
    assert type(rows) is list
    assert type(rows[0]) is list
    _assert_floats(rows)
    assert shape_of(rows) == (2, 2)
    # A tuple is not an ndarray, so the reverse conversion stays a nested list.
    assert from_2d_list(rows, like=((1, 2), (3, 4))) is rows
    assert from_2d_list(rows) is rows


def test_rejects_non_numeric_string():
    with pytest.raises(InvalidInputError, match="non-numeric"):
        to_2d_list([[1, "2"], [3, 4]])
    with pytest.raises(InvalidInputError, match="non-numeric"):
        to_2d_list([["a", "b"], ["c", "d"]])


def test_list_of_ints_and_tolist_object():
    rows = to_2d_list([[1, 2], [3, 4]])
    assert rows == [[1.0, 2.0], [3.0, 4.0]]
    _assert_floats(rows)

    class Boxed:
        def tolist(self):
            return [[1, 2], [3, 4]]

    assert to_2d_list(Boxed()) == [[1.0, 2.0], [3.0, 4.0]]
