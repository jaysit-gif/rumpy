"""Public matpow wrapper."""

import sys
import types

import numpy as np
import pytest

from nrumpy import (
    CoreError,
    DimensionMismatchError,
    InvalidInputError,
    matpow,
    matpow_into,
)

_FIB = [[1.0, 1.0], [1.0, 0.0]]
_FIB5 = [[8.0, 5.0], [5.0, 3.0]]


@pytest.mark.needs_core
@pytest.mark.parametrize("leaf_size", [0, 1, 64])
@pytest.mark.parametrize("exponent", [0, 1, 2, 5, 8])
def test_fibonacci_powers_match_numpy(leaf_size, exponent):
    got = matpow(_FIB, exponent, leaf_size=leaf_size)
    expected = np.linalg.matrix_power(np.array(_FIB), exponent)
    assert type(got) is list
    np.testing.assert_array_equal(got, expected)


@pytest.mark.needs_core
def test_fifth_fibonacci_power_is_the_hand_result():
    assert matpow(_FIB, 5) == _FIB5


@pytest.mark.needs_core
def test_numpy_in_numpy_out_and_integer_exponent():
    matrix = np.array(_FIB, dtype=np.int64)
    got = matpow(matrix, np.int64(5))
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, _FIB5)


@pytest.mark.needs_core
def test_random_square_matches_numpy():
    rng = np.random.default_rng(2026)
    matrix = rng.integers(-3, 4, size=(5, 5))
    got = matpow(matrix, 6, leaf_size=1)
    expected = np.linalg.matrix_power(matrix.astype(np.float64), 6)
    np.testing.assert_allclose(got, expected)


@pytest.mark.needs_core
def test_out_buffer_is_written_and_returned():
    out = np.zeros((2, 2), dtype=np.float64)
    returned = matpow(np.array(_FIB), 5, out=out)
    assert returned is out
    np.testing.assert_array_equal(out, _FIB5)

    via_into = np.zeros((2, 2), dtype=np.float64)
    assert matpow_into(_FIB, 5, via_into) is via_into
    np.testing.assert_array_equal(via_into, _FIB5)


def test_non_square_raises_dimension_mismatch():
    wide = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with pytest.raises(DimensionMismatchError, match="not square") as caught:
        matpow(wide, 2)
    assert str(caught.value) == "matrix is not square: 2×3"
    with pytest.raises(DimensionMismatchError, match="not square"):
        matpow(wide, 0)


@pytest.mark.parametrize("exponent", [-1, 1.5, True, None, "5"])
def test_bad_exponent_raises_invalid_input(exponent):
    with pytest.raises(InvalidInputError, match="exponent"):
        matpow([[1.0, 0.0], [0.0, 1.0]], exponent)


def test_exponent_is_positional_and_leaf_size_is_keyword_only():
    with pytest.raises(TypeError):
        matpow([[1.0]], 2, 0)


def test_bad_out_raises():
    with pytest.raises(InvalidInputError, match="float64"):
        matpow(_FIB, 2, out=[[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="shape"):
        matpow(_FIB, 2, out=np.zeros((3, 3), dtype=np.float64))
    with pytest.raises(InvalidInputError, match="output array"):
        matpow_into(_FIB, 2, None)


def test_rust_not_square_maps_to_dimension_mismatch(monkeypatch):
    fake = types.ModuleType("rumpy_core")

    def fake_matpow(a, n, force=None):
        del a, n, force
        raise ValueError("matrix is not square: 2×3")

    fake.matpow_default = fake_matpow
    monkeypatch.setitem(sys.modules, "nrumpy.rumpy_core", fake)
    monkeypatch.setitem(sys.modules, "rumpy_core", fake)
    with pytest.raises(DimensionMismatchError, match="not square") as caught:
        matpow([[1.0, 0.0], [0.0, 1.0]], 2)
    assert isinstance(caught.value.__cause__, ValueError)


def test_unexpected_core_failure_is_wrapped(monkeypatch):
    fake = types.ModuleType("rumpy_core")

    def explode(a, n, force=None):
        del a, n, force
        raise RuntimeError("power blew up")

    fake.matpow_default = explode
    monkeypatch.setitem(sys.modules, "nrumpy.rumpy_core", fake)
    monkeypatch.setitem(sys.modules, "rumpy_core", fake)
    with pytest.raises(CoreError, match="power blew up") as caught:
        matpow([[1.0]], 3)
    assert isinstance(caught.value.__cause__, RuntimeError)
