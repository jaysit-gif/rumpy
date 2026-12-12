"""Public matmul wrapper."""

import sys
import types

import numpy as np
import pytest

from nrumpy import (
    CoreError,
    DimensionMismatchError,
    InvalidInputError,
    matmul,
    matmul_into,
)

_A2 = [[1.0, 2.0], [3.0, 4.0]]
_B2 = [[5.0, 6.0], [7.0, 8.0]]
_C2 = [[19.0, 22.0], [43.0, 50.0]]

_A3 = [[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]]
_B3 = [[1.0, 2.0, 1.0], [0.0, 1.0, 2.0], [3.0, 0.0, 1.0]]
_C3 = [[10.0, 4.0, 8.0], [12.0, 1.0, 6.0], [5.0, 16.0, 17.0]]


@pytest.mark.needs_core
@pytest.mark.parametrize("leaf_size", [0, 1, 64])
def test_two_by_two_matches_hand_product(leaf_size):
    assert matmul(_A2, _B2, leaf_size=leaf_size) == _C2


@pytest.mark.needs_core
@pytest.mark.parametrize("leaf_size", [0, 1, 64])
def test_three_by_three_matches_hand_product(leaf_size):
    assert matmul(_A3, _B3, leaf_size=leaf_size) == _C3


@pytest.mark.needs_core
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [(5, 7, 3), (1, 8, 4), (6, 6, 2), (3, 1, 5), (9, 4, 8)],
)
def test_random_shapes_match_numpy(m, k, n):
    rng = np.random.default_rng(1000 + m * 100 + k * 10 + n)
    a = rng.standard_normal((m, k))
    b = rng.standard_normal((k, n))
    got = matmul(a, b)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, a @ b)


@pytest.mark.needs_core
def test_leaf_sizes_agree_on_non_power_of_two():
    a = [[float((i * 7 + j) % 5) for j in range(7)] for i in range(5)]
    b = [[float((i * 3 + j) % 7) for j in range(3)] for i in range(7)]
    results = [matmul(a, b, leaf_size=leaf) for leaf in (0, 1, 2, 64, 1000)]
    assert all(result == results[0] for result in results)
    np.testing.assert_allclose(results[0], np.asarray(a) @ np.asarray(b))


def test_dimension_mismatch_message():
    a = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(4)]
    with pytest.raises(DimensionMismatchError) as caught:
        matmul(a, b)
    assert str(caught.value) == (
        "shapes (2,3) and (4,5) not aligned: 3 (dim 1) != 4 (dim 0)"
    )


@pytest.mark.parametrize(
    "value",
    [
        [[1, 2], [3]],
        [[True, False], [False, True]],
        [["a", "b"], ["c", "d"]],
        [[1, "2"], [3, 4]],
        [],
        np.ones((2, 2, 2, 2)),
        np.array([[True, False], [False, True]]),
    ],
)
def test_bad_inputs_raise_invalid_input(value):
    with pytest.raises(InvalidInputError):
        matmul(value, [[1.0, 0.0], [0.0, 1.0]])


@pytest.mark.parametrize("leaf_size", [-1, 1.5, True, None, "64"])
def test_bad_leaf_size_raises_invalid_input(leaf_size):
    with pytest.raises(InvalidInputError):
        matmul([[1.0]], [[1.0]], leaf_size=leaf_size)


def test_leaf_size_is_keyword_only():
    with pytest.raises(TypeError):
        matmul([[1.0]], [[1.0]], 0)


@pytest.mark.needs_core
def test_numpy_in_numpy_out_and_list_in_list_out():
    numpy_product = matmul(np.array(_A2), np.array(_B2))
    assert isinstance(numpy_product, np.ndarray)
    assert numpy_product.dtype == np.float64
    np.testing.assert_array_equal(numpy_product, _C2)

    list_product = matmul(_A2, _B2)
    assert type(list_product) is list
    assert type(list_product[0]) is list
    assert list_product == _C2

    integer_product = matmul(
        np.array(_A2, dtype=np.int64), np.array(_B2, dtype=np.int32)
    )
    assert isinstance(integer_product, np.ndarray)
    assert integer_product.dtype == np.float64


@pytest.mark.needs_core
def test_out_buffer_is_written_and_returned():
    out = np.zeros((2, 2), dtype=np.float64)
    returned = matmul(np.array(_A2), np.array(_B2), out=out)
    assert returned is out
    np.testing.assert_array_equal(out, _C2)

    via_into = np.zeros((2, 2), dtype=np.float64)
    assert matmul_into(_A2, _B2, via_into) is via_into
    np.testing.assert_array_equal(via_into, _C2)


def test_bad_out_raises_invalid_input():
    with pytest.raises(InvalidInputError, match="float64"):
        matmul(_A2, _B2, out=[[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="dtype"):
        matmul(_A2, _B2, out=np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        matmul(_A2, _B2, out=np.zeros((3, 3), dtype=np.float64))
    fortran = np.zeros((2, 2), dtype=np.float64, order="F")
    assert not fortran.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError, match="C-contiguous"):
        matmul(_A2, _B2, out=fortran)
    frozen = np.zeros((2, 2), dtype=np.float64)
    frozen.setflags(write=False)
    with pytest.raises(InvalidInputError, match="writeable"):
        matmul(_A2, _B2, out=frozen)
    with pytest.raises(InvalidInputError, match="output array"):
        matmul_into(_A2, _B2, None)


def test_rust_value_error_maps_to_domain_errors(monkeypatch):
    fake = types.ModuleType("rumpy_core")
    pending = []

    def fake_matmul(a, b, force=None):
        del a, b, force
        raise ValueError(pending.pop(0))

    fake.matmul_default = fake_matmul
    monkeypatch.setitem(sys.modules, "nrumpy.rumpy_core", fake)
    monkeypatch.setitem(sys.modules, "rumpy_core", fake)

    pending.append("dimension mismatch: 1×1 is not compatible with 1×1")
    with pytest.raises(DimensionMismatchError, match="dimension mismatch") as caught:
        matmul([[1.0]], [[1.0]])
    assert isinstance(caught.value.__cause__, ValueError)

    pending.append("dimensions 4×4 do not fit in memory")
    with pytest.raises(InvalidInputError, match="do not fit") as caught:
        matmul([[1.0]], [[1.0]])
    assert isinstance(caught.value.__cause__, ValueError)


def test_unexpected_core_failure_is_wrapped(monkeypatch):
    fake = types.ModuleType("rumpy_core")

    def explode(a, b, force=None):
        del a, b, force
        raise RuntimeError("kernel blew up")

    fake.matmul_default = explode
    monkeypatch.setitem(sys.modules, "nrumpy.rumpy_core", fake)
    monkeypatch.setitem(sys.modules, "rumpy_core", fake)
    with pytest.raises(CoreError, match="kernel blew up") as caught:
        matmul([[2.0]], [[3.0]])
    assert isinstance(caught.value.__cause__, RuntimeError)
