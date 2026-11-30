"""Public trace and Frobenius norm wrappers."""

import sys
import types

import numpy as np
import pytest

from nrumpy import CoreError, InvalidInputError, norm, trace


@pytest.mark.needs_core
def test_trace_matches_numpy_for_square_and_rectangular():
    square = np.array([[1, 2], [3, 4]], dtype=np.int64)
    wide = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    tall = np.array([[1.0], [2.0], [3.0]])
    assert trace(square) == float(np.trace(square))
    assert trace(wide.tolist()) == float(np.trace(wide))
    assert trace(tall) == float(np.trace(tall))
    assert type(trace([[1.0, 2.0], [3.0, 4.0]])) is float


@pytest.mark.needs_core
def test_norm_matches_numpy():
    matrix = np.array([[3.0, -4.0], [1.0, 2.0]])
    assert norm(matrix) == pytest.approx(float(np.linalg.norm(matrix)))
    assert norm([[3.0, 4.0]]) == 5.0
    assert type(norm(matrix)) is float

    huge = np.array([[1e200, 1e200]])
    assert norm(huge) == pytest.approx(1e200 * np.sqrt(2.0))
    assert np.isfinite(norm(huge))


@pytest.mark.parametrize(
    "value",
    [
        [[1, 2], [3]],
        [[True, False]],
        [["a", "b"]],
        [],
        np.ones((2, 2, 2)),
    ],
)
def test_bad_inputs_raise_invalid_input(value):
    with pytest.raises(InvalidInputError):
        trace(value)
    with pytest.raises(InvalidInputError):
        norm(value)


def test_unexpected_core_failure_is_wrapped(monkeypatch):
    fake = types.ModuleType("rumpy_core")

    def explode(a):
        del a
        raise RuntimeError("reduction blew up")

    fake.trace = explode
    fake.norm = explode
    monkeypatch.setitem(sys.modules, "nrumpy.rumpy_core", fake)
    monkeypatch.setitem(sys.modules, "rumpy_core", fake)
    with pytest.raises(CoreError, match="reduction blew up") as caught:
        trace([[1.0, 0.0], [0.0, 1.0]])
    assert isinstance(caught.value.__cause__, RuntimeError)
    with pytest.raises(CoreError, match="reduction blew up"):
        norm([[1.0, 0.0], [0.0, 1.0]])
