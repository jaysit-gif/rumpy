"""Automatic fused-or-classical choice and the force override."""

import os

import numpy as np
import pytest

from nrumpy import InvalidInputError, fused_threshold, matmul, matpow

_A2 = [[1.0, 2.0], [3.0, 4.0]]
_B2 = [[5.0, 6.0], [7.0, 8.0]]
_C2 = [[19.0, 22.0], [43.0, 50.0]]

_A4 = [[float((i * 3 + j) % 5) for j in range(4)] for i in range(4)]
_B4 = [[float((i * 2 + j) % 4) for j in range(4)] for i in range(4)]


def _env_pins_a_path() -> bool:
    return os.environ.get("NRUMPY_FORCE", "").strip().lower() in {"fused", "classical"}


def _auto_leaf(n: int) -> int:
    """Leaf the omitted path uses for an ``n×n`` square at the live threshold."""
    if n % 2 == 0 and n >= fused_threshold():
        return n // 2
    return n


@pytest.mark.needs_core
def test_force_selects_one_level_or_one_gemm_on_a_small_square():
    classical = matmul(_A4, _B4, leaf_size=4)
    fused = matmul(_A4, _B4, leaf_size=2)
    assert matmul(_A4, _B4, force="classical") == classical
    assert matmul(_A4, _B4, force=" Fused ") == fused
    assert matmul(_A4, _B4, force="auto") == matmul(_A4, _B4, leaf_size=_auto_leaf(4))
    assert classical == matmul(_A4, _B4, leaf_size=0)
    assert fused == matmul(_A4, _B4, leaf_size=0)


@pytest.mark.needs_core
def test_odd_side_stays_classical_when_fused_is_forced():
    a = [[float((i * 3 + j) % 5) for j in range(3)] for i in range(3)]
    b = [[float((i + j) % 4) for j in range(3)] for i in range(3)]
    assert matmul(a, b, force="fused") == matmul(a, b, leaf_size=4)
    assert matmul(a, b, force="classical") == matmul(a, b, leaf_size=4)


@pytest.mark.needs_core
@pytest.mark.skipif(
    _env_pins_a_path(), reason="NRUMPY_FORCE overrides the omitted leaf"
)
def test_omitted_leaf_follows_the_threshold_on_a_small_square():
    assert matmul(_A2, _B2) == _C2
    assert matmul(_A4, _B4) == matmul(_A4, _B4, leaf_size=_auto_leaf(4))
    assert matpow([[1.0, 1.0], [1.0, 0.0]], 5) == [[8.0, 5.0], [5.0, 3.0]]


@pytest.mark.needs_core
def test_float32_force_fused_matches_the_classical_leaf():
    a = np.array(_A4, dtype=np.float32)
    b = np.array(_B4, dtype=np.float32)
    got = matmul(a, b, force="fused")
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, matmul(a, b, leaf_size=4))


def test_bad_force_and_combined_controls_raise():
    with pytest.raises(InvalidInputError):
        matmul(_A2, _B2, force="strassen")
    with pytest.raises(InvalidInputError):
        matmul(_A2, _B2, force=1)
    with pytest.raises(InvalidInputError):
        matmul(_A2, _B2, leaf_size=64, force="classical")
    with pytest.raises(InvalidInputError):
        matmul(_A2, _B2, leaf_size=None)
