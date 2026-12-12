"""Automatic Strassen leaf size."""

import pytest

import nrumpy
from nrumpy import (
    auto_leaf_size,
    cached_leaf_size,
    calibrate_leaf_size,
    clear_leaf_size,
    matmul,
    matpow,
    set_leaf_size,
)
from nrumpy.errors import InvalidInputError

_A2 = [[1.0, 2.0], [3.0, 4.0]]
_B2 = [[5.0, 6.0], [7.0, 8.0]]
_C2 = [[19.0, 22.0], [43.0, 50.0]]
_FIB = [[1.0, 1.0], [1.0, 0.0]]
_CANDIDATES = {128, 256, 512, 1024}


@pytest.mark.needs_core
def test_auto_matches_the_calibrated_leaf_on_a_hand_product():
    leaf = calibrate_leaf_size()
    assert leaf in _CANDIDATES
    assert cached_leaf_size() == leaf
    assert auto_leaf_size() == leaf
    assert matmul(_A2, _B2, leaf_size="auto") == _C2
    assert matmul(_A2, _B2, leaf_size=" Auto ") == _C2
    assert matmul(_A2, _B2, leaf_size=leaf) == _C2
    assert matpow(_FIB, 5, leaf_size="auto") == matpow(_FIB, 5, leaf_size=leaf)
    assert "calibrate_leaf_size" in nrumpy.__all__


@pytest.mark.needs_core
def test_set_leaf_size_overrides_auto_until_cleared():
    previous = cached_leaf_size()
    try:
        set_leaf_size(0)
        assert cached_leaf_size() == 0
        assert auto_leaf_size() == 0
        assert matmul(_A2, _B2, leaf_size="auto") == matmul(_A2, _B2, leaf_size=0)
    finally:
        if previous is None:
            clear_leaf_size()
        else:
            set_leaf_size(previous)
    assert cached_leaf_size() == previous


def test_set_leaf_size_rejects_a_non_integer():
    with pytest.raises(InvalidInputError):
        set_leaf_size(-1)
    with pytest.raises(InvalidInputError):
        set_leaf_size(True)
    with pytest.raises(InvalidInputError):
        set_leaf_size("auto")
