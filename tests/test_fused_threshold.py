"""Process cache for the fused-or-classical threshold."""

import pytest

import nrumpy
from nrumpy import (
    cached_fused_threshold,
    clear_fused_threshold,
    fused_threshold,
    matmul,
    set_fused_threshold,
)
from nrumpy.errors import InvalidInputError

_A4 = [[float((i * 3 + j) % 5) for j in range(4)] for i in range(4)]
_B4 = [[float((i * 2 + j) % 4) for j in range(4)] for i in range(4)]


def test_set_fused_threshold_rejects_a_non_integer():
    with pytest.raises(InvalidInputError):
        set_fused_threshold(-1)
    with pytest.raises(InvalidInputError):
        set_fused_threshold(True)
    with pytest.raises(InvalidInputError):
        set_fused_threshold("auto")


def test_names_are_exported():
    assert "calibrate_fused_threshold" in nrumpy.__all__
    assert "fused_threshold" in nrumpy.__all__
    assert "cached_fused_threshold" in nrumpy.__all__
    assert "set_fused_threshold" in nrumpy.__all__
    assert "clear_fused_threshold" in nrumpy.__all__


@pytest.mark.needs_core
def test_set_fused_threshold_changes_auto_on_a_small_square():
    previous = cached_fused_threshold()
    try:
        set_fused_threshold(2)
        assert cached_fused_threshold() == 2
        assert fused_threshold() == 2
        assert matmul(_A4, _B4, force="auto") == matmul(_A4, _B4, leaf_size=2)
    finally:
        if previous is None:
            clear_fused_threshold()
        else:
            set_fused_threshold(previous)
    assert cached_fused_threshold() == previous
