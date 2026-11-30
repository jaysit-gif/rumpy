"""Scaffold checks. These do not require the compiled extension."""

import builtins
import sys
from typing import Union

import numpy as np
import pytest

import nrumpy
from nrumpy import (
    CoreError,
    DimensionMismatchError,
    InvalidInputError,
    Matrix,
    RumpyError,
    matmul,
    matmul_into,
    matpow,
    matpow_into,
    norm,
    trace,
)


def test_version_matches_project():
    assert nrumpy.__version__ == "0.2.0"


def test_error_classes_are_exported():
    assert nrumpy.RumpyError is RumpyError
    assert nrumpy.DimensionMismatchError is DimensionMismatchError
    assert nrumpy.InvalidInputError is InvalidInputError
    assert nrumpy.CoreError is CoreError
    assert nrumpy.matmul is matmul
    assert nrumpy.matmul_into is matmul_into
    assert nrumpy.matpow is matpow
    assert nrumpy.matpow_into is matpow_into
    assert nrumpy.trace is trace
    assert nrumpy.norm is norm
    assert nrumpy.Matrix == Matrix
    assert Matrix == Union[np.ndarray, list[list[float]]]
    assert "matmul" in nrumpy.__all__
    assert "matpow" in nrumpy.__all__
    assert "trace" in nrumpy.__all__
    assert "norm" in nrumpy.__all__
    assert "Matrix" in nrumpy.__all__


def test_errors_subclass_rumpy_error():
    assert issubclass(RumpyError, Exception)
    assert issubclass(DimensionMismatchError, RumpyError)
    assert issubclass(InvalidInputError, RumpyError)
    assert issubclass(CoreError, RumpyError)


def test_package_imports_when_extension_is_missing(monkeypatch):
    real_import = builtins.__import__

    def block_extension(name, *args, **kwargs):
        if name in {"rumpy_core", "nrumpy.rumpy_core"} or name.startswith(
            "rumpy_core."
        ):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_extension)
    assert nrumpy.__version__ == "0.2.0"
    assert RumpyError.__name__ == "RumpyError"


def test_matmul_names_the_build_command_when_extension_is_missing(monkeypatch):
    real_import = builtins.__import__

    def block_extension(name, *args, **kwargs):
        if name in {"rumpy_core", "nrumpy.rumpy_core"} or name.startswith(
            "rumpy_core."
        ):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_extension)
    # None in sys.modules makes the import system report the module as missing.
    monkeypatch.setitem(sys.modules, "nrumpy.rumpy_core", None)
    monkeypatch.setitem(sys.modules, "rumpy_core", None)
    with pytest.raises(ImportError, match="maturin develop"):
        nrumpy.matmul([[1.0]], [[1.0]])
