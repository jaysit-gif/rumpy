"""Scaffold checks. These do not require the compiled extension."""

import builtins
import sys
from typing import Union

import numpy as np
import pytest

import rumpy
from rumpy import (
    CoreError,
    DimensionMismatchError,
    InvalidInputError,
    Matrix,
    RumpyError,
    matmul,
    matmul_into,
)


def test_version_matches_project():
    assert rumpy.__version__ == "0.1.0"


def test_error_classes_are_exported():
    assert rumpy.RumpyError is RumpyError
    assert rumpy.DimensionMismatchError is DimensionMismatchError
    assert rumpy.InvalidInputError is InvalidInputError
    assert rumpy.CoreError is CoreError
    assert rumpy.matmul is matmul
    assert rumpy.matmul_into is matmul_into
    assert rumpy.Matrix == Matrix
    assert Matrix == Union[np.ndarray, list[list[float]]]
    assert "matmul" in rumpy.__all__
    assert "Matrix" in rumpy.__all__


def test_errors_subclass_rumpy_error():
    assert issubclass(RumpyError, Exception)
    assert issubclass(DimensionMismatchError, RumpyError)
    assert issubclass(InvalidInputError, RumpyError)
    assert issubclass(CoreError, RumpyError)


def test_package_imports_when_extension_is_missing(monkeypatch):
    real_import = builtins.__import__

    def block_extension(name, *args, **kwargs):
        if name in {"rumpy_core", "rumpy.rumpy_core"} or name.startswith("rumpy_core."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_extension)
    assert rumpy.__version__ == "0.1.0"
    assert RumpyError.__name__ == "RumpyError"


def test_matmul_names_the_build_command_when_extension_is_missing(monkeypatch):
    real_import = builtins.__import__

    def block_extension(name, *args, **kwargs):
        if name in {"rumpy_core", "rumpy.rumpy_core"} or name.startswith("rumpy_core."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_extension)
    # None in sys.modules makes the import system report the module as missing.
    monkeypatch.setitem(sys.modules, "rumpy.rumpy_core", None)
    monkeypatch.setitem(sys.modules, "rumpy_core", None)
    with pytest.raises(ImportError, match="maturin develop"):
        rumpy.matmul([[1.0]], [[1.0]])
