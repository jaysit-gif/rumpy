"""Strassen matrix multiplication.

``matmul`` multiplies matrices through the ``rumpy_core`` extension.
``matpow`` raises a square matrix to a non-negative integer power.
``trace`` sums the main diagonal, and ``norm`` is the Frobenius norm.
Importing this package does not import that extension.

``Matrix`` is a 2-D NumPy array or a nested list of floats. ``matmul`` also
accepts ``float32`` and a batch of matrices. A NumPy left operand returns an
array. A list left operand returns a list.

Examples:
    >>> import nrumpy
    >>> callable(nrumpy.matmul)
    True
    >>> isinstance(nrumpy.__version__, str)
    True
"""

from typing import TypeAlias, Union

import numpy as np

from nrumpy.core import (
    auto_leaf_size,
    cached_fused_threshold,
    cached_leaf_size,
    calibrate_fused_threshold,
    calibrate_leaf_size,
    clear_fused_threshold,
    clear_leaf_size,
    fused_threshold,
    matmul,
    matmul_into,
    matpow,
    matpow_into,
    norm,
    set_fused_threshold,
    set_leaf_size,
    trace,
)
from nrumpy.errors import (
    CoreError,
    DimensionMismatchError,
    InvalidInputError,
    RumpyError,
)

# A 2-D NumPy array or a nested list of floats.
Matrix: TypeAlias = Union[np.ndarray, list[list[float]]]

__all__ = [
    "CoreError",
    "DimensionMismatchError",
    "InvalidInputError",
    "Matrix",
    "RumpyError",
    "__version__",
    "auto_leaf_size",
    "cached_fused_threshold",
    "cached_leaf_size",
    "calibrate_fused_threshold",
    "calibrate_leaf_size",
    "clear_fused_threshold",
    "clear_leaf_size",
    "fused_threshold",
    "matmul",
    "matmul_into",
    "matpow",
    "matpow_into",
    "norm",
    "set_fused_threshold",
    "set_leaf_size",
    "trace",
]

__version__ = "0.2.1"
