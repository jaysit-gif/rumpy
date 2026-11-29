"""Strassen matrix multiplication.

``matmul`` multiplies matrices through the ``rumpy_core`` extension.
Importing this package does not import that extension.

``Matrix`` is a 2-D NumPy array or a nested list of floats. A NumPy left
operand returns an array. A list left operand returns a list.

Examples:
    >>> import rumpy
    >>> callable(rumpy.matmul)
    True
    >>> isinstance(rumpy.__version__, str)
    True
"""

from typing import TypeAlias, Union

import numpy as np

from rumpy.core import matmul, matmul_into
from rumpy.errors import (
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
    "matmul",
    "matmul_into",
]

__version__ = "0.1.0"
