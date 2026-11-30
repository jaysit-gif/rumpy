# rumpy

`nrumpy` multiplies matrices with Strassen's algorithm. The heavy product runs in the Rust crate `rumpy-core` and is exposed to Python as `nrumpy.matmul`. Values are `f64`. Storage in the core is row-major.

```python
import nrumpy

nrumpy.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])
# [[19.0, 22.0], [43.0, 50.0]]
```

Python 3.10 or newer. The only runtime dependency is NumPy.

## Install

From a clone of this repository, with a Rust toolchain and [maturin](https://www.maturin.rs/) available:

```bash
# editable install, debug
maturin develop

# editable install, release
maturin develop --release

# wheel, then install
maturin build --release
pip install target/wheels/nrumpy-*.whl
```

`pyproject.toml` already selects the `extension-module` feature, so those commands build a cdylib that does not link `libpython`. `make dev` is `maturin develop --release`.

`import nrumpy` succeeds before that extension exists. Calling `nrumpy.matmul` requires it. The installed module name is `nrumpy.rumpy_core`.

## Quick start

`a` has shape `(m, k)` and `b` has shape `(k, n)`. The product has shape `(m, n)`.

```python
import numpy as np
import nrumpy

lists = nrumpy.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])
# [[19.0, 22.0], [43.0, 50.0]]

a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]], dtype=np.int64)
arrays = nrumpy.matmul(a, b)
# float64 ndarray [[19.0, 22.0], [43.0, 50.0]]

buffer = np.zeros((2, 2))
nrumpy.matmul_into(a, b, buffer)  # writes buffer and returns it
```

`leaf_size` is keyword-only and defaults to 64. `0` selects the plain triple loop.

```python
nrumpy.matmul(a, b, leaf_size=0)
```

## `matmul`

```python
matmul(a, b, *, leaf_size: int = 64, out=None)
```

| Argument | Meaning |
| --- | --- |
| `a` | Left matrix, shape `(m, k)`. |
| `b` | Right matrix, shape `(k, n)`. |
| `leaf_size` | Strassen cutoff. An integer greater than or equal to 0. |
| `out` | Optional C-contiguous, writeable `float64` array of shape `(m, n)`. |

The result follows the left operand when `out` is omitted:

| Left operand | Result |
| --- | --- |
| `numpy.ndarray` | A new `float64` array. |
| `list` or `tuple` of rows | A nested `list` of Python `float`s. |

`Matrix` is the type alias for those two containers: `numpy.ndarray` or `list[list[float]]`. A tuple of rows is accepted as input and returns a nested list.

When `out` is given, the product is copied into that array with `numpy.copyto` and the same object is returned. `out` must already be a C-contiguous, writeable `float64` array of shape `(m, n)`. `matmul` does not cast or resize it. A wrong shape, a wrong dtype, or a Fortran-order array raises `ValueError`. A value that is not a NumPy array raises `InvalidInputError`.

`matmul_into(a, b, out, leaf_size=64)` is the same call with `out` required.

```python
out = np.zeros((2, 2))
assert nrumpy.matmul(a, b, out=out) is out
assert nrumpy.matmul_into(a, b, out) is out
```

The Rust product runs without the GIL. The Python wrapper checks shapes and converts values before that call, and converts the nested-list result afterward.

## Accepted matrices

Each operand is one of:

- a 2-D NumPy array of an integer or floating dtype
- a list of rows
- a tuple of rows
- any object whose `tolist()` returns one of those

Integers are cast to Python `float` before the `f64` core. A NumPy integer array therefore comes back as `float64`.

`matmul` rejects an operand and raises `InvalidInputError` when it is:

- not 2-D, including a 1-D vector or a 3-D array
- ragged, with rows of different lengths
- empty, including `[]`, `[[]]`, or a NumPy array with a zero side
- boolean, including `True` / `False` inside a row and a boolean NumPy array
- non-numeric, including strings

`leaf_size` must be an integer greater than or equal to 0. `True` is rejected because `bool` is a subclass of `int`. A negative value is rejected.

## Errors

Every rumpy exception subclasses `RumpyError`.

| Exception | When |
| --- | --- |
| `DimensionMismatchError` | `a` has shape `(m, k)` and `b` does not have `k` rows. |
| `InvalidInputError` | An operand or `leaf_size` cannot be used, `out` is not a NumPy array, or the core reports an input failure such as a product that does not fit in memory. |
| `ValueError` | `out` is not a C-contiguous `float64` array of shape `(m, n)`. |
| `CoreError` | The extension fails for some other reason. The message is the extension's message, and the original exception is chained with `raise ... from`. |

A shape mismatch uses this text:

```text
shapes (2,3) and (4,5) not aligned: 3 (dim 1) != 4 (dim 0)
```

```python
import nrumpy

try:
    nrumpy.matmul([[1, 2, 3], [4, 5, 6]], [[1, 2, 3, 4, 5]] * 4)
except nrumpy.DimensionMismatchError as exc:
    print(exc)
```

## How the product is computed

Strassen splits a square into four quadrants and forms seven products:

```text
M1 = (A11 + A22) (B11 + B22)
M2 = (A21 + A22) B11
M3 = A11 (B12 - B22)
M4 = A22 (B21 - B11)
M5 = (A11 + A12) B22
M6 = (A21 - A11) (B11 + B12)
M7 = (A12 - A22) (B21 + B22)
```

The quadrants of the product are

```text
C11 = M1 + M4 - M5 + M7
C12 = M3 + M5
C21 = M2 + M4
C22 = M1 - M2 + M3 + M6
```

Each product uses the same recurrence until the side is at most `leaf_size`, then a cache-blocked triple loop. `leaf_size == 0` skips Strassen and uses the plain `i, k, j` triple loop on the original shapes.

The recursive step needs a square whose side is a power of two. For shapes `m×k` and `k×n`, let `s` be the next power of two of `max(m, k, n)`. Each input is copied into the top-left of an `s×s` matrix of zeros, those squares are multiplied, and the result is the top-left `m×n` block. The extra zeros do not change the product. A `5×7` times a `7×3` pads to `8×8` and crops back to `5×3`. A square that is already a power of two is copied as itself. A `2×1000` times a `1000×3` pads to `1024×1024`.

The Python function calls the single-threaded Rust product. `rumpy_core::matmul_parallel` is the same algorithm with the seven quadrant products forked through `rayon::join` while the side is at least 256 (`PARALLEL_CUTOFF`). Smaller blocks stay on the thread that created them. That parallel entry is available from Rust and is not a Python argument.

## Rust crate

The crate is `rumpy-core`. Its library name is `rumpy_core`. Matrices are row-major `f64` values with private dimensions.

```rust
use rumpy_core::{matmul, matmul_parallel, Matrix};

let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
let c = matmul(&a, &b, 64)?;
let p = matmul_parallel(&a, &b, 64)?;
```

`naive_matmul` is the plain triple loop. `blocked_matmul` tiles `i`, then `j`, then `k`, and is the default Strassen leaf. `strassen_matmul` requires equal squares. The padding and cropping described above live in `matmul` and `matmul_parallel`.

On a zero side, `next_power_of_two(0)` is `1`, so the Rust functions skip padding and use the triple loop on the original shapes. The Python wrapper rejects empty matrices before that path.

`cargo test` builds the library without Python. The `extension-module` feature turns on PyO3 and exports `nrumpy.rumpy_core.matmul`.

## Development

From the repository root:

```bash
make dev    # maturin develop --release
make test   # pytest -q
make fmt    # cargo fmt and ruff format
make lint   # cargo clippy and ruff check
```

`pytest -q` runs the tests under `tests/`. Docstring examples are collected with `pytest --doctest-modules python/nrumpy`.
