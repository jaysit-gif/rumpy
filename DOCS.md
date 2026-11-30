# rumpy

`nrumpy` multiplies matrices with Strassen's algorithm, raises a square matrix to a non-negative integer power, sums a diagonal, and computes a Frobenius norm. The work runs in the Rust crate `rumpy-core`. Values are `f64`. Storage in the core is row-major.

Python 3.10 or newer. The only runtime dependency is NumPy.

## Install

From a clone of this repository, with a Rust toolchain and [maturin](https://www.maturin.rs/):

```bash
# editable install, debug
maturin develop

# editable install, release
maturin develop --release

# wheel, then install
maturin build --release
pip install target/wheels/nrumpy-*.whl
```

`pyproject.toml` selects the `extension-module` feature, so those commands build a cdylib and leave `libpython` to the interpreter that loads it. `make dev` is `maturin develop --release`.

`import nrumpy` succeeds before that extension exists. Calling `matmul`, `matpow`, `trace`, or `norm` requires it. The installed module name is `nrumpy.rumpy_core`.

For a released build:

```bash
pip install nrumpy
```

## Usage

```python
import numpy as np
import nrumpy

nrumpy.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])
# [[19.0, 22.0], [43.0, 50.0]]

a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]], dtype=np.int64)
nrumpy.matmul(a, b)
# float64 ndarray [[19.0, 22.0], [43.0, 50.0]]

buffer = np.zeros((2, 2))
nrumpy.matmul_into(a, b, buffer)  # writes buffer and returns it

nrumpy.matmul(a, b, leaf_size=0)  # plain triple loop
nrumpy.matpow([[1, 1], [1, 0]], 5)
# [[8.0, 5.0], [5.0, 3.0]]

nrumpy.trace([[1, 2, 3], [4, 5, 6]])
# 6.0

nrumpy.norm([[3, 4]])
# 5.0
```

`a` has shape `(m, k)` and `b` has shape `(k, n)`. The product has shape `(m, n)`. `leaf_size` is keyword-only and defaults to 64.

## `matmul`

```python
matmul(a, b, *, leaf_size: int = 64, out=None)
```

| Argument | Meaning |
| --- | --- |
| `a` | Left matrix, shape `(m, k)`. |
| `b` | Right matrix, shape `(k, n)`. |
| `leaf_size` | Strassen cutoff. An integer greater than or equal to 0. `0` selects the plain triple loop. |
| `out` | Optional C-contiguous, writeable `float64` array of shape `(m, n)`. |

The result follows the left operand when `out` is omitted:

| Left operand | Result |
| --- | --- |
| `numpy.ndarray` | A new `float64` array. |
| `list` or `tuple` of rows | A nested `list` of Python `float`s. |

`Matrix` is the type alias for those two containers: `numpy.ndarray` or `list[list[float]]`. A tuple of rows is accepted as input and returns a nested list.

When `out` is given, the product is copied into that array with `numpy.copyto` and the same object is returned. `out` must already have the product shape, dtype `float64`, and C order, and it must be writeable. `matmul` leaves its shape and dtype alone. A wrong shape, a wrong dtype, or Fortran order raises `ValueError`. Any other `out` value raises `InvalidInputError`.

`matmul_into(a, b, out, leaf_size=64)` is the same call with `out` required.

The Rust product runs without the GIL. The Python wrapper checks shapes and converts values before that call, and converts the nested-list result afterward.

## `matpow`

```python
matpow(a, n, *, leaf_size: int = 64, out=None)
```

`a` has shape `(m, m)`. `n` is an integer greater than or equal to 0. The result is `a` to the power `n`, computed by exponentiation by squaring. Each product is `matmul` with the same `leaf_size`.

| `n` | Result |
| --- | --- |
| `0` | The `m×m` identity. |
| `1` | A copy of `a`. |
| `2` and up | Squares and products of `a`. The number of products follows the bits of `n`. |

The result container and the `out` buffer follow `matmul`. The buffer shape is `(m, m)`. `matpow_into(a, n, out, leaf_size=64)` is the same call with `out` required.

A matrix that is not square raises `DimensionMismatchError`. A negative exponent, a boolean, or a non-integer raises `InvalidInputError`.

The running power starts as `a`. Each lower bit of `n` squares it, and a set bit multiplies by `a` again. `matpow_parallel` uses `matmul_parallel` for those products. Python calls the single-threaded `matpow`.

## `trace` and `norm`

```python
trace(a)
norm(a)
```

`trace` returns the sum of `a[i, i]` for every `i` below both dimensions. A `2×3` matrix contributes `a[0, 0] + a[1, 1]`. `norm` returns the Frobenius norm, the square root of the sum of squares of every entry.

Both accept the same matrices as `matmul` and return a Python `float`. The norm uses a scaled sum of squares, so large finite entries stay finite when the mathematical result is finite.

## Accepted matrices

Each operand is one of:

- a 2-D NumPy array of an integer or floating dtype
- a list of rows
- a tuple of rows
- any object whose `tolist()` returns one of those

Integers are cast to `f64` before the core runs. A NumPy operand to `matmul` or `matpow` therefore comes back as `float64`. `trace` and `norm` return a Python `float`.

An operand raises `InvalidInputError` when it is:

- not 2-D, including a 1-D vector or a 3-D array
- ragged, with rows of different lengths
- empty, including `[]`, `[[]]`, or a NumPy array with a zero side
- boolean, including `True` / `False` inside a row and a boolean NumPy array
- non-numeric, including strings

`leaf_size` and a `matpow` exponent must be integers greater than or equal to 0. `True` is rejected because `bool` is a subclass of `int`.

## Errors

Every exception from this package subclasses `RumpyError`.

| Exception | When |
| --- | --- |
| `DimensionMismatchError` | `a` has shape `(m, k)` and `b` has a row count other than `k`, or `matpow` is given a matrix that is not square. |
| `InvalidInputError` | An operand, `leaf_size`, or exponent cannot be used, `out` is not a NumPy array, or the core reports an input failure such as a product that does not fit in memory. |
| `ValueError` | `out` is not a C-contiguous `float64` array of the result shape. |
| `CoreError` | The extension fails for another reason. The message is the extension's message, and the original exception is chained with `raise ... from`. |

```python
import nrumpy

try:
    nrumpy.matmul([[1, 2, 3], [4, 5, 6]], [[1, 2, 3, 4, 5]] * 4)
except nrumpy.DimensionMismatchError as exc:
    print(exc)
# shapes (2,3) and (4,5) not aligned: 3 (dim 1) != 4 (dim 0)
```

A non-square power reports `matrix is not square: 2×3`.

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

The recursive step needs a square whose side is a power of two. For shapes `m×k` and `k×n`, let `s` be the next power of two of `max(m, k, n)`. Each input is copied into the top-left of an `s×s` matrix of zeros, those squares are multiplied, and the result is the top-left `m×n` block. The extra zeros add nothing to the product. A `5×7` times a `7×3` pads to `8×8` and crops back to `5×3`. A square that is already a power of two is copied as itself. A `2×1000` times a `1000×3` pads to `1024×1024`.

A zero side stays on the triple loop. `next_power_of_two(0)` is `1`, which would turn an empty product into a `1×1`. The Python wrapper rejects empty matrices before that path.

Python calls the single-threaded product. `rumpy_core::matmul_parallel` forks the seven quadrant products through `rayon::join` while the side is at least 256 (`PARALLEL_CUTOFF`). Smaller blocks stay on the thread that created them. That entry is available from Rust.

## Rust crate

The crate is `rumpy-core`. Its library name is `rumpy_core`. Matrices are row-major `f64` values with private dimensions.

```rust
use rumpy_core::{matmul, matmul_parallel, matpow, norm, trace, Matrix};

let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
let product = matmul(&a, &b, 64)?;
let parallel = matmul_parallel(&a, &b, 64)?;
let power = matpow(&a, 5, 64)?;
let diagonal = trace(&a); // 5.0
let row = Matrix::from_vec(1, 2, vec![3.0, 4.0])?;
let magnitude = norm(&row); // 5.0
```

`naive_matmul` is the plain triple loop. `blocked_matmul` tiles `i`, then `j`, then `k`, and is the default Strassen leaf. `strassen_matmul` requires equal squares. Padding and cropping live in `matmul` and `matmul_parallel`.

`cargo test` builds the library without Python. The `extension-module` feature turns on PyO3 and exports `nrumpy.rumpy_core.matmul`, `nrumpy.rumpy_core.matpow`, `nrumpy.rumpy_core.trace`, and `nrumpy.rumpy_core.norm`.

## Development

From the repository root:

```bash
make dev    # maturin develop --release
make test   # pytest -q
make fmt    # cargo fmt and ruff format
make lint   # cargo clippy and ruff check
```

`pytest -q` runs the tests under `tests/`. Docstring examples are collected with `pytest --doctest-modules python/nrumpy`.
