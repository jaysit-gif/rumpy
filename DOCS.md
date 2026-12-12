# rumpy

`nrumpy` multiplies matrices with Strassen's algorithm, raises a square matrix to a non-negative integer power, sums a diagonal, and computes a Frobenius norm. The work runs in the Rust crate `rumpy-core`. `matmul` stores row-major `f32` or `f64`. Powers, trace, and the norm use `f64`.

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

nrumpy.matmul(a.astype(np.float32), b.astype(np.float32))  # float32 array
nrumpy.matmul(a, b, leaf_size=0)  # plain triple loop
nrumpy.matmul(a, b, leaf_size="auto")  # cached crossover; measures on first use
batch = np.stack([a, a])
nrumpy.matmul(batch, b)  # shape (2, 2, 2)
nrumpy.matpow([[1, 1], [1, 0]], 5)
# [[8.0, 5.0], [5.0, 3.0]]

nrumpy.trace([[1, 2, 3], [4, 5, 6]])
# 6.0

nrumpy.norm([[3, 4]])
# 5.0
```

`a` has shape `(m, k)` and `b` has shape `(k, n)`. The product has shape `(m, n)`. `leaf_size` and `force` are keyword-only. Leave `leaf_size` out and the product is chosen automatically. An integer is still the Strassen cutoff. `"auto"` is the measured leaf, not that automatic choice.

## `matmul`

```python
matmul(a, b, *, leaf_size: int | "auto" = <omitted>, dtype=None, out=None, force=None)
```

| Argument | Meaning |
| --- | --- |
| `a` | Left matrix, shape `(m, k)`, or a batch of shape `(B, m, k)`. |
| `b` | Right matrix, shape `(k, n)`, or a batch of shape `(B, k, n)`. |
| `leaf_size` | Strassen cutoff when passed. An integer greater than or equal to 0, or `"auto"`. `0` selects the plain triple loop. Omit it for the automatic choice. `None` is rejected. |
| `dtype` | Optional `"float32"` or `"float64"`, or `numpy.float32` / `numpy.float64`. |
| `out` | Optional C-contiguous, writeable array of the product shape and the computation dtype. |
| `force` | Optional `"fused"`, `"classical"`, or `"auto"`. Overrides the automatic choice. Cannot be combined with `leaf_size`. |

Omitting `leaf_size` chooses from the longest side `n`, before padding. The cutoff is `fused_threshold()`: a stored calibration, then `NRUMPY_FUSED_THRESHOLD`, then the cache file, then `2048` (`FUSED_AUTO_THRESHOLD`). When that side is even and `n` is at least the cutoff, a square `float64` product uses one pre-packed Strassen level on the padded square and classical GEMM on the halves. A `float64` rectangle uses that one level on its own blocks when every side is at least 8. A shorter side is one classical GEMM on the original shape, not a square pad. An odd longest side, `float32`, and a build without `prepacked-gemm` also stay on one classical GEMM. `NRUMPY_FORCE=fused`, `classical`, or `auto` overrides the choice, and the `force` keyword does the same; an explicit `leaf_size` ignores both. `--no-default-features` keeps the older three-buffer fused level for `force="fused"` and leaves the automatic path on classical GEMM. 1-level Strassen has slightly higher rounding error than classical GEMM.

`calibrate_fused_threshold()` measures that cutoff. It does not run on a normal `matmul`. A release build (`maturin develop --release`) times classical GEMM against one fused level at `1024`, `2048`, and `4096`. Fused has to be more than 5% faster. The stored value is the smallest of those sides at which that side and every larger probe still win. When none win, the result is twice the largest probe, so the automatic path stays classical through the sizes that were timed. The same integer is written to `$XDG_CACHE_HOME/nrumpy/fused-threshold`, or `$HOME/.cache/nrumpy/fused-threshold` when `XDG_CACHE_HOME` is unset. A debug build times `32` and `64` only and does not write the file. Expect a release calibration to take on the order of half a minute. The `4096` probe dominates.

`set_fused_threshold(n)` stores `n` for this process without timing or writing the file. `0` fuses every even side. `clear_fused_threshold()` drops the process value so the next call re-reads the environment, then the file, then `2048`. `NRUMPY_FUSED_THRESHOLD` set to a non-negative integer wins over the file. `NRUMPY_FUSED_THRESHOLD=default` ignores the file and uses `2048`. An empty `NRUMPY_FUSED_THRESHOLD_FILE` ignores the file. Any other path replaces it. `cached_fused_threshold()` is the process value, or `None` before one is stored.

The result follows the left operand when `out` is omitted:

| Left operand | Result |
| --- | --- |
| `numpy.ndarray` | A new array of the computation dtype. |
| `list` or `tuple` | A nested `list` of Python `float`s. A batch is a list of matrices. |

`Matrix` is the type alias for a 2-D array or `list[list[float]]`. A tuple of rows is accepted as input and returns a nested list.

`dtype` wins when it is passed. Otherwise a `float32` NumPy left operand selects `float32`, and every other left operand selects `float64`. Integer arrays, `float16`, and lists stay on that `float64` path unless `dtype="float32"` is passed. The right operand is cast to the same dtype. The product is computed in that dtype. A list result still holds Python floats, which can represent every `float32` value exactly.

A batch is a 3-D NumPy array or a list of matrices. `matmul` detects rank 3 and multiplies in Rust, one pair at a time, with the same padding and leaf as a single product. The shapes are `(B, m, k)` and `(B, k, n)`, and the product is `(B, m, n)`. A batch of length 1 is reused for every matrix on the other side. A 2-D matrix beside a batch is that length-1 case. `(0, m, k)` with a batch of length 0 or 1 returns shape `(0, m, n)` without calling the kernel. Any other pair of batch lengths raises `DimensionMismatchError`.

When `out` is given, the product is copied into that array with `numpy.copyto` and the same object is returned. `out` must already have the product shape, the computation dtype, and C order, and it must be writeable. `matmul` leaves its shape and dtype alone. A wrong shape, a wrong dtype, or Fortran order raises `ValueError`. Any other `out` value raises `InvalidInputError`. A `float64` product rejects a `float32` buffer.

`matmul_into(a, b, out, leaf_size=<omitted>, *, dtype=None, force=None)` is the same call with `out` required. `dtype` and `force` are keyword-only. `leaf_size="auto"` is accepted there too.

The Rust product runs without the GIL. The Python wrapper checks shapes and converts values before that call, and converts the nested-list result afterward.

## Automatic leaf size

`leaf_size="auto"` on `matmul` or `matpow` uses one integer for the whole process. The first call measures it, or reads a saved value. Later calls reuse that integer. Omitting `leaf_size` does not measure a leaf and does not use this cache. It uses the fused threshold above, which falls back to `2048` until `calibrate_fused_threshold()` has run. Pass `64` to keep the old cutoff.

```python
nrumpy.matmul(a, b, leaf_size="auto")
leaf = nrumpy.calibrate_leaf_size()  # measure again and return the leaf
nrumpy.set_leaf_size(leaf)           # restore a saved leaf, no measurement
nrumpy.cached_leaf_size()            # that integer, or None before the first choice
nrumpy.auto_leaf_size()              # cached value, or measure / read the environment
nrumpy.clear_leaf_size()             # drop the cache
```

`"auto"` is case-insensitive, and surrounding spaces are ignored. Any other string is `InvalidInputError`, as is a boolean or a negative integer.

### How auto mode works

The cache lives in the Rust extension, so Python and `rumpy_core` share it.

1. If a leaf is already stored, `"auto"` uses it.
2. Otherwise, if the environment variable `NRUMPY_LEAF_SIZE` parses as an integer greater than or equal to 0, that integer is stored and returned. Empty text, `"auto"`, and any other non-integer are ignored.
3. Otherwise the measurement below runs, and its result is stored.

`calibrate_leaf_size()` always measures and replaces the cache. `set_leaf_size(n)` stores `n` with no measurement, which is how a saved leaf is restored on the next run. `clear_leaf_size()` drops the cache so the next `"auto"` call starts again at step 2. `0` is a legal stored leaf and selects the plain triple loop.

The measurement times serial `f64` Strassen (`strassen_matmul`), the kernel behind Python `matmul`. It does not time `float32`, and it does not time `matmul_parallel`. Python then uses the same integer for both dtypes. `float32` still finishes its leaf with the blocked triple loop.

One untimed `128×128` product runs first and its time is discarded. That warms the allocator and the GEMM kernels.

The deciding product is `512×512`. Three leaves are timed on the same pair of deterministic `f64` squares:

| Leaf | What runs |
| --- | --- |
| `512` | Classical. One `matrixmultiply` `dgemm`, no Strassen recursion. |
| `256` | One Strassen level, then GEMM on the `256×256` quadrants. |
| `128` | Two Strassen levels, then GEMM on the `128×128` blocks. |

Each leaf is warmed up once, then run three times. The sample is the median. The fastest leaf wins. A leaf within 5% of that fastest time loses to a larger leaf, so a close race stays on fewer Strassen levels. The matrices are built before the timer starts. The timer wraps only `strassen_matmul`.

When the winner is `512`, classical GEMM was ahead at that size. A release build then compares leaf `1024` and leaf `512` on a `1024×1024` square with the same median and 5% rule. The stored leaf is `1024` or `512`. Otherwise the stored leaf is `256` or `128`.

A debug build skips the `1024` probe and times each leaf once after its warmup. Debug kernels are not the crossover a release wheel should use. `maturin develop --release` is the build that follows the full procedure.

Rust callers use `auto_leaf_size`, `calibrate_leaf_size`, `cached_leaf_size`, `set_leaf_size`, and `clear_leaf_size`, and pass the integer into `matmul`.

### Benchmark methodology

The selector answers a narrow question: on this build and this machine, at which block size does one extra Strassen split stop paying for itself inside nrumpy? It does not search for a win over NumPy.

Compare products yourself with a release build (`maturin develop --release`). A debug build times the debug kernels and is not a useful leaf. Reuse one pair of C-contiguous `float64` arrays, warm each path once, and take a median. Sides that are not powers of two also pay for padding, so include both.

```python
import time
import numpy as np
import nrumpy

def median(seconds, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        seconds()
        samples.append(time.perf_counter() - start)
    samples.sort()
    return samples[len(samples) // 2]

def row(n, repeats):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    b = rng.standard_normal((n, n))
    leaf = nrumpy.auto_leaf_size()
    paths = {
        "leaf 0": lambda: nrumpy.matmul(a, b, leaf_size=0),
        "leaf 64": lambda: nrumpy.matmul(a, b, leaf_size=64),
        "auto": lambda: nrumpy.matmul(a, b, leaf_size="auto"),
        "numpy": lambda: a @ b,
    }
    for call in paths.values():
        call()
    print(f"n={n} auto_leaf={leaf}")
    for name, call in paths.items():
        print(f"  {name:8} {median(call, repeats) * 1e3:8.2f} ms")

leaf = nrumpy.calibrate_leaf_size()
print("calibrated", leaf)
for n, repeats in ((64, 7), (128, 5), (256, 5), (512, 3), (1024, 3)):
    row(n, repeats)
```

### Example numbers

One release build, one process, on a 12th Gen Intel Core i5-1235U. NumPy is 2.5.5. Each cell is the median of a few repeats after one warmup, in milliseconds, for a square `float64` product. Calibration ran first and stored `1024`, so the `"auto"` column is steady state and does not include the measurement. Run the script above on your machine before using these milliseconds as a crossover.

| n | `leaf_size=0` | `leaf_size=64` | `"auto"` (1024) | `numpy.matmul` |
| --- | ---: | ---: | ---: | ---: |
| 64 | 0.83 | 0.77 | 0.78 | 0.03 |
| 128 | 3.73 | 3.26 | 3.08 | 0.12 |
| 256 | 28.61 | 16.26 | 14.48 | 5.93 |
| 512 | 132.29 | 91.60 | 75.38 | 9.04 |
| 1024 | 1002.25 | 584.49 | 431.60 | 49.07 |

On this machine the `512` and `1024` probes both kept the classical GEMM, so `"auto"` does not recurse at these sizes. That single GEMM beats the triple loop everywhere in the table, and it beats `leaf_size=64` from `128` upward because `64` still pays for Strassen splits that lost the micro-benchmark. `numpy.matmul` is faster at every size here, about nine times faster at `1024`.

### When to expect a win

- Against `leaf_size=0`, expect a win once the side is large enough for `matrixmultiply` to beat the four-wide triple loop. That is the common case from a few dozen upward on `float64`. `"auto"` uses that GEMM leaf, or Strassen on top of it, so it should stay ahead of `leaf_size=0` on large squares.
- Against `leaf_size=64`, `"auto"` wins when this machine wants a larger classical block, or when a `512` square is faster with one or two Strassen levels than with one GEMM. When those three `512` samples are within 5%, the selector keeps the larger leaf, and `"auto"` can match a big fixed leaf while losing a little to `64` on small squares. The small-square difference is the cost of not splitting, which is zero until the side exceeds the leaf, plus the one-time measurement.
- Against `numpy.matmul`, expect NumPy to win on small and medium sizes. NumPy multiplies the whole product with a BLAS GEMM. nrumpy's classical path is `matrixmultiply`, and Strassen replaces one multiplication with seven smaller ones plus additions. A win for nrumpy, when it shows up, is on large power-of-two `float64` squares, where fewer multiplications offset the weaker GEMM. A side that is not a power of two is padded to the next power of two, and that extra work can remove the win. `float32` is not what the measurement times.
- Strassen changes the rounding order. 1-level Strassen has slightly higher rounding error than classical GEMM. For a result that must stay close to a classical product, pass an explicit leaf at least as large as the padded side, or pass `0` for the triple loop. `"auto"` will split once the side exceeds the stored leaf.
- The first `"auto"` call in a process pays for the measurement. In a release build that is a handful of `512×512` products, and `1024×1024` only when classical GEMM wins at `512`. Later calls do not measure. Set `NRUMPY_LEAF_SIZE` or call `set_leaf_size` with a saved integer to skip it.

### One-level fused Strassen

This is a separate release run of the Rust harness `cargo bench --bench fused`. It does not include the Python round trip in the table above. The matrices are square `f64` values with small integer entries. Each cell is the median of 3 repeats. The harness warms each call once before those repeats.

```bash
NRUMPY_BENCH_SIZES=1024,2048,4096,8192 NRUMPY_BENCH_REPEATS=3 cargo bench --bench fused --offline
```

The installed package can time the same choice, plus NumPy, without the Rust harness:

```bash
python scripts/compare_fused.py --sizes 1024,2048 --residual
```

`force="fused"` is one Strassen level and `force="classical"` is one GEMM. The table is `n`, `classical_ms`, `fused_ms`, `numpy_ms`, and those two times as ratios. `--residual` adds the Frobenius norm of fused minus classical for one random pair per size. Sizes may also be set with `NRUMPY_BENCH_SIZES`. The default list is `1024,2048,4096,8192`.

![Release fused bench for n = 1024, 2048, 4096, and 8192](benchmarks.png)

Three algorithms:

- `classical` is `strassen_matmul` with `leaf_size = n`, so the square is one `matrixmultiply` `dgemm`.
- `copying` is one Strassen level whose quadrants and seven products are owned matrices. Each product is a leaf GEMM.
- `fused` is `strassen_matmul` with `leaf_size = n/2`. That is one Strassen level. Quadrant sums are packed into the GEMM panels and multiplied with `dgemm_packed`.

`peak_MiB` is the high-water of allocations made inside the call. The two inputs are allocated before the timer and are excluded. `extra_MiB` subtracts the `n×n` result from that peak. `total_MiB` sums every allocation made during the call, including buffers that were freed. The fused pool is two kernel panels plus one `(n/2)²` product. `dgemm_packed` does not allocate, so fused `total_MiB` equals fused `peak_MiB`.

The check at `n=1024` printed Frobenius gaps of `0.000e0` for fused against classical and for copying against classical.

| n | algorithm | median_ms | peak_MiB | extra_MiB | total_MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 1024 | classical | 132.00 | 10.12 | 2.12 | 10.12 |
| 1024 | copying | 165.17 | 46.00 | 38.00 | 81.88 |
| 1024 | fused | 139.82 | 11.12 | 3.12 | 11.12 |
| 2048 | classical | 1099.04 | 34.12 | 2.12 | 34.12 |
| 2048 | copying | 1127.26 | 184.00 | 152.00 | 310.88 |
| 2048 | fused | 1039.05 | 42.12 | 10.12 | 42.12 |
| 4096 | classical | 8580.24 | 130.12 | 2.12 | 130.12 |
| 4096 | copying | 8381.81 | 736.00 | 608.00 | 1198.88 |
| 4096 | fused | 8038.79 | 162.12 | 34.12 | 162.12 |
| 8192 | classical | 67857.16 | 514.12 | 2.12 | 514.12 |
| 8192 | copying | 63523.82 | 2944.00 | 2432.00 | 4750.88 |
| 8192 | fused | 62175.96 | 642.12 | 130.12 | 642.12 |

At `1024`, fused takes 139.82 ms and classical takes 132.00 ms. From `2048` through `8192`, fused is the fastest of the three. Fused extra memory is 3.12, 10.12, 34.12, and 130.12 MiB. Copying extra memory at those sizes is 38.00, 152.00, 608.00, and 2432.00 MiB. Fused `total_MiB` equals `peak_MiB` on every row.

1-level Strassen has slightly higher rounding error than classical GEMM. These rows used small integers, and that harness check matched exactly. A general `float64` product still rounds the seven quadrant sums, so the fused result can differ from one `dgemm` by a small multiple of unit roundoff.

## `matpow`

```python
matpow(a, n, *, leaf_size: int | "auto" = <omitted>, out=None, force=None)
```

`a` has shape `(m, m)`. `n` is an integer greater than or equal to 0. The result is `a` to the power `n`, computed by exponentiation by squaring. Each product uses the same `leaf_size` or the same automatic choice as `matmul`.

| `n` | Result |
| --- | --- |
| `0` | The `m×m` identity. |
| `1` | A copy of `a`. |
| `2` and up | Squares and products of `a`. The number of products follows the bits of `n`. |

The result container and the `out` buffer follow `matmul`. The buffer shape is `(m, m)`. `matpow_into(a, n, out, leaf_size=<omitted>, *, force=None)` is the same call with `out` required.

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
- a 3-D NumPy array, a batch of matrices, for `matmul` only
- a list of rows, or a list of matrices for `matmul`
- a tuple of rows
- any object whose `tolist()` returns one of those

Integers are cast to the computation dtype before the core runs. For `matpow` that dtype is `f64`. For `matmul` it is `f32` only when the left operand is `float32` or `dtype` selects `float32`. `trace` and `norm` return a Python `float`.

`matpow`, `trace`, and `norm` still require a 2-D matrix. An operand raises `InvalidInputError` when it is:

- not 2-D for those three functions, including a 1-D vector or a 3-D array
- not 2-D or 3-D for `matmul`, including a 1-D vector or a 4-D array
- ragged, with rows of different lengths, or a batch whose matrices differ in shape
- empty, including `[]`, `[[]]`, a NumPy matrix with a zero side, or a batch whose matrices have a zero side
- boolean, including `True` / `False` inside a row and a boolean NumPy array
- non-numeric, including strings

A NumPy batch of length 0 is not empty in that sense. Its matrix shape is known, and `matmul` returns an empty batch of the product shape.

`leaf_size` must be an integer greater than or equal to 0, or the string `"auto"`. A `matpow` exponent must be an integer greater than or equal to 0. `True` is rejected because `bool` is a subclass of `int`.

## Errors

Every exception from this package subclasses `RumpyError`.

| Exception | When |
| --- | --- |
| `DimensionMismatchError` | The inner dimensions differ, two batch lengths differ and neither is 1, or `matpow` is given a matrix that is not square. |
| `InvalidInputError` | An operand, `dtype`, `leaf_size`, or exponent cannot be used, `out` is not a NumPy array, or the core reports an input failure such as a product that does not fit in memory. |
| `ValueError` | `out` is not a C-contiguous array of the result shape and dtype. |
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

Each product uses the same recurrence until the side is at most `leaf_size`. An `f64` leaf calls `matrixmultiply`'s `dgemm` on the row-major square. That call is single-threaded. An `f32` leaf stays on the cache-blocked triple loop and updates four columns at a time with `wide::f32x4`. `leaf_size == 0` skips Strassen and uses the plain `i, k, j` triple loop on the original shapes. `f32` and `f64` share the recurrence above the leaf. A batched product calls the same function on each pair.

The recursive step needs a square whose side is a power of two. For a square, for `float32`, and for `matmul_parallel`, let `s` be the next power of two of `max(m, k, n)`. Each input is copied into the top-left of an `s×s` matrix of zeros, those squares are multiplied, and the result is the top-left `m×n` block. The extra zeros add nothing to the product. A square that is already a power of two is copied as itself. A `1000×1000` square pads to `1024×1024`.

A serial `float64` product that is not square does not build that square. One fused level runs when every side is at least 8 and `leaf_size` is at least each half after rounding a side up to even. The seven products are `(m/2)×(k/2)` times `(k/2)×(n/2)`, packed with the same panels as a square and multiplied with `dgemm_packed`. An odd side is padded by one zero row or column and cropped. A side below 8, a leaf that already covers `m`, `k`, and `n`, and a half that is still larger than `leaf_size` all use one classical GEMM on the original shape. There is no second Strassen level on a rectangle. The automatic choice still requires an even longest side, so an odd longest side stays one GEMM even when a one-row pad would fit a level. `float32` and `matmul_parallel` still use the square pad. A build without `prepacked-gemm` keeps the rectangular level, but `dgemm` packs the half-matrices again. 1-level Strassen has slightly higher rounding error than classical GEMM.

A zero side stays on the triple loop. `next_power_of_two(0)` is `1`, which would turn an empty product into a `1×1`. The Python wrapper rejects empty matrices before that path.

Python calls the single-threaded product. `rumpy_core::matmul_parallel` forks the seven quadrant products through `rayon::join` while the side is at least 256 (`PARALLEL_CUTOFF`). Smaller blocks stay on the thread that created them. That entry is available from Rust.

## Rust crate

The crate is `rumpy-core`. Its library name is `rumpy_core`. `Matrix` is `Matrix<f64>`. `Matrix<f32>` uses the same kernels. Fields stay private.

```rust
use rumpy_core::{
    auto_leaf_size, matmul, matmul_batch, matmul_parallel, matpow, norm, trace, Matrix,
};

let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
let leaf = auto_leaf_size();
let product = matmul(&a, &b, leaf)?;
let parallel = matmul_parallel(&a, &b, 64)?;
let batch = matmul_batch(&[a.clone()], &[b.clone(), b], 64)?;
let narrow = Matrix::<f32>::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
let power = matpow(&a, 5, 64)?;
let diagonal = trace(&a); // 5.0
let row = Matrix::from_vec(1, 2, vec![3.0, 4.0])?;
let magnitude = norm(&row); // 5.0
```

`naive_matmul` is the plain triple loop. `blocked_matmul` tiles `i`, then `j`, then `k`, and is the `f32` Strassen leaf. The `f64` leaf is `matrixmultiply::dgemm`. `strassen_matmul` requires equal squares. Padding and cropping live in `matmul` and `matmul_parallel`. `matmul_batch` broadcasts a batch of length 1 and then calls `matmul`. `matmul_default`, `matmul_with_force`, `matmul_batch_with_force`, and `matpow_with_force` are the automatic path. `fused_threshold` is the cutoff those functions read. `FUSED_AUTO_THRESHOLD` is the fallback, `2048`. `calibrate_fused_threshold` measures and stores a new cutoff. `set_fused_threshold` and `clear_fused_threshold` edit the process cache. `cached_fused_threshold` is `None` until one of those runs. `parse_force` reads `fused`, `classical`, or `auto`. `force_from_env` reads `NRUMPY_FORCE` and treats any other text as `auto`. An explicit `leaf_size` does not read that variable or the fused-threshold cache.

`auto_leaf_size` returns the process leaf. `calibrate_leaf_size` measures it again. `set_leaf_size` and `clear_leaf_size` edit the cache. `cached_leaf_size` is `None` until one of those runs. That cache is separate from the fused threshold. `NRUMPY_LEAF_SIZE`, `NRUMPY_FUSED_THRESHOLD`, and `NRUMPY_FORCE` do not stand in for each other.

`cargo test` builds the library without Python. The `extension-module` feature turns on PyO3 and exports `nrumpy.rumpy_core.matmul`, `matmul_f32`, `matmul_batch`, `matmul_batch_f32`, `matpow`, `trace`, `norm`, `calibrate_leaf_size`, `auto_leaf_size`, `cached_leaf_size`, `set_leaf_size`, `clear_leaf_size`, `calibrate_fused_threshold`, `fused_threshold`, `cached_fused_threshold`, `set_fused_threshold`, and `clear_fused_threshold`.

## Development

From the repository root:

```bash
make dev    # maturin develop --release
make test   # pytest -q
make fmt    # cargo fmt and ruff format
make lint   # cargo clippy and ruff check
```

`pytest -q` runs the tests under `tests/`. Docstring examples are collected with `pytest --doctest-modules python/nrumpy`.
