# nrumpy

`nrumpy` multiplies matrices. The compute is the Rust crate `rumpy-core`, which stores row-major `f32` and `f64` values. Install the package as `nrumpy` and import `nrumpy`.

```python
import nrumpy

nrumpy.matmul([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
# [[19.0, 22.0], [43.0, 50.0]]

nrumpy.matpow([[1.0, 1.0], [1.0, 0.0]], 5)
# [[8.0, 5.0], [5.0, 3.0]]

nrumpy.trace([[1.0, 2.0], [3.0, 4.0]])
# 5.0

nrumpy.norm([[3.0, 4.0]])
# 5.0
```

`matmul` accepts nested lists, tuples of rows, NumPy arrays, and a batch of matrices. A `float32` NumPy left operand stays `float32`. Other numeric arrays use `float64`, and `dtype` can select either type. A list or tuple returns a nested list. `matpow`, `trace`, and `norm` stay `float64`. `trace` sums the main diagonal. `norm` is the Frobenius norm. Both return a Python `float`.

Omitting `leaf_size` uses one fused Strassen level when the longest side is even and at least the calibrated threshold, and one classical GEMM otherwise. A rectangle fuses only when every side is at least 8; a shorter side stays one classical GEMM and is not padded to a square. Until `calibrate_fused_threshold()` has run, that threshold is 2048. `NRUMPY_FORCE` or `force` selects `fused`, `classical`, or `auto`. 1-level Strassen has slightly higher rounding error than classical GEMM. Shapes, an explicit `leaf_size`, calibration, the `out` buffer, errors, and timings are in [DOCS.md](https://github.com/jaysit-gif/rumpy/blob/main/DOCS.md).

## Install

Python 3.10 or newer. NumPy is the only runtime dependency.

```bash
pip install nrumpy
```

From a clone, with a Rust toolchain and [maturin](https://www.maturin.rs/):

```bash
maturin develop --release
```

`make dev` runs that command.

`NRUMPY_BENCH_SIZES=1024,2048,4096,8192 NRUMPY_BENCH_REPEATS=3 cargo bench --bench fused --offline` times classical GEMM, classical Strassen, and one-level fused Strassen.

## License

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
