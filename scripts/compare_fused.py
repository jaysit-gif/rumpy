"""Compare fused Strassen, classical GEMM, and numpy.matmul.

Imports the installed ``nrumpy`` package. ``force="fused"`` is one Strassen
level on an even square. ``force="classical"`` is one GEMM. On a power of
two those are ``leaf_size=n/2`` and ``leaf_size=n``. Ratios are ``fused_ms``
divided by the other time. Below 1 means fused is faster. A debug build
times the debug kernels; use a release install for a real comparison.

    python scripts/compare_fused.py
    python scripts/compare_fused.py --sizes 1024,2048 --residual
    NRUMPY_BENCH_SIZES=1024,2048 python scripts/compare_fused.py

Sizes come from the command line, then ``NRUMPY_BENCH_SIZES``, then
1024,2048,4096,8192. ``--repeats`` or ``NRUMPY_BENCH_REPEATS`` sets the
timed samples. The default is 3 below 4096 and 1 from 4096 up. Each path
is warmed once and the reported time is the median.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

DEFAULT_SIZES = (1024, 2048, 4096, 8192)
HEADERS = (
    "n",
    "classical_ms",
    "fused_ms",
    "numpy_ms",
    "fused_vs_classical",
    "fused_vs_numpy",
)
RESIDUAL_HEADER = "residual"


def main() -> None:
    args = parse_args()
    chosen = resolve_sizes(args)
    numpy, nrumpy = require_packages()
    print("# fused_vs_* = fused_ms / other; below 1 means fused is faster")
    if args.residual:
        print("# residual is ||fused - classical||_F on one random pair")
    headers = list(HEADERS)
    if args.residual:
        headers.append(RESIDUAL_HEADER)
    rows: list[list[str]] = []
    for n in chosen:
        count = resolve_repeats(n, args.repeats)
        print(f"# timing n={n} repeats={count}", file=sys.stderr, flush=True)
        rows.append(measure(numpy, nrumpy, n, count, args.residual))
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    print(format_row(headers, widths))
    for row in rows:
        print(format_row(row, widths), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time nrumpy fused, nrumpy classical, and numpy.matmul."
    )
    parser.add_argument(
        "sizes",
        nargs="*",
        help="even sides, separated by spaces or commas",
    )
    parser.add_argument(
        "--sizes",
        dest="sizes_csv",
        help="comma-separated even sides; overrides NRUMPY_BENCH_SIZES",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        help="timed samples per path (default: 3 below 4096, else 1)",
    )
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Frobenius norm of fused minus classical, one pair per size",
    )
    return parser.parse_args()


def resolve_sizes(args: argparse.Namespace) -> list[int]:
    if args.sizes and args.sizes_csv:
        raise SystemExit("pass sizes as arguments or as --sizes, not both")
    if args.sizes_csv:
        return parse_size_text(args.sizes_csv)
    if args.sizes:
        return parse_size_text(" ".join(args.sizes))
    env = os.environ.get("NRUMPY_BENCH_SIZES", "").strip()
    if env:
        return parse_size_text(env)
    return list(DEFAULT_SIZES)


def parse_size_text(text: str) -> list[int]:
    parts = [part for part in text.replace(",", " ").split() if part]
    if not parts:
        raise SystemExit("sizes list is empty")
    parsed: list[int] = []
    for part in parts:
        try:
            n = int(part)
        except ValueError as exc:
            raise SystemExit(f"size {part!r} is not an integer") from exc
        if n < 2 or n % 2 != 0:
            raise SystemExit(f"size {n} must be even and at least 2")
        parsed.append(n)
    return parsed


def resolve_repeats(n: int, requested: int | None) -> int:
    if requested is not None:
        return positive_repeats(requested, "--repeats")
    env = os.environ.get("NRUMPY_BENCH_REPEATS", "").strip()
    if env:
        try:
            count = int(env)
        except ValueError as exc:
            raise SystemExit("NRUMPY_BENCH_REPEATS must be an integer") from exc
        return positive_repeats(count, "NRUMPY_BENCH_REPEATS")
    if n >= 4096:
        return 1
    return 3


def positive_repeats(count: int, label: str) -> int:
    if count < 1:
        raise SystemExit(f"{label} must be at least 1")
    return count


def require_packages() -> tuple[object, object]:
    try:
        import numpy

        import nrumpy
    except ImportError as exc:
        raise SystemExit(
            f"{exc}. Install nrumpy and numpy, or run maturin develop --release."
        ) from exc
    return numpy, nrumpy


def measure(
    numpy: object,
    nrumpy: object,
    n: int,
    repeats: int,
    residual: bool,
) -> list[str]:
    rng = numpy.random.default_rng(n)
    left = rng.standard_normal((n, n))
    right = rng.standard_normal((n, n))
    calls = {
        "classical": lambda: nrumpy.matmul(left, right, force="classical"),
        "fused": lambda: nrumpy.matmul(left, right, force="fused"),
        "numpy": lambda: numpy.matmul(left, right),
    }
    seconds = {name: median_seconds(fn, repeats, n) for name, fn in calls.items()}
    classical_ms = seconds["classical"] * 1000
    fused_ms = seconds["fused"] * 1000
    numpy_ms = seconds["numpy"] * 1000
    cells = [
        str(n),
        f"{classical_ms:.2f}",
        f"{fused_ms:.2f}",
        f"{numpy_ms:.2f}",
        ratio(fused_ms, classical_ms),
        ratio(fused_ms, numpy_ms),
    ]
    if residual:
        fused = calls["fused"]()
        classical = calls["classical"]()
        gap = float(numpy.linalg.norm(fused - classical, ord="fro"))
        cells.append(f"{gap:.6e}")
    return cells


def median_seconds(fn, repeats: int, n: int) -> float:
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        product = fn()
        samples.append(time.perf_counter() - start)
        if getattr(product, "shape", None) != (n, n):
            raise SystemExit(f"product shape {getattr(product, 'shape', None)}")
    samples.sort()
    return samples[len(samples) // 2]


def ratio(numerator: float, denominator: float) -> str:
    if denominator == 0:
        return "inf" if numerator != 0 else "nan"
    return f"{numerator / denominator:.3f}"


def format_row(cells: list[str], widths: list[int]) -> str:
    return "  ".join(
        cell.rjust(width) for cell, width in zip(cells, widths, strict=True)
    )


if __name__ == "__main__":
    main()
