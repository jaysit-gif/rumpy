//! Naive, blocked, Strassen, and parallel Strassen on square powers of two.
//!
//! Strassen's `f64` leaf is a `matrixmultiply` GEMM at side 64. The blocked
//! kernel's tile is also 64. Parallel Strassen forks only at side 256 and
//! above ([`rumpy_core::PARALLEL_CUTOFF`]),
//! so 64 and 128 run the same recurrence as serial Strassen.
//!
//! Sides of 512 and 1024 take hundreds of milliseconds per product, so their
//! measurement window is longer than the one used for 64, 128, and 256.
//!
//! `scalar` and `simd` run only at 64 and 128. They compare
//! [`scalar_matmul`](rumpy_core::scalar_matmul) with
//! [`simd_matmul`](rumpy_core::simd_matmul) directly. The `naive` id is the
//! public [`naive_matmul`](rumpy_core::naive_matmul), which uses the SIMD
//! kernel at every size here.

use criterion::{
    criterion_group, criterion_main, BenchmarkId, Criterion, SamplingMode, Throughput,
};
use rumpy_core::{
    blocked_matmul, naive_matmul, scalar_matmul, simd_matmul, strassen_matmul,
    strassen_matmul_parallel, Matrix,
};
use std::time::Duration;

const LEAF_SIZE: usize = 64;
const BLOCK_SIZE: usize = 64;

fn fill(n: usize, salt: i32) -> Matrix {
    Matrix::from_vec(
        n,
        n,
        (0..n * n)
            .map(|i| ((i as i32 * 3 + salt) % 17 - 8) as f64)
            .collect(),
    )
    .unwrap()
}

fn matmul_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));

    for n in [64usize, 128, 256, 512, 1024] {
        // A 1024 product is about 0.8s, so ten samples need a window past 2s.
        let measure_secs = if n >= 512 { 10 } else { 2 };
        group.measurement_time(Duration::from_secs(measure_secs));
        let a = fill(n, 1);
        let b = fill(n, 4);
        group.throughput(Throughput::Elements(
            (n as u64).saturating_mul(n as u64).saturating_mul(n as u64),
        ));

        group.bench_with_input(BenchmarkId::new("naive", n), &n, |bencher, _| {
            bencher.iter(|| {
                std::hint::black_box(
                    naive_matmul(std::hint::black_box(&a), std::hint::black_box(&b)).unwrap(),
                )
            });
        });
        if n == 64 || n == 128 {
            group.bench_with_input(BenchmarkId::new("scalar", n), &n, |bencher, _| {
                bencher.iter(|| {
                    std::hint::black_box(
                        scalar_matmul(std::hint::black_box(&a), std::hint::black_box(&b)).unwrap(),
                    )
                });
            });
            group.bench_with_input(BenchmarkId::new("simd", n), &n, |bencher, _| {
                bencher.iter(|| {
                    std::hint::black_box(
                        simd_matmul(std::hint::black_box(&a), std::hint::black_box(&b)).unwrap(),
                    )
                });
            });
        }
        group.bench_with_input(BenchmarkId::new("blocked", n), &n, |bencher, _| {
            bencher.iter(|| {
                std::hint::black_box(
                    blocked_matmul(
                        std::hint::black_box(&a),
                        std::hint::black_box(&b),
                        BLOCK_SIZE,
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("strassen", n), &n, |bencher, _| {
            bencher.iter(|| {
                std::hint::black_box(
                    strassen_matmul(
                        std::hint::black_box(&a),
                        std::hint::black_box(&b),
                        LEAF_SIZE,
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_with_input(
            BenchmarkId::new("strassen-parallel", n),
            &n,
            |bencher, _| {
                bencher.iter(|| {
                    std::hint::black_box(
                        strassen_matmul_parallel(
                            std::hint::black_box(&a),
                            std::hint::black_box(&b),
                            LEAF_SIZE,
                        )
                        .unwrap(),
                    )
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, matmul_sizes);
criterion_main!(benches);
