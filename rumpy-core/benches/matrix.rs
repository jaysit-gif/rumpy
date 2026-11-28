//! Storage benchmarks. Multiplication is in `benches/matmul.rs`.

use criterion::{criterion_group, criterion_main, Criterion};
use rumpy_core::Matrix;

fn transpose_64(c: &mut Criterion) {
    let matrix = Matrix::from_vec(64, 64, vec![1.0; 64 * 64]).unwrap();
    c.bench_function("transpose 64x64", |b| {
        b.iter(|| std::hint::black_box(matrix.transpose()));
    });
}

criterion_group!(benches, transpose_64);
criterion_main!(benches);
