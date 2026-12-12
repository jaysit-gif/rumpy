//! `matmul` against an independent `i, j, k` product.
//!
//! Shapes are small and not the square powers of two Strassen splits on its
//! own. Values are small integers from a fixed seed, so the comparison is
//! bit-exact and the same on every run.

use rumpy_core::{matmul, Error, Matrix};

/// Plain `i, j, k` product. Deliberately not the `i, k, j` kernel.
fn reference(a: &Matrix, b: &Matrix) -> Matrix {
    let (m, k) = a.shape();
    let n = b.shape().1;
    let mut c = Matrix::<f64>::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for t in 0..k {
                acc += a.get(i, t) * b.get(t, j);
            }
            c.set(i, j, acc);
        }
    }
    c
}

fn patterned(rows: usize, cols: usize, seed: u64) -> Matrix {
    let mut state = seed | 1;
    let mut data = Vec::with_capacity(rows.saturating_mul(cols));
    for _ in 0..rows * cols {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value = ((state >> 16) % 11) as i32 - 5;
        data.push(value as f64);
    }
    Matrix::from_vec(rows, cols, data).unwrap()
}

/// Seeded shapes, starting from the `5×7 * 7×3` example.
///
/// A shape is kept when at least one side is not a power of two, so the case
/// exercises padding rather than a native Strassen square.
fn shapes() -> Vec<(usize, usize, usize)> {
    let mut out = vec![(5, 7, 3)];
    let mut state = 0x5A17_u64;
    while out.len() < 8 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let m = (state % 13) as usize + 1;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let k = (state % 13) as usize + 1;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let n = (state % 13) as usize + 1;
        if m.is_power_of_two() && k.is_power_of_two() && n.is_power_of_two() {
            continue;
        }
        out.push((m, k, n));
    }
    out.push((0, 4, 3));
    out.push((2, 0, 5));
    out
}

fn leaves_for(m: usize, k: usize, n: usize) -> [usize; 3] {
    let longest = m.max(k).max(n);
    [0, 1, longest.saturating_add(8)]
}

#[test]
fn random_shapes_match_the_reference() {
    for (index, (m, k, n)) in shapes().into_iter().enumerate() {
        let a = patterned(m, k, 20 + index as u64);
        let b = patterned(k, n, 90 + index as u64);
        let expected = reference(&a, &b);
        for leaf in leaves_for(m, k, n) {
            let product = matmul(&a, &b, leaf).unwrap();
            assert_eq!(product.shape(), (m, n), "{m}×{k}×{n} leaf {leaf}");
            assert_eq!(product, expected, "{m}×{k}×{n} leaf {leaf}");
        }
    }
}

#[test]
fn leaf_edges_on_five_by_seven() {
    let a = patterned(5, 7, 3);
    let b = patterned(7, 3, 9);
    let expected = reference(&a, &b);
    // 0 is the triple loop. 1 and 32 are one GEMM: the sides are below the
    // rectangular fused minimum, and 32 already covers every side.
    for leaf in [0usize, 1, 32] {
        assert_eq!(matmul(&a, &b, leaf).unwrap(), expected, "leaf {leaf}");
    }
}

#[test]
fn dimension_mismatch_is_reported() {
    let cases = [
        (5, 7, 6, 3, 0usize),
        (5, 7, 8, 3, 1),
        (4, 4, 2, 2, 64),
        (3, 1, 2, 5, 1),
    ];
    for (rows, cols, other_rows, other_cols, leaf) in cases {
        let err = matmul(
            &Matrix::<f64>::zeros(rows, cols),
            &Matrix::<f64>::zeros(other_rows, other_cols),
            leaf,
        )
        .unwrap_err();
        assert_eq!(
            err,
            Error::DimensionMismatch {
                rows,
                cols,
                other_rows,
                other_cols,
            }
        );
    }
}
