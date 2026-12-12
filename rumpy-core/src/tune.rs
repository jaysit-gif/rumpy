//! Machine-specific Strassen leaf.
//!
//! [`calibrate_leaf_size`] times a classical GEMM against one and two levels
//! of Strassen and stores the winner. [`auto_leaf_size`] returns that stored
//! value, measuring only on the first call in the process.

use crate::matrix::Matrix;
use crate::strassen::strassen_matmul;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A leaf within this fraction of the fastest sample loses to a larger leaf.
const RELATIVE_BAND: f64 = 0.05;

/// Problem side that decides the leaf. Classical, one Strassen level, and two
/// levels are `leaf_size` `512`, `256`, and `128` on this square.
const DECIDE_AT: usize = 512;

/// Extra probe used when classical GEMM still wins at [`DECIDE_AT`].
const CONFIRM_AT: usize = 1024;

static LEAF_CACHE: Mutex<Option<usize>> = Mutex::new(None);

/// Re-time the crossover and store it for this process.
///
/// The stored leaf is one of `128`, `256`, `512`, and `1024`. See the module
/// docs for the sizes and the 5% tie rule. A later [`auto_leaf_size`] returns
/// this value without timing again.
pub fn calibrate_leaf_size() -> usize {
    let leaf = measure_leaf();
    *cache_lock() = Some(leaf);
    leaf
}

/// Leaf size for this process.
///
/// The first call uses `NRUMPY_LEAF_SIZE` when that variable is a non-negative
/// integer, and otherwise runs [`calibrate_leaf_size`]'s measurement. Later
/// calls return the same integer. [`set_leaf_size`] replaces it.
/// [`clear_leaf_size`] makes the next call read the environment or measure
/// again.
pub fn auto_leaf_size() -> usize {
    let mut slot = cache_lock();
    if let Some(leaf) = *slot {
        return leaf;
    }
    if let Some(leaf) = env_leaf() {
        *slot = Some(leaf);
        return leaf;
    }
    let leaf = measure_leaf();
    *slot = Some(leaf);
    leaf
}

/// Stored leaf, or [`None`] before the first [`auto_leaf_size`] or
/// [`calibrate_leaf_size`] and after [`clear_leaf_size`].
pub fn cached_leaf_size() -> Option<usize> {
    *cache_lock()
}

/// Store `leaf_size` without timing.
///
/// `0` remains a valid leaf: it selects the plain triple loop. The value is
/// what [`auto_leaf_size`] returns until [`clear_leaf_size`] or
/// [`calibrate_leaf_size`].
pub fn set_leaf_size(leaf_size: usize) {
    *cache_lock() = Some(leaf_size);
}

/// Drop the stored leaf.
pub fn clear_leaf_size() {
    *cache_lock() = None;
}

fn cache_lock() -> std::sync::MutexGuard<'static, Option<usize>> {
    LEAF_CACHE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

fn env_leaf() -> Option<usize> {
    let text = std::env::var("NRUMPY_LEAF_SIZE").ok()?;
    parse_leaf_text(&text)
}

/// `NRUMPY_LEAF_SIZE` text. Empty and non-integer text do not select a leaf.
fn parse_leaf_text(text: &str) -> Option<usize> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    text.parse().ok()
}

/// Time classical GEMM against one and two Strassen levels.
///
/// A `128×128` product runs first and its time is discarded, so the deciding
/// samples are not the first touch of the allocator or the GEMM kernels.
/// At `512`, the three leaves are the whole side (no recursion), half the
/// side (one Strassen level), and a quarter of the side (two levels). Each
/// leaf is warmed up once. The sample is the median of three runs. A leaf
/// within 5% of the fastest time loses to a larger leaf.
///
/// When that winner is `512`, classical GEMM was ahead at the deciding size.
/// The same rules then compare leaf `1024` and leaf `512` on a `1024×1024`
/// square. The result is `1024` or `512`.
///
/// Debug builds skip that `1024` probe and time each leaf once after its
/// warmup. A debug `matrixmultiply` kernel is too slow to put a `1024` probe
/// on the `cargo test` path, and its timings are not the release crossover.
fn measure_leaf() -> usize {
    let warm_a = fill(128, 1);
    let warm_b = fill(128, 4);
    let _ = time_once(&warm_a, &warm_b, 128);

    let chosen = bench_size(DECIDE_AT, &[DECIDE_AT, DECIDE_AT / 2, DECIDE_AT / 4]);
    if chosen >= DECIDE_AT && !cfg!(debug_assertions) {
        return bench_size(CONFIRM_AT, &[CONFIRM_AT, CONFIRM_AT / 2]);
    }
    chosen
}

fn bench_size(n: usize, leaves: &[usize]) -> usize {
    let a = fill(n, 1);
    let b = fill(n, 4);
    let mut samples = Vec::with_capacity(leaves.len());
    for &leaf in leaves {
        samples.push((leaf, timed_sample(&a, &b, leaf)));
    }
    choose_leaf(&samples)
}

fn timed_sample(a: &Matrix, b: &Matrix, leaf: usize) -> Duration {
    let _ = time_once(a, b, leaf);
    if cfg!(debug_assertions) {
        return time_once(a, b, leaf);
    }
    median([
        time_once(a, b, leaf),
        time_once(a, b, leaf),
        time_once(a, b, leaf),
    ])
}

fn time_once(a: &Matrix, b: &Matrix, leaf: usize) -> Duration {
    let start = Instant::now();
    let product = strassen_matmul(a, b, leaf).expect("calibration square is a power of two");
    std::hint::black_box(product);
    start.elapsed()
}

fn median(mut samples: [Duration; 3]) -> Duration {
    samples.sort_unstable();
    samples[1]
}

/// Fastest leaf. Within [`RELATIVE_BAND`], the larger leaf wins.
fn choose_leaf(samples: &[(usize, Duration)]) -> usize {
    assert!(!samples.is_empty(), "leaf calibration needs a sample");
    let mut best_leaf = samples[0].0;
    let mut best_time = samples[0].1.as_secs_f64();
    for &(leaf, time) in &samples[1..] {
        let secs = time.as_secs_f64();
        if best_time == 0.0 {
            if secs == 0.0 && leaf > best_leaf {
                best_leaf = leaf;
            }
            continue;
        }
        let ratio = secs / best_time;
        let clearly_faster = ratio < 1.0 - RELATIVE_BAND;
        let close_but_larger = ratio <= 1.0 + RELATIVE_BAND && leaf > best_leaf;
        if clearly_faster || close_but_larger {
            best_leaf = leaf;
            best_time = secs;
        }
    }
    best_leaf
}

fn fill(n: usize, salt: i32) -> Matrix {
    Matrix::from_vec(
        n,
        n,
        (0..n * n)
            .map(|i| ((i as i32 * 3 + salt) % 17 - 8) as f64)
            .collect(),
    )
    .expect("n² fits")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clear_strassen_win_sets_that_leaf() {
        let samples = [
            (512, Duration::from_micros(110)),
            (256, Duration::from_micros(80)),
            (128, Duration::from_micros(90)),
        ];
        assert_eq!(choose_leaf(&samples), 256);
    }

    #[test]
    fn a_close_race_keeps_the_larger_leaf() {
        let samples = [
            (128, Duration::from_micros(96)),
            (256, Duration::from_micros(97)),
            (512, Duration::from_micros(100)),
        ];
        assert_eq!(choose_leaf(&samples), 512);
    }

    #[test]
    fn two_levels_win_when_they_are_clearly_faster() {
        let samples = [
            (512, Duration::from_micros(110)),
            (256, Duration::from_micros(100)),
            (128, Duration::from_micros(70)),
        ];
        assert_eq!(choose_leaf(&samples), 128);
    }

    #[test]
    fn env_text_accepts_a_non_negative_integer_only() {
        assert_eq!(parse_leaf_text("64"), Some(64));
        assert_eq!(parse_leaf_text("  128 "), Some(128));
        assert_eq!(parse_leaf_text("0"), Some(0));
        assert_eq!(parse_leaf_text(""), None);
        assert_eq!(parse_leaf_text("auto"), None);
        assert_eq!(parse_leaf_text("-1"), None);
        assert_eq!(parse_leaf_text("1.5"), None);
    }

    #[test]
    fn calibration_caches_a_leaf_and_set_replaces_it() {
        let leaf = calibrate_leaf_size();
        assert!(
            matches!(leaf, 128 | 256 | 512 | 1024),
            "calibrated leaf {leaf}"
        );
        assert_eq!(cached_leaf_size(), Some(leaf));
        assert_eq!(auto_leaf_size(), leaf);

        set_leaf_size(40);
        assert_eq!(cached_leaf_size(), Some(40));
        assert_eq!(auto_leaf_size(), 40);
        clear_leaf_size();
        assert_eq!(cached_leaf_size(), None);
        // Restore a value so a later test in this process does not measure
        // again just because this test cleared the cache. `auto_leaf_size`
        // would also re-read `NRUMPY_LEAF_SIZE`.
        set_leaf_size(leaf);
    }
}
