//! Automatic choice between one fused Strassen level and one classical GEMM.
//!
//! [`crate::matmul`] and [`crate::strassen_matmul`] keep the caller's
//! `leaf_size` and do not read `NRUMPY_FORCE`. [`matmul_default`] is the path
//! used when that cutoff is omitted. [`fused_threshold`] is the longest side
//! at which an even `f64` product takes one pre-packed Strassen level. That
//! value is a stored calibration, `NRUMPY_FUSED_THRESHOLD`, a cache file, or
//! [`FUSED_AUTO_THRESHOLD`] when none of those is set. The automatic path
//! does not measure. [`calibrate_fused_threshold`] is the measurement.

use crate::error::Error;
use crate::matrix::Matrix;
use crate::naive::naive_matmul;
use crate::scalar::Scalar;
use crate::strassen::strassen_matmul;
use std::any::TypeId;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Fallback longest side at which the default `f64` product uses one fused level.
///
/// [`fused_threshold`] returns a stored calibration, `NRUMPY_FUSED_THRESHOLD`,
/// or the cache file before this constant. The comparison uses the longest of
/// `m`, `k`, and `n` before padding. A square fused level runs on the padded
/// power-of-two square. A rectangle fuses on its own blocks when every side
/// is at least 8.
pub const FUSED_AUTO_THRESHOLD: usize = 2048;

/// Fused must beat classical by more than this fraction to lower the threshold.
const THRESHOLD_RELATIVE_BAND: f64 = 0.05;

/// At this side and above, calibration times one run after the warmup.
const SINGLE_SAMPLE_AT: usize = 4096;

static THRESHOLD_CACHE: Mutex<Option<usize>> = Mutex::new(None);

/// Override for [`choose_path`].
///
/// `NRUMPY_FORCE` and the Python `force` argument use these three names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Force {
    /// Apply [`choose_path`]'s threshold.
    Auto,
    /// One fused level when the side is even and the scalar can fuse.
    Fused,
    /// One classical leaf GEMM.
    Classical,
}

/// Product selected by [`choose_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductPath {
    /// One leaf GEMM on the padded square. No Strassen split.
    Classical,
    /// One fused Strassen level. The half-size products are leaves.
    Fused,
}

/// Parse `fused`, `classical`, or `auto`.
///
/// The match is case-insensitive and ignores surrounding whitespace. Empty
/// text and any other word return [`None`].
pub fn parse_force(text: &str) -> Option<Force> {
    match text.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(Force::Auto),
        "fused" => Some(Force::Fused),
        "classical" => Some(Force::Classical),
        _ => None,
    }
}

/// `NRUMPY_FORCE` for this process.
///
/// A missing variable, empty text, and any value [`parse_force`] rejects all
/// mean [`Force::Auto`]. This function does not panic and does not cache the
/// value.
pub fn force_from_env() -> Force {
    std::env::var("NRUMPY_FORCE")
        .ok()
        .and_then(|text| parse_force(&text))
        .unwrap_or(Force::Auto)
}

/// Choose one fused level or one classical GEMM.
///
/// `n` is the longest side before padding. `threshold` is the cutoff from
/// [`fused_threshold`] or an explicit value such as [`FUSED_AUTO_THRESHOLD`].
/// [`Force::Auto`] returns [`ProductPath::Fused`] only when `prepacked` is
/// set, `can_fuse` is set, `n` is even, and `n` is at least `threshold`.
/// [`Force::Fused`] returns the fused path for any even `n >= 2` when
/// `can_fuse` is set, including a build that did not enable `prepacked-gemm`.
/// [`Force::Classical`], an odd side, a side below 2, and `can_fuse == false`
/// return [`ProductPath::Classical`].
///
/// `prepacked` is `cfg!(feature = "prepacked-gemm")` on the real product path.
/// Passing it in keeps this function free of that feature so both branches
/// can be checked directly. This function does not read the threshold cache.
pub fn choose_path(
    n: usize,
    mode: Force,
    prepacked: bool,
    can_fuse: bool,
    threshold: usize,
) -> ProductPath {
    if !can_fuse {
        return ProductPath::Classical;
    }
    let fuse = match mode {
        Force::Classical => false,
        Force::Fused => n >= 2 && n % 2 == 0,
        Force::Auto => prepacked && n >= threshold && n % 2 == 0,
    };
    if fuse {
        ProductPath::Fused
    } else {
        ProductPath::Classical
    }
}

/// Product chosen by [`force_from_env`].
///
/// Shapes, padding, and cropping match [`crate::matmul`]. The leaf passed to
/// that kernel is the padded side for [`ProductPath::Classical`] and half of
/// that side for [`ProductPath::Fused`], so a fused product is exactly one
/// level. `f32` never fuses. An explicit leaf still belongs to [`crate::matmul`].
///
/// # Errors
///
/// Same as [`crate::matmul`].
///
/// # Examples
///
/// ```
/// use rumpy_core::{matmul_default, Matrix};
///
/// let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
/// let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
/// let c = matmul_default(&a, &b)?;
/// assert_eq!(c.get(0, 0), 19.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn matmul_default<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
    matmul_with_force(a, b, force_from_env())
}

/// [`matmul_default`] with the override already parsed.
///
/// # Errors
///
/// Same as [`crate::matmul`].
///
/// # Examples
///
/// ```
/// use rumpy_core::{matmul_with_force, Force, Matrix};
///
/// let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
/// let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0])?;
/// let c = matmul_with_force(&a, &b, Force::Classical)?;
/// assert_eq!(c.get(0, 0), 19.0);
/// # Ok::<(), rumpy_core::Error>(())
/// ```
pub fn matmul_with_force<T: Scalar>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    mode: Force,
) -> Result<Matrix<T>, Error> {
    let leaf = leaf_for_default(a.shape(), b.shape(), mode, scalar_can_fuse::<T>())?;
    if leaf == 0 {
        return naive_matmul(a, b);
    }
    crate::strassen::padded_matmul(a, b, leaf, false)
}

/// Leaf that makes [`crate::strassen::padded_matmul`] follow `mode`.
///
/// A zero side returns `0`, which is the plain triple loop. A fused square
/// returns half the padded side, so that square has exactly one Strassen
/// level. A fused rectangle returns the largest even half when every side
/// is large enough, and the longest real side otherwise.
fn leaf_for_default(
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    mode: Force,
    can_fuse: bool,
) -> Result<usize, Error> {
    leaf_for(a_shape, b_shape, mode, can_fuse, fused_threshold())
}

/// Leaf for `mode` at an explicit `threshold`.
///
/// [`leaf_for_default`] passes [`fused_threshold`]. Tests pass
/// [`FUSED_AUTO_THRESHOLD`] so a stored calibration cannot change them.
fn leaf_for(
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    mode: Force,
    can_fuse: bool,
    threshold: usize,
) -> Result<usize, Error> {
    let (m, k) = a_shape;
    let (inner, n) = b_shape;
    if k != inner {
        return Err(Error::DimensionMismatch {
            rows: m,
            cols: k,
            other_rows: inner,
            other_cols: n,
        });
    }
    if m == 0 || k == 0 || n == 0 {
        return Ok(0);
    }
    let problem = m.max(k).max(n);
    let Some(side) = problem.checked_next_power_of_two() else {
        return Err(Error::DimensionOverflow {
            rows: problem,
            cols: problem,
        });
    };
    if side.checked_mul(side).is_none() {
        return Err(Error::DimensionOverflow {
            rows: side,
            cols: side,
        });
    }
    let path = choose_path(
        problem,
        mode,
        cfg!(feature = "prepacked-gemm"),
        can_fuse,
        threshold,
    );
    // A rectangle does not inherit the square pad's leaf. Fused uses the
    // largest even half when that split is worthwhile, and one GEMM on the
    // real shape otherwise. Squares keep `side` or `side / 2`.
    if can_fuse && (m != k || k != n) {
        let full = m.max(k).max(n);
        let leaf = match path {
            ProductPath::Fused => crate::fused::rectangular_auto_leaf(m, k, n).unwrap_or(full),
            ProductPath::Classical => full,
        };
        return Ok(leaf);
    }
    Ok(match path {
        ProductPath::Classical => side,
        ProductPath::Fused => side / 2,
    })
}

/// Re-time classical GEMM against one fused level and store the crossover.
///
/// A release build probes `1024`, `2048`, and `4096`. Fused has to be more
/// than 5% faster. The stored value is the smallest probed side at which that
/// side and every larger probe still win. When none win, the result is twice
/// the largest probe. The process cache is updated, and the same integer is
/// written to the cache file. A debug build probes `32` and `64` once each
/// and does not write the file. Those timings are not the release crossover.
///
/// The GIL is released by the Python wrapper. This function does not read
/// `NRUMPY_FORCE` or the leaf cache.
pub fn calibrate_fused_threshold() -> usize {
    let threshold = measure_threshold();
    set_fused_threshold(threshold);
    persist_threshold(threshold);
    threshold
}

/// Threshold [`matmul_default`] uses for [`Force::Auto`].
///
/// A stored value is returned as it is. Otherwise `NRUMPY_FUSED_THRESHOLD` is
/// used when it is a non-negative integer or `default` (which selects
/// [`FUSED_AUTO_THRESHOLD`] and skips the file). Otherwise the cache file is
/// read. Otherwise the result is [`FUSED_AUTO_THRESHOLD`]. The resolved value
/// is stored, so later calls do not read the file again. This function does
/// not measure.
pub fn fused_threshold() -> usize {
    let mut slot = threshold_lock();
    if let Some(threshold) = *slot {
        return threshold;
    }
    let resolved = resolve_threshold();
    *slot = Some(resolved);
    resolved
}

/// Stored threshold, or [`None`] before the first [`fused_threshold`] or
/// [`calibrate_fused_threshold`] and after [`clear_fused_threshold`].
///
/// This is the process cache only. It does not read the environment or the file.
pub fn cached_fused_threshold() -> Option<usize> {
    *threshold_lock()
}

/// Store `threshold` without timing and without writing the cache file.
///
/// `0` fuses every even side on the automatic path. The value is what
/// [`fused_threshold`] returns until [`clear_fused_threshold`] or
/// [`calibrate_fused_threshold`].
pub fn set_fused_threshold(threshold: usize) {
    *threshold_lock() = Some(threshold);
}

/// Drop the stored threshold.
///
/// The next [`fused_threshold`] reads `NRUMPY_FUSED_THRESHOLD`, then the cache
/// file, then [`FUSED_AUTO_THRESHOLD`]. The file is left in place.
pub fn clear_fused_threshold() {
    *threshold_lock() = None;
}

fn threshold_lock() -> std::sync::MutexGuard<'static, Option<usize>> {
    THRESHOLD_CACHE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

fn resolve_threshold() -> usize {
    if let Some(threshold) = env_threshold() {
        return threshold;
    }
    if let Some(threshold) = read_threshold_file() {
        return threshold;
    }
    FUSED_AUTO_THRESHOLD
}

fn env_threshold() -> Option<usize> {
    let text = std::env::var("NRUMPY_FUSED_THRESHOLD").ok()?;
    parse_env_threshold(&text)
}

/// `NRUMPY_FUSED_THRESHOLD` text.
///
/// A non-negative integer selects that threshold. `default` selects
/// [`FUSED_AUTO_THRESHOLD`] and, because the environment is checked first,
/// ignores the cache file. Empty text and any other word return [`None`].
fn parse_env_threshold(text: &str) -> Option<usize> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if text.eq_ignore_ascii_case("default") {
        return Some(FUSED_AUTO_THRESHOLD);
    }
    text.parse().ok()
}

fn read_threshold_file() -> Option<usize> {
    let path = threshold_file_path()?;
    load_threshold_file(&path)
}

/// Cache file for this process, if a file should be used.
///
/// `NRUMPY_FUSED_THRESHOLD_FILE` replaces the default path. An empty value
/// disables the file. The default is `$XDG_CACHE_HOME/nrumpy/fused-threshold`,
/// then `$HOME/.cache/nrumpy/fused-threshold`, then
/// `$USERPROFILE/.cache/nrumpy/fused-threshold`. Unit tests never return a
/// path, so `cargo test` does not read or write the user's cache.
fn threshold_file_path() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    match std::env::var("NRUMPY_FUSED_THRESHOLD_FILE") {
        Ok(text) if text.is_empty() => None,
        Ok(text) => Some(PathBuf::from(text)),
        Err(_) => default_threshold_file(),
    }
}

fn default_threshold_file() -> Option<PathBuf> {
    let name = Path::new("nrumpy").join("fused-threshold");
    if let Some(xdg) = non_empty_var("XDG_CACHE_HOME") {
        return Some(xdg.join(name));
    }
    if let Some(home) = non_empty_var("HOME") {
        return Some(home.join(".cache").join(name));
    }
    non_empty_var("USERPROFILE").map(|profile| profile.join(".cache").join(name))
}

fn non_empty_var(key: &str) -> Option<PathBuf> {
    let value = std::env::var_os(key)?;
    if value.is_empty() {
        return None;
    }
    Some(PathBuf::from(value))
}

fn persist_threshold(threshold: usize) {
    if cfg!(debug_assertions) {
        return;
    }
    if let Some(path) = threshold_file_path() {
        let _ = save_threshold_file(&path, threshold);
    }
}

fn save_threshold_file(path: &Path, threshold: usize) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = sibling_tmp(path);
    std::fs::write(&tmp, format!("{threshold}\n"))?;
    replace_file(&tmp, path)
}

fn sibling_tmp(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| std::ffi::OsString::from("fused-threshold"));
    name.push(".tmp");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            std::fs::remove_file(to)?;
            std::fs::rename(from, to)
        }
        Err(err) => Err(err),
    }
}

fn load_threshold_file(path: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(path).ok()?;
    parse_threshold_value(&text)
}

/// Cache-file text. One non-negative integer. Any other text is ignored.
fn parse_threshold_value(text: &str) -> Option<usize> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    text.parse().ok()
}

fn measure_threshold() -> usize {
    let sizes: &[usize] = if cfg!(debug_assertions) {
        &[32, 64]
    } else {
        &[1024, 2048, 4096]
    };
    measure_sizes(sizes)
}

/// Time classical (`leaf = n`) against one fused level (`leaf = n / 2`).
///
/// The first size is run once for each leaf and discarded. Every sample,
/// including that size, is warmed up again before it is timed. Below
/// [`SINGLE_SAMPLE_AT`], a release build uses the median of three runs.
/// Debug builds, and any side at least [`SINGLE_SAMPLE_AT`], time one run
/// after that warmup.
fn measure_sizes(sizes: &[usize]) -> usize {
    if let Some(&warm) = sizes.first() {
        let a = fill(warm, 1);
        let b = fill(warm, 4);
        let _ = time_once(&a, &b, warm);
        let _ = time_once(&a, &b, (warm / 2).max(1));
    }
    let mut samples = Vec::with_capacity(sizes.len());
    for &n in sizes {
        let a = fill(n, 1);
        let b = fill(n, 4);
        let classical = timed_sample(&a, &b, n, n);
        let fused_leaf = (n / 2).max(1);
        let fused = timed_sample(&a, &b, n, fused_leaf);
        samples.push((n, classical, fused));
    }
    crossover_threshold(&samples)
}

fn timed_sample(a: &Matrix, b: &Matrix, n: usize, leaf: usize) -> Duration {
    let _ = time_once(a, b, leaf);
    if cfg!(debug_assertions) || n >= SINGLE_SAMPLE_AT {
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

/// Smallest probed side whose larger probes also have a clear fused win.
///
/// A sample wins when its fused time is below `classical * (1 - 0.05)`. A
/// zero classical time is not a win. Walking from the largest side stops at
/// the first loss, so a win at a small side does not count when a larger
/// probe lost. No win returns twice the largest probe, saturating. Empty
/// input returns [`FUSED_AUTO_THRESHOLD`].
fn crossover_threshold(samples: &[(usize, Duration, Duration)]) -> usize {
    if samples.is_empty() {
        return FUSED_AUTO_THRESHOLD;
    }
    let mut ordered = samples.to_vec();
    ordered.sort_by_key(|(n, _, _)| *n);
    let mut chosen = None;
    for &(n, classical, fused) in ordered.iter().rev() {
        if !fused_is_faster(classical, fused) {
            break;
        }
        chosen = Some(n);
    }
    let largest = ordered[ordered.len() - 1].0;
    chosen.unwrap_or_else(|| largest.saturating_mul(2))
}

fn fused_is_faster(classical: Duration, fused: Duration) -> bool {
    let classical = classical.as_secs_f64();
    if classical == 0.0 {
        return false;
    }
    fused.as_secs_f64() < classical * (1.0 - THRESHOLD_RELATIVE_BAND)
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

/// `f64` can take the fused level. `f32` stays on its blocked leaf.
fn scalar_can_fuse<T: Scalar>() -> bool {
    TypeId::of::<T>() == TypeId::of::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::naive_matmul;

    #[test]
    fn parse_force_accepts_the_three_names_only() {
        assert_eq!(parse_force("fused"), Some(Force::Fused));
        assert_eq!(parse_force(" FUSED "), Some(Force::Fused));
        assert_eq!(parse_force("classical"), Some(Force::Classical));
        assert_eq!(parse_force("Classical"), Some(Force::Classical));
        assert_eq!(parse_force("auto"), Some(Force::Auto));
        assert_eq!(parse_force(" AUTO "), Some(Force::Auto));
        assert_eq!(parse_force(""), None);
        assert_eq!(parse_force(" "), None);
        assert_eq!(parse_force("strassen"), None);
        assert_eq!(parse_force("64"), None);
    }

    #[test]
    fn choose_path_uses_the_threshold_feature_and_parity() {
        let auto = Force::Auto;
        let fused = Force::Fused;
        let classical = Force::Classical;
        let cutoff = FUSED_AUTO_THRESHOLD;
        assert_eq!(
            choose_path(2048, auto, true, true, cutoff),
            ProductPath::Fused
        );
        assert_eq!(
            choose_path(4096, auto, true, true, cutoff),
            ProductPath::Fused
        );
        assert_eq!(
            choose_path(3000, auto, true, true, cutoff),
            ProductPath::Fused
        );
        assert_eq!(
            choose_path(2046, auto, true, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(2047, auto, true, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(2048, auto, false, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(4096, auto, true, false, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(1024, auto, true, true, 1024),
            ProductPath::Fused
        );
        assert_eq!(
            choose_path(2048, auto, true, true, 4096),
            ProductPath::Classical
        );
        assert_eq!(choose_path(4, auto, true, true, 0), ProductPath::Fused);
        assert_eq!(choose_path(3, auto, true, true, 0), ProductPath::Classical);
        assert_eq!(
            choose_path(4, fused, false, true, cutoff),
            ProductPath::Fused
        );
        assert_eq!(
            choose_path(2, fused, true, true, cutoff),
            ProductPath::Fused
        );
        assert_eq!(
            choose_path(3, fused, true, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(1, fused, true, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(0, fused, true, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(8192, classical, true, true, cutoff),
            ProductPath::Classical
        );
        assert_eq!(
            choose_path(4096, fused, true, false, cutoff),
            ProductPath::Classical
        );
    }

    fn leaf_at(
        a: (usize, usize),
        b: (usize, usize),
        mode: Force,
        can_fuse: bool,
    ) -> Result<usize, Error> {
        leaf_for(a, b, mode, can_fuse, FUSED_AUTO_THRESHOLD)
    }

    #[test]
    fn auto_leaf_follows_the_threshold_and_the_compiled_feature() {
        let square = |n| ((n, n), (n, n));
        let (a, b) = square(2048);
        let auto = leaf_at(a, b, Force::Auto, true).unwrap();
        if cfg!(feature = "prepacked-gemm") {
            assert_eq!(auto, 1024);
        } else {
            assert_eq!(auto, 2048);
        }
        assert_eq!(leaf_at(a, b, Force::Classical, true).unwrap(), 2048);
        assert_eq!(leaf_at(a, b, Force::Fused, true).unwrap(), 1024);
        assert_eq!(leaf_at(a, b, Force::Fused, false).unwrap(), 2048);

        let (a, b) = square(2047);
        assert_eq!(leaf_at(a, b, Force::Auto, true).unwrap(), 2048);
        assert_eq!(leaf_at(a, b, Force::Fused, true).unwrap(), 2048);

        let (a, b) = square(2000);
        assert_eq!(leaf_at(a, b, Force::Auto, true).unwrap(), 2048);

        let (a, b) = square(3000);
        let wide = leaf_at(a, b, Force::Auto, true).unwrap();
        if cfg!(feature = "prepacked-gemm") {
            assert_eq!(wide, 2048);
        } else {
            assert_eq!(wide, 4096);
        }

        let (a, b) = square(6);
        assert_eq!(leaf_at(a, b, Force::Fused, true).unwrap(), 4);
        assert_eq!(leaf_at(a, b, Force::Auto, true).unwrap(), 8);

        // Odd longest side stays classical. The leaf is the real longest
        // side, so the rectangle is one GEMM and not an 8×8 pad.
        assert_eq!(leaf_at((3, 5), (5, 7), Force::Fused, true).unwrap(), 7);
        // 9×12 @ 12×10 rounds the odd side up by one. The fused leaf is the
        // largest half, 6, rather than half of the 16×16 pad.
        assert_eq!(leaf_at((9, 12), (12, 10), Force::Fused, true).unwrap(), 6);
        assert_eq!(
            leaf_at((8, 12), (12, 20), Force::Classical, true).unwrap(),
            20
        );
        // Force::Fused on a worthwhile rectangle is the largest even half.
        assert_eq!(leaf_at((8, 12), (12, 20), Force::Fused, true).unwrap(), 10);
        // Auto below the threshold is one GEMM on the real longest side.
        assert_eq!(leaf_at((9, 12), (12, 10), Force::Auto, true).unwrap(), 12);
        // A side below 8 stays classical even when the longest side would fuse.
        assert_eq!(
            leaf_at((4, 8), (8, 2048), Force::Fused, true).unwrap(),
            2048
        );
        // Without a fused scalar the rectangle keeps the square-pad leaf.
        assert_eq!(leaf_at((8, 12), (12, 20), Force::Fused, false).unwrap(), 32);
        assert_eq!(leaf_at((0, 2), (2, 2), Force::Fused, true).unwrap(), 0);
        assert!(matches!(
            leaf_at((2, 3), (4, 5), Force::Auto, true),
            Err(Error::DimensionMismatch { .. })
        ));

        let lowered = leaf_for((4, 4), (4, 4), Force::Auto, true, 4).unwrap();
        if cfg!(feature = "prepacked-gemm") {
            assert_eq!(lowered, 2);
        } else {
            assert_eq!(lowered, 4);
        }
    }

    fn patterned(rows: usize, cols: usize, salt: i32) -> Matrix {
        Matrix::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| (((i as i32) * 3 + salt) % 7 - 3) as f64)
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn forced_paths_match_the_explicit_leaf_on_a_small_square() {
        let a = patterned(4, 4, 1);
        let b = patterned(4, 4, 4);
        let naive = naive_matmul(&a, &b).unwrap();
        assert_eq!(
            matmul_with_force(&a, &b, Force::Classical).unwrap(),
            crate::matmul(&a, &b, 4).unwrap()
        );
        assert_eq!(
            matmul_with_force(&a, &b, Force::Fused).unwrap(),
            crate::matmul(&a, &b, 2).unwrap()
        );
        assert_eq!(matmul_with_force(&a, &b, Force::Auto).unwrap(), naive);
        assert_eq!(matmul_with_force(&a, &b, Force::Classical).unwrap(), naive);
        assert_eq!(matmul_with_force(&a, &b, Force::Fused).unwrap(), naive);

        let odd_a = patterned(3, 3, 0);
        let odd_b = patterned(3, 3, 2);
        let odd = naive_matmul(&odd_a, &odd_b).unwrap();
        assert_eq!(
            matmul_with_force(&odd_a, &odd_b, Force::Fused).unwrap(),
            crate::matmul(&odd_a, &odd_b, 4).unwrap()
        );
        assert_eq!(
            matmul_with_force(&odd_a, &odd_b, Force::Fused).unwrap(),
            odd
        );

        let empty = Matrix::<f64>::zeros(0, 0);
        assert_eq!(
            matmul_with_force(&empty, &empty, Force::Auto)
                .unwrap()
                .shape(),
            (0, 0)
        );
    }

    #[test]
    fn float32_stays_on_the_classical_leaf() {
        let values: Vec<f32> = (0..16).map(|i| ((i * 3 + 1) % 7 - 3) as f32).collect();
        let a = Matrix::<f32>::from_vec(4, 4, values.clone()).unwrap();
        let b = Matrix::<f32>::from_vec(4, 4, values).unwrap();
        assert_eq!(
            matmul_with_force(&a, &b, Force::Fused).unwrap(),
            crate::matmul(&a, &b, 4).unwrap()
        );
    }

    fn micros(value: u64) -> Duration {
        Duration::from_micros(value)
    }

    #[test]
    fn crossover_keeps_the_smallest_winning_suffix() {
        let win = [
            (1024, micros(100), micros(80)),
            (2048, micros(100), micros(80)),
            (4096, micros(100), micros(70)),
        ];
        assert_eq!(crossover_threshold(&win), 1024);

        let from_2048 = [
            (1024, micros(100), micros(99)),
            (2048, micros(100), micros(80)),
            (4096, micros(100), micros(70)),
        ];
        assert_eq!(crossover_threshold(&from_2048), 2048);

        let only_largest = [
            (1024, micros(100), micros(80)),
            (2048, micros(100), micros(96)),
            (4096, micros(100), micros(70)),
        ];
        assert_eq!(crossover_threshold(&only_largest), 4096);

        let none = [
            (1024, micros(100), micros(100)),
            (4096, micros(100), micros(98)),
            (2048, micros(100), micros(99)),
        ];
        assert_eq!(crossover_threshold(&none), 8192);
        assert_eq!(
            crossover_threshold(&[(1024, Duration::ZERO, Duration::ZERO)]),
            2048
        );
        assert_eq!(crossover_threshold(&[]), FUSED_AUTO_THRESHOLD);
        assert!(fused_is_faster(micros(1000), micros(940)));
        assert!(!fused_is_faster(micros(1000), micros(960)));
    }

    #[test]
    fn env_and_file_text_accept_a_threshold_or_nothing() {
        assert_eq!(parse_env_threshold("1024"), Some(1024));
        assert_eq!(parse_env_threshold("  0 "), Some(0));
        assert_eq!(parse_env_threshold("default"), Some(FUSED_AUTO_THRESHOLD));
        assert_eq!(parse_env_threshold(" DEFAULT "), Some(FUSED_AUTO_THRESHOLD));
        assert_eq!(parse_env_threshold(""), None);
        assert_eq!(parse_env_threshold("auto"), None);
        assert_eq!(parse_env_threshold("-1"), None);
        assert_eq!(parse_env_threshold("1.5"), None);

        assert_eq!(parse_threshold_value("2048\n"), Some(2048));
        assert_eq!(parse_threshold_value("  64 \n"), Some(64));
        assert_eq!(parse_threshold_value("default"), None);
        assert_eq!(parse_threshold_value("2048 extra"), None);
        assert_eq!(parse_threshold_value(""), None);
    }

    #[test]
    fn threshold_file_roundtrip_reads_one_integer() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("nrumpy-fused-threshold-{}-{n}", std::process::id()));
        let path = dir.join("fused-threshold");
        save_threshold_file(&path, 1024).unwrap();
        assert_eq!(load_threshold_file(&path), Some(1024));
        std::fs::write(&path, "nope\n").unwrap();
        assert_eq!(load_threshold_file(&path), None);
        std::fs::write(&path, "  4096 \n").unwrap();
        assert_eq!(load_threshold_file(&path), Some(4096));
        assert_eq!(load_threshold_file(&dir.join("missing")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unit_tests_do_not_open_the_user_cache_file() {
        assert!(threshold_file_path().is_none());
    }

    #[test]
    fn set_fused_threshold_replaces_the_process_cache() {
        set_fused_threshold(777);
        assert_eq!(cached_fused_threshold(), Some(777));
        assert_eq!(fused_threshold(), 777);
        clear_fused_threshold();
        assert_ne!(cached_fused_threshold(), Some(777));
        set_fused_threshold(FUSED_AUTO_THRESHOLD);
    }

    #[test]
    fn small_probes_return_a_probe_or_twice_the_largest() {
        let threshold = measure_sizes(&[8, 16]);
        assert!(matches!(threshold, 8 | 16 | 32), "threshold {threshold}");
    }
}
