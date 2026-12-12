//! Runtime and allocation high-water for one-level Strassen.
//!
//! ```text
//! cargo bench --bench fused
//! NRUMPY_BENCH_SIZES=256,512 cargo bench --bench fused
//! NRUMPY_BENCH_REPEATS=1 cargo bench --bench fused
//! ```
//!
//! Three algorithms, all f64 and row-major:
//!
//! - `classical`: `strassen_matmul` with `leaf_size = n`, one `dgemm`.
//! - `copying`: the old one-level Strassen. Quadrants and the seven products
//!   are real matrices. Each product is a leaf GEMM (`leaf_size = n/2`), so
//!   this does not enter the fused path.
//! - `fused`: `strassen_matmul` with `leaf_size = n/2`.
//!
//! `peak` is the high-water of bytes allocated during the call and not yet
//! freed. The two inputs are allocated before the timer and are not included.
//! `extra` is `peak` minus the `n×n` result. NumPy is measured by
//! `scripts/compare_fused.py`.
//!
//! With `prepacked-gemm` (the default), the fused product allocates its
//! panels once. `total` equals `peak`, and the Frobenius gap against the
//! classical product is 0. The bench exits 1 when either check fails.

use rumpy_core::{norm, strassen_matmul, Matrix};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const DEFAULT_SIZES: [usize; 5] = [256, 512, 1024, 2048, 4096];

struct Tracking {
    inner: System,
    current: AtomicUsize,
    peak: AtomicUsize,
    total: AtomicUsize,
}

#[global_allocator]
static ALLOC: Tracking = Tracking {
    inner: System,
    current: AtomicUsize::new(0),
    peak: AtomicUsize::new(0),
    total: AtomicUsize::new(0),
};

impl Tracking {
    fn reset(&self) {
        self.current.store(0, Ordering::Relaxed);
        self.peak.store(0, Ordering::Relaxed);
        self.total.store(0, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (usize, usize) {
        (
            self.peak.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }

    fn record_alloc(&self, size: usize) {
        let previous = self.current.fetch_add(size, Ordering::Relaxed);
        self.total.fetch_add(size, Ordering::Relaxed);
        self.peak.fetch_max(previous + size, Ordering::Relaxed);
    }

    fn record_free(&self, size: usize) {
        let mut current = self.current.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_sub(size);
            match self.current.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is the layout the allocator was asked to satisfy.
        let ptr = unsafe { self.inner.alloc(layout) };
        if !ptr.is_null() {
            self.record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.record_free(layout.size());
        // SAFETY: `ptr` came from this allocator with `layout`.
        unsafe { self.inner.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is the layout the allocator was asked to satisfy.
        let ptr = unsafe { self.inner.alloc_zeroed(layout) };
        if !ptr.is_null() {
            self.record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr` came from this allocator with `layout`.
        let new_ptr = unsafe { self.inner.realloc(ptr, layout, new_size) };
        if new_ptr.is_null() {
            return new_ptr;
        }
        self.record_free(layout.size());
        self.record_alloc(new_size);
        new_ptr
    }
}

struct Sample {
    time: Duration,
    peak: usize,
    total: usize,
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

/// Old one-level Strassen: owned quadrants, owned sums, seven leaf GEMMs.
fn copying_one_level(a: &Matrix, b: &Matrix) -> Matrix {
    let (a11, a12, a21, a22) = a.split_quadrants();
    let (b11, b12, b21, b22) = b.split_quadrants();
    let leaf = a11.shape().0;
    let m1 = strassen_matmul(&a11.add(&a22).unwrap(), &b11.add(&b22).unwrap(), leaf).unwrap();
    let m2 = strassen_matmul(&a21.add(&a22).unwrap(), &b11, leaf).unwrap();
    let m3 = strassen_matmul(&a11, &b12.sub(&b22).unwrap(), leaf).unwrap();
    let m4 = strassen_matmul(&a22, &b21.sub(&b11).unwrap(), leaf).unwrap();
    let m5 = strassen_matmul(&a11.add(&a12).unwrap(), &b22, leaf).unwrap();
    let m6 = strassen_matmul(&a21.sub(&a11).unwrap(), &b11.add(&b12).unwrap(), leaf).unwrap();
    let m7 = strassen_matmul(&a12.sub(&a22).unwrap(), &b21.add(&b22).unwrap(), leaf).unwrap();
    let c11 = m1.add(&m4).unwrap().sub(&m5).unwrap().add(&m7).unwrap();
    let c12 = m3.add(&m5).unwrap();
    let c21 = m2.add(&m4).unwrap();
    let c22 = m1.sub(&m2).unwrap().add(&m3).unwrap().add(&m6).unwrap();
    Matrix::combine_quadrants(&c11, &c12, &c21, &c22).unwrap()
}

fn classical(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.shape().0;
    strassen_matmul(a, b, n).unwrap()
}

fn fused(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.shape().0;
    strassen_matmul(a, b, n / 2).unwrap()
}

fn measure(mut product: impl FnMut() -> Matrix) -> Sample {
    let warmup = product();
    std::hint::black_box(&warmup);
    drop(warmup);

    ALLOC.reset();
    let start = Instant::now();
    let value = product();
    let time = start.elapsed();
    std::hint::black_box(&value);
    let (peak, total) = ALLOC.snapshot();
    drop(value);
    Sample { time, peak, total }
}

fn sizes() -> Vec<usize> {
    let Ok(text) = std::env::var("NRUMPY_BENCH_SIZES") else {
        return DEFAULT_SIZES.to_vec();
    };
    let text = text.trim();
    if text.is_empty() {
        return DEFAULT_SIZES.to_vec();
    }
    text.split(',')
        .map(|part| {
            let part = part.trim();
            let Ok(n) = part.parse::<usize>() else {
                eprintln!("NRUMPY_BENCH_SIZES: {part:?} is not a usize");
                std::process::exit(2);
            };
            if n < 2 || n % 2 != 0 {
                eprintln!("NRUMPY_BENCH_SIZES: {n} must be even and at least 2");
                std::process::exit(2);
            }
            n
        })
        .collect()
}

fn repeats(n: usize) -> usize {
    if let Ok(text) = std::env::var("NRUMPY_BENCH_REPEATS") {
        if let Ok(count) = text.trim().parse::<usize>() {
            if count > 0 {
                return count;
            }
        }
    }
    if n >= 2048 {
        1
    } else if n >= 1024 {
        2
    } else {
        3
    }
}

fn median_time(samples: &mut [Sample]) -> Duration {
    samples.sort_by_key(|sample| sample.time);
    samples[samples.len() / 2].time
}

fn median_bytes(samples: &mut [Sample], field: impl Fn(&Sample) -> usize) -> usize {
    let mut values: Vec<usize> = samples.iter().map(field).collect();
    values.sort_unstable();
    values[values.len() / 2]
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

type Algorithm = fn(&Matrix, &Matrix) -> Matrix;

fn result_bytes(n: usize) -> usize {
    n.checked_mul(n)
        .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()))
        .unwrap_or(usize::MAX)
}

fn main() {
    let sizes = sizes();
    let smallest = sizes[0];
    let a = fill(smallest, 1);
    let b = fill(smallest, 4);
    let reference = classical(&a, &b);
    let fused_gap = norm(&fused(&a, &b).sub(&reference).unwrap());
    let copying_gap = norm(&copying_one_level(&a, &b).sub(&reference).unwrap());
    println!(
        "check n={smallest}: Frobenius fused-classical {fused_gap:.3e}, copying-classical {copying_gap:.3e}"
    );
    if fused_gap != 0.0 || copying_gap > 1e-6 {
        eprintln!("correctness check failed at n={smallest}: fused gap {fused_gap:.3e}");
        std::process::exit(1);
    }

    println!(
        "{:>6}  {:<10}  {:>10}  {:>10}  {:>10}  {:>10}",
        "n", "algorithm", "median_ms", "peak_MiB", "extra_MiB", "total_MiB"
    );
    for n in sizes {
        let a = fill(n, 1);
        let b = fill(n, 4);
        let count = repeats(n);
        let runs: [(&str, Algorithm); 3] = [
            ("classical", classical),
            ("copying", copying_one_level),
            ("fused", fused),
        ];
        for (name, algorithm) in runs {
            let mut samples = Vec::with_capacity(count);
            for _ in 0..count {
                samples.push(measure(|| algorithm(&a, &b)));
            }
            #[cfg(feature = "prepacked-gemm")]
            if name == "fused" {
                for sample in &samples {
                    if sample.total != sample.peak {
                        eprintln!(
                            "fused packed path allocated inside the product at n={n}: total {} peak {}",
                            sample.total, sample.peak
                        );
                        std::process::exit(1);
                    }
                }
            }
            let millis = median_time(&mut samples).as_secs_f64() * 1_000.0;
            let peak = median_bytes(&mut samples, |sample| sample.peak);
            let total = median_bytes(&mut samples, |sample| sample.total);
            let extra = peak.saturating_sub(result_bytes(n));
            println!(
                "{n:>6}  {name:<10}  {millis:>10.2}  {:>10.2}  {:>10.2}  {:>10.2}",
                mib(peak),
                mib(extra),
                mib(total),
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }

    println!();
    println!("peak_MiB is the high-water of allocations made inside the call.");
    println!("extra_MiB subtracts the n×n result. Inputs are excluded.");
    #[cfg(feature = "prepacked-gemm")]
    {
        println!("Fused workspace is two kernel panels plus one (n/2)² product.");
        println!("dgemm_packed does not allocate. fused total_MiB equals peak_MiB.");
    }
    #[cfg(not(feature = "prepacked-gemm"))]
    {
        println!("Fused workspace is 3 * (n/2)² f64s, reused across the seven products.");
        println!("dgemm may allocate its own packing buffers on top of that pool.");
    }
    println!("NumPy: python scripts/compare_fused.py");
}
