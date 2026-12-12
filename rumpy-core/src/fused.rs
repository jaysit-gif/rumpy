//! One-level fused Strassen for [`f64`], with a small reused workspace.
//!
//! A copying one-level product owns every quadrant and all seven matrices
//! `M1`…`M7`. This path keeps the same seven products, but the linear
//! combinations are written by the packer. Each factor is one quadrant, or
//! the sum or difference of two. Those rows are contiguous half-rows of the
//! parent, so the packer adds or subtracts them into a buffer and never
//! calls [`Matrix::add`].
//!
//! # Workspace
//!
//! The `prepacked-gemm` feature is on by default. Its pool is two kernel
//! panels plus one half-matrix, reused by all seven products:
//!
//! - `a` is A~, one `mc×kc` panel in the microkernel layout
//! - `b` is B~, one `kc×nc` panel in that same layout
//! - `m` is the row-major quadrant product, `(n/2)×(n/2)` on a square and
//!   `(m/2)×(n/2)` on a rectangle
//!
//! The Strassen sum is written straight into A~ and B~.
//! [`matrixmultiply::dgemm_packed`] reads those panels and does not pack
//! them again. `m` is then scattered into `C`. The panels are allocated
//! once, aligned to [`matrixmultiply::DgemmPacking::align`]. Nothing inside
//! the seven products allocates.
//!
//! `--no-default-features` keeps three row-major buffers for the two factors
//! and the product. On a square each is `(n/2)×(n/2)`. On a rectangle they
//! are `(m/2)×(k/2)`, `(k/2)×(n/2)`, and `(m/2)×(n/2)`.
//! [`matrixmultiply::dgemm`] packs the factors again.
//!
//! The seven products share `C`, so this frame stays on the calling thread.
//! `leaf_size` still decides the frame. A deeper square keeps the copying
//! recurrence. A square that already fits in `leaf_size` is one GEMM.
//! [`f32`] does not use this path.
//!
//! A serial [`f64`] rectangle does not go through that square. When every
//! side is at least [`RECT_FUSED_MIN`] and one level covers the halves, the
//! same packer runs on `(m/2)×(k/2)` and `(k/2)×(n/2)` blocks. An odd side
//! grows by one zero row or column first. A smaller side, or a leaf that
//! does not cover those halves, is one classical GEMM on the original shape.

#[cfg(not(feature = "prepacked-gemm"))]
use crate::gemm::f64_gemm_into;
use crate::matrix::Matrix;
use wide::f64x4;

/// Reused row-major factor and product buffers when `prepacked-gemm` is off.
#[cfg(all(test, not(feature = "prepacked-gemm")))]
const WORKSPACE_BUFFERS: usize = 3;

const I11: usize = 0;
const I12: usize = 1;
const I21: usize = 2;
const I22: usize = 3;

/// Quadrant view into a row-major parent. `origin` is element `(0, 0)`.
///
/// `row_stride` is the parent's column count. A square passes the same side
/// for the row and column splits.
#[derive(Clone, Copy)]
struct Quad {
    origin: usize,
    row_stride: usize,
}

/// One virtual operand: a quadrant, or `left ± right`.
#[derive(Clone, Copy)]
struct Pair {
    left: usize,
    right: Option<usize>,
    subtract: bool,
}

impl Pair {
    const fn copy(left: usize) -> Self {
        Self {
            left,
            right: None,
            subtract: false,
        }
    }

    const fn add(left: usize, right: usize) -> Self {
        Self {
            left,
            right: Some(right),
            subtract: false,
        }
    }

    const fn sub(left: usize, right: usize) -> Self {
        Self {
            left,
            right: Some(right),
            subtract: true,
        }
    }
}

/// One of the seven products and the quadrants it updates.
struct Term {
    a: Pair,
    b: Pair,
    /// `(quadrant, scale)` pairs. Only the first `update_count` entries apply.
    updates: [(usize, f64); 2],
    update_count: usize,
}

/// `C11 = M1 + M4 − M5 + M7`, `C12 = M3 + M5`, `C21 = M2 + M4`,
/// `C22 = M1 − M2 + M3 + M6`.
static TERMS: [Term; 7] = [
    Term {
        a: Pair::add(I11, I22),
        b: Pair::add(I11, I22),
        updates: [(I11, 1.0), (I22, 1.0)],
        update_count: 2,
    },
    Term {
        a: Pair::add(I21, I22),
        b: Pair::copy(I11),
        updates: [(I21, 1.0), (I22, -1.0)],
        update_count: 2,
    },
    Term {
        a: Pair::copy(I11),
        b: Pair::sub(I12, I22),
        updates: [(I12, 1.0), (I22, 1.0)],
        update_count: 2,
    },
    Term {
        a: Pair::copy(I22),
        b: Pair::sub(I21, I11),
        updates: [(I11, 1.0), (I21, 1.0)],
        update_count: 2,
    },
    Term {
        a: Pair::add(I11, I12),
        b: Pair::copy(I22),
        updates: [(I11, -1.0), (I12, 1.0)],
        update_count: 2,
    },
    Term {
        a: Pair::sub(I21, I11),
        b: Pair::add(I11, I12),
        updates: [(I22, 1.0), (I22, 0.0)],
        update_count: 1,
    },
    Term {
        a: Pair::sub(I12, I22),
        b: Pair::add(I21, I22),
        updates: [(I11, 1.0), (I11, 0.0)],
        update_count: 1,
    },
];

/// Smallest side of an `f64` rectangle that uses one fused level.
///
/// A shorter side is one classical GEMM. The split is not useful below this,
/// and the microkernel panels would be mostly padding.
pub(crate) const RECT_FUSED_MIN: usize = 8;

/// Elements in the reused pool for an even `n×n` product.
#[cfg(test)]
fn workspace_elems(n: usize) -> usize {
    let half = n / 2;
    let square = half.checked_mul(half).expect("half-matrix length fits");
    #[cfg(not(feature = "prepacked-gemm"))]
    {
        WORKSPACE_BUFFERS * square
    }
    #[cfg(feature = "prepacked-gemm")]
    {
        let spec = matrixmultiply::dgemm_packing();
        panel_elems(spec.kc.min(half), spec.mc.min(half), spec.mr)
            + panel_elems(spec.kc.min(half), spec.nc.min(half), spec.nr)
            + square
    }
}

/// `k * round_up(side, width)` elements in one microkernel panel.
#[cfg(feature = "prepacked-gemm")]
fn panel_elems(k: usize, side: usize, width: usize) -> usize {
    k * round_up(side, width)
}

/// Round `value` up to a multiple of `multiple`.
#[cfg(feature = "prepacked-gemm")]
fn round_up(value: usize, multiple: usize) -> usize {
    let remainder = value % multiple;
    if remainder == 0 {
        value
    } else {
        value + (multiple - remainder)
    }
}

/// Packed factors and the single product buffer they share.
struct Workspace {
    #[cfg(feature = "prepacked-gemm")]
    a: AlignedF64,
    #[cfg(feature = "prepacked-gemm")]
    b: AlignedF64,
    #[cfg(not(feature = "prepacked-gemm"))]
    a: Vec<f64>,
    #[cfg(not(feature = "prepacked-gemm"))]
    b: Vec<f64>,
    m: Vec<f64>,
    #[cfg(feature = "prepacked-gemm")]
    spec: matrixmultiply::DgemmPacking,
}

impl Workspace {
    #[cfg(not(feature = "prepacked-gemm"))]
    fn new(mh: usize, kh: usize, nh: usize) -> Self {
        Self {
            a: vec![0.0; mh * kh],
            b: vec![0.0; kh * nh],
            m: vec![0.0; mh * nh],
        }
    }

    /// Panels sized from `spec`. A test shrinks `mc`/`kc`/`nc` to force
    /// several tiles, including a `beta = 1` accumulation across `k`.
    ///
    /// `mh`, `kh`, and `nh` are the quadrant sizes. A square passes the same
    /// value for all three, which is `n / 2`.
    #[cfg(feature = "prepacked-gemm")]
    fn from_spec(mh: usize, kh: usize, nh: usize, spec: matrixmultiply::DgemmPacking) -> Self {
        let words = mh.checked_mul(nh).expect("product length fits");
        let a_len = panel_elems(spec.kc.min(kh), spec.mc.min(mh), spec.mr);
        let b_len = panel_elems(spec.kc.min(kh), spec.nc.min(nh), spec.nr);
        Self {
            a: AlignedF64::zeros(a_len, spec.align),
            b: AlignedF64::zeros(b_len, spec.align),
            m: vec![0.0; words],
            spec,
        }
    }
}

/// Owned `f64` buffer aligned for `_mm256_load_pd` / `_mm512_load_pd`.
#[cfg(feature = "prepacked-gemm")]
struct AlignedF64 {
    ptr: std::ptr::NonNull<f64>,
    len: usize,
    layout: std::alloc::Layout,
}

#[cfg(feature = "prepacked-gemm")]
impl AlignedF64 {
    fn zeros(len: usize, align: usize) -> Self {
        assert!(len > 0, "panel holds at least one element");
        let align = align.max(std::mem::align_of::<f64>());
        assert!(align.is_power_of_two(), "panel alignment is a power of two");
        let layout = std::alloc::Layout::array::<f64>(len)
            .expect("panel size fits")
            .align_to(align)
            .expect("panel alignment fits");
        // SAFETY: `layout` has a non-zero size because `len > 0`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout);
        };
        Self {
            ptr: ptr.cast(),
            len,
            layout,
        }
    }

    fn as_ptr(&self) -> *const f64 {
        self.ptr.as_ptr()
    }

    fn as_mut_slice(&mut self) -> &mut [f64] {
        // SAFETY: `ptr` addresses `len` initialized `f64`s allocated by
        // `zeros`. The slice does not outlive `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(feature = "prepacked-gemm")]
impl Drop for AlignedF64 {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `layout` came from `alloc_zeroed` in `zeros`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), self.layout) }
    }
}

/// Fused product when `leaf_size` leaves exactly one level, otherwise `None`.
///
/// `a` and `b` are equal squares. A side that is odd, already a leaf, or
/// still large enough to split twice, keeps the copying recurrence.
pub(crate) fn fused_if_one_level(
    a: &Matrix<f64>,
    b: &Matrix<f64>,
    leaf_size: usize,
) -> Result<Option<Matrix<f64>>, crate::Error> {
    let (rows, cols) = a.shape();
    let (other_rows, other_cols) = b.shape();
    if rows != cols || other_rows != other_cols || rows != other_rows {
        return Ok(None);
    }
    // One level means the quadrants are leaves and the parent is not.
    if leaf_size == 0 || rows <= leaf_size || rows % 2 != 0 || rows / 2 > leaf_size {
        return Ok(None);
    }
    Ok(Some(multiply(a, b)))
}

/// One fused level when `leaf_size` covers the rectangle, otherwise `None`.
///
/// `m`, `k`, and `n` are the real product sides, before the one-row pad an
/// odd side receives. A side shorter than [`RECT_FUSED_MIN`], a product that
/// already fits in `leaf_size`, and a half that is still larger than
/// `leaf_size` all return `false`.
pub(crate) fn rectangular_uses_fused(m: usize, k: usize, n: usize, leaf_size: usize) -> bool {
    if leaf_size == 0 || m < RECT_FUSED_MIN || k < RECT_FUSED_MIN || n < RECT_FUSED_MIN {
        return false;
    }
    if m <= leaf_size && k <= leaf_size && n <= leaf_size {
        return false;
    }
    let Some((mp, kp, np)) = padded_even(m, k, n) else {
        return false;
    };
    mp / 2 <= leaf_size && kp / 2 <= leaf_size && np / 2 <= leaf_size
}

/// Leaf for an automatic fused rectangle, or [`None`] when that shape stays
/// on one classical GEMM.
pub(crate) fn rectangular_auto_leaf(m: usize, k: usize, n: usize) -> Option<usize> {
    let (mp, kp, np) = padded_even(m, k, n)?;
    let half = mp.max(kp).max(np) / 2;
    if rectangular_uses_fused(m, k, n, half) {
        Some(half)
    } else {
        None
    }
}

/// Serial [`f64`] rectangle: one fused level, or one classical GEMM.
pub(crate) fn rectangular_f64(
    a: &Matrix<f64>,
    b: &Matrix<f64>,
    leaf_size: usize,
) -> Result<Option<Matrix<f64>>, crate::Error> {
    let (m, k) = a.shape();
    let n = b.shape().1;
    if rectangular_uses_fused(m, k, n, leaf_size) {
        return fused_rectangular(a, b).map(Some);
    }
    crate::gemm::f64_leaf(a, b).map(Some)
}

fn padded_even(m: usize, k: usize, n: usize) -> Option<(usize, usize, usize)> {
    Some((even_up(m)?, even_up(k)?, even_up(n)?))
}

fn even_up(n: usize) -> Option<usize> {
    if n % 2 == 0 {
        Some(n)
    } else {
        n.checked_add(1)
    }
}

fn fused_rectangular(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<Matrix<f64>, crate::Error> {
    let (m, k) = a.shape();
    let n = b.shape().1;
    let (mp, kp, np) =
        padded_even(m, k, n).ok_or(crate::Error::DimensionOverflow { rows: m, cols: n })?;
    if mp.checked_mul(kp).is_none() || kp.checked_mul(np).is_none() || mp.checked_mul(np).is_none()
    {
        return Err(crate::Error::DimensionOverflow { rows: mp, cols: np });
    }
    if m == mp && k == kp && n == np {
        return Ok(multiply(a, b));
    }
    let a_pad = pad_rect(a, mp, kp);
    let b_pad = pad_rect(b, kp, np);
    Ok(crop_rect(&multiply(&a_pad, &b_pad), m, n))
}

fn pad_rect(source: &Matrix<f64>, rows: usize, cols: usize) -> Matrix<f64> {
    let (m, n) = source.shape();
    debug_assert!(m <= rows && n <= cols);
    let mut out = Matrix::<f64>::zeros(rows, cols);
    for row in 0..m {
        let from = row * n;
        let to = row * cols;
        out.as_mut_slice()[to..to + n].copy_from_slice(&source.as_slice()[from..from + n]);
    }
    out
}

fn crop_rect(source: &Matrix<f64>, rows: usize, cols: usize) -> Matrix<f64> {
    let width = source.shape().1;
    let mut out = Matrix::<f64>::zeros(rows, cols);
    for row in 0..rows {
        let from = row * width;
        let to = row * cols;
        out.as_mut_slice()[to..to + cols].copy_from_slice(&source.as_slice()[from..from + cols]);
    }
    out
}

/// `C = A B` for an even `f64` product.
///
/// `a` is `m×k` and `b` is `k×n`, with `m`, `k`, and `n` all even. A square
/// passes `m == k == n`. Allocates the workspace once, then packs each of
/// the seven factors into that pool.
fn multiply(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    #[cfg(feature = "prepacked-gemm")]
    {
        multiply_with(a, b, matrixmultiply::dgemm_packing())
    }
    #[cfg(not(feature = "prepacked-gemm"))]
    {
        let blocks = Blocks::from_shapes(a.shape().0, a.shape().1, b.shape().1);
        let mut c = Matrix::<f64>::zeros(blocks.m, blocks.n);
        let mut pool = Workspace::new(blocks.mh, blocks.kh, blocks.nh);
        for term in &TERMS {
            multiply_term(
                a.as_slice(),
                b.as_slice(),
                c.as_mut_slice(),
                &blocks,
                term,
                &mut pool,
            );
        }
        c
    }
}

/// One-level product using the panel edges in `spec`.
#[cfg(feature = "prepacked-gemm")]
fn multiply_with(
    a: &Matrix<f64>,
    b: &Matrix<f64>,
    spec: matrixmultiply::DgemmPacking,
) -> Matrix<f64> {
    let blocks = Blocks::from_shapes(a.shape().0, a.shape().1, b.shape().1);
    let mut c = Matrix::<f64>::zeros(blocks.m, blocks.n);
    let mut pool = Workspace::from_spec(blocks.mh, blocks.kh, blocks.nh, spec);
    for term in &TERMS {
        multiply_term(
            a.as_slice(),
            b.as_slice(),
            c.as_mut_slice(),
            &blocks,
            term,
            &mut pool,
        );
    }
    c
}

/// Quadrant geometry for one even product.
struct Blocks {
    m: usize,
    n: usize,
    mh: usize,
    kh: usize,
    nh: usize,
    a_quads: [Quad; 4],
    b_quads: [Quad; 4],
    c_quads: [Quad; 4],
}

impl Blocks {
    fn from_shapes(m: usize, k: usize, n: usize) -> Self {
        debug_assert!(m % 2 == 0 && k % 2 == 0 && n % 2 == 0);
        Self {
            m,
            n,
            mh: m / 2,
            kh: k / 2,
            nh: n / 2,
            a_quads: block_quads(m, k),
            b_quads: block_quads(k, n),
            c_quads: block_quads(m, n),
        }
    }
}

#[cfg(test)]
fn quadrants(n: usize) -> [Quad; 4] {
    block_quads(n, n)
}

/// Four equal blocks of a row-major `rows×cols` matrix. Both sides are even.
fn block_quads(rows: usize, cols: usize) -> [Quad; 4] {
    let rh = rows / 2;
    let ch = cols / 2;
    [
        Quad {
            origin: 0,
            row_stride: cols,
        },
        Quad {
            origin: ch,
            row_stride: cols,
        },
        Quad {
            origin: rh * cols,
            row_stride: cols,
        },
        Quad {
            origin: rh * cols + ch,
            row_stride: cols,
        },
    ]
}

/// One Strassen product: pack both factors, one GEMM, scatter into `C`.
fn multiply_term(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    blocks: &Blocks,
    term: &Term,
    pool: &mut Workspace,
) {
    #[cfg(feature = "prepacked-gemm")]
    {
        let spec = pool.spec;
        for (col0, nc) in tiles(blocks.nh, spec.nc) {
            for (k0, kc) in tiles(blocks.kh, spec.kc) {
                pack_b_panel(
                    pool.b.as_mut_slice(),
                    b,
                    &blocks.b_quads,
                    term.b,
                    Panel {
                        origin_row: k0,
                        origin_col: col0,
                        rows: kc,
                        cols: nc,
                        width: spec.nr,
                    },
                );
                let beta = if k0 == 0 { 0.0 } else { 1.0 };
                for (row0, mc) in tiles(blocks.mh, spec.mc) {
                    pack_a_panel(
                        pool.a.as_mut_slice(),
                        a,
                        &blocks.a_quads,
                        term.a,
                        Panel {
                            origin_row: row0,
                            origin_col: k0,
                            rows: mc,
                            cols: kc,
                            width: spec.mr,
                        },
                    );
                    let a_ptr = pool.a.as_ptr();
                    let b_ptr = pool.b.as_ptr();
                    let c_index = row0 * blocks.nh + col0;
                    let c_ptr = pool.m.as_mut_ptr().wrapping_add(c_index);
                    let rsc = isize::try_from(blocks.nh).expect("row stride fits in isize");
                    // SAFETY:
                    // `a_ptr` addresses A~ for this `mc×kc` tile. `pack_a_panel`
                    // wrote `kc * round_up(mc, mr)` elements, zero past `mc`,
                    // and the allocation is aligned to `spec.align`.
                    // `b_ptr` addresses B~ for this `kc×nc` tile the same way.
                    // `c_ptr` is `m[row0, col0]` in a row-major `(m/2)×(n/2)`
                    // buffer. The `mc×nc` block stays inside that buffer
                    // because each tile start and length came from `tiles`.
                    // Column stride is 1, so the block has no aliasing indexes.
                    // `a`, `b`, and `m` are distinct allocations.
                    // `mc`, `kc`, and `nc` are non-zero. `beta` is 0 on the
                    // first `k` tile, so `m` is not read before this store,
                    // and 1 afterwards, which accumulates into the same block.
                    unsafe {
                        matrixmultiply::dgemm_packed(
                            mc, kc, nc, 1.0, a_ptr, b_ptr, beta, c_ptr, rsc, 1,
                        );
                    }
                }
            }
        }
    }
    #[cfg(not(feature = "prepacked-gemm"))]
    {
        pack_operand(
            &mut pool.a,
            a,
            &blocks.a_quads,
            term.a,
            blocks.mh,
            blocks.kh,
        );
        pack_operand(
            &mut pool.b,
            b,
            &blocks.b_quads,
            term.b,
            blocks.kh,
            blocks.nh,
        );
        f64_gemm_into(
            blocks.mh,
            blocks.kh,
            blocks.nh,
            &pool.a,
            &pool.b,
            &mut pool.m,
        );
    }
    for &(block, scale) in term.updates.iter().take(term.update_count) {
        scatter(
            &pool.m,
            scale,
            c,
            blocks.c_quads[block],
            blocks.mh,
            blocks.nh,
        );
    }
}

/// Splits `n` into contiguous chunks of at most `step`.
#[cfg(feature = "prepacked-gemm")]
fn tiles(n: usize, step: usize) -> impl Iterator<Item = (usize, usize)> {
    debug_assert!(step > 0);
    (0..n).step_by(step).map(move |start| {
        let width = step.min(n - start);
        (start, width)
    })
}

/// One microkernel panel: `rows` by `cols`, starting at `(origin_row, origin_col)`.
///
/// `width` is `mr` for A~ and `nr` for B~.
#[cfg(feature = "prepacked-gemm")]
struct Panel {
    origin_row: usize,
    origin_col: usize,
    rows: usize,
    cols: usize,
    width: usize,
}

/// Writes one A~ panel: `A[row, col]` at `panel * cols * mr + col_in_panel * mr + lane`.
#[cfg(feature = "prepacked-gemm")]
fn pack_a_panel(dst: &mut [f64], data: &[f64], quads: &[Quad; 4], pair: Pair, panel: Panel) {
    let Panel {
        origin_row,
        origin_col,
        rows,
        cols,
        width: mr,
    } = panel;
    let panels = rows.div_ceil(mr);
    debug_assert!(dst.len() >= cols * panels * mr);
    let mut p = 0;
    for panel_index in 0..panels {
        let row_base = origin_row + panel_index * mr;
        for col in 0..cols {
            for lane in 0..mr {
                let row = row_base + lane;
                dst[p] = if row < origin_row + rows {
                    factor_at(data, quads, pair, row, origin_col + col)
                } else {
                    0.0
                };
                p += 1;
            }
        }
    }
}

/// Writes one B~ panel: `B[row, col]` at `panel * rows * nr + row_in_panel * nr + lane`.
#[cfg(feature = "prepacked-gemm")]
fn pack_b_panel(dst: &mut [f64], data: &[f64], quads: &[Quad; 4], pair: Pair, panel: Panel) {
    let Panel {
        origin_row,
        origin_col,
        rows: kc,
        cols: nc,
        width: nr,
    } = panel;
    let panels = nc.div_ceil(nr);
    debug_assert!(dst.len() >= kc * panels * nr);
    let mut p = 0;
    for panel_index in 0..panels {
        let col_base = origin_col + panel_index * nr;
        let valid = (origin_col + nc).saturating_sub(col_base).min(nr);
        for row_offset in 0..kc {
            let row = origin_row + row_offset;
            let mut lane = 0;
            while lane + 4 <= valid {
                write4(&mut dst[p..p + 4], data, quads, pair, row, col_base + lane);
                p += 4;
                lane += 4;
            }
            while lane < nr {
                dst[p] = if lane < valid {
                    factor_at(data, quads, pair, row, col_base + lane)
                } else {
                    0.0
                };
                p += 1;
                lane += 1;
            }
        }
    }
}

/// `left ± right` at one quadrant coordinate, or `left` when `pair` is a copy.
#[cfg(feature = "prepacked-gemm")]
fn factor_at(data: &[f64], quads: &[Quad; 4], pair: Pair, row: usize, col: usize) -> f64 {
    let left = at(data, quads[pair.left], row, col);
    match pair.right {
        None => left,
        Some(right) => {
            let right = at(data, quads[right], row, col);
            if pair.subtract {
                left - right
            } else {
                left + right
            }
        }
    }
}

/// Four contiguous columns of one virtual operand.
#[cfg(feature = "prepacked-gemm")]
fn write4(dst: &mut [f64], data: &[f64], quads: &[Quad; 4], pair: Pair, row: usize, col: usize) {
    let left = load4(data, quads[pair.left], row, col);
    let combined = match pair.right {
        None => left,
        Some(right) => {
            let right = load4(data, quads[right], row, col);
            if pair.subtract {
                left - right
            } else {
                left + right
            }
        }
    };
    dst.copy_from_slice(&combined.to_array());
}

#[cfg(feature = "prepacked-gemm")]
fn load4(data: &[f64], quad: Quad, row: usize, col: usize) -> f64x4 {
    let start = quad.origin + row * quad.row_stride + col;
    let lane = &data[start..start + 4];
    f64x4::new([lane[0], lane[1], lane[2], lane[3]])
}

#[cfg(feature = "prepacked-gemm")]
fn at(data: &[f64], quad: Quad, row: usize, col: usize) -> f64 {
    data[quad.origin + row * quad.row_stride + col]
}

/// Writes one full `rows×cols` block of `left` or `left ± right` into `dst`.
#[cfg(any(test, not(feature = "prepacked-gemm")))]
fn pack_operand(
    dst: &mut [f64],
    data: &[f64],
    quads: &[Quad; 4],
    pair: Pair,
    rows: usize,
    cols: usize,
) {
    for row in 0..rows {
        let dst_row = &mut dst[row * cols..(row + 1) * cols];
        let left = segment(data, quads[pair.left], row, cols);
        match pair.right {
            None => dst_row.copy_from_slice(left),
            Some(right) => {
                let right = segment(data, quads[right], row, cols);
                if pair.subtract {
                    sub_rows(dst_row, left, right);
                } else {
                    add_rows(dst_row, left, right);
                }
            }
        }
    }
}

#[cfg(any(test, not(feature = "prepacked-gemm")))]
fn segment(data: &[f64], quad: Quad, row: usize, len: usize) -> &[f64] {
    let start = quad.origin + row * quad.row_stride;
    &data[start..start + len]
}

/// Adds one `rows×cols` product into a quadrant of `C`.
///
/// `src` is row-major with `cols` entries per row. A square passes the same
/// value for `rows` and `cols`.
fn scatter(src: &[f64], scale: f64, c: &mut [f64], quad: Quad, rows: usize, cols: usize) {
    for row in 0..rows {
        let start = quad.origin + row * quad.row_stride;
        let row_src = &src[row * cols..(row + 1) * cols];
        scale_rows(scale, row_src, &mut c[start..start + cols]);
    }
}

#[cfg(any(test, not(feature = "prepacked-gemm")))]
fn add_rows(dst: &mut [f64], left: &[f64], right: &[f64]) {
    debug_assert_eq!(dst.len(), left.len());
    debug_assert_eq!(dst.len(), right.len());
    combine_rows(dst, left, right, false);
}

#[cfg(any(test, not(feature = "prepacked-gemm")))]
fn sub_rows(dst: &mut [f64], left: &[f64], right: &[f64]) {
    debug_assert_eq!(dst.len(), left.len());
    debug_assert_eq!(dst.len(), right.len());
    combine_rows(dst, left, right, true);
}

/// `dst = left + right`, or `dst = left - right` when `subtract` is set.
///
/// Groups of four lanes use [`f64x4`]. The tail is scalar.
#[cfg(any(test, not(feature = "prepacked-gemm")))]
fn combine_rows(dst: &mut [f64], left: &[f64], right: &[f64], subtract: bool) {
    let mut dst_chunks = dst.chunks_exact_mut(4);
    let mut left_chunks = left.chunks_exact(4);
    let mut right_chunks = right.chunks_exact(4);
    for ((slot, lhs), rhs) in dst_chunks
        .by_ref()
        .zip(left_chunks.by_ref())
        .zip(right_chunks.by_ref())
    {
        let lhs_v = f64x4::new([lhs[0], lhs[1], lhs[2], lhs[3]]);
        let rhs_v = f64x4::new([rhs[0], rhs[1], rhs[2], rhs[3]]);
        let combined = if subtract {
            lhs_v - rhs_v
        } else {
            lhs_v + rhs_v
        };
        slot.copy_from_slice(&combined.to_array());
    }
    for ((slot, &lhs), &rhs) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(left_chunks.remainder())
        .zip(right_chunks.remainder())
    {
        *slot = if subtract { lhs - rhs } else { lhs + rhs };
    }
}

/// `dest += scale * src`, four lanes at a time.
fn scale_rows(scale: f64, src: &[f64], dest: &mut [f64]) {
    debug_assert_eq!(src.len(), dest.len());
    let scale_v = f64x4::splat(scale);
    let mut dest_chunks = dest.chunks_exact_mut(4);
    let mut src_chunks = src.chunks_exact(4);
    for (slot, rhs) in dest_chunks.by_ref().zip(src_chunks.by_ref()) {
        let acc = f64x4::new([slot[0], slot[1], slot[2], slot[3]]);
        let term = f64x4::new([rhs[0], rhs[1], rhs[2], rhs[3]]);
        let sum = acc + scale_v * term;
        slot.copy_from_slice(&sum.to_array());
    }
    for (slot, &rhs) in dest_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder())
    {
        *slot += scale * rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::naive_matmul;
    use crate::strassen_matmul;
    use crate::strassen_matmul_parallel;

    fn matrix(rows: usize, cols: usize, values: &[f64]) -> Matrix {
        Matrix::from_vec(rows, cols, values.to_vec()).unwrap()
    }

    fn patterned(dim: usize, salt: i32) -> Matrix {
        Matrix::from_vec(
            dim,
            dim,
            (0..dim * dim)
                .map(|i| (((i as i32) * 3 + salt) % 7 - 3) as f64)
                .collect(),
        )
        .unwrap()
    }

    /// Copying one-or-more-level Strassen. Children call this function, so
    /// the fused dispatcher in `strassen_rec` is not used.
    fn copying_strassen(a: &Matrix, b: &Matrix, leaf: usize) -> Matrix {
        let n = a.shape().0;
        if n <= leaf {
            return strassen_matmul(a, b, n).unwrap();
        }
        let (a11, a12, a21, a22) = a.split_quadrants();
        let (b11, b12, b21, b22) = b.split_quadrants();
        let m1 = copying_strassen(&a11.add(&a22).unwrap(), &b11.add(&b22).unwrap(), leaf);
        let m2 = copying_strassen(&a21.add(&a22).unwrap(), &b11, leaf);
        let m3 = copying_strassen(&a11, &b12.sub(&b22).unwrap(), leaf);
        let m4 = copying_strassen(&a22, &b21.sub(&b11).unwrap(), leaf);
        let m5 = copying_strassen(&a11.add(&a12).unwrap(), &b22, leaf);
        let m6 = copying_strassen(&a21.sub(&a11).unwrap(), &b11.add(&b12).unwrap(), leaf);
        let m7 = copying_strassen(&a12.sub(&a22).unwrap(), &b21.add(&b22).unwrap(), leaf);
        let c11 = m1.add(&m4).unwrap().sub(&m5).unwrap().add(&m7).unwrap();
        let c12 = m3.add(&m5).unwrap();
        let c21 = m2.add(&m4).unwrap();
        let c22 = m1.sub(&m2).unwrap().add(&m3).unwrap().add(&m6).unwrap();
        Matrix::combine_quadrants(&c11, &c12, &c21, &c22).unwrap()
    }

    #[cfg(not(feature = "prepacked-gemm"))]
    #[test]
    fn workspace_is_three_reused_half_matrices() {
        assert_eq!(WORKSPACE_BUFFERS, 3);
        // 8×8 -> h = 4 -> 3×16 elements.
        assert_eq!(workspace_elems(8), 48);
        let half = 512;
        assert_eq!(workspace_elems(1024), 3 * half * half);
        // Copying one level owns 8 quadrants and 7 products at the same time.
        let copying_words = (8 + 7) * half * half;
        assert!(workspace_elems(1024) < copying_words);
    }

    #[cfg(feature = "prepacked-gemm")]
    #[test]
    fn workspace_is_two_panels_and_one_half_matrix() {
        let spec = matrixmultiply::dgemm_packing();
        let half = 512;
        let panels = panel_elems(spec.kc.min(half), spec.mc.min(half), spec.mr)
            + panel_elems(spec.kc.min(half), spec.nc.min(half), spec.nr);
        assert_eq!(workspace_elems(1024), panels + half * half);
        // Two full half-matrices would be the old `a` and `b` buffers.
        assert!(panels < 2 * half * half);
        assert!(spec.align.is_power_of_two());
        assert!(spec.mr > 0 && spec.nr > 0);
    }

    #[cfg(feature = "prepacked-gemm")]
    #[test]
    fn panel_pack_writes_the_quadrant_sum_in_kernel_order() {
        // 4×4, so each quadrant is 2×2. A11 + A22 is [[12, 14], [20, 22]].
        let values: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let n = 4;
        let half = 2;
        let quads = quadrants(n);
        let pair = Pair::add(I11, I22);
        let spec = matrixmultiply::dgemm_packing();
        let mr = spec.mr;
        let a_len = panel_elems(half, half, mr);
        let mut packed_a = vec![0.0; a_len];
        pack_a_panel(
            &mut packed_a,
            &values,
            &quads,
            pair,
            Panel {
                origin_row: 0,
                origin_col: 0,
                rows: half,
                cols: half,
                width: mr,
            },
        );
        let expected = [[12.0, 14.0], [20.0, 22.0]];
        for (row, expected_row) in expected.iter().enumerate() {
            for (col, &expect) in expected_row.iter().enumerate() {
                let index = (row / mr) * half * mr + col * mr + (row % mr);
                assert_eq!(packed_a[index], expect);
            }
        }
        for &lane in packed_a.iter().take(mr).skip(half) {
            assert_eq!(lane, 0.0);
        }

        let nr = spec.nr;
        let b_len = panel_elems(half, half, nr);
        let mut packed_b = vec![0.0; b_len];
        pack_b_panel(
            &mut packed_b,
            &values,
            &quads,
            pair,
            Panel {
                origin_row: 0,
                origin_col: 0,
                rows: half,
                cols: half,
                width: nr,
            },
        );
        for (row, expected_row) in expected.iter().enumerate() {
            for (col, &expect) in expected_row.iter().enumerate() {
                let index = (col / nr) * half * nr + row * nr + (col % nr);
                assert_eq!(packed_b[index], expect);
            }
        }
    }

    #[cfg(feature = "prepacked-gemm")]
    #[test]
    fn short_panels_accumulate_across_k() {
        // Tile edges below the kernel cache sizes, so one product takes more
        // than one `k` panel and the later panels must use `beta = 1`.
        let mut spec = matrixmultiply::dgemm_packing();
        spec.mc = 5;
        spec.kc = 3;
        spec.nc = 3;
        let a = patterned(12, 1);
        let b = patterned(12, 4);
        let got = multiply_with(&a, &b, spec);
        assert_eq!(got, naive_matmul(&a, &b).unwrap());
    }

    #[test]
    fn pack_writes_the_quadrant_sum_without_a_temporary() {
        // 4×4, so each quadrant is 2×2. A11 + A22 is packed in one pass.
        let values: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let n = 4;
        let quads = quadrants(n);
        let mut packed = vec![0.0; 4];
        pack_operand(&mut packed, &values, &quads, Pair::add(I11, I22), 2, 2);
        // A11 = [[1, 2], [5, 6]], A22 = [[11, 12], [15, 16]].
        assert_eq!(packed, vec![12.0, 14.0, 20.0, 22.0]);
    }

    #[test]
    fn one_level_matches_naive_and_copying_strassen() {
        let hand_a = matrix(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let hand_b = matrix(2, 2, &[5.0, 6.0, 7.0, 8.0]);
        let hand = strassen_matmul(&hand_a, &hand_b, 1).unwrap();
        assert_eq!(hand, matrix(2, 2, &[19.0, 22.0, 43.0, 50.0]));
        assert_eq!(hand, naive_matmul(&hand_a, &hand_b).unwrap());
        assert_eq!(hand, copying_strassen(&hand_a, &hand_b, 1));

        // Even sides, one of them not a power of two, plus a deeper tree
        // whose top frame still splits and whose bottom frame fuses.
        let cases = [(6, 3), (8, 4), (12, 6), (32, 16), (64, 32), (32, 4)];
        for (dim, leaf) in cases {
            let a = patterned(dim, 1);
            let b = patterned(dim, 4);
            let naive = naive_matmul(&a, &b).unwrap();
            let copying = copying_strassen(&a, &b, leaf);
            let fused = strassen_matmul(&a, &b, leaf).unwrap();
            assert_eq!(fused, naive, "naive {dim} leaf {leaf}");
            assert_eq!(fused, copying, "copying {dim} leaf {leaf}");
            assert_eq!(
                strassen_matmul_parallel(&a, &b, leaf).unwrap(),
                naive,
                "parallel {dim} leaf {leaf}"
            );
        }
    }

    #[test]
    fn a_deeper_leaf_still_matches_and_a_full_leaf_skips_fusion() {
        let a = patterned(16, 2);
        let b = patterned(16, 5);
        let naive = naive_matmul(&a, &b).unwrap();
        assert_eq!(strassen_matmul(&a, &b, 2).unwrap(), naive);
        assert_eq!(strassen_matmul(&a, &b, 16).unwrap(), naive);
        assert!(fused_if_one_level(&a, &b, 16).unwrap().is_none());
        assert!(fused_if_one_level(&a, &b, 0).unwrap().is_none());
        // Half of 16 is 8, so leaf 8 is one level and leaf 4 still splits.
        assert!(fused_if_one_level(&a, &b, 8).unwrap().is_some());
        assert!(fused_if_one_level(&a, &b, 4).unwrap().is_none());
    }

    #[test]
    fn random_one_level_stays_close_to_the_triple_loop() {
        let dim = 20;
        let leaf = 10;
        let mut state = 0xA5A5_u64;
        let mut fill = || {
            let mut data = Vec::with_capacity(dim * dim);
            for _ in 0..dim * dim {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = ((state >> 16) % 10_000) as f64 / 10_000.0 - 0.5;
                data.push(unit);
            }
            Matrix::from_vec(dim, dim, data).unwrap()
        };
        let a = fill();
        let b = fill();
        let expected = naive_matmul(&a, &b).unwrap();
        let got = strassen_matmul(&a, &b, leaf).unwrap();
        let mut peak = 0.0_f64;
        for index in 0..dim * dim {
            peak = peak.max((got.as_slice()[index] - expected.as_slice()[index]).abs());
        }
        assert!(peak < 1e-9, "peak abs diff {peak}");
        let copying = copying_strassen(&a, &b, leaf);
        let mut copy_peak = 0.0_f64;
        for index in 0..dim * dim {
            copy_peak = copy_peak.max((got.as_slice()[index] - copying.as_slice()[index]).abs());
        }
        assert!(copy_peak < 1e-9, "peak abs diff vs copying {copy_peak}");
    }

    fn rect(rows: usize, cols: usize, salt: i32) -> Matrix {
        Matrix::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| (((i as i32) * 3 + salt) % 7 - 3) as f64)
                .collect(),
        )
        .unwrap()
    }

    fn gap(got: &Matrix, expected: &Matrix) -> f64 {
        crate::norm(&got.sub(expected).unwrap())
    }

    #[test]
    fn rectangular_levels_match_naive_with_a_zero_gap() {
        // (m, k, n, leaf). The first shapes take one fused level, including
        // odd sides that grow by one zero row or column. The rest are
        // awkward and fall back to one GEMM: a short side, a leaf that
        // already covers the product, a leaf smaller than a half, and a
        // side below 8.
        let cases = [
            (8, 12, 10, 6),
            (8, 16, 12, 8),
            (9, 12, 10, 6),
            (8, 9, 16, 8),
            (9, 11, 13, 7),
            (8, 12, 6, 4),
            (8, 12, 16, 16),
            (8, 12, 16, 1),
            (8, 8, 5, 4),
        ];
        for (m, k, n, leaf) in cases {
            let fused = rectangular_uses_fused(m, k, n, leaf);
            let expect_fused = matches!(
                (m, k, n, leaf),
                (8, 12, 10, 6) | (8, 16, 12, 8) | (9, 12, 10, 6) | (8, 9, 16, 8) | (9, 11, 13, 7)
            );
            assert_eq!(fused, expect_fused, "{m}×{k}×{n} leaf {leaf}");
            let a = rect(m, k, 1);
            let b = rect(k, n, 4);
            let expected = naive_matmul(&a, &b).unwrap();
            let got = crate::matmul(&a, &b, leaf).unwrap();
            assert_eq!(got, expected, "naive {m}×{k}×{n} leaf {leaf}");
            assert_eq!(gap(&got, &expected), 0.0);
        }

        // Parallel rectangles stay on the square pad and still match.
        let a = rect(8, 12, 2);
        let b = rect(12, 10, 5);
        let expected = naive_matmul(&a, &b).unwrap();
        assert_eq!(crate::matmul_parallel(&a, &b, 6).unwrap(), expected);

        // The square gate is unchanged: an even square with one level left
        // fuses, and a rectangle never enters that gate.
        let square = rect(6, 6, 1);
        assert!(fused_if_one_level(&square, &square, 3).unwrap().is_some());
        assert!(fused_if_one_level(&a, &b, 6).unwrap().is_none());
    }

    #[test]
    fn rectangular_random_gap_stays_near_zero() {
        let mut state = 0xC3D2_u64;
        let mut fill = |rows: usize, cols: usize| {
            let mut data = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = ((state >> 16) % 10_000) as f64 / 10_000.0 - 0.5;
                data.push(unit);
            }
            Matrix::from_vec(rows, cols, data).unwrap()
        };
        // One even product and one that pads every odd side by one.
        for (m, k, n, leaf) in [(12, 16, 10, 8), (9, 15, 11, 8)] {
            assert!(rectangular_uses_fused(m, k, n, leaf));
            let a = fill(m, k);
            let b = fill(k, n);
            let expected = naive_matmul(&a, &b).unwrap();
            let got = crate::matmul(&a, &b, leaf).unwrap();
            let distance = gap(&got, &expected);
            assert!(distance < 1e-8, "Frobenius gap {distance} for {m}×{k}×{n}");
        }
    }
}
