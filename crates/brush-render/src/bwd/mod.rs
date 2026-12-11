//! Backward (differentiable) render path.
//!
//! Lives in `brush-render` rather than a separate crate because the
//! `#[backend_extension]`-generated `Dispatch` impl calls the `Autodiff` arm,
//! so `impl SplatOps for Autodiff<..>` must be visible from the crate that
//! defines `SplatOps`.
pub mod burn_glue;
mod kernels;
mod render_bwd;

pub use burn_glue::{SplatOutputDiff, render_splats, render_splats_with_pass};

// Rasterize backward kernel choice: the strip-parallel kernel by default,
// the single-group kernel with `HS_RBWD=legacy` or `set_legacy_rasterize_backward`.
static LEGACY_RBWD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn set_legacy_rasterize_backward(on: bool) {
    LEGACY_RBWD.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn legacy_rasterize_backward() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    LEGACY_RBWD.load(std::sync::atomic::Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("HS_RBWD").is_ok_and(|v| v == "legacy"))
}

// SH second-moment input: ProjectBackwards' per-row mean square by default,
// the old square + reduce + gather with `HS_SHSQ=legacy` / the setter (A/B).
static LEGACY_SHSQ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn set_legacy_coeffs_sq(on: bool) {
    LEGACY_SHSQ.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn legacy_coeffs_sq() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    LEGACY_SHSQ.load(std::sync::atomic::Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("HS_SHSQ").is_ok_and(|v| v == "legacy"))
}
