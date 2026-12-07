//! Aligned storage, Euclidean metrics and numerical primitives. No model dependency;
//! optional BLAS FFI is isolated behind checked adapters.
#![cfg_attr(
    all(
        feature = "simd",
        any(test, not(any(feature = "faer", feature = "openblas")))
    ),
    feature(portable_simd)
)]
pub mod affine;
pub mod buffer;
pub mod exact;
#[cfg(feature = "faer")]
pub mod fisher;
pub mod gemm;
#[cfg(feature = "faer")]
pub mod information;
pub mod interpolation;
#[cfg(feature = "faer")]
pub mod least_squares;
pub mod matrix;
pub mod metric;
pub mod numeric;
pub mod quasi_newton;
pub mod random;

/// Common imports for ordinary Alkat workflows.
///
/// This is a convenience prelude, not a release or stability boundary. The
/// original owning modules remain available. Experimental methods require
/// explicit imports from their documented modules.
pub mod prelude;
