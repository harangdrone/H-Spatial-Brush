#![recursion_limit = "256"]

pub mod checkpoint;
pub mod config;
pub mod eval;
pub mod lod;
pub mod msg;
pub mod prof;
pub mod train;

mod adam_kernel;
mod adam_scaled;
pub use adam_scaled::{set_bf16_moments, set_legacy_adam};
mod multinomial;
mod quat_vec;
mod stats;

mod splat_init;

pub use splat_init::{RandomSplatsConfig, create_random_splats, to_init_splats};
