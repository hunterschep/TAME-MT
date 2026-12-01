//! Exact train/test exposure for parallel corpora.
//!
//! `docs/method.md` defines the behavior of every function in this crate.

pub mod format;
pub mod grams;
pub mod index;
pub mod io;
pub mod query;
pub mod text;

mod error;
mod types;

pub use error::{Error, Result};
pub use types::{
    Best, Exposure, Fingerprint, Gram, Index, IndexView, Lines, MAX_ORDER, Query, Settings, Side,
    SideView,
};
