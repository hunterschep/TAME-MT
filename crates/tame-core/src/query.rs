//! Exact exposure search.

use crate::{Exposure, IndexView, Query, Result};

/// Returns the exposure of each query, in order. Runs on the current Rayon thread pool.
pub fn query_batch(index: &IndexView<'_>, queries: &[Query]) -> Result<Vec<Exposure>> {
    todo!("{} {}", index.source.rows(), queries.len())
}
