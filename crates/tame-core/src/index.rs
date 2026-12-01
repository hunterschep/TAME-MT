//! Parallel index construction.

use crate::{Index, Lines, Result, Settings};

/// Builds an index. The result does not depend on the number of threads.
pub fn build(settings: &Settings, source: Lines, target: Option<Lines>) -> Result<Index> {
    todo!(
        "{settings:?} {} {:?}",
        source.len(),
        target.map(|lines| lines.len())
    )
}
