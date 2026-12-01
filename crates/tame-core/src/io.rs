//! Corpus file reading.

use std::path::Path;

use crate::{Lines, Result};

/// Reads a UTF-8 text file, or a gzip file if the name ends in `.gz`.
pub fn read_lines(path: &Path) -> Result<Lines> {
    todo!("{path:?}")
}
