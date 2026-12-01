//! The `.tameidx` file format.

use std::path::Path;

use crate::{IndexView, Result};

/// Writes an index. The destination is replaced only after a complete write.
pub fn save(index: &IndexView<'_>, path: &Path) -> Result<()> {
    todo!("{} {path:?}", index.source.rows())
}

/// An open index file. Its sections are mapped, not copied.
pub struct MappedIndex {}

impl MappedIndex {
    /// Opens a file and checks everything except section contents that need a full scan.
    pub fn open(path: &Path) -> Result<Self> {
        todo!("{path:?}")
    }

    pub fn view(&self) -> IndexView<'_> {
        todo!()
    }

    /// Checks every checksum and every structural rule.
    pub fn verify(&self) -> Result<()> {
        todo!()
    }
}
