//! Text normalization with one pinned Unicode version.

use crate::{Fingerprint, Settings};

/// The Unicode version of the pinned ICU4X data.
pub const UNICODE_VERSION: &str = "18.0.0";

/// Normalizes one line. The result is empty if the line is blank.
pub fn normalize(line: &str, settings: &Settings) -> String {
    todo!("{line} {settings:?}")
}

/// Returns the fingerprint of an already normalized line.
pub fn fingerprint(normalized: &str) -> Fingerprint {
    todo!("{normalized}")
}
