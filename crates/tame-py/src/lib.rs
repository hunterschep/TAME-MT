//! Python bindings for tame-core.

use pyo3::prelude::*;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("UNICODE_VERSION", tame_core::text::UNICODE_VERSION)
}
