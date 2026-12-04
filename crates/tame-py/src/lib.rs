//! Python bindings for tame-core.

use std::path::PathBuf;

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use rayon::prelude::*;
use tame_core::format::{MappedIndex, save};
use tame_core::{Best, Error, Lines, Query, Settings, SideView, index, io, query, text};

/// A match as (score, row, reference, exact).
type Match = (f64, Option<u32>, u32, bool);
type Exposure = (Option<Match>, Option<Match>, Option<Match>);

/// Converts an error to the matching class in `tame_mt.errors`, or to `OSError`.
fn to_python(py: Python<'_>, error: Error) -> PyErr {
    let class = match &error {
        Error::Config(_) => "ConfigError",
        Error::Input(_) => "InputError",
        Error::Format(_) => "FormatError",
        Error::Io(path, source) => {
            // With an error number, Python picks a subclass such as FileNotFoundError.
            // Windows codes go in the winerror slot so Python maps them to errno.
            let Some(code) = source.raw_os_error() else {
                return PyOSError::new_err(error.to_string());
            };
            let text = source.to_string();
            let reason = text.split(" (os error ").next().unwrap_or(&text).to_owned();
            #[cfg(windows)]
            return PyOSError::new_err((code, reason, path.clone(), code));
            #[cfg(not(windows))]
            return PyOSError::new_err((code, reason, path.clone()));
        }
    };
    py.import("tame_mt.errors")
        .and_then(|module| module.getattr(class))
        .and_then(|class| class.call1((error.to_string(),)))
        .map_or_else(|failure| failure, PyErr::from_value)
}

/// Runs work without the GIL, on its own thread pool if `threads` is set.
fn run<T: Send>(
    py: Python<'_>,
    threads: Option<usize>,
    work: impl FnOnce() -> tame_core::Result<T> + Send,
) -> PyResult<T> {
    py.detach(|| match threads {
        None => work(),
        Some(0) => Err(Error::Config("threads must be at least 1".into())),
        Some(count) => rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .map_err(|error| Error::Config(format!("cannot start {count} threads: {error}")))?
            .install(work),
    })
    .map_err(|error| to_python(py, error))
}

fn hash<'a>(lines: impl Iterator<Item = tame_core::Result<&'a str>>) -> tame_core::Result<String> {
    let mut hasher = blake3::Hasher::new();
    for line in lines {
        let line = line?;
        // The length prefix keeps ["ab"] and ["a", "b"] different.
        hasher.update(&(line.len() as u64).to_le_bytes());
        hasher.update(line.as_bytes());
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn hash_side(side: &SideView<'_>) -> tame_core::Result<String> {
    hash((0..side.rows()).map(|row| side.line(row)))
}

fn to_match(best: Best) -> Match {
    (best.score, best.row, best.reference, best.exact)
}

fn to_settings(settings: (Vec<u8>, bool, bool, bool)) -> Settings {
    let (orders, lowercase, strip_diacritics, normalize_punctuation) = settings;
    Settings {
        orders,
        lowercase,
        strip_diacritics,
        normalize_punctuation,
    }
}

enum Storage {
    Memory(Box<tame_core::Index>),
    File(Box<MappedIndex>),
}

#[pyclass(frozen, module = "tame_mt._native")]
struct Index {
    storage: Storage,
}

impl Index {
    fn view(&self) -> tame_core::IndexView<'_> {
        match &self.storage {
            Storage::Memory(index) => index.view(),
            Storage::File(index) => index.view(),
        }
    }
}

#[pymethods]
impl Index {
    /// `settings` is (orders, lowercase, strip_diacritics, normalize_punctuation).
    #[staticmethod]
    #[pyo3(signature = (source, target, settings, threads=None))]
    fn build(
        py: Python<'_>,
        source: Vec<String>,
        target: Option<Vec<String>>,
        settings: (Vec<u8>, bool, bool, bool),
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let settings = to_settings(settings);
        let built = run(py, threads, move || {
            let source: Lines = source.into_iter().collect();
            let target = target.map(|lines| lines.into_iter().collect());
            index::build(&settings, source, target)
        })?;
        Ok(Self {
            storage: Storage::Memory(Box::new(built)),
        })
    }

    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let opened = run(py, None, || MappedIndex::open(&path))?;
        Ok(Self {
            storage: Storage::File(Box::new(opened)),
        })
    }

    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        run(py, None, || save(&self.view(), &path))
    }

    /// Checks every byte of an index file. An index built in memory needs no check.
    fn verify(&self, py: Python<'_>) -> PyResult<()> {
        match &self.storage {
            Storage::Memory(_) => Ok(()),
            Storage::File(index) => run(py, None, || index.verify()),
        }
    }

    #[getter]
    fn rows(&self) -> usize {
        self.view().source.rows()
    }

    #[getter]
    fn has_target(&self) -> bool {
        self.view().target.is_some()
    }

    #[getter]
    fn settings(&self) -> (Vec<u32>, bool, bool, bool) {
        let settings = self.view().settings;
        (
            settings.orders.iter().copied().map(u32::from).collect(),
            settings.lowercase,
            settings.strip_diacritics,
            settings.normalize_punctuation,
        )
    }

    /// Returns hashes of the original source and target lines.
    fn hashes(&self, py: Python<'_>) -> PyResult<(String, Option<String>)> {
        run(py, None, || {
            let view = self.view();
            let target = view.target.as_ref().map(hash_side).transpose()?;
            Ok((hash_side(&view.source)?, target))
        })
    }

    /// Returns original target lines. The result is empty if there is no target side.
    fn target_lines(&self, py: Python<'_>, rows: Vec<u32>) -> PyResult<Vec<String>> {
        let Some(target) = self.view().target else {
            return Ok(Vec::new());
        };
        rows.into_iter()
            .map(|row| target.line(row as usize).map(str::to_string))
            .collect::<tame_core::Result<_>>()
            .map_err(|error| to_python(py, error))
    }

    /// Returns one (source, target, pair) result per segment. `references` holds one
    /// list of references per segment.
    #[pyo3(signature = (sources, references, threads=None))]
    fn search(
        &self,
        py: Python<'_>,
        sources: Vec<String>,
        references: Vec<Vec<String>>,
        threads: Option<usize>,
    ) -> PyResult<Vec<Exposure>> {
        let found = run(py, threads, || {
            let view = self.view();
            if sources.len() != references.len() {
                return Err(Error::Input(format!(
                    "got {} sources but references for {} segments",
                    sources.len(),
                    references.len()
                )));
            }
            let normalize = |line: &String| text::normalize(line, view.settings);
            let queries: Vec<Query> = sources
                .par_iter()
                .zip(&references)
                .map(|(source, references)| Query {
                    source: normalize(source),
                    references: references.iter().map(normalize).collect(),
                })
                .collect();
            query::query_batch(&view, &queries)
        })?;
        Ok(found
            .into_iter()
            .map(|item| {
                (
                    item.source.map(to_match),
                    item.target.map(to_match),
                    item.pair.map(to_match),
                )
            })
            .collect())
    }
}

/// Reads the training files, builds an index, saves it and returns its row count. Only one side is in memory at
/// a time while building, and Python never holds the text.
#[pyfunction]
#[pyo3(signature = (source, target, out, settings, threads=None))]
fn build_file(
    py: Python<'_>,
    source: PathBuf,
    target: Option<PathBuf>,
    out: PathBuf,
    settings: (Vec<u8>, bool, bool, bool),
    threads: Option<usize>,
) -> PyResult<usize> {
    let settings = to_settings(settings);
    run(py, threads, move || {
        let source = io::read_lines(&source)?;
        let rows = source.len();
        let target = target.map(|path| io::read_lines(&path)).transpose()?;
        index::build_to_file(&settings, source, target, &out)?;
        Ok(rows)
    })
}

/// Reads the lines of a text or gzip file.
#[pyfunction]
fn read_lines(py: Python<'_>, path: PathBuf) -> PyResult<Vec<String>> {
    let lines = run(py, None, || io::read_lines(&path))?;
    Ok(lines.iter().map(str::to_string).collect())
}

/// Returns a hash of lines and their boundaries.
#[pyfunction]
fn hash_lines(py: Python<'_>, lines: Vec<String>) -> PyResult<String> {
    run(py, None, || {
        hash(lines.iter().map(|line| Ok(line.as_str())))
    })
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("UNICODE_VERSION", text::UNICODE_VERSION)?;
    module.add_class::<Index>()?;
    module.add_function(wrap_pyfunction!(build_file, module)?)?;
    module.add_function(wrap_pyfunction!(read_lines, module)?)?;
    module.add_function(wrap_pyfunction!(hash_lines, module)?)
}
