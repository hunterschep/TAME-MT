use std::fmt;

/// A user-facing error. Messages say what is wrong and, when possible, how to fix it.
#[derive(Debug)]
pub enum Error {
    /// A setting is invalid.
    Config(String),
    /// Corpus text is invalid or misaligned.
    Input(String),
    /// An index file is invalid, corrupt, or from an unsupported version.
    Format(String),
    /// The operating system could not read or write a file.
    Io(String, std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(message) | Self::Input(message) | Self::Format(message) => {
                f.write_str(message)
            }
            Self::Io(path, error) => write!(f, "{path}: {error}"),
        }
    }
}

impl std::error::Error for Error {}
