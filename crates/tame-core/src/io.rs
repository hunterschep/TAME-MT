//! Corpus file reading.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;

use crate::{Error, Lines, Result};

const BUFFER_SIZE: usize = 64 * 1024;
const BOM: &[u8] = b"\xef\xbb\xbf";

/// Reads a UTF-8 text file, or a gzip file if the name ends in `.gz`.
pub fn read_lines(path: &Path) -> Result<Lines> {
    let file = File::open(path).map_err(|error| Error::Io(path.display().to_string(), error))?;
    let gzip = path
        .file_name()
        .is_some_and(|name| name.as_encoded_bytes().ends_with(b".gz"));
    if gzip {
        read_all(MultiGzDecoder::new(file), path, true)
    } else {
        read_all(BufReader::new(file), path, false)
    }
}

/// Reads with a fixed buffer so that the corpus is never held twice.
fn read_all<R: Read>(mut reader: R, path: &Path, gzip: bool) -> Result<Lines> {
    let mut parser = Parser::new(path);
    let mut buffer = [0u8; BUFFER_SIZE];
    let mut carry = Vec::new();
    loop {
        let size = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(size) => size,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(read_error(path, gzip, error)),
        };
        let mut chunk = &buffer[..size];
        if !carry.is_empty() {
            // Finish the line that started in an earlier chunk.
            let Some(newline) = chunk.iter().position(|&byte| byte == b'\n') else {
                carry.extend_from_slice(chunk);
                continue;
            };
            carry.extend_from_slice(&chunk[..newline]);
            parser.push(&carry, true)?;
            carry.clear();
            chunk = &chunk[newline + 1..];
        }
        while let Some(newline) = chunk.iter().position(|&byte| byte == b'\n') {
            parser.push(&chunk[..newline], true)?;
            chunk = &chunk[newline + 1..];
        }
        carry.extend_from_slice(chunk);
    }
    if !carry.is_empty() {
        parser.push(&carry, false)?;
    }
    Ok(parser.lines)
}

fn read_error(path: &Path, gzip: bool, error: std::io::Error) -> Error {
    // A gzip decoder reports bad data without an operating system error. An error
    // number means that the file system failed instead, as when a directory has a
    // name ending in .gz.
    if gzip && error.raw_os_error().is_none() {
        Error::Input(format!(
            "{}: cannot decode gzip data: {error}",
            path.display()
        ))
    } else {
        Error::Io(path.display().to_string(), error)
    }
}

struct Parser<'a> {
    path: &'a Path,
    lines: Lines,
    line_number: u64,
    first: bool,
}

impl<'a> Parser<'a> {
    fn new(path: &'a Path) -> Self {
        Self {
            path,
            lines: Lines::default(),
            line_number: 0,
            first: true,
        }
    }

    fn push(&mut self, mut bytes: &[u8], terminated: bool) -> Result<()> {
        self.line_number += 1;
        if self.first {
            self.first = false;
            if let Some(rest) = bytes.strip_prefix(BOM) {
                bytes = rest;
                // The file held only a byte-order mark, so it has no lines.
                if bytes.is_empty() && !terminated {
                    return Ok(());
                }
            }
        }
        if terminated && let Some(rest) = bytes.strip_suffix(b"\r") {
            bytes = rest;
        }
        let line = std::str::from_utf8(bytes).map_err(|_| {
            Error::Input(format!(
                "{}: line {} is not valid UTF-8",
                self.path.display(),
                self.line_number
            ))
        })?;
        self.lines.push(line);
        Ok(())
    }
}
