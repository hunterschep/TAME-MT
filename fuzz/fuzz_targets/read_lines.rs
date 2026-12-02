#![no_main]

use libfuzzer_sys::fuzz_target;
use tame_core::Error;
use tame_core::io::read_lines;

/// Parses plain text with an independent implementation of the Inputs rules.
fn expected(bytes: &[u8]) -> Result<Vec<String>, ()> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let mut lines = Vec::new();
    let mut rest = bytes;
    while let Some(position) = rest.iter().position(|&byte| byte == b'\n') {
        let line = rest[..position]
            .strip_suffix(b"\r")
            .unwrap_or(&rest[..position]);
        lines.push(std::str::from_utf8(line).map_err(|_| ())?.to_string());
        rest = &rest[position + 1..];
    }
    if !rest.is_empty() {
        lines.push(std::str::from_utf8(rest).map_err(|_| ())?.to_string());
    }
    Ok(lines)
}

fuzz_target!(|data: &[u8]| {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("input.txt"), data).expect("write plain text");
    match (read_lines(&dir.path().join("input.txt")), expected(data)) {
        (Ok(lines), Ok(wanted)) => {
            assert_eq!(lines.iter().map(str::to_string).collect::<Vec<_>>(), wanted);
        }
        (Err(Error::Input(_)), Err(())) => {}
        (actual, wanted) => panic!("plain text mismatch: {actual:?} {wanted:?}"),
    }

    // Arbitrary bytes named `.gz` reach the gzip decoder, which must not panic.
    std::fs::write(dir.path().join("input.gz"), data).expect("write gzip");
    let _ = read_lines(&dir.path().join("input.gz"));
});
