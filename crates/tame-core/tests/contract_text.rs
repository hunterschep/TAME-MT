#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;

use flate2::Compression;
use flate2::write::GzEncoder;
use tame_core::io::read_lines;
use tame_core::text::{fingerprint, normalize};
use tame_core::{Error, Result, Settings};

fn read(name: &str, bytes: &[u8]) -> Result<Vec<String>> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).unwrap();
    read_lines(&path).map(|lines| lines.iter().map(str::to_string).collect())
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn splits_only_on_line_feeds() {
    assert_eq!(read("a", b"").unwrap(), Vec::<String>::new());
    assert_eq!(read("a", b"\n").unwrap(), [""]);
    assert_eq!(read("a", b"one\ntwo").unwrap(), ["one", "two"]);
    assert_eq!(
        read("a", b"one\r\ntwo\r\n\r\n").unwrap(),
        ["one", "two", ""]
    );
    assert_eq!(
        read("a", b"one\rmore\ntwo\r\r\n").unwrap(),
        ["one\rmore", "two\r"]
    );
    assert_eq!(read("a", b"last\r").unwrap(), ["last\r"]);
    let unusual = "a\u{85}b\u{2028}c\u{b}d\u{c}e\0f";
    assert_eq!(read("a", unusual.as_bytes()).unwrap(), [unusual]);
}

#[test]
fn removes_one_leading_bom() {
    assert_eq!(
        read("a", "\u{feff}one\n\u{feff}two".as_bytes()).unwrap(),
        ["one", "\u{feff}two"]
    );
    assert_eq!(
        read("a", "\u{feff}".as_bytes()).unwrap(),
        Vec::<String>::new()
    );
}

#[test]
fn keeps_the_blank_line_after_a_byte_order_mark() {
    assert_eq!(read("a", b"\xef\xbb\xbf\n").unwrap(), [""]);
    assert_eq!(read("a", b"\xef\xbb\xbf\n\n").unwrap(), ["", ""]);
}

#[test]
fn lines_are_empty_only_without_lines() {
    use tame_core::Lines;

    assert!(Lines::default().is_empty());
    let blank: Lines = [""].into_iter().collect();
    assert_eq!(blank.len(), 1);
    assert!(!blank.is_empty());
}

#[test]
fn reports_a_gzip_path_file_system_error_as_io() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("corpus.gz");
    std::fs::create_dir(&folder).unwrap();
    let error = read_lines(&folder).unwrap_err();
    assert!(
        matches!(&error, Error::Io(_, source) if source.raw_os_error().is_some()),
        "{error}"
    );
    for bytes in [&b"not gzip"[..], &b""[..]] {
        let error = read("bad.gz", bytes).unwrap_err();
        assert!(matches!(&error, Error::Input(_)), "{error}");
    }
}

#[test]
fn reads_gzip_with_several_members() {
    let joined = [gzip("\u{feff}one\ntw".as_bytes()), gzip(b"o\n")].concat();
    assert_eq!(read("a.gz", &joined).unwrap(), ["one", "two"]);
}

#[test]
fn reports_bad_files_clearly() {
    let error = read("bad.txt", b"fine\nalso fine\n\xff\n").unwrap_err();
    assert!(
        matches!(&error, Error::Input(m) if m.contains("bad.txt") && m.contains("line 3")),
        "{error}"
    );
    let full = gzip("some text\n".repeat(2_000).as_bytes());
    for bytes in [
        &full[..full.len() / 2],
        &full[..full.len() - 4],
        b"not gzip",
        b"",
    ] {
        let error = read("bad.gz", bytes).unwrap_err();
        assert!(
            matches!(&error, Error::Input(m) if m.contains("bad.gz") && m.contains("gzip")),
            "{error}"
        );
    }
    let missing = read_lines(std::path::Path::new("/no/such/file.txt")).unwrap_err();
    assert!(matches!(&missing, Error::Io(path, _) if path.contains("file.txt")));
}

fn with(edit: impl Fn(&mut Settings)) -> impl Fn(&str) -> String {
    let mut settings = Settings::default();
    edit(&mut settings);
    move |line| normalize(line, &settings)
}

#[test]
fn normalizes_nfkc_and_whitespace() {
    let run = with(|_| ());
    assert_eq!(run("  a \t\r b\u{a0}\u{3000}\u{2028}c\u{85} "), "a b c");
    assert_eq!(run(" \u{3000}\t "), "");
    assert_eq!(run("ﬁ Ａ① e\u{301} ｶﾞ"), "fi A1 é ガ");
    assert_eq!(
        run("Keep Case, “quotes” – and é"),
        "Keep Case, “quotes” – and é"
    );
    // Information separators are not Unicode White_Space.
    assert_eq!(run("a\u{1f}b"), "a\u{1f}b");
}

#[test]
fn folds_case_fully_and_stays_nfkc() {
    let run = with(|s| s.lowercase = true);
    assert_eq!(run("Straße ΣΑΣ İ ﬀ"), "strasse σασ i\u{307} ff");
    assert_eq!(run("\u{1F0}\u{345}"), run(&run("\u{1F0}\u{345}")));
}

#[test]
fn strips_only_nonspacing_marks() {
    let run = with(|s| s.strip_diacritics = true);
    assert_eq!(run("mañana Việt ё"), "manana Viet е");
    // U+093E is a spacing mark (Mc), so it stays. U+094D is nonspacing (Mn), so it goes.
    assert_eq!(run("का क्"), "का क");
    assert_eq!(run("한국"), "한국");
}

#[test]
fn maps_listed_punctuation_only() {
    let run = with(|s| s.normalize_punctuation = true);
    assert_eq!(run("‘a’ ‚b‛ “c” „d‟"), "'a' 'b' \"c\" \"d\"");
    assert_eq!(run("‐‑‒–—―"), "------");
    assert_eq!(run("«x» …"), "«x» ...");
}

#[test]
fn is_idempotent_with_every_option() {
    for bits in 0..8 {
        let run = with(|s| {
            s.lowercase = bits & 1 != 0;
            s.strip_diacritics = bits & 2 != 0;
            s.normalize_punctuation = bits & 4 != 0;
        });
        for line in [
            "ǰ\u{345} ΐ",
            "ᾳ\u{301}",
            "İI\u{307}",
            "a\u{315}\u{300}",
            "ſ\u{307}",
            "ϓ ﷺ",
            "K Å",
        ] {
            assert_eq!(run(&run(line)), run(line), "{bits} {line:?}");
        }
    }
}

#[test]
fn fingerprints_are_truncated_blake3() {
    assert_eq!(fingerprint("abc"), blake3::hash(b"abc").as_bytes()[..16]);
}
