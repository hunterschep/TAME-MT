#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use std::path::{Path, PathBuf};

use common::{index, strings};
use tame_core::format::{MappedIndex, save};
use tame_core::{Error, Index, Settings};

fn sample(has_target: bool) -> Index {
    let source = strings(&["abcdef", "", "測試 句子", "x"]);
    let target = strings(&["uvwxyz", "é", "", "abcdef"]);
    index(&Settings::default(), &source, has_target.then_some(&target))
}

fn saved(index: &Index, dir: &Path) -> PathBuf {
    let path = dir.join("train.tameidx");
    save(&index.view(), &path).unwrap();
    path
}

/// Opens, verifies, and reads every value. Bad files must fail without panicking.
fn read_everything(path: &Path) -> Result<(), Error> {
    let file = MappedIndex::open(path)?;
    let view = file.view();
    for side in [Some(view.source), view.target].into_iter().flatten() {
        for row in 0..side.rows() + 2 {
            let _ = side.line(row);
        }
    }
    file.verify()
}

#[test]
fn round_trips_without_changes() {
    for original in [
        sample(true),
        sample(false),
        index(&Settings::default(), &[], Some(&[])),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let file = MappedIndex::open(&saved(&original, dir.path())).unwrap();
        file.verify().unwrap();
        let view = file.view();
        assert_eq!(view.settings, &original.settings);
        assert_eq!(view.target.is_some(), original.target.is_some());
        let sides = [
            (Some(view.source), Some(&original.source)),
            (view.target, original.target.as_ref()),
        ];
        for (actual, wanted) in sides.into_iter().filter_map(|(a, w)| a.zip(w)) {
            assert_eq!(actual.grams, wanted.grams);
            assert_eq!(actual.offsets, wanted.offsets);
            assert_eq!(actual.postings, wanted.postings);
            assert_eq!(actual.gram_counts, wanted.gram_counts);
            assert_eq!(actual.fingerprints, wanted.fingerprints);
            for (row, line) in wanted.lines.iter().enumerate() {
                assert_eq!(actual.line(row).unwrap(), line);
            }
            assert!(matches!(
                actual.line(wanted.lines.len()),
                Err(Error::Format(_))
            ));
        }
    }
}

#[test]
fn saves_the_same_bytes_and_replaces_files_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let path = saved(&sample(false), dir.path());
    // Windows cannot replace a file while it is mapped.
    let opened = cfg!(unix).then(|| MappedIndex::open(&path).unwrap());
    let first = std::fs::read(saved(&sample(true), dir.path())).unwrap();
    assert_eq!(
        first,
        std::fs::read(saved(&sample(true), dir.path())).unwrap()
    );
    // The earlier mapping still sees the old file.
    if let Some(opened) = opened {
        assert!(opened.view().target.is_none());
        opened.verify().unwrap();
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

    let missing = dir.path().join("no-such-directory/train.tameidx");
    assert!(matches!(
        save(&sample(true).view(), &missing),
        Err(Error::Io(..))
    ));
}

#[test]
fn explains_old_unknown_and_missing_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.tameidx");
    let cases: [(&[u8], &str); 4] = [
        (b"PK\x03\x04rest of zip", "rebuild"),
        (b"", "not a TAME-MT index"),
        (b"hello", "not a TAME-MT index"),
        (&[0; 4096], "not a TAME-MT index"),
    ];
    for (bytes, text) in cases {
        std::fs::write(&path, bytes).unwrap();
        let error = MappedIndex::open(&path).err().unwrap();
        assert!(
            matches!(&error, Error::Format(m) if m.contains(text)),
            "{error}"
        );
    }
    let missing = MappedIndex::open(&dir.path().join("missing"))
        .err()
        .unwrap();
    assert!(matches!(missing, Error::Io(..)));
}

#[test]
fn truncated_files_never_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = saved(&sample(true), dir.path());
    let bytes = std::fs::read(&path).unwrap();
    for length in 0..bytes.len() {
        std::fs::write(&path, &bytes[..length]).unwrap();
        assert!(
            matches!(MappedIndex::open(&path), Err(Error::Format(_))),
            "length {length}"
        );
    }
    std::fs::write(&path, [&bytes[..], &[0]].concat()).unwrap();
    assert!(
        matches!(MappedIndex::open(&path), Err(Error::Format(_))),
        "extra byte"
    );
}

#[test]
fn every_changed_byte_is_detected() {
    let dir = tempfile::tempdir().unwrap();
    let path = saved(&sample(true), dir.path());
    let bytes = std::fs::read(&path).unwrap();
    for position in 0..bytes.len() {
        for mask in [0x01, 0x80, 0xff] {
            let mut bad = bytes.clone();
            bad[position] ^= mask;
            std::fs::write(&path, &bad).unwrap();
            let result = read_everything(&path);
            assert!(
                matches!(result, Err(Error::Format(_))),
                "byte {position}: {result:?}"
            );
        }
    }
}

#[test]
fn verify_finds_bad_structure_even_with_valid_checksums() {
    let edits: [fn(&mut Index); 7] = [
        |i| i.source.grams.swap(0, 1),
        |i| i.source.postings[0] = 1_000,
        |i| i.source.gram_counts[0] += 1,
        |i| i.source.offsets[1] = u64::MAX,
        |i| i.source.offsets[0] = 1,
        |i| i.source.fingerprints.truncate(1),
        |i| i.target = Some(common::side(&strings(&["one row"]), &[3, 4, 5])),
    ];
    for (number, edit) in edits.into_iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let mut bad = sample(true);
        edit(&mut bad);
        let path = dir.path().join("bad.tameidx");
        // `save` may refuse a bad index. If it writes one, reading must fail.
        let result = save(&bad.view(), &path).and_then(|()| read_everything(&path));
        assert!(
            matches!(result, Err(Error::Format(_))),
            "edit {number}: {result:?}"
        );
    }
}
