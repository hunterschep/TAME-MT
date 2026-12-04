#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use std::path::{Path, PathBuf};

use common::{index, strings};
use tame_core::format::{MappedIndex, save};
use tame_core::index::{build, build_to_file};
use tame_core::{Error, Index, Lines, Settings};

fn sample(has_target: bool) -> Index {
    let source = strings(&["abcdef", "", "測試 句子", "abcd"]);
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
fn building_straight_to_a_file_gives_the_same_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let words = |seed: usize| -> Vec<String> {
        (0..4000)
            .map(|row| {
                let mix = (row * 7919 + seed) * 2654435761 % 100_003;
                format!("w{} x{} y{}", mix % 997, mix % 31, row % 10_007)
            })
            .collect()
    };
    let (source, target) = (words(1), words(2));
    let settings = Settings::default();
    let cases = [
        (Vec::new(), None),
        (source.clone(), None),
        (source.clone(), Some(target.clone())),
    ];
    for (source, target) in cases {
        let source: Lines = source.iter().collect();
        let target: Option<Lines> = target.map(|lines| lines.iter().collect());
        let built = build(&settings, source.clone(), target.clone()).unwrap();
        let wanted = saved(&built, dir.path());
        let wanted = std::fs::read(wanted).unwrap();
        let path = dir.path().join("direct.tameidx");
        build_to_file(&settings, source, target, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), wanted);
        MappedIndex::open(&path).unwrap().verify().unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }
    let bad = build_to_file(&settings, Lines::default(), None, &dir.path().join("a/b"));
    assert!(matches!(bad, Err(Error::Io(..))));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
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

/// Writes a file from raw sections, following the documented layout. Unlike `save`, it
/// accepts bad values and gives them valid checksums.
fn write_raw(path: &Path, sides: &[[Vec<u8>; 7]]) {
    let section = |bytes: &Vec<u8>| {
        serde_json::json!({
            "length": bytes.len(),
            "hash": blake3::hash(bytes).to_hex().to_string(),
        })
    };
    let side = |index: usize| {
        sides
            .get(index)
            .map(|side| side.iter().map(section).collect::<Vec<_>>())
    };
    let header = serde_json::json!({
        "unicode_version": tame_core::text::UNICODE_VERSION,
        "settings": Settings::default(),
        "source": side(0),
        "target": side(1),
    })
    .to_string();
    let mut file = b"TAMEIDX\0\x01\0\0\0".to_vec();
    file.extend((header.len() as u32).to_le_bytes());
    file.extend(blake3::hash(header.as_bytes()).as_bytes());
    file.extend(header.as_bytes());
    for bytes in sides.iter().flatten() {
        file.resize(file.len().next_multiple_of(64), 0);
        file.extend(bytes);
    }
    std::fs::write(path, file).unwrap();
}

fn raw(side: &tame_core::Side) -> [Vec<u8>; 7] {
    [
        bytemuck::cast_slice(&side.grams).to_vec(),
        bytemuck::cast_slice(&side.offsets).to_vec(),
        bytemuck::cast_slice(&side.postings).to_vec(),
        bytemuck::cast_slice(&side.gram_counts).to_vec(),
        side.fingerprints.concat(),
        side.lines.text().as_bytes().to_vec(),
        bytemuck::cast_slice(side.lines.ends()).to_vec(),
    ]
}

#[test]
fn follows_the_documented_layout() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("raw.tameidx");
    for has_target in [true, false] {
        let index = sample(has_target);
        let sides: Vec<_> = [Some(&index.source), index.target.as_ref()]
            .into_iter()
            .flatten()
            .map(raw)
            .collect();
        write_raw(&path, &sides);
        read_everything(&path).unwrap();
        let saved = MappedIndex::open(&saved(&index, dir.path())).unwrap();
        let written = MappedIndex::open(&path).unwrap();
        assert_eq!(saved.view().source.postings, written.view().source.postings);
    }
    // Any change to these bytes needs a new format version.
    let bytes = std::fs::read(saved(&sample(true), dir.path())).unwrap();
    let sections = |start: usize| blake3::hash(&bytes[start..]).to_hex().to_string();
    let header_end = 48 + u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut expected = Vec::new();
    for part in raw(&sample(true).source)
        .iter()
        .chain(&raw(sample(true).target.as_ref().unwrap()))
    {
        expected.resize(expected.len().next_multiple_of(64), 0);
        expected.extend(part);
    }
    let first = header_end.next_multiple_of(64);
    assert!(bytes[header_end..first].iter().all(|byte| *byte == 0));
    assert_eq!(
        sections(first),
        blake3::hash(&expected).to_hex().to_string()
    );
}

#[test]
fn keeps_layout_padding_for_every_header_length() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("layout.tameidx");
    let source = strings(&["abcdef", "", "測試 句子", "abcd"]);
    let flags = |orders: Vec<u8>, all: bool| Settings {
        orders,
        lowercase: all,
        strip_diacritics: all,
        normalize_punctuation: all,
    };
    let settings = [
        flags(vec![1], false),
        flags(vec![1], true),
        flags(vec![1, 2], false),
        flags(vec![1, 2], true),
        flags(vec![1, 2, 3, 4], false),
        flags(vec![1, 2, 3, 4], true),
        flags(vec![1, 2, 3, 4, 5, 6], false),
        flags(vec![1, 2, 3, 4, 5, 6], true),
    ];
    let mut residues = std::collections::BTreeSet::new();
    for item in &settings {
        let index = index(item, &source, Some(&source));
        save(&index.view(), &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let header_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let header_end = 48 + header_len;
        let first = header_end.next_multiple_of(64);
        assert!(bytes[header_end..first].iter().all(|byte| *byte == 0));
        let mut parts = raw(&index.source).to_vec();
        parts.extend(raw(index.target.as_ref().unwrap()));
        let mut expected = Vec::new();
        for part in parts {
            expected.resize(expected.len().next_multiple_of(64), 0);
            expected.extend(part);
        }
        assert_eq!(&bytes[first..], expected.as_slice());
        residues.insert(header_len % 64);
    }
    assert_eq!(residues.len(), settings.len());
}

#[test]
fn partial_elements_never_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial.tameidx");
    let good = raw(&sample(false).source);
    for section in [0, 1, 2, 3, 4, 6] {
        let mut bad = good.clone();
        bad[section].push(0);
        write_raw(&path, &[bad]);
        let error = MappedIndex::open(&path).err().unwrap();
        assert!(
            matches!(&error, Error::Format(m) if m.contains("bad length")),
            "section {section}: {error}"
        );
    }
}

#[test]
fn verify_checks_values_that_have_valid_checksums() {
    let edits: [fn(&mut tame_core::Side); 8] = [
        // A repeated gram.
        |side| side.grams[1] = side.grams[0],
        // A gram with no rows.
        |side| {
            side.grams.push(u128::MAX);
            side.offsets.push(side.postings.len() as u64);
        },
        // Rows in the wrong order, then a repeated row. The counts still match.
        |side| swap_first_shared(side, false),
        |side| swap_first_shared(side, true),
        // The first posting belongs to no gram, but the counts match.
        |side| {
            let row = side.postings[0];
            side.postings.insert(0, row);
            side.offsets.iter_mut().for_each(|offset| *offset += 1);
        },
        // A line that ends inside a character.
        |side| {
            let mut ends = side.lines.ends().to_vec();
            ends[2] = ends[1] + 1;
            replace_ends(side, ends);
        },
        // A line that ends before it starts.
        |side| {
            let mut ends = side.lines.ends().to_vec();
            ends[1] = 0;
            replace_ends(side, ends);
        },
        // Text after the last line.
        |side| {
            let mut ends = side.lines.ends().to_vec();
            ends[3] -= 1;
            replace_ends(side, ends);
        },
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.tameidx");
    for (number, edit) in edits.into_iter().enumerate() {
        let mut side = sample(false).source;
        edit(&mut side);
        let mut sections = raw(&side);
        if let Some(ends) = ENDS.take() {
            sections[6] = bytemuck::cast_slice(&ends).to_vec();
        }
        write_raw(&path, &[sections]);
        let file = MappedIndex::open(&path).unwrap();
        let result = file.verify();
        assert!(matches!(result, Err(Error::Format(_))), "edit {number}");
    }

    let mut empty = raw(&index(&Settings::default(), &[], None).source);
    empty[5] = b"text without lines".to_vec();
    write_raw(&path, &[empty]);
    let result = MappedIndex::open(&path).unwrap().verify();
    assert!(matches!(result, Err(Error::Format(_))));
}

thread_local! {
    // `Lines` cannot hold bad ends, so an edit passes them to the writer here.
    static ENDS: std::cell::Cell<Option<Vec<u64>>> = const { std::cell::Cell::new(None) };
}

fn replace_ends(_side: &mut tame_core::Side, ends: Vec<u64>) {
    ENDS.set(Some(ends));
}

/// Finds a gram shared by two rows, then reverses its rows or repeats the first one.
fn swap_first_shared(side: &mut tame_core::Side, repeat: bool) {
    let gram = (0..side.grams.len())
        .find(|gram| side.offsets[gram + 1] - side.offsets[*gram] == 2)
        .unwrap();
    let start = side.offsets[gram] as usize;
    if repeat {
        let (first, second) = (side.postings[start], side.postings[start + 1]);
        side.postings[start + 1] = first;
        side.gram_counts[first as usize] += 1;
        side.gram_counts[second as usize] -= 1;
    } else {
        side.postings.swap(start, start + 1);
    }
}
