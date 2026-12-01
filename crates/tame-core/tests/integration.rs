#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use common::{expected, index, query, strings};
use tame_core::format::{MappedIndex, save};
use tame_core::index::build;
use tame_core::io::read_lines;
use tame_core::query::query_batch;
use tame_core::{Index, Settings};

const SOURCE: &str = " The  quick\nbrown fox\n\nΣίσυφος  ﬁle\n";
const TARGET: &str = "Le  chat\nassis\n\nsur le tapis\n";

fn sections(index: &Index) -> impl Iterator<Item = Vec<u8>> + '_ {
    [&index.source, index.target.as_ref().unwrap()]
        .into_iter()
        .flat_map(|side| {
            [
                bytemuck::cast_slice(&side.grams).to_vec(),
                bytemuck::cast_slice(&side.offsets).to_vec(),
                bytemuck::cast_slice(&side.postings).to_vec(),
                bytemuck::cast_slice(&side.gram_counts).to_vec(),
                bytemuck::cast_slice(&side.fingerprints).to_vec(),
                side.lines.text().as_bytes().to_vec(),
                bytemuck::cast_slice(side.lines.ends()).to_vec(),
            ]
        })
}

fn find(haystack: &[u8], needle: &[u8]) -> usize {
    let mut windows = haystack.windows(needle.len());
    windows.position(|window| window == needle).unwrap()
}

#[test]
fn full_path_and_damaged_files() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("source.txt"), SOURCE).unwrap();
    std::fs::write(dir.path().join("target.txt"), TARGET).unwrap();
    let source = read_lines(&dir.path().join("source.txt")).unwrap();
    let target = read_lines(&dir.path().join("target.txt")).unwrap();
    let in_memory = build(&Settings::default(), source, Some(target)).unwrap();
    let path = dir.path().join("train.tameidx");
    save(&in_memory.view(), &path).unwrap();
    let file = MappedIndex::open(&path).unwrap();
    file.verify().unwrap();
    let view = file.view();
    let queries = [query("brown fox", &["sur le tapis", ""])];
    let mapped = query_batch(&view, &queries).unwrap();
    assert_eq!(mapped, query_batch(&in_memory.view(), &queries).unwrap());

    let bytes = std::fs::read(&path).unwrap();
    let damaged_path = dir.path().join("damaged.tameidx");
    for section in sections(&in_memory) {
        let start = find(&bytes, &section);
        let mut damaged = bytes.clone();
        damaged[start + section.len() / 2] ^= 0x5a;
        std::fs::write(&damaged_path, &damaged).unwrap();
        let Ok(file) = MappedIndex::open(&damaged_path) else {
            continue;
        };
        let _ = query_batch(&file.view(), &queries);
        assert!(file.verify().is_err(), "section {start}");
    }
}

#[test]
fn exact_pairs_need_one_row_and_blank_rows_never_match() {
    let source = strings(&["", "abcdef", "abcxyz"]);
    let target = strings(&["", "uvwxyz", "abcxyz"]);
    let settings = Settings::default();
    let built = index(&settings, &source, Some(&target));
    let queries = [query("abcdef", &["abcxyz"]), query("zzz", &["qqq"])];
    let actual = query_batch(&built.view(), &queries).unwrap();
    for (exposure, q) in actual.iter().zip(&queries) {
        let wanted = expected(&settings.orders, &source, Some(&target), q);
        assert_eq!(exposure, &wanted);
    }
    assert_eq!(actual[0].pair.unwrap().row, Some(1));
    assert!(!actual[0].pair.unwrap().exact);
    assert_eq!(actual[1].source.unwrap().row, None);
    assert_eq!(actual[1].source.unwrap().reference, 0);
    let found = query_batch(&built.view(), &[query("abd", &[])]).unwrap();
    assert_eq!(found[0].source.unwrap().row, None);
}
