#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use tame_core::format::{MappedIndex, save};
use tame_core::index::build;
use tame_core::query::query_batch;
use tame_core::{Lines, Query, Settings};

/// The bytes of one valid index file, built once per process.
fn base_bytes() -> &'static [u8] {
    static BASE: OnceLock<Vec<u8>> = OnceLock::new();
    BASE.get_or_init(|| {
        let source: Lines = ["abcdef", "", "測試 句子"].into_iter().collect();
        let target: Lines = ["uvwxyz", "é", ""].into_iter().collect();
        let index = build(&Settings::default(), source, Some(target)).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base.tameidx");
        save(&index.view(), &path).unwrap();
        std::fs::read(path).unwrap()
    })
}

fuzz_target!(|data: &[u8]| {
    let base = base_bytes();
    let mut damaged = base.to_vec();
    for chunk in data.chunks_exact(3) {
        let position = u16::from_le_bytes([chunk[0], chunk[1]]) as usize % base.len();
        damaged[position] ^= chunk[2];
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("damaged.tameidx");
    std::fs::write(&path, &damaged).unwrap();
    let Ok(file) = MappedIndex::open(&path) else {
        return;
    };
    let verified = file.verify();
    let view = file.view();
    let queries = [Query {
        source: "abcdef".into(),
        references: vec!["uvwxyz".into(), "é".into()],
    }];
    let rows = view.source.rows();
    if let Ok(results) = query_batch(&view, &queries) {
        for exposure in &results {
            let bests = [exposure.source, exposure.target, exposure.pair];
            for best in bests.into_iter().flatten() {
                assert!(best.score.is_finite() && (0.0..=1.0).contains(&best.score));
                assert!(best.row.is_none_or(|row| (row as usize) < rows));
            }
        }
    }
    let _ = view.source.line(rows);
    if verified.is_ok() {
        let copy = dir.path().join("copy.tameidx");
        save(&view, &copy).unwrap();
        assert_eq!(std::fs::read(copy).unwrap(), base);
    }
});
