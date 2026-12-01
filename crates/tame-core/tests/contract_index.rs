#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use common::{char_grams, index, pack, strings};
use proptest::prelude::*;
use tame_core::grams::gram_set;
use tame_core::index::build;
use tame_core::{Error, Lines, Settings};

fn settings(orders: &[u8]) -> Settings {
    Settings {
        orders: orders.to_vec(),
        ..Settings::default()
    }
}

fn grams(line: &str, orders: &[u8]) -> Vec<u128> {
    let mut out = vec![99];
    gram_set(line, orders, &mut out);
    out
}

#[test]
fn packs_grams_as_documented() {
    let (a, b, c) = (
        u128::from(b'a') + 1,
        u128::from(b'b') + 1,
        u128::from(b'c') + 1,
    );
    assert_eq!(grams("", &[3]), Vec::<u128>::new());
    assert_eq!(grams("ab", &[3, 4]), vec![(a << 21) | b]);
    assert_eq!(grams("abc", &[3, 4]), vec![(((a << 21) | b) << 21) | c]);
    assert_eq!(grams("aaa", &[1, 2]), vec![a, (a << 21) | a]);
    assert_eq!(grams(&"\u{10FFFF}".repeat(6), &[6]).len(), 1);
    assert_ne!(grams("\0", &[1]), grams("\0\0", &[2]));
}

#[test]
fn keeps_original_lines_and_indexes_normalized_text() {
    let source = strings(&["  Hello   World ", "", "hello"]);
    let built = build(
        &Settings {
            lowercase: true,
            ..settings(&[3])
        },
        source.iter().collect(),
        None,
    )
    .unwrap();
    let normalized = strings(&["hello world", "", "hello"]);
    let wanted = index(&settings(&[3]), &normalized, None);
    assert_eq!(built.source.lines, source.iter().collect::<Lines>());
    assert_eq!(built.source.grams, wanted.source.grams);
    assert_eq!(built.source.postings, wanted.source.postings);
    assert_eq!(built.source.fingerprints, wanted.source.fingerprints);
    assert_eq!(built.source.gram_counts, vec![9, 0, 3]);
}

#[test]
fn rejects_bad_settings_and_misaligned_sides() {
    let lines: Lines = ["a", "b"].into_iter().collect();
    for orders in [&[][..], &[0], &[7], &[3, 3], &[4, 3]] {
        assert!(matches!(
            build(&settings(orders), lines.clone(), None),
            Err(Error::Config(_))
        ));
    }
    let short: Lines = ["a"].into_iter().collect();
    let error = build(&settings(&[3]), lines, Some(short)).unwrap_err();
    assert!(
        matches!(&error, Error::Input(message) if message.contains('2') && message.contains('1'))
    );
}

#[test]
fn thread_count_does_not_change_the_index() {
    let lines: Vec<String> = (0..40_000)
        .map(|i| format!("row {} x{} é{}", i, i % 31, i % 7))
        .collect();
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            build(
                &Settings::default(),
                lines.iter().collect(),
                Some(lines.iter().rev().collect()),
            )
            .unwrap()
        })
    };
    let single = run(1);
    assert!(single == run(4) && single == run(14));
    let reversed: Vec<String> = lines.iter().rev().cloned().collect();
    assert!(single == index(&Settings::default(), &lines, Some(&reversed)));
}

#[test]
fn rows_past_the_u16_limit_keep_their_numbers() {
    // Builders use 16-bit row numbers inside each partition, so cross that limit twice.
    let lines: Vec<String> = (0..140_000).map(|row| format!("{}", row % 7_919)).collect();
    let wanted = index(&settings(&[3]), &lines, None);
    for threads in [1, 2, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let built = pool.install(|| build(&settings(&[3]), lines.iter().collect(), None).unwrap());
        assert!(built == wanted, "{threads} threads");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]
    #[test]
    fn matches_the_reference(
        line in "[ab測\u{10FFFF}]{0,12}",
        rows in prop::collection::vec("[abc測]{0,9}", 0..40),
        orders in prop::sample::subsequence(vec![1_u8, 2, 3, 4, 5, 6], 1..=6),
    ) {
        let mut wanted: Vec<u128> = char_grams(&line, &orders).iter().map(|gram| pack(gram)).collect();
        wanted.sort_unstable();
        prop_assert_eq!(grams(&line, &orders), wanted);
        let built = build(&settings(&orders), rows.iter().collect(), Some(rows.iter().collect())).unwrap();
        prop_assert_eq!(built, index(&settings(&orders), &rows, Some(&rows)));
    }
}
