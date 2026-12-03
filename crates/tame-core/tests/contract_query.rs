#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use common::{expected, index, query, strings};
use proptest::prelude::*;
use tame_core::query::query_batch;
use tame_core::{Error, Exposure, Query, Settings};

fn check(
    orders: &[u8],
    source: &[String],
    target: Option<&[String]>,
    queries: &[Query],
) -> Vec<Exposure> {
    let settings = Settings {
        orders: orders.to_vec(),
        ..Settings::default()
    };
    let index = index(&settings, source, target);
    let actual = query_batch(&index.view(), queries).unwrap();
    let wanted: Vec<Exposure> = queries
        .iter()
        .map(|q| expected(orders, source, target, q))
        .collect();
    assert_eq!(actual, wanted);
    for exposure in &actual {
        if let (Some(s), Some(t), Some(p)) = (exposure.source, exposure.target, exposure.pair) {
            assert!(p.score <= s.score && p.score <= t.score);
            assert!(!p.exact || p.score == 1.0);
        }
    }
    actual
}

#[test]
fn finds_the_pair_behind_one_sided_exact_matches() {
    let (s, t) = ("the cat sat on the mat", "le chat est assis sur le tapis");
    let source = strings(&["unrelated line here", s, s]);
    let target = strings(&[t, "zzzz qqqq wwww", t]);
    let result = check(&[3, 4, 5], &source, Some(&target), &[query(s, &[t])]);
    let pair = result[0].pair.unwrap();
    assert_eq!((pair.row, pair.exact, pair.score), (Some(2), true, 1.0));
}

#[test]
fn finds_the_pair_behind_many_better_one_sided_matches() {
    let mut source = vec!["hello there my friend".to_string(); 300];
    let mut target: Vec<String> = (0..300).map(|i| format!("{i} {i} {i}")).collect();
    source.push("hello there my friends".to_string());
    target.push("bonjour mon ami".to_string());
    let result = check(
        &[3, 4, 5],
        &source,
        Some(&target),
        &[query("hello there my friend", &["bonjour mon amie"])],
    );
    assert_eq!(result[0].pair.unwrap().row, Some(300));
}

#[test]
fn prefers_identical_text_over_an_earlier_row_with_the_same_grams() {
    // Both lines have the grams {aba, bab}, but only row 1 is identical.
    let source = strings(&["abab", "babab"]);
    let result = check(&[3], &source, Some(&source), &[query("babab", &["babab"])]);
    assert_eq!(result[0].source.unwrap().row, Some(1));
    assert_eq!(result[0].pair.unwrap().row, Some(1));
}

#[test]
fn handles_blanks_missing_targets_and_no_overlap() {
    let source = strings(&["", "abcdef", "ab"]);
    let target = strings(&["xyz", "", "uvw"]);
    let queries = [
        query("", &["xyz"]),
        query("abcdef", &["", ""]),
        query("abcdef", &[]),
        query("abcdef", &["", "xyz"]),
        query("qqqq", &["rrrr"]),
        query("ab", &["uvw"]),
    ];
    let result = check(&[3, 4, 5], &source, Some(&target), &queries);
    assert_eq!((result[0].source, result[0].pair), (None, None));
    assert_eq!(result[1].target, None);
    assert_eq!(result[3].target.unwrap().reference, 1);
    assert_eq!(result[4].source.unwrap().row, None);
    check(&[3, 4, 5], &source, None, &queries);
    check(&[1, 6], &[], Some(&[]), &queries);
}

#[test]
fn counts_more_than_u16_shared_grams() {
    let line: String = (0..70_000_u32)
        .filter_map(|i| char::from_u32(0x1_0000 + i))
        .collect();
    let nearby: String = line.chars().skip(1).collect();
    let rows = vec![nearby, line.clone()];
    let settings = Settings {
        orders: vec![1],
        ..Settings::default()
    };
    let index = index(&settings, &rows, Some(&rows));
    let result = query_batch(&index.view(), &[query(&line, &[&line])]).unwrap();
    let pair = result[0].pair.unwrap();
    assert_eq!((pair.row, pair.score, pair.exact), (Some(1), 1.0, true));
}

#[test]
fn corrupt_values_return_format_errors() {
    let lines = strings(&["abcdef", "abcxyz", "abcd"]);
    let good = index(&Settings::default(), &lines, Some(&lines));
    let queries = [query("abcdef", &["abcxyz"])];
    let mut broken = Vec::new();
    for edit in 0..6 {
        let mut bad = good.clone();
        match edit {
            0 => bad.source.postings.fill(u32::MAX),
            1 => bad.source.gram_counts.fill(1),
            2 => bad.source.offsets.fill(u64::MAX),
            3 => drop(bad.source.offsets.pop()),
            4 => bad.source.fingerprints.clear(),
            _ => drop(bad.target.as_mut().unwrap().gram_counts.pop()),
        }
        broken.push(bad);
    }
    for (edit, bad) in broken.iter().enumerate() {
        let result = query_batch(&bad.view(), &queries);
        assert!(
            matches!(result, Err(Error::Format(_))),
            "edit {edit}: {result:?}"
        );
    }
}

#[test]
fn thread_count_does_not_change_results() {
    let source: Vec<String> = (0..3_000)
        .map(|i| format!("row {} of {}", i % 97, i % 13))
        .collect();
    let target: Vec<String> = (0..3_000)
        .map(|i| format!("ligne {} sur {}", i % 89, i % 7))
        .collect();
    let queries: Vec<Query> = (0..60)
        .map(|i| {
            query(
                &format!("row {i} of {}", i % 13),
                &[&format!("ligne {i} sur {}", i % 7), "autre"],
            )
        })
        .collect();
    let index = index(&Settings::default(), &source, Some(&target));
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| query_batch(&index.view(), &queries).unwrap())
    };
    let single = run(1);
    assert_eq!(single, run(4));
    assert_eq!(single, run(14));
    let wanted: Vec<Exposure> = queries
        .iter()
        .map(|q| expected(&[3, 4, 5], &source, Some(&target), q))
        .collect();
    assert_eq!(single, wanted);
}

// A tiny alphabet creates many ties, duplicates, and lines with the same gram sets.
fn rows() -> impl Strategy<Value = Vec<(String, String)>> {
    prop::collection::vec(("[ab ]{0,7}", "[ab測é]{0,7}"), 0..25)
}

proptest! {
    #![proptest_config(common::cases(400))]
    #[test]
    fn matches_brute_force(
        rows in rows(),
        raw in prop::collection::vec(("[ab ]{0,7}", prop::collection::vec("[ab測é]{0,7}", 0..4)), 1..8),
        orders in prop::sample::subsequence(vec![1_u8, 2, 3, 4, 5, 6], 1..=6),
        has_target in any::<bool>(),
    ) {
        let (source, target): (Vec<String>, Vec<String>) = rows.into_iter().unzip();
        let queries: Vec<Query> =
            raw.into_iter().map(|(source, references)| Query { source, references }).collect();
        check(&orders, &source, has_target.then_some(target.as_slice()), &queries);
    }
}

type Edit = (usize, u8, char);

/// Inserts, deletes, substitutes, or truncates per edit, so lines stay near their base.
fn edited(base: &str, edits: &[Edit]) -> String {
    let mut chars: Vec<char> = base.chars().collect();
    for &(at, kind, c) in edits {
        let at = at % (chars.len() + 1);
        match kind % 4 {
            0 => chars.insert(at, c),
            1 if at < chars.len() => drop(chars.remove(at)),
            2 if at < chars.len() => chars[at] = c,
            3 => chars.truncate(at),
            _ => {}
        }
    }
    chars.into_iter().collect()
}

fn line() -> impl Strategy<Value = Line> {
    let edit = (0..60_usize, 0..4_u8, prop::sample::select(vec!['a', 'b']));
    (0..2_usize, prop::collection::vec(edit, 0..3))
}

type Line = (usize, Vec<Edit>);
/// A query source, its references, and optionally a training row to copy.
type RawQuery = (
    Option<Line>,
    Vec<Option<Line>>,
    Option<(prop::sample::Index, prop::sample::Index, bool)>,
);

// Large corpora of near-duplicate lines are the only way to reach the pruned scan and
// its early stop: a scan is pruned when its grams have at least 32 postings per row.
// Queries that copy a training source stop the source scan early and create many ties,
// which sends pair search through its separate path.
proptest! {
    #![proptest_config(common::cases(60))]
    #[test]
    fn matches_brute_force_on_pruned_scans(
        bases in prop::collection::vec("[ab]{14,40}", 2),
        rows in prop::collection::vec((line(), line()), 100..400),
        raw in prop::collection::vec(
            (
                prop::option::weighted(0.9, line()),
                prop::collection::vec(prop::option::weighted(0.9, line()), 1..=3),
                prop::option::weighted(0.5, any::<(prop::sample::Index, prop::sample::Index, bool)>()),
            ),
            2..6,
        ),
        orders in prop::sample::select(vec![
            vec![1_u8, 2, 3, 4, 5, 6],
            vec![2, 3, 4, 5, 6],
            vec![3, 4, 5, 6],
            vec![1, 3, 5],
            vec![4, 5, 6],
            vec![2],
        ]),
        has_target in prop::bool::weighted(0.8),
    ) {
        let build = |(base, edits): &Line| edited(&bases[*base], edits);
        let source: Vec<String> = rows.iter().map(|(s, _)| build(s)).collect();
        let target: Vec<String> = rows.iter().map(|(_, t)| build(t)).collect();
        let text = |l: &Option<Line>| l.as_ref().map(build).unwrap_or_default();
        let query = |(s, refs, copy): &RawQuery| {
            let mut references: Vec<String> = refs.iter().map(text).collect();
            let Some((row, other, same)) = copy else {
                return Query { source: text(s), references };
            };
            let row = row.index(source.len());
            let pick = if *same { row } else { other.index(source.len()) };
            references.insert(0, target[pick].clone());
            Query { source: source[row].clone(), references }
        };
        let queries: Vec<Query> = raw.iter().map(query).collect();
        check(&orders, &source, has_target.then_some(target.as_slice()), &queries);
    }
}
