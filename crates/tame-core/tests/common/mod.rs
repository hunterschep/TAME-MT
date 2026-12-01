//! Slow, simple reference code. It must not call any engine code.
#![allow(dead_code, clippy::unwrap_used)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use proptest::test_runner::Config;
use tame_core::{Best, Exposure, Fingerprint, Gram, Index, Lines, Query, Settings, Side};

pub fn char_grams(line: &str, orders: &[u8]) -> BTreeSet<Vec<char>> {
    let chars: Vec<char> = line.chars().collect();
    let shortest = orders[0] as usize;
    if chars.is_empty() {
        return BTreeSet::new();
    }
    if chars.len() < shortest {
        return BTreeSet::from([chars]);
    }
    orders
        .iter()
        .flat_map(|order| chars.windows(*order as usize).map(<[char]>::to_vec))
        .collect()
}

pub fn pack(gram: &[char]) -> Gram {
    gram.iter()
        .fold(0, |key, c| key * (1 << 21) + u128::from(u32::from(*c)) + 1)
}

pub fn hash(line: &str) -> Fingerprint {
    blake3::hash(line.as_bytes()).as_bytes()[..16]
        .try_into()
        .unwrap()
}

/// Builds one side from lines that are already normalized.
pub fn side(lines: &[String], orders: &[u8]) -> Side {
    let mut postings: BTreeMap<Gram, Vec<u32>> = BTreeMap::new();
    let mut result = Side {
        offsets: vec![0],
        lines: lines.iter().collect::<Lines>(),
        ..Side::default()
    };
    for (row, line) in lines.iter().enumerate() {
        let grams = char_grams(line, orders);
        result.gram_counts.push(grams.len() as u32);
        result.fingerprints.push(hash(line));
        for gram in &grams {
            postings.entry(pack(gram)).or_default().push(row as u32);
        }
    }
    for (gram, rows) in postings {
        result.grams.push(gram);
        result.postings.extend(rows);
        result.offsets.push(result.postings.len() as u64);
    }
    result
}

pub fn index(settings: &Settings, source: &[String], target: Option<&[String]>) -> Index {
    Index {
        settings: settings.clone(),
        source: side(source, &settings.orders),
        target: target.map(|lines| side(lines, &settings.orders)),
    }
}

fn similarity(a: &str, b: &str, orders: &[u8]) -> f64 {
    let (a, b) = (char_grams(a, orders), char_grams(b, orders));
    let shared = a.intersection(&b).count();
    let total = a.union(&b).count();
    if shared == 0 {
        0.0
    } else {
        shared as f64 / total as f64
    }
}

/// Picks the highest score, then exact text, then the lowest row, then the lowest reference.
fn best(candidates: impl Iterator<Item = (f64, bool, u32, u32)>) -> Best {
    candidates
        .filter(|(score, ..)| *score > 0.0)
        .max_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| Reverse((a.2, a.3)).cmp(&Reverse((b.2, b.3))))
        })
        .map_or(
            Best {
                score: 0.0,
                row: None,
                reference: 0,
                exact: false,
            },
            |(score, exact, row, reference)| Best {
                score,
                row: Some(row),
                reference,
                exact,
            },
        )
}

/// Compares the query with every training row.
pub fn expected(
    orders: &[u8],
    source: &[String],
    target: Option<&[String]>,
    query: &Query,
) -> Exposure {
    let rows = 0..source.len();
    let match_source = |row: usize| {
        (
            similarity(&query.source, &source[row], orders),
            !query.source.is_empty() && query.source == source[row],
        )
    };
    let references: Vec<(u32, &String)> = (0..)
        .zip(&query.references)
        .filter(|(_, text)| !text.is_empty())
        .collect();
    let source_best = (!query.source.is_empty()).then(|| {
        best(rows.clone().map(|row| {
            let (score, exact) = match_source(row);
            (score, exact, row as u32, 0)
        }))
    });
    let Some(target) = target.filter(|_| !references.is_empty()) else {
        return Exposure {
            source: source_best,
            target: None,
            pair: None,
        };
    };
    let match_target =
        |row: usize, text: &String| (similarity(text, &target[row], orders), *text == target[row]);
    let target_best = best(rows.clone().flat_map(|row| {
        references.iter().map(move |(reference, text)| {
            let (score, exact) = match_target(row, text);
            (score, exact, row as u32, *reference)
        })
    }));
    let pair_best = source_best.map(|_| {
        best(rows.flat_map(|row| {
            let (source_score, source_exact) = match_source(row);
            references.iter().map(move |(reference, text)| {
                let (target_score, target_exact) = match_target(row, text);
                (
                    source_score.min(target_score),
                    source_exact && target_exact,
                    row as u32,
                    *reference,
                )
            })
        }))
    });
    Exposure {
        source: source_best,
        target: Some(target_best),
        pair: pair_best,
    }
}

pub fn strings(lines: &[&str]) -> Vec<String> {
    lines.iter().map(ToString::to_string).collect()
}

pub fn query(source: &str, references: &[&str]) -> Query {
    Query {
        source: source.to_string(),
        references: strings(references),
    }
}

/// Runs `cases` property cases, unless PROPTEST_CASES asks for a different number.
pub fn cases(cases: u32) -> Config {
    if std::env::var_os("PROPTEST_CASES").is_some() {
        Config::default()
    } else {
        Config::with_cases(cases)
    }
}
