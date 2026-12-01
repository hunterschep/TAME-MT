#![no_main]

use libfuzzer_sys::fuzz_target;
use tame_core::grams::gram_set;
use tame_core::index::build;
use tame_core::query::query_batch;
use tame_core::{Best, Exposure, Gram, Lines, Query, Settings};

const NONE: Best = Best {
    score: 0.0,
    row: None,
    reference: 0,
    exact: false,
};

fn text(chunk: &[u8]) -> String {
    format!("{:?}", &chunk[..chunk.len().min(6)])
}
fn grams(text: &str, orders: &[u8]) -> Vec<Gram> {
    let mut grams = Vec::new();
    gram_set(text, orders, &mut grams);
    grams
}

fn similarity(left: &[Gram], right: &[Gram]) -> f64 {
    let hits = left.iter().filter(|g| right.binary_search(g).is_ok());
    let shared = hits.count() as f64;
    let total = (left.len() + right.len()) as f64 - shared;
    if shared == 0.0 { 0.0 } else { shared / total }
}

/// Keeps the candidate that ranks highest by score, exact text, row, then reference.
fn consider(best: &mut Best, score: f64, exact: bool, row: u32, reference: u32) {
    let old_row = best.row.unwrap_or(u32::MAX);
    let better = score > best.score
        || (score == best.score
            && score > 0.0
            && (exact > best.exact
                || (exact == best.exact
                    && (row < old_row || (row == old_row && reference < best.reference)))));
    if better {
        *best = Best {
            score,
            row: Some(row),
            reference,
            exact,
        };
    }
}

fn expected(source: &[String], target: &[String], orders: &[u8], q: &Query) -> Exposure {
    let query = grams(&q.source, orders);
    let mut refs: Vec<(u32, &String)> = Vec::new();
    for (reference, text) in q.references.iter().enumerate() {
        if !text.is_empty() {
            refs.push((reference as u32, text));
        }
    }
    let mut source_found = NONE;
    if !q.source.is_empty() {
        for row in 0..source.len() {
            let score = similarity(&query, &grams(&source[row], orders));
            let exact = q.source == source[row];
            consider(&mut source_found, score, exact, row as u32, 0);
        }
    }
    let mut target_found = NONE;
    let mut pair_found = NONE;
    if !refs.is_empty() {
        for row in 0..target.len() {
            let row_grams = grams(&target[row], orders);
            let source_score = similarity(&query, &grams(&source[row], orders));
            let source_exact = q.source == source[row];
            for (r, text) in &refs {
                let score = similarity(&grams(text, orders), &row_grams);
                let exact = text.as_str() == target[row].as_str();
                consider(&mut target_found, score, exact, row as u32, *r);
                let pair_score = source_score.min(score);
                let pair_exact = source_exact && exact;
                consider(&mut pair_found, pair_score, pair_exact, row as u32, *r);
            }
        }
    }
    let has_target = !refs.is_empty();
    let source_exposure = (!q.source.is_empty()).then_some(source_found);
    Exposure {
        source: source_exposure,
        target: has_target.then_some(target_found),
        pair: (source_exposure.is_some() && has_target).then_some(pair_found),
    }
}

fuzz_target!(|data: &[u8]| {
    let settings = Settings::default();
    let mut chunks = data.split(|&byte| byte == 0).skip(1);
    let rows: Vec<String> = chunks.by_ref().take(6).map(text).collect();
    let rows = &rows[..rows.len() / 2 * 2];
    let (source, target) = rows.split_at(rows.len() / 2);
    let queries: Vec<Query> = chunks
        .take(4)
        .map(|chunk| Query {
            source: text(chunk),
            references: target.iter().take(2).cloned().collect(),
        })
        .collect();
    let source_lines: Lines = source.iter().collect();
    let target_lines: Lines = target.iter().collect();
    let index = build(&settings, source_lines, Some(target_lines)).unwrap();
    let actual = query_batch(&index.view(), &queries).unwrap();
    let wanted: Vec<Exposure> = queries
        .iter()
        .map(|q| expected(source, target, &settings.orders, q))
        .collect();
    assert_eq!(actual, wanted);
});
