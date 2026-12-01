//! Exact exposure search.

use rayon::prelude::*;

use crate::grams::gram_set;
use crate::text::fingerprint;
use crate::{Best, Error, Exposure, Fingerprint, Gram, IndexView, Query, Result, SideView};

const NO_MATCH: Best = Best {
    score: 0.0,
    row: None,
    reference: 0,
    exact: false,
};

/// Buffers that one worker reuses between queries.
#[derive(Default)]
struct Scratch {
    grams: Vec<Gram>,
    source_counts: Vec<u32>,
    target_counts: Vec<u32>,
}

/// Returns the exposure of each query, in order. Runs on the current Rayon thread pool.
pub fn query_batch(index: &IndexView<'_>, queries: &[Query]) -> Result<Vec<Exposure>> {
    index.settings.validate()?;
    validate_side(&index.source)?;
    if let Some(target) = &index.target {
        validate_side(target)?;
        if target.rows() != index.source.rows() {
            return Err(Error::Format(
                "index sides have different row counts".into(),
            ));
        }
    }
    queries
        .par_iter()
        .map_init(Scratch::default, |scratch, query| {
            search(index, query, scratch)
        })
        .collect()
}

/// Checks every value used as an array index, except row numbers in postings. Those are
/// checked as they are read, because checking them all would slow down small batches.
fn validate_side(side: &SideView<'_>) -> Result<()> {
    let rows = side.rows();
    let valid = u32::try_from(rows).is_ok()
        && side.fingerprints.len() == rows
        && side.offsets.len() == side.grams.len() + 1
        && side.offsets.first() == Some(&0)
        && side.offsets.last() == Some(&(side.postings.len() as u64))
        && side.offsets.is_sorted()
        && side.grams.is_sorted_by(|left, right| left < right);
    if !valid {
        return Err(Error::Format("index arrays are inconsistent".into()));
    }
    Ok(())
}

/// The number of grams one text shares with each row of one side.
struct Scan<'a> {
    side: &'a SideView<'a>,
    grams: usize,
    fingerprint: Fingerprint,
    shared: &'a [u32],
}

impl<'a> Scan<'a> {
    fn new(
        side: &'a SideView<'a>,
        orders: &[u8],
        text: &str,
        grams: &mut Vec<Gram>,
        counts: &'a mut Vec<u32>,
    ) -> Result<Self> {
        gram_set(text, orders, grams);
        counts.clear();
        counts.resize(side.rows(), 0);
        for gram in grams.iter() {
            let Ok(position) = side.grams.binary_search(gram) else {
                continue;
            };
            let start = side.offsets[position] as usize;
            let end = side.offsets[position + 1] as usize;
            for &row in &side.postings[start..end] {
                let Some(count) = counts.get_mut(row as usize) else {
                    return Err(Error::Format(format!(
                        "index row number {row} is out of range"
                    )));
                };
                *count += 1;
            }
        }
        Ok(Self {
            side,
            grams: grams.len(),
            fingerprint: fingerprint(text),
            shared: counts,
        })
    }

    /// Returns the similarity to a row and whether the text is identical.
    fn score(&self, row: usize) -> Result<(f64, bool)> {
        let shared = self.shared[row] as usize;
        if shared == 0 {
            return Ok((0.0, false));
        }
        let row_grams = self.side.gram_counts[row] as usize;
        if shared > row_grams || shared > self.grams {
            return Err(Error::Format(format!(
                "index n-gram count for row {row} is invalid"
            )));
        }
        let score = shared as f64 / (self.grams + row_grams - shared) as f64;
        // Different lines can have the same grams, so a score of 1 is not enough.
        let exact = score == 1.0 && self.side.fingerprints[row] == self.fingerprint;
        Ok((score, exact))
    }
}

fn search(index: &IndexView<'_>, query: &Query, scratch: &mut Scratch) -> Result<Exposure> {
    let orders = &index.settings.orders;
    let Scratch {
        grams,
        source_counts,
        target_counts,
    } = scratch;
    let mut exposure = Exposure::default();

    let mut source = None;
    if !query.source.is_empty() {
        let scan = Scan::new(&index.source, orders, &query.source, grams, source_counts)?;
        let mut best = NO_MATCH;
        for row in 0..index.source.rows() {
            update(&mut best, scan.score(row)?, row, 0);
        }
        exposure.source = Some(best);
        source = Some(scan);
    }

    let Some(target) = &index.target else {
        return Ok(exposure);
    };
    for (reference, text) in (0..).zip(&query.references) {
        if text.is_empty() {
            continue;
        }
        let scan = Scan::new(target, orders, text, grams, target_counts)?;
        let target_best = exposure.target.get_or_insert(NO_MATCH);
        let mut pair = source
            .as_ref()
            .map(|source| (source, exposure.pair.get_or_insert(NO_MATCH)));
        for row in 0..target.rows() {
            let (score, exact) = scan.score(row)?;
            update(target_best, (score, exact), row, reference);
            // A pair score is never above the target score, so most rows need no more work.
            if let Some((source, pair_best)) = &mut pair
                && score > 0.0
                && score >= pair_best.score
            {
                let (source_score, source_exact) = source.score(row)?;
                let candidate = (score.min(source_score), exact && source_exact);
                update(pair_best, candidate, row, reference);
            }
        }
    }
    Ok(exposure)
}

/// Keeps the best candidate: highest score, then exact, then lowest row, then lowest
/// reference. References are visited in order, so a later one must have a lower row.
fn update(best: &mut Best, (score, exact): (f64, bool), row: usize, reference: u32) {
    let row = row as u32;
    let better = score > best.score
        || (score > 0.0 && score == best.score && (exact, best.row) > (best.exact, Some(row)));
    if better {
        *best = Best {
            score,
            row: Some(row),
            reference,
            exact,
        };
    }
}
