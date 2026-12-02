//! Exact exposure search: shortest posting lists first, with proven bounds.

use rayon::prelude::*;

use crate::grams::gram_set;
use crate::text::fingerprint;
use crate::{Best, Error, Exposure, Fingerprint, Gram, IndexView, Query, Result, SideView};

/// The result before any row has matched.
const NO_MATCH: Best = Best {
    score: 0.0,
    row: None,
    reference: 0,
    exact: false,
};

/// Bounds keep rows this close below the best, so rounding can never prune a tie.
const SLACK: f64 = 1e-12;
/// Rows scored before pruning starts, to give the bounds a best score to beat.
const SEED_ROWS: usize = 8;
/// A scan uses checkpoints only when it visits at least this many postings per row.
const MIN_POSTINGS_PER_ROW: u64 = 32;
/// The first checkpoint covers this fraction of a scan's posting visits.
const FIRST_CHECKPOINT_DIVISOR: u64 = 8;

type PairInput<'s, 'i, 'b> = Option<(&'s mut Scan<'i>, &'b mut Best)>;

type PairSides<'s, 'i, 'b> = ((&'s mut Scan<'i>, &'b Best), (&'s mut Scan<'i>, &'b Best));

/// One side of one query, with the shared-gram counts gathered so far.
struct Scan<'a> {
    /// The index side being searched.
    side: &'a SideView<'a>,
    /// Matched query grams as (posting length, start, end), shortest list first.
    positions: Vec<(u64, usize, usize)>,
    /// How many of `positions` have been applied to every row.
    applied: usize,
    /// Posting entries visited by the applied grams.
    visited: u64,
    /// Posting entries of all matched query grams.
    total: u64,
    /// Largest gram count in `side`, used to bound rows that were never touched.
    max_row_grams: usize,
    /// Distinct grams in the whole query text, including grams the index lacks.
    query_grams: usize,
    /// Shared count per row after `applied` grams, or the exact count once resolved.
    shared: Vec<u32>,
    /// Rows whose exact shared count is in `shared`.
    resolved: Vec<bool>,
    /// Rows resolved with an exact count, in resolution order.
    settled: Vec<u32>,
    /// Fingerprint of the query text, for the exact-match check.
    fingerprint: Fingerprint,
    /// Whether this scan is long enough to use checkpoints.
    planned: bool,
}

impl<'a> Scan<'a> {
    fn new(
        side: &'a SideView<'a>,
        orders: &[u8],
        text: &str,
        grams: &mut Vec<Gram>,
        max_row_grams: usize,
    ) -> Self {
        gram_set(text, orders, grams);
        let mut positions = Vec::with_capacity(grams.len());
        let mut total = 0u64;
        for gram in grams.iter() {
            let Ok(position) = side.grams.binary_search(gram) else {
                continue;
            };
            let range = side.offsets[position] as usize..side.offsets[position + 1] as usize;
            total += range.len() as u64;
            positions.push((range.len() as u64, range.start, range.end));
        }
        positions.sort_unstable();
        let planned = total >= MIN_POSTINGS_PER_ROW * side.rows() as u64;
        Self {
            side,
            positions,
            applied: 0,
            visited: 0,
            total,
            max_row_grams,
            query_grams: grams.len(),
            shared: vec![0; side.rows()],
            resolved: vec![false; side.rows()],
            settled: Vec::new(),
            fingerprint: fingerprint(text),
            planned,
        }
    }

    /// Applies grams, shortest list first, until `limit` postings have been visited.
    /// Rows already resolved are skipped on planned scans, since their count is final.
    fn advance_to(&mut self, limit: u64) -> Result<()> {
        while self.applied < self.positions.len() && self.visited < limit {
            let (length, start, end) = self.positions[self.applied];
            for &row in &self.side.postings[start..end] {
                let row = row as usize;
                let Some(slot) = self.shared.get_mut(row) else {
                    let message = format!("index row number {row} is out of range");
                    return Err(Error::Format(message));
                };
                if self.planned && self.resolved[row] {
                    continue;
                }
                *slot += 1;
            }
            self.visited += length;
            self.applied += 1;
        }
        Ok(())
    }

    /// Rejects a shared count that is impossible for this row, which means a corrupt index.
    fn check(&self, row: usize, shared: u64) -> Result<()> {
        let row_grams = self.side.gram_counts[row] as usize;
        if shared as usize > row_grams || shared as usize > self.query_grams {
            let message = format!("index n-gram count for row {row} is invalid");
            return Err(Error::Format(message));
        }
        Ok(())
    }

    /// Finishes one row's count by binary searching the grams not yet applied.
    fn settle(&mut self, row: usize) -> Result<()> {
        let mut shared = u64::from(self.shared[row]);
        for &(_, start, end) in &self.positions[self.applied..] {
            let postings = &self.side.postings[start..end];
            if postings.binary_search(&(row as u32)).is_ok() {
                shared += 1;
            }
        }
        self.check(row, shared)?;
        self.shared[row] = shared as u32;
        self.resolved[row] = true;
        self.settled.push(row as u32);
        Ok(())
    }

    /// Jaccard score of the query against a row, and whether the text matches exactly.
    fn score_row(&mut self, row: usize) -> Result<(f64, bool)> {
        if !self.resolved[row] && self.applied < self.positions.len() {
            self.settle(row)?;
        }
        let shared = u64::from(self.shared[row]);
        if shared == 0 {
            return Ok((0.0, false));
        }
        self.check(row, shared)?;
        let row_grams = self.side.gram_counts[row] as usize;
        let score = shared as f64 / (self.query_grams + row_grams - shared as usize) as f64;
        // Different lines can have the same grams, so a score of 1 is not enough.
        let exact = score == 1.0 && self.side.fingerprints[row] == self.fingerprint;
        Ok((score, exact))
    }

    /// Whether a row can still reach `ratio`, where `ratio = t / (1 + t)`.
    /// score = n / (q + r - n), so score >= t means n >= ratio * (q + r).
    fn can_reach(&self, row: usize, ratio: f64) -> Result<bool> {
        let row_grams = self.side.gram_counts[row] as usize;
        let shared = self.shared[row] as usize;
        self.check(row, shared as u64)?;
        let n = if self.resolved[row] || self.applied == self.positions.len() {
            shared
        } else {
            // A partly counted row can add at most the unapplied grams, capped by capacity.
            shared + (self.positions.len() - self.applied).min(row_grams - shared)
        };
        Ok(n as f64 >= ratio * ((self.query_grams + row_grams) as f64))
    }
}

/// Returns the exposure of each query, in order. Runs on the current Rayon thread pool.
pub fn query_batch(index: &IndexView<'_>, queries: &[Query]) -> Result<Vec<Exposure>> {
    index.settings.validate()?;
    let source_max = validate_side(&index.source)?;
    let mut target_max = 0;
    if let Some(target) = &index.target {
        target_max = validate_side(target)?;
        if target.rows() != index.source.rows() {
            return Err(Error::Format(
                "index sides have different row counts".into(),
            ));
        }
    }
    let run_query = |grams: &mut Vec<Gram>, query: &Query| {
        search(index, query, grams, [source_max, target_max])
    };
    queries.par_iter().map_init(Vec::new, run_query).collect()
}

/// Checks index array values and returns the largest row n-gram count; posting row
/// numbers are checked as they are read.
fn validate_side(side: &SideView<'_>) -> Result<usize> {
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
    Ok(side.gram_counts.iter().copied().max().unwrap_or(0) as usize)
}

fn search(
    index: &IndexView<'_>,
    query: &Query,
    grams: &mut Vec<Gram>,
    maxes: [usize; 2],
) -> Result<Exposure> {
    let orders = &index.settings.orders;
    let mut exposure = Exposure::default();
    let mut source = None;
    if !query.source.is_empty() {
        let mut scan = Scan::new(&index.source, orders, &query.source, grams, maxes[0]);
        let mut best = NO_MATCH;
        scan_side(&mut scan, &mut best, 0, None)?;
        exposure.source = Some(best);
        source = Some(scan);
    }
    let Some(target) = &index.target else {
        return Ok(exposure);
    };
    // target_best and pair_best accumulate across references, and earlier bests stay
    // valid: a pruned row is strictly below the accumulated best, and update keeps the
    // old result unless the new one is exact or lower, so references keep tie priority.
    for (reference, text) in (0..).zip(&query.references) {
        if text.is_empty() {
            continue;
        }
        let mut scan = Scan::new(target, orders, text, grams, maxes[1]);
        let mut target_best = exposure.target.unwrap_or(NO_MATCH);
        let mut pair_best = exposure.pair.unwrap_or(NO_MATCH);
        // Pair scores can share this pass only when the source counts are complete.
        let pair = source
            .as_mut()
            .filter(|scan| scan.applied > 0 && scan.applied == scan.positions.len())
            .map(|scan| (scan, &mut pair_best));
        let source_complete = pair.is_some();
        let target_stopped = scan_side(&mut scan, &mut target_best, reference, pair)?;
        exposure.target = Some(target_best);
        if let Some(source) = source.as_mut() {
            let pair_handled_inline = source_complete && !target_stopped;
            if !pair_handled_inline && !source.positions.is_empty() && !scan.positions.is_empty() {
                let source_best = exposure.source.unwrap_or(NO_MATCH);
                let sides = ((source, &source_best), (&mut scan, &target_best));
                finish_pair(sides, &mut pair_best, reference)?;
            }
            exposure.pair = Some(pair_best);
        }
    }
    Ok(exposure)
}

fn scan_side(
    scan: &mut Scan<'_>,
    best: &mut Best,
    reference: u32,
    pair: PairInput<'_, '_, '_>,
) -> Result<bool> {
    if scan.planned && advance_checkpoints(scan, best, reference)? {
        return Ok(true);
    }
    scan.advance_to(u64::MAX)?;
    score_complete(scan, best, reference, pair)?;
    Ok(false)
}

/// Counts checkpoint by checkpoint, stopping when no unsettled row can reach the best.
fn advance_checkpoints(scan: &mut Scan<'_>, best: &mut Best, reference: u32) -> Result<bool> {
    let mut limit = (scan.total / FIRST_CHECKPOINT_DIVISOR).max(1);
    while scan.applied < scan.positions.len() {
        scan.advance_to(limit)?;
        if scan.applied < scan.positions.len() && try_stop(scan, best, reference)? {
            return Ok(true);
        }
        limit = limit.saturating_mul(2).min(scan.total);
    }
    Ok(false)
}

/// Scores every row from complete counts, pairing in the same pass when possible.
fn score_complete(
    scan: &mut Scan<'_>,
    best: &mut Best,
    reference: u32,
    mut pair: PairInput<'_, '_, '_>,
) -> Result<()> {
    for row in 0..scan.side.rows() {
        let shared = scan.shared[row];
        if shared == 0 {
            continue;
        }
        let (score, exact) = scan.score_row(row)?;
        update(best, (score, exact), row, reference);
        if let Some((source, pair_best)) = pair.as_mut()
            && score > 0.0
            && score >= pair_best.score
        {
            let (source_score, source_exact) = source.score_row(row)?;
            let min = score.min(source_score);
            update(pair_best, (min, exact && source_exact), row, reference);
        }
    }
    Ok(())
}

/// Whether every row that is not settled is strictly below the best, so the scan can end.
fn try_stop(scan: &mut Scan<'_>, best: &mut Best, reference: u32) -> Result<bool> {
    seed_best(scan, best, reference)?;
    let threshold = best.score - SLACK;
    let ratio = threshold / (1.0 + threshold);
    // A partly counted row may still collect unapplied grams, so it must be scored.
    for row in 0..scan.side.rows() {
        if !scan.resolved[row] && scan.can_reach(row, ratio)? {
            return Ok(false);
        }
    }
    // A row never touched shares none of the applied grams and can collect at most
    // min(remaining, max_row_grams) / query_grams; SLACK makes this test rounding-safe.
    let remaining = scan.positions.len() - scan.applied;
    Ok((remaining.min(scan.max_row_grams) as f64) / (scan.query_grams as f64) < threshold)
}

/// Scores the rows with the most shared grams so far, to give the bounds a best to beat.
fn seed_best(scan: &mut Scan<'_>, best: &mut Best, reference: u32) -> Result<()> {
    if best.score > 0.0 {
        return Ok(());
    }
    let mut seeds: Vec<(u32, u32)> = Vec::new();
    for (row, &count) in scan.shared[..scan.side.rows()].iter().enumerate() {
        if count > 0 && (seeds.len() < SEED_ROWS || count > seeds[SEED_ROWS - 1].0) {
            seeds.push((count, row as u32));
            seeds.sort_unstable_by(|a, b| b.cmp(a));
            seeds.truncate(SEED_ROWS);
        }
    }
    for &(_, row) in &seeds {
        let (score, exact) = scan.score_row(row as usize)?;
        update(best, (score, exact), row as usize, reference);
    }
    Ok(())
}

/// Pair search for the case where it could not share the target pass.
fn finish_pair(sides: PairSides<'_, '_, '_>, pair: &mut Best, reference: u32) -> Result<()> {
    let ((source, source_best), (target, target_best)) = sides;
    // The rows that won either side give pair a lower bound before the rest are checked.
    for row in [source_best.row, target_best.row].into_iter().flatten() {
        evaluate(source, target, pair, row as usize, reference)?;
    }
    // Pair cannot exceed the lower best. At that value only fully scored rows can tie:
    // a stopped scan proved every row it did not settle is strictly below its best.
    let at_maximum = pair.score + SLACK >= source_best.score.min(target_best.score);
    let both_stopped =
        source.applied < source.positions.len() && target.applied < target.positions.len();
    if at_maximum && both_stopped {
        let mut rows: Vec<u32> = source.settled.clone();
        rows.extend_from_slice(&target.settled);
        for row in rows {
            evaluate(source, target, pair, row as usize, reference)?;
        }
        return Ok(());
    }
    source.advance_to(u64::MAX)?;
    target.advance_to(u64::MAX)?;
    for row in 0..target.side.rows() {
        evaluate(source, target, pair, row, reference)?;
    }
    Ok(())
}

/// Scores one row on both sides and updates the pair best.
fn evaluate(
    source: &mut Scan<'_>,
    target: &mut Scan<'_>,
    pair: &mut Best,
    row: usize,
    reference: u32,
) -> Result<()> {
    let (target_score, target_exact) = target.score_row(row)?;
    if target_score <= 0.0 || target_score < pair.score {
        return Ok(());
    }
    let (source_score, source_exact) = source.score_row(row)?;
    let min = target_score.min(source_score);
    update(pair, (min, target_exact && source_exact), row, reference);
    Ok(())
}

/// Keeps the best: highest score, then exact text, then lowest row; references keep ties.
fn update(best: &mut Best, (score, exact): (f64, bool), row: usize, reference: u32) {
    let row = row as u32;
    let better = score > best.score
        || (score > 0.0 && score == best.score && (exact, best.row) > (best.exact, Some(row)));
    if better {
        best.score = score;
        best.row = Some(row);
        best.reference = reference;
        best.exact = exact;
    }
}
