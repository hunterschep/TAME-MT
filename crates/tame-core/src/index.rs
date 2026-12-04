//! Parallel index construction.

use std::cmp::Ordering;
use std::path::Path;

use rayon::prelude::*;

use crate::format::{SpillWriter, Spilled, save_spilled};
use crate::grams::gram_set;
use crate::text;
use crate::{Error, Fingerprint, Gram, Index, Lines, Result, Settings, Side};

/// Partitions stay at or below this many rows so a local row number fits in `u16`.
const PARTITION_ROWS: usize = u16::MAX as usize + 1;

/// Ranges per thread. A range is the unit of output, so more of them mean smaller waves.
const RANGES_PER_THREAD: usize = 16;

/// How many pairs a chunk may collect before it is sorted and compressed.
const PAIR_LIMIT: usize = 1 << 18;

/// A sorted gram run over a contiguous range of rows.
struct Run {
    /// The first global row of the partition. Values in `rows` count from here.
    first_row: u32,
    grams: Vec<Gram>,
    /// `rows[starts[g]..starts[g + 1]]` are the local rows containing `grams[g]`.
    starts: Vec<u64>,
    rows: Vec<u16>,
}

/// A gram and the row that contains it. Packed, because `(u128, u16)` would take 32 bytes.
#[repr(C, packed)]
struct Pair {
    gram: Gram,
    row: u16,
}

/// Builds an index. The result does not depend on the number of threads.
pub fn build(settings: &Settings, source: Lines, target: Option<Lines>) -> Result<Index> {
    check_inputs(settings, &source, target.as_ref())?;
    let source = build_side(settings, source)?;
    let target = target
        .map(|lines| build_side(settings, lines))
        .transpose()?;
    Ok(Index {
        settings: settings.clone(),
        source,
        target,
    })
}

/// Builds an index and saves it to `path`. The file is the same as `build` and `save`
/// give, but each side is written to disk as it is merged, which lowers the peak memory.
pub fn build_to_file(
    settings: &Settings,
    source: Lines,
    target: Option<Lines>,
    path: &Path,
) -> Result<()> {
    check_inputs(settings, &source, target.as_ref())?;
    let source = spill_side(settings, source, path)?;
    let target = target
        .map(|lines| spill_side(settings, lines, path))
        .transpose()?;
    save_spilled(settings, &source, target.as_ref(), path)
}

fn spill_side(settings: &Settings, lines: Lines, near: &Path) -> Result<Spilled> {
    let mut writer = SpillWriter::create(near)?;
    let (gram_counts, fingerprints) = merge_side(settings, &lines, &mut writer)?;
    writer.finish(&gram_counts, &fingerprints, &lines)
}

fn check_inputs(settings: &Settings, source: &Lines, target: Option<&Lines>) -> Result<()> {
    settings.validate()?;
    if let Some(target) = target
        && target.len() != source.len()
    {
        return Err(Error::Input(format!(
            "source has {} rows but target has {}",
            source.len(),
            target.len()
        )));
    }
    if source.len() > u32::MAX as usize {
        return Err(Error::Input(format!(
            "corpus has {} rows, but at most {} are supported",
            source.len(),
            u32::MAX
        )));
    }
    Ok(())
}

fn build_side(settings: &Settings, lines: Lines) -> Result<Side> {
    let mut merged = Merged::default();
    let (gram_counts, fingerprints) = merge_side(settings, &lines, &mut merged)?;
    Ok(Side {
        grams: merged.grams,
        offsets: merged.offsets,
        postings: merged.postings,
        gram_counts,
        fingerprints,
        lines,
    })
}

/// Indexes the lines and sends the merged grams to `sink`. Returns the per-row counts
/// and fingerprints.
fn merge_side(
    settings: &Settings,
    lines: &Lines,
    sink: &mut (impl Sink + Send),
) -> Result<(Vec<u32>, Vec<Fingerprint>)> {
    let rows = lines.len();
    let workers = rayon::current_num_threads().max(1);
    // Keep every worker busy with the same number of partitions; a row-local id must
    // still fit in `u16`, so very large corpora need more than one round.
    let rounds = rows.div_ceil(workers * PARTITION_ROWS).max(1);
    let partitions = (workers * rounds).min(rows.max(1));
    let part_rows = rows.div_ceil(partitions);

    let parts: Vec<Partition> = (0..partitions)
        .into_par_iter()
        .map(|part| {
            let first = (part * part_rows).min(rows);
            let end = (first + part_rows).min(rows);
            build_partition(settings, lines, first, end)
        })
        .collect();

    let mut gram_counts = Vec::with_capacity(rows);
    let mut fingerprints = Vec::with_capacity(rows);
    let mut runs = Vec::with_capacity(partitions);
    for (run, counts, prints) in parts {
        runs.push(run);
        gram_counts.extend(counts);
        fingerprints.extend(prints);
    }

    merge_runs(&runs, sink)?;
    Ok((gram_counts, fingerprints))
}

type Partition = (Run, Vec<u32>, Vec<Fingerprint>);

fn build_partition(settings: &Settings, lines: &Lines, first: usize, end: usize) -> Partition {
    let rows = end - first;
    let mut gram_counts = Vec::with_capacity(rows);
    let mut fingerprints = Vec::with_capacity(rows);
    let mut pairs: Vec<Pair> = Vec::new();
    let mut runs: Vec<Run> = Vec::new();
    let mut grams: Vec<Gram> = Vec::new();
    let mut batch_start = 0;

    while batch_start < rows {
        pairs.clear();
        let mut batch_end = batch_start;
        while batch_end < rows && pairs.len() < PAIR_LIMIT {
            let normalized = text::normalize(lines.get(first + batch_end), settings);
            fingerprints.push(text::fingerprint(&normalized));
            gram_set(&normalized, &settings.orders, &mut grams);
            gram_counts.push(grams.len() as u32);
            let row = batch_end as u16;
            pairs.extend(grams.iter().map(|&gram| Pair { gram, row }));
            batch_end += 1;
        }
        pairs.sort_unstable_by_key(|pair| (pair.gram, pair.row));
        runs.push(run_from_pairs(&pairs, first as u32));
        // Merge like a binary counter so that only a few runs exist at any time.
        while let [.., older, newer] = runs.as_slice()
            && older.rows.len() < 2 * newer.rows.len()
        {
            let (Some(newer), Some(older)) = (runs.pop(), runs.pop()) else {
                break;
            };
            runs.push(merge_pair(older, newer));
        }
        batch_start = batch_end;
    }

    let run = runs
        .into_iter()
        .rev()
        .reduce(|newer, older| merge_pair(older, newer))
        .unwrap_or_else(|| run_from_pairs(&[], first as u32));
    (run, gram_counts, fingerprints)
}

fn run_from_pairs(pairs: &[Pair], first_row: u32) -> Run {
    let mut grams = Vec::new();
    let mut starts = vec![0u64];
    let mut rows = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let (gram, row) = (pair.gram, pair.row);
        if grams.last() != Some(&gram) {
            if !grams.is_empty() {
                starts.push(rows.len() as u64);
            }
            grams.push(gram);
        }
        rows.push(row);
    }
    if !grams.is_empty() {
        starts.push(rows.len() as u64);
    }
    Run {
        first_row,
        grams,
        starts,
        rows,
    }
}

fn append_rows(rows: &mut Vec<u16>, run: &Run, index: usize) {
    let start = run.starts[index] as usize;
    let end = run.starts[index + 1] as usize;
    rows.extend_from_slice(&run.rows[start..end]);
}

fn append_gram(
    grams: &mut Vec<Gram>,
    starts: &mut Vec<u64>,
    rows: &mut Vec<u16>,
    run: &Run,
    index: usize,
) {
    grams.push(run.grams[index]);
    append_rows(rows, run, index);
    starts.push(rows.len() as u64);
}

fn merge_pair(left: Run, right: Run) -> Run {
    let mut grams = Vec::with_capacity(left.grams.len() + right.grams.len());
    let mut starts = Vec::with_capacity(left.grams.len() + right.grams.len() + 1);
    starts.push(0);
    let mut rows = Vec::with_capacity(left.rows.len() + right.rows.len());
    let (mut i, mut j) = (0, 0);
    while i < left.grams.len() || j < right.grams.len() {
        let order = match (left.grams.get(i), right.grams.get(j)) {
            (Some(a), Some(b)) => a.cmp(b),
            (Some(_), None) => Ordering::Less,
            _ => Ordering::Greater,
        };
        match order {
            Ordering::Less => {
                append_gram(&mut grams, &mut starts, &mut rows, &left, i);
                i += 1;
            }
            Ordering::Greater => {
                append_gram(&mut grams, &mut starts, &mut rows, &right, j);
                j += 1;
            }
            Ordering::Equal => {
                grams.push(left.grams[i]);
                append_rows(&mut rows, &left, i);
                append_rows(&mut rows, &right, j);
                starts.push(rows.len() as u64);
                i += 1;
                j += 1;
            }
        }
    }
    Run {
        first_row: left.first_row,
        grams,
        starts,
        rows,
    }
}

/// Splits the gram space so ranges can be merged in parallel.
fn cut_ranges(runs: &[Run]) -> Vec<(Gram, Option<Gram>)> {
    let wanted = rayon::current_num_threads().max(1) * RANGES_PER_THREAD;
    let per_run = wanted * 2;
    let mut sample = Vec::new();
    for run in runs {
        let step = run.grams.len().div_ceil(per_run).max(1);
        sample.extend(run.grams.iter().step_by(step).copied());
    }
    sample.sort_unstable();
    sample.dedup();

    let mut cuts = Vec::new();
    if sample.len() >= wanted {
        for index in 1..wanted {
            let cut = sample[index * sample.len() / wanted];
            if cuts.last() != Some(&cut) {
                cuts.push(cut);
            }
        }
    }
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut low = 0;
    for cut in cuts {
        ranges.push((low, Some(cut)));
        low = cut;
    }
    ranges.push((low, None));
    ranges
}

fn range_cursors(runs: &[Run], lo: Gram, hi: Option<Gram>) -> Vec<(usize, usize)> {
    runs.iter()
        .map(|run| {
            let start = run.grams.partition_point(|&gram| gram < lo);
            let end = match hi {
                Some(hi) => run.grams.partition_point(|&gram| gram < hi),
                None => run.grams.len(),
            };
            (start, end)
        })
        .collect()
}

fn next_gram(runs: &[Run], cursors: &[(usize, usize)]) -> Option<Gram> {
    let mut min = None;
    for (index, &(cursor, end)) in cursors.iter().enumerate() {
        if cursor < end {
            let gram = runs[index].grams[cursor];
            if min.is_none_or(|current| gram < current) {
                min = Some(gram);
            }
        }
    }
    min
}

fn count_range(runs: &[Run], lo: Gram, hi: Option<Gram>) -> (usize, u64) {
    let mut cursors = range_cursors(runs, lo, hi);
    let mut distinct = 0;
    let mut postings = 0;
    while let Some(gram) = next_gram(runs, &cursors) {
        distinct += 1;
        for (index, cursor) in cursors.iter_mut().enumerate() {
            if cursor.0 < cursor.1 && runs[index].grams[cursor.0] == gram {
                postings += runs[index].starts[cursor.0 + 1] - runs[index].starts[cursor.0];
                cursor.0 += 1;
            }
        }
    }
    (distinct, postings)
}

fn fill_range(
    runs: &[Run],
    lo: Gram,
    hi: Option<Gram>,
    (grams, offsets, postings): &mut Piece,
    base: u64,
) {
    let mut cursors = range_cursors(runs, lo, hi);
    let mut position = 0;
    let mut next = base;
    while let Some(gram) = next_gram(runs, &cursors) {
        grams[position] = gram;
        offsets[position] = next;
        position += 1;
        for (index, cursor) in cursors.iter_mut().enumerate() {
            if cursor.0 < cursor.1 && runs[index].grams[cursor.0] == gram {
                let start = runs[index].starts[cursor.0] as usize;
                let end = runs[index].starts[cursor.0 + 1] as usize;
                let first_row = runs[index].first_row;
                for &row in &runs[index].rows[start..end] {
                    postings[(next - base) as usize] = first_row + u32::from(row);
                    next += 1;
                }
                cursor.0 += 1;
            }
        }
    }
}

/// Receives the merged grams of one side, in order.
pub(crate) trait Sink {
    /// Called once, before any output, with the final sizes.
    fn begin(&mut self, grams: usize, postings: u64) -> Result<()>;
    /// Takes the next grams, their offsets (counted over the whole side), and postings.
    fn emit(&mut self, grams: &[Gram], offsets: &[u64], postings: &[u32]) -> Result<()>;
}

/// Collects a side in memory.
#[derive(Default)]
struct Merged {
    grams: Vec<Gram>,
    offsets: Vec<u64>,
    postings: Vec<u32>,
}

impl Sink for Merged {
    fn begin(&mut self, grams: usize, postings: u64) -> Result<()> {
        self.grams.reserve_exact(grams);
        self.offsets.reserve_exact(grams + 1);
        self.postings.reserve_exact(postings as usize);
        Ok(())
    }

    fn emit(&mut self, grams: &[Gram], offsets: &[u64], postings: &[u32]) -> Result<()> {
        self.grams.extend_from_slice(grams);
        self.offsets.extend_from_slice(offsets);
        self.postings.extend_from_slice(postings);
        Ok(())
    }
}

type Piece = (Vec<Gram>, Vec<u64>, Vec<u32>);

/// Merges the runs range by range. A wave of ranges is computed while the previous wave
/// goes to the sink, so only a few ranges of output exist at once.
fn merge_runs(runs: &[Run], sink: &mut (impl Sink + Send)) -> Result<()> {
    let total_postings: u64 = runs.iter().map(|run| run.rows.len() as u64).sum();
    let ranges = cut_ranges(runs);
    let counts: Vec<(usize, u64)> = ranges
        .par_iter()
        .map(|&(lo, hi)| count_range(runs, lo, hi))
        .collect();
    let distinct: usize = counts.iter().map(|&(count, _)| count).sum();
    sink.begin(distinct, total_postings)?;

    let wave = rayon::current_num_threads().max(1) * 2;
    let mut base = 0u64;
    let mut ready: Vec<Piece> = Vec::new();
    for (ranges, counts) in ranges.chunks(wave).zip(counts.chunks(wave)) {
        let jobs: Vec<_> = ranges
            .iter()
            .zip(counts)
            .map(|(&(lo, hi), &(count, count_postings))| {
                let job = (lo, hi, count, count_postings as usize, base);
                base += count_postings;
                job
            })
            .collect();
        let (written, made) = rayon::join(
            || emit_all(sink, &ready),
            || {
                jobs.par_iter()
                    .map(|&(lo, hi, count, postings, base)| {
                        let mut piece = (vec![0; count], vec![0; count], vec![0; postings]);
                        fill_range(runs, lo, hi, &mut piece, base);
                        piece
                    })
                    .collect()
            },
        );
        written?;
        ready = made;
    }
    emit_all(sink, &ready)?;
    // Each range writes the start of its grams; only the trailing boundary is left.
    sink.emit(&[], &[total_postings], &[])
}

fn emit_all(sink: &mut impl Sink, pieces: &[Piece]) -> Result<()> {
    pieces
        .iter()
        .try_for_each(|(grams, offsets, postings)| sink.emit(grams, offsets, postings))
}
