use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// A character n-gram, packed without collisions. See `grams::gram_set`.
pub type Gram = u128;

/// The first 16 bytes of the BLAKE3 hash of a normalized line.
pub type Fingerprint = [u8; 16];

/// The largest n-gram order that fits in a [`Gram`].
pub const MAX_ORDER: u8 = 6;

/// Settings that change similarity scores.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Sorted, unique n-gram orders from 1 to [`MAX_ORDER`].
    pub orders: Vec<u8>,
    pub lowercase: bool,
    pub strip_diacritics: bool,
    pub normalize_punctuation: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            orders: vec![3, 4, 5],
            lowercase: false,
            strip_diacritics: false,
            normalize_punctuation: false,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        let sorted = self.orders.windows(2).all(|pair| pair[0] < pair[1]);
        let in_range = self
            .orders
            .iter()
            .all(|order| (1..=MAX_ORDER).contains(order));
        if self.orders.is_empty() || !sorted || !in_range {
            return Err(Error::Config(format!(
                "n-gram orders must be unique, increasing values from 1 to {MAX_ORDER}"
            )));
        }
        Ok(())
    }
}

/// Text lines stored in one buffer. Line `i` ends at byte `ends[i]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lines {
    text: String,
    ends: Vec<u64>,
}

impl Lines {
    pub fn push(&mut self, line: &str) {
        self.text.push_str(line);
        self.ends.push(self.text.len() as u64);
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Returns line `index`. Panics if it is out of range, like slice indexing.
    pub fn get(&self, index: usize) -> &str {
        let start = if index == 0 {
            0
        } else {
            self.ends[index - 1] as usize
        };
        &self.text[start..self.ends[index] as usize]
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len()).map(|index| self.get(index))
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn ends(&self) -> &[u64] {
        &self.ends
    }
}

impl<S: AsRef<str>> FromIterator<S> for Lines {
    fn from_iter<I: IntoIterator<Item = S>>(lines: I) -> Self {
        let mut result = Self::default();
        for line in lines {
            result.push(line.as_ref());
        }
        result
    }
}

/// One side (source or target) of an index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Side {
    /// Every distinct gram, in increasing order.
    pub grams: Vec<Gram>,
    /// `postings[offsets[g]..offsets[g + 1]]` holds the rows that contain `grams[g]`.
    /// Always has `grams.len() + 1` items and starts with 0.
    pub offsets: Vec<u64>,
    /// Row numbers, strictly increasing within each gram.
    pub postings: Vec<u32>,
    /// The number of distinct grams in each row. Zero means the row is blank.
    pub gram_counts: Vec<u32>,
    /// The fingerprint of each normalized row.
    pub fingerprints: Vec<Fingerprint>,
    /// The original lines, before normalization.
    pub lines: Lines,
}

/// A training index. When `target` is present, both sides have the same number of rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Index {
    pub settings: Settings,
    pub source: Side,
    pub target: Option<Side>,
}

impl Index {
    pub fn view(&self) -> IndexView<'_> {
        IndexView {
            settings: &self.settings,
            source: SideView::from(&self.source),
            target: self.target.as_ref().map(SideView::from),
        }
    }
}

/// A borrowed [`Side`], from memory or from a mapped file.
///
/// Code that reads a view must not trust its values. A corrupt file can contain any
/// bytes, so bad values must return [`Error::Format`] and must never panic.
#[derive(Clone, Copy, Debug)]
pub struct SideView<'a> {
    pub grams: &'a [Gram],
    pub offsets: &'a [u64],
    pub postings: &'a [u32],
    pub gram_counts: &'a [u32],
    pub fingerprints: &'a [Fingerprint],
    pub text: &'a [u8],
    pub ends: &'a [u64],
}

impl<'a> From<&'a Side> for SideView<'a> {
    fn from(side: &'a Side) -> Self {
        Self {
            grams: &side.grams,
            offsets: &side.offsets,
            postings: &side.postings,
            gram_counts: &side.gram_counts,
            fingerprints: &side.fingerprints,
            text: side.lines.text().as_bytes(),
            ends: side.lines.ends(),
        }
    }
}

impl<'a> SideView<'a> {
    pub fn rows(&self) -> usize {
        self.gram_counts.len()
    }

    /// Returns the original text of a row.
    pub fn line(&self, row: usize) -> Result<&'a str> {
        let start = match row.checked_sub(1) {
            None => Some(&0),
            Some(previous) => self.ends.get(previous),
        };
        start
            .zip(self.ends.get(row))
            .and_then(|(start, end)| self.text.get(*start as usize..*end as usize))
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .ok_or_else(|| Error::Format(format!("index text for row {row} is invalid")))
    }
}

/// A borrowed [`Index`].
#[derive(Clone, Copy, Debug)]
pub struct IndexView<'a> {
    pub settings: &'a Settings,
    pub source: SideView<'a>,
    pub target: Option<SideView<'a>>,
}

/// One test segment. All text must already be normalized.
#[derive(Clone, Debug)]
pub struct Query {
    pub source: String,
    pub references: Vec<String>,
}

/// The best training match for one part of a test segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    /// Jaccard similarity from 0 to 1.
    pub score: f64,
    /// The training row, or `None` when the score is 0.
    pub row: Option<u32>,
    /// The reference that produced the match. Always 0 for source matches and zero scores.
    pub reference: u32,
    /// Whether the normalized text is identical. For pairs, both sides must be.
    pub exact: bool,
}

/// Exposure for one test segment. `None` means undefined, which differs from a score of 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exposure {
    /// `None` when the source is blank.
    pub source: Option<Best>,
    /// `None` when the index has no target side or every reference is blank.
    pub target: Option<Best>,
    /// `None` when either `source` or `target` is `None`.
    pub pair: Option<Best>,
}
