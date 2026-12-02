//! Text normalization with one pinned Unicode version.

use std::borrow::Cow;

use icu_casemap::CaseMapperBorrowed;
use icu_normalizer::{ComposingNormalizerBorrowed, DecomposingNormalizerBorrowed};
use icu_properties::props::GeneralCategory;
use icu_properties::{CodePointMapData, CodePointMapDataBorrowed};

use crate::{Fingerprint, Settings};

/// The Unicode version of the pinned ICU4X data.
pub const UNICODE_VERSION: &str = "18.0.0";

/// Normalizes one line. The result is empty if the line is blank.
pub fn normalize(line: &str, settings: &Settings) -> String {
    if line.is_ascii() {
        // ASCII is NFKC-stable and holds none of the mapped punctuation or
        // nonspacing marks, so only case folding can change it.
        return if settings.lowercase {
            collapse_whitespace(&line.to_ascii_lowercase())
        } else {
            collapse_whitespace(line)
        };
    }

    let nfkc = ComposingNormalizerBorrowed::new_nfkc();
    let nfd = DecomposingNormalizerBorrowed::new_nfd();
    let case = CaseMapperBorrowed::new();
    let categories = CodePointMapData::<GeneralCategory>::new();

    let mut text = nfkc.normalize(line);

    if settings.normalize_punctuation
        && let Some(mapped) = map_punctuation(&text)
    {
        text = Cow::Owned(mapped);
    }

    if settings.lowercase {
        text = Cow::Owned(fold_twice(&text, &case, &nfkc));
    }

    if settings.strip_diacritics
        && let Some(stripped) = strip_diacritics(&text, &nfd, &nfkc, categories)
    {
        text = Cow::Owned(stripped);
    }

    collapse_whitespace(&text)
}

/// Applies full case folding and NFKC twice, as step 3 requires.
fn fold_twice(
    text: &str,
    case: &CaseMapperBorrowed<'_>,
    nfkc: &ComposingNormalizerBorrowed<'_>,
) -> String {
    let folded = case.fold_string(text);
    let normalized = nfkc.normalize(&folded);
    let folded = case.fold_string(&normalized);
    nfkc.normalize(&folded).into_owned()
}

/// Removes nonspacing marks, returning `None` when there are none.
///
/// The input is already NFKC, so NFD followed by NFKC is the identity when no
/// mark is removed.
fn strip_diacritics(
    text: &str,
    nfd: &DecomposingNormalizerBorrowed<'_>,
    nfkc: &ComposingNormalizerBorrowed<'_>,
    categories: CodePointMapDataBorrowed<'_, GeneralCategory>,
) -> Option<String> {
    let is_mark = |ch: char| categories.get(ch) == GeneralCategory::NonspacingMark;
    let decomposed = nfd.normalize(text);
    if !decomposed.chars().any(is_mark) {
        return None;
    }
    let stripped: String = decomposed.chars().filter(|ch| !is_mark(*ch)).collect();
    Some(nfkc.normalize(&stripped).into_owned())
}

/// Replaces the punctuation listed in step 2, returning `None` if none occurs.
fn map_punctuation(text: &str) -> Option<String> {
    let listed = |ch: char| {
        matches!(
            ch,
            '\u{2010}'..='\u{2015}' | '\u{2018}'..='\u{201F}'
        )
    };
    if !text.chars().any(listed) {
        return None;
    }
    Some(
        text.chars()
            .map(|ch| match ch {
                '\u{2018}'..='\u{201B}' => '\'',
                '\u{201C}'..='\u{201F}' => '"',
                '\u{2010}'..='\u{2015}' => '-',
                _ => ch,
            })
            .collect(),
    )
}

/// Collapses each run of Unicode whitespace to one space and trims the ends.
fn collapse_whitespace(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut separated = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            separated = !result.is_empty();
        } else {
            if separated {
                result.push(' ');
                separated = false;
            }
            result.push(ch);
        }
    }
    result
}

/// Returns the fingerprint of an already normalized line.
pub fn fingerprint(normalized: &str) -> Fingerprint {
    let mut fingerprint = [0u8; 16];
    fingerprint.copy_from_slice(&blake3::hash(normalized.as_bytes()).as_bytes()[..16]);
    fingerprint
}
