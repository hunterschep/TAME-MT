//! Character n-gram extraction.

use crate::Gram;

/// Replaces `out` with the sorted, unique grams of an already normalized line.
///
/// `orders` must be valid (see `Settings::validate`). Each character takes 21 bits and is
/// stored as its code point plus 1, so grams of different lengths never collide. The
/// first character uses the highest bits: `key = (key << 21) | (code_point + 1)`.
pub fn gram_set(normalized: &str, orders: &[u8], out: &mut Vec<Gram>) {
    todo!("{normalized} {orders:?} {out:?}")
}
