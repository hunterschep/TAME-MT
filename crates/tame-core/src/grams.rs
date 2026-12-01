//! Character n-gram extraction.

use crate::{Gram, MAX_ORDER};

/// Replaces `out` with the sorted, unique grams of an already normalized line.
///
/// `orders` must be valid (see `Settings::validate`). Each character takes 21 bits and is
/// stored as its code point plus 1, so grams of different lengths never collide. The
/// first character uses the highest bits: `key = (key << 21) | (code_point + 1)`.
pub fn gram_set(normalized: &str, orders: &[u8], out: &mut Vec<Gram>) {
    out.clear();
    let mut length = 0usize;
    // keys[n] holds the packed gram of the last n characters seen.
    let mut keys = [0 as Gram; MAX_ORDER as usize + 1];
    for character in normalized.chars() {
        length += 1;
        let code = u128::from(character as u32) + 1;
        // Descending order keeps the shorter prefixes from the previous character.
        for order in (1..keys.len()).rev() {
            keys[order] = (keys[order - 1] << 21) | code;
        }
        for &order in orders {
            if usize::from(order) <= length {
                out.push(keys[usize::from(order)]);
            }
        }
    }
    // A line shorter than the smallest order is itself the only gram.
    if length > 0 && length < usize::from(orders[0]) {
        out.clear();
        out.push(keys[length]);
    }
    out.sort_unstable();
    out.dedup();
}
