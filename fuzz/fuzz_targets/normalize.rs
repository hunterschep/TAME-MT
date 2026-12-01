#![no_main]

use libfuzzer_sys::fuzz_target;
use tame_core::Settings;
use tame_core::text::normalize;
fuzz_target!(|data: &[u8]| {
    let flags = data.first().copied().unwrap_or(0);
    let text = data.get(1..).unwrap_or_default();
    let Ok(text) = std::str::from_utf8(text) else {
        return;
    };
    let mut settings = Settings::default();
    settings.lowercase = flags & 1 != 0;
    settings.strip_diacritics = flags & 2 != 0;
    settings.normalize_punctuation = flags & 4 != 0;
    let once = normalize(text, &settings);
    assert_eq!(normalize(&once, &settings), once);
    assert_eq!(once.trim_matches(char::is_whitespace), once);
    assert!(!once.contains("  ") && once.chars().all(|ch| !ch.is_whitespace() || ch == ' '));
});
