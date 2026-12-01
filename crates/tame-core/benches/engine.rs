//! Instruction-count benchmark for index building and querying.
//!
//! Results are checked against a stored hash. Set `TAME_BENCH_SMALL=1` for CI.

use std::time::Instant;

use blake3::Hasher;
use tame_core::index::build;
use tame_core::query::query_batch;
use tame_core::{Exposure, Lines, Query, Settings};

const SMALL_HASH: &str = "d4fb29cd71ef81560c73554cc6545f3f63887fb0a31e5f4625e0bd4781889bc1";
const FULL_HASH: &str = "78ac74a1dee321121ab16fd56f77323584fae566b825b7fc99cc2bac092f4c03";

fn digest(exposures: &[Exposure]) -> String {
    let mut hasher = Hasher::new();
    for exposure in exposures {
        for best in [exposure.source, exposure.target, exposure.pair] {
            let mut bytes = [0u8; 19];
            if let Some(best) = best {
                bytes[0] = 1;
                bytes[1..9].copy_from_slice(&best.score.to_bits().to_le_bytes());
                bytes[9] = u8::from(best.row.is_some());
                bytes[10..14].copy_from_slice(&best.row.unwrap_or(0).to_le_bytes());
                bytes[14..18].copy_from_slice(&best.reference.to_le_bytes());
                bytes[18] = u8::from(best.exact);
            }
            hasher.update(&bytes);
        }
    }
    hasher.finalize().to_hex().to_string()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let small = matches!(std::env::var("TAME_BENCH_SMALL"), Ok(value) if value == "1");
    let (rows, count) = if small { (1_000, 25) } else { (20_000, 200) };
    let (mut source, mut target) = (Lines::default(), Lines::default());
    for i in 0..rows {
        source.push(&format!("row {i} words {}", i % 97));
        target.push(&format!("ligne {i} mots {}", i % 89));
    }
    let queries: Vec<Query> = (0..count)
        .map(|number| {
            let row = (number * 13) % rows;
            let source = match number % 3 {
                0 => source.get(row).to_string(),
                1 => format!("{} extra", source.get(row)),
                _ => format!("fresh row {number} words"),
            };
            let reference = match number % 3 {
                0 => target.get(row).to_string(),
                _ => format!("fresh target {number}"),
            };
            Query {
                source,
                references: vec![reference],
            }
        })
        .collect();

    let started = Instant::now();
    let index = build(&Settings::default(), source, Some(target))?;
    let build_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let started = Instant::now();
    let exposures = query_batch(&index.view(), &queries)?;
    let query_ms = started.elapsed().as_secs_f64() * 1_000.0;

    let hash = digest(&exposures);
    let expected = if small { SMALL_HASH } else { FULL_HASH };
    if hash != expected {
        return Err(std::io::Error::other(format!("hash {hash}, expected {expected}")).into());
    }
    println!(
        "{{\"small\":{small},\"rows\":{rows},\"queries\":{count},\
         \"build_ms\":{build_ms:.3},\"query_ms\":{query_ms:.3},\"hash\":\"{hash}\"}}"
    );
    Ok(())
}
