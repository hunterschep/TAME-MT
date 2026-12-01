//! The `.tameidx` file format.
use crate::text::UNICODE_VERSION;
use crate::{Error, Fingerprint, Gram, IndexView, Result, Settings, SideView};
use bytemuck::Pod;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
const MAGIC: &[u8; 8] = b"TAMEIDX\0";
const VERSION: u32 = 1;
const ALIGN: usize = 64;
const MAX_HEADER: usize = 1 << 20;
const PREAMBLE: usize = 48;
#[rustfmt::skip]
const NAMES: [&str; 7] = ["grams", "offsets", "postings", "gram_counts", "fingerprints", "text", "ends"];
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
const ZEROS: [u8; ALIGN] = [0; ALIGN];
#[cfg(target_endian = "big")]
compile_error!("TAME-MT indexes store native values in little-endian order");
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Header {
    unicode_version: String,
    settings: Settings,
    file_length: u64,
    sections: Vec<SectionEntry>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SectionEntry {
    side: String,
    name: String,
    offset: u64,
    length: u64,
    hash: String,
}
type RawSection<'a> = (&'static str, &'static str, &'a [u8]);
struct MappedSide {
    sections: [(Range<usize>, blake3::Hash); 7],
    padding_start: usize,
}
/// An open index file. Its sections are mapped, not copied.
pub struct MappedIndex {
    map: Mmap,
    settings: Settings,
    source: MappedSide,
    target: Option<MappedSide>,
}
macro_rules! ensure {
    ($condition:expr, $($message:tt)*) => {
        if !$condition {
            return Err(Error::Format(format!($($message)*)));
        }
    };
}
fn too_large() -> Error {
    Error::Format("index is too large".into())
}
fn io_err(path: &Path) -> impl Fn(io::Error) -> Error + '_ {
    move |error| Error::Io(path.display().to_string(), error)
}
fn as_usize(value: u64, what: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::Format(format!("{what} is too large")))
}
fn as_u64(value: usize, what: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::Format(format!("{what} is too long")))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(too_large)
}
fn bytes<'a>(map: &'a [u8], range: &Range<usize>) -> &'a [u8] {
    map.get(range.clone()).unwrap_or_default()
}
/// Runs after `open` has checked the range, so the fallback cannot hide a bad file.
fn cast<'a, T: Pod>(map: &'a [u8], range: &Range<usize>) -> &'a [T] {
    bytemuck::try_cast_slice(bytes(map, range)).unwrap_or_default()
}
/// Checks the cast that `view` repeats; `Gram` needs 16-byte alignment, which the
/// 64-byte section starts provide.
fn check_cast<T: Pod>(map: &[u8], range: &Range<usize>) -> Result<()> {
    let bytes = bytes(map, range);
    ensure! { bytes.is_empty() || bytemuck::try_cast_slice::<u8, T>(bytes).is_ok(), "bad section length or alignment" }
    Ok(())
}
impl MappedSide {
    fn view<'a>(&'a self, map: &'a [u8]) -> SideView<'a> {
        SideView {
            grams: cast(map, &self.sections[0].0),
            offsets: cast(map, &self.sections[1].0),
            postings: cast(map, &self.sections[2].0),
            gram_counts: cast(map, &self.sections[3].0),
            fingerprints: cast(map, &self.sections[4].0),
            text: bytes(map, &self.sections[5].0),
            ends: cast(map, &self.sections[6].0),
        }
    }
    fn verify(&self, map: &[u8], side: &str) -> Result<()> {
        let mut cursor = self.padding_start;
        for (index, (range, hash)) in self.sections.iter().enumerate() {
            let name = NAMES[index];
            let gap = map.get(cursor..range.start);
            ensure! { gap.is_some(), "{side} {name} overlaps the previous section" }
            ensure! { gap.is_some_and(|gap| gap.iter().all(|&byte| byte == 0)), "padding before {side} {name} is not zero" }
            ensure! { hash == &blake3::hash(bytes(map, range)), "{side} {name} checksum does not match" }
            cursor = range.end;
        }
        verify_side(&self.view(map), side)
    }
}
fn align_up(value: usize) -> Result<usize> {
    add(value, ALIGN - 1).map(|value| value & !(ALIGN - 1))
}
fn layout(header_len: usize, sections: &[RawSection<'_>]) -> Result<(Vec<u64>, u64)> {
    let mut cursor = align_up(add(PREAMBLE, header_len)?)?;
    let mut offsets = Vec::with_capacity(sections.len());
    let mut end = cursor;
    for (_, _, bytes) in sections {
        offsets.push(as_u64(cursor, "section offset")?);
        end = add(cursor, bytes.len())?;
        cursor = align_up(end)?;
    }
    Ok((offsets, as_u64(end, "file length")?))
}
fn layout_header(
    settings: &Settings,
    raw: &[RawSection<'_>],
    hashes: &[blake3::Hash],
) -> Result<(Vec<u64>, Vec<u8>)> {
    let mut header_len = 0;
    loop {
        let (offsets, file_length) = layout(header_len, raw)?;
        let mut entries = Vec::with_capacity(raw.len());
        for (index, ((side, name, bytes), hash)) in raw.iter().zip(hashes).enumerate() {
            entries.push(SectionEntry {
                side: side.to_string(),
                name: name.to_string(),
                offset: offsets[index],
                length: as_u64(bytes.len(), "section length")?,
                hash: hash.to_hex().to_string(),
            });
        }
        let header = Header {
            unicode_version: UNICODE_VERSION.to_string(),
            settings: settings.clone(),
            file_length,
            sections: entries,
        };
        let bytes = serde_json::to_vec(&header);
        let bytes =
            bytes.map_err(|error| Error::Format(format!("cannot encode header: {error}")))?;
        if bytes.len() == header_len {
            ensure! { bytes.len() <= MAX_HEADER, "index header is larger than 1 MiB" }
            return Ok((offsets, bytes));
        }
        header_len = bytes.len();
    }
}
fn side_sections<'a>(side: &'static str, view: &SideView<'a>) -> [RawSection<'a>; 7] {
    [
        (side, NAMES[0], bytemuck::cast_slice(view.grams)),
        (side, NAMES[1], bytemuck::cast_slice(view.offsets)),
        (side, NAMES[2], bytemuck::cast_slice(view.postings)),
        (side, NAMES[3], bytemuck::cast_slice(view.gram_counts)),
        (side, NAMES[4], bytemuck::cast_slice(view.fingerprints)),
        (side, NAMES[5], view.text),
        (side, NAMES[6], bytemuck::cast_slice(view.ends)),
    ]
}
fn check_lengths(side: &SideView<'_>, name: &str) -> Result<usize> {
    let rows = side.gram_counts.len();
    ensure! { side.grams.len().checked_add(1) == Some(side.offsets.len()), "{name} offsets do not match its grams" }
    ensure! { side.fingerprints.len() == rows && side.ends.len() == rows, "{name} rows disagree" }
    Ok(rows)
}
fn check_side(side: &SideView<'_>, name: &str) -> Result<usize> {
    let rows = check_lengths(side, name)?;
    ensure! { side.offsets.last() == Some(&as_u64(side.postings.len(), name)?), "{name} offsets do not end at its postings" }
    let text = as_u64(side.text.len(), name)?;
    let ends_match = side
        .ends
        .last()
        .map_or(side.text.is_empty(), |&last| last == text);
    ensure! { ends_match, "{name} ends do not match its text" }
    Ok(rows)
}
fn temporary_path(path: &Path) -> Result<PathBuf> {
    let Some(name) = path.file_name() else {
        let error = io::Error::new(io::ErrorKind::InvalidInput, "path does not name a file");
        return Err(Error::Io(path.display().to_string(), error));
    };
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut temp = OsString::from(".");
    temp.push(name);
    temp.push(format!(".tmp.{}.{unique}", std::process::id()));
    Ok(path.with_file_name(temp))
}
fn write_bytes(file: &mut File, bytes: &[u8], path: &str) -> Result<()> {
    file.write_all(bytes)
        .map_err(|error| Error::Io(path.to_string(), error))
}
fn write_file(
    temp: &Path,
    destination: &Path,
    start: &[u8],
    header: &[u8],
    offsets: &[u64],
    sections: &[RawSection<'_>],
) -> Result<()> {
    let path = destination.display().to_string();
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    let mut file = options
        .open(temp)
        .map_err(|error| Error::Io(path.clone(), error))?;
    write_bytes(&mut file, start, &path)?;
    write_bytes(&mut file, header, &path)?;
    let mut cursor = add(PREAMBLE, header.len())?;
    for ((_, _, bytes), &offset) in sections.iter().zip(offsets) {
        let offset = as_usize(offset, "section offset")?;
        let gap = offset.checked_sub(cursor).ok_or_else(too_large)?;
        let zeros = ZEROS.get(..gap).ok_or_else(too_large)?;
        write_bytes(&mut file, zeros, &path)?;
        write_bytes(&mut file, bytes, &path)?;
        cursor = add(offset, bytes.len())?;
    }
    file.flush()
        .map_err(|error| Error::Io(path.clone(), error))?;
    file.sync_all().map_err(|error| Error::Io(path, error))
}
/// Writes an index. The destination is replaced only after a complete write.
pub fn save(index: &IndexView<'_>, path: &Path) -> Result<()> {
    let rows = check_side(&index.source, "source")?;
    if let Some(target) = index.target.as_ref()
        && check_side(target, "target")? != rows
    {
        return Err(Error::Format(
            "index sides have different row counts".into(),
        ));
    }
    let mut raw = side_sections("source", &index.source).to_vec();
    if let Some(target) = index.target.as_ref() {
        raw.extend(side_sections("target", target));
    }
    let hashes: Vec<_> = raw
        .par_iter()
        .map(|(_, _, bytes)| blake3::hash(bytes))
        .collect();
    let (offsets, header) = layout_header(index.settings, &raw, &hashes)?;
    let mut start = MAGIC.to_vec();
    start.extend_from_slice(&VERSION.to_le_bytes());
    start.extend_from_slice(
        &u32::try_from(header.len())
            .map_err(|_| too_large())?
            .to_le_bytes(),
    );
    start.extend_from_slice(blake3::hash(&header).as_bytes());
    let temp = temporary_path(path)?;
    if let Err(error) = write_file(&temp, path, &start, &header, &offsets, &raw) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    std::fs::rename(&temp, path).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        Error::Io(path.display().to_string(), error)
    })
}
fn fill(file: &mut File, buffer: &mut [u8], path: &Path) -> Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(io_err(path)(error)),
        }
    }
    Ok(filled)
}
fn read_full(file: &mut File, buffer: &mut [u8], path: &Path) -> Result<()> {
    file.read_exact(buffer).map_err(|error| match error.kind() {
        io::ErrorKind::UnexpectedEof => Error::Format("index file is truncated".into()),
        _ => io_err(path)(error),
    })
}
#[allow(unsafe_code)]
fn map_file(file: &File) -> io::Result<Mmap> {
    // SAFETY: the mapping is read only. Another process can still change or truncate
    // the file while it is mapped, so a read can return garbage or fault; the file is
    // untrusted and that race cannot be prevented here.
    unsafe { Mmap::map(file) }
}
fn map_side(
    map: &[u8],
    entries: &[SectionEntry],
    side: &str,
    previous_end: &mut usize,
) -> Result<MappedSide> {
    let padding_start = *previous_end;
    let mut sections = Vec::with_capacity(7);
    for (index, entry) in entries.iter().enumerate() {
        ensure! { entry.side == side && NAMES.get(index) == Some(&entry.name.as_str()), "bad section order at {side} {index}" }
        let offset = as_usize(entry.offset, "section offset")?;
        let length = as_usize(entry.length, "section length")?;
        let end = offset.checked_add(length);
        let fits = end
            .is_some_and(|end| end <= map.len() && offset % ALIGN == 0 && offset >= *previous_end);
        ensure! { fits, "{side} {} is misplaced", entry.name }
        let end = end.ok_or_else(too_large)?;
        let range = offset..end;
        match index {
            0 => check_cast::<Gram>(map, &range)?,
            1 | 6 => check_cast::<u64>(map, &range)?,
            2 | 3 => check_cast::<u32>(map, &range)?,
            4 => check_cast::<Fingerprint>(map, &range)?,
            _ => {}
        }
        let hash = blake3::Hash::from_hex(&entry.hash);
        let hash =
            hash.map_err(|_| Error::Format(format!("{side} {} has a bad hash", entry.name)))?;
        *previous_end = end;
        sections.push((range, hash));
    }
    let sections = sections.try_into();
    let sections = sections.map_err(|_| Error::Format("wrong number of sections".into()))?;
    Ok(MappedSide {
        sections,
        padding_start,
    })
}
impl MappedIndex {
    /// Opens a file and checks everything except section contents that need a full scan.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(io_err(path))?;
        let actual_length = file.metadata().map_err(io_err(path))?.len();
        let mut magic = [0u8; MAGIC.len()];
        let filled = fill(&mut file, &mut magic, path)?;
        if filled >= 2 && magic[..2] == *b"PK" {
            return Err(Error::Format(
                "this is a TAME-MT 0.x index; rebuild with `tame-mt index build`".into(),
            ));
        }
        ensure! { filled == MAGIC.len() && &magic == MAGIC, "not a TAME-MT index" }
        let mut raw = [0u8; 4];
        read_full(&mut file, &mut raw, path)?;
        let version = u32::from_le_bytes(raw);
        ensure! { version == VERSION, "unsupported index version {version}; rebuild with `tame-mt index build`" }
        read_full(&mut file, &mut raw, path)?;
        let header_len = as_usize(u64::from(u32::from_le_bytes(raw)), "header length")?;
        ensure! { header_len <= MAX_HEADER, "index header is larger than 1 MiB" }
        let mut header_hash = [0u8; 32];
        read_full(&mut file, &mut header_hash, path)?;
        let header_end = add(PREAMBLE, header_len)?;
        ensure! { as_u64(header_end, "header")? <= actual_length, "index file is truncated" }
        let mut header_bytes = vec![0u8; header_len];
        read_full(&mut file, &mut header_bytes, path)?;
        ensure! { blake3::hash(&header_bytes).as_bytes() == &header_hash, "index header checksum does not match" }
        let header: Header = serde_json::from_slice(&header_bytes)
            .map_err(|error| Error::Format(format!("index header is invalid: {error}")))?;
        ensure! { header.unicode_version == UNICODE_VERSION, "index uses Unicode {} not {UNICODE_VERSION}; rebuild with `tame-mt index build`", header.unicode_version }
        header
            .settings
            .validate()
            .map_err(|e| Error::Format(format!("bad settings: {e}")))?;
        ensure! { header.file_length == actual_length, "index is {actual_length} bytes, header says {}", header.file_length }
        let count = header.sections.len();
        ensure! { count == 7 || count == 14, "header lists {count} sections, expected 7 or 14" }
        let (source_entries, target_entries) = header.sections.split_at(7);
        let map = map_file(&file).map_err(io_err(path))?;
        let mut previous_end = header_end;
        let source = map_side(&map, source_entries, "source", &mut previous_end)?;
        let target =
            (count == 14).then(|| map_side(&map, target_entries, "target", &mut previous_end));
        let target = target.transpose()?;
        let source_rows = check_lengths(&source.view(&map), "source")?;
        let target_rows = match &target {
            Some(target) => check_lengths(&target.view(&map), "target")?,
            None => source_rows,
        };
        ensure! { source_rows == target_rows, "index sides have different row counts" }
        ensure! { previous_end == map.len() && as_u64(map.len(), "file")? == actual_length, "index file has bytes after its sections" }
        Ok(Self {
            map,
            settings: header.settings,
            source,
            target,
        })
    }
    pub fn view(&self) -> IndexView<'_> {
        let map: &[u8] = &self.map;
        IndexView {
            settings: &self.settings,
            source: self.source.view(map),
            target: self.target.as_ref().map(|side| side.view(map)),
        }
    }
    /// Checks every checksum and every structural rule.
    pub fn verify(&self) -> Result<()> {
        let map: &[u8] = &self.map;
        let (source, target) = rayon::join(
            || self.source.verify(map, "source"),
            || {
                self.target
                    .as_ref()
                    .map_or(Ok(()), |target| target.verify(map, "target"))
            },
        );
        source.and(target)
    }
}
fn verify_side(side: &SideView<'_>, name: &str) -> Result<()> {
    ensure! { side.grams.windows(2).all(|pair| pair[0] < pair[1]), "{name} grams are not strictly increasing" }
    let postings = as_u64(side.postings.len(), name)?;
    ensure! { side.offsets.first() == Some(&0) && side.offsets.last() == Some(&postings), "{name} offsets do not span the postings" }
    let rows = side.gram_counts.len();
    let mut counts: Vec<u64> = Vec::new();
    ensure! { counts.try_reserve_exact(rows).is_ok(), "{name} has too many rows" }
    counts.resize(rows, 0);
    for (gram, _) in side.grams.iter().enumerate() {
        let (start, end) = (side.offsets[gram], side.offsets[gram + 1]);
        let (start, end) = (as_usize(start, name)?, as_usize(end, name)?);
        ensure! { start < end && end <= side.postings.len(), "{name} offsets for gram {gram} are bad" }
        ensure! { side.postings[start..end].windows(2).all(|pair| pair[0] < pair[1]), "{name} postings for gram {gram} are not increasing" }
        for &row in &side.postings[start..end] {
            let index = as_usize(u64::from(row), name)?;
            ensure! { index < rows, "{name} row {row} is out of range" }
            counts[index] += 1;
        }
    }
    for (row, (&count, &expected)) in counts.iter().zip(side.gram_counts.iter()).enumerate() {
        ensure! { count == u64::from(expected), "{name} gram_counts for row {row} is {expected} but has {count} postings" }
    }
    let text = as_u64(side.text.len(), name)?;
    ensure! { side.ends.last().is_some_and(|&last| last == text) || (side.ends.is_empty() && side.text.is_empty()), "{name} ends do not end at the text length" }
    let mut start = 0usize;
    for (row, &end) in side.ends.iter().enumerate() {
        let end = as_usize(end, name)?;
        let line = side
            .text
            .get(start..end)
            .and_then(|line| std::str::from_utf8(line).ok());
        ensure! { line.is_some(), "{name} ends decrease or text at {row} is not UTF-8" }
        start = end;
    }
    Ok(())
}
