//! The `.tameidx` file format.
//!
//! A file holds a fixed preamble, a JSON header, and 7 aligned sections per side. The
//! header stores each section's length and hash. Positions are always calculated from
//! the lengths, so a bad file cannot make sections overlap.

use std::fmt::Display;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Pod;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::index::Sink;
use crate::text::UNICODE_VERSION;
use crate::{Error, Fingerprint, Gram, IndexView, Lines, Result, Settings, SideView};

const MAGIC: &[u8; 8] = b"TAMEIDX\0";
const VERSION: u32 = 1;
const ALIGN: usize = 64;
const MAX_HEADER: usize = 1 << 20;
const PREAMBLE: usize = 48;
const SECTION_COUNT: usize = 7;
const NAMES: [&str; SECTION_COUNT] = [
    "grams",
    "offsets",
    "postings",
    "gram_counts",
    "fingerprints",
    "text",
    "ends",
];
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
const ZEROS: [u8; ALIGN] = [0; ALIGN];
const COPY_BUFFER: usize = 1 << 20;
#[cfg(target_endian = "big")]
compile_error!("TAME-MT indexes store native values in little-endian order");

type Spans = [Range<usize>];
type Sections = [Section; SECTION_COUNT];

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Header {
    unicode_version: String,
    settings: Settings,
    source: Sections,
    target: Option<Sections>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Section {
    length: u64,
    hash: String,
}

struct Layout {
    ranges: Vec<Range<usize>>,
    header_len: usize,
    file_length: u64,
}

impl Layout {
    fn target(&self) -> Option<&Spans> {
        (self.ranges.len() > SECTION_COUNT).then(|| &self.ranges[SECTION_COUNT..])
    }
}

/// An open index file. Its sections are mapped, not copied.
pub struct MappedIndex {
    map: Mmap,
    header: Header,
    spans: Layout,
}

fn io_err(path: &Path) -> impl Fn(io::Error) -> Error + '_ {
    move |error| Error::Io(path.display().to_string(), error)
}

fn too_large() -> Error {
    Error::Format("index is too large".into())
}

/// Returns `Error::Format` when `ok` is false.
fn check(ok: bool, message: impl Display) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::Format(message.to_string()))
    }
}

/// Places the header and every section, aligning each section start to 64 bytes.
fn layout(header_len: usize, header: &Header) -> Result<Layout> {
    let start = header_len.checked_add(PREAMBLE).ok_or_else(too_large)?;
    let mut cursor = start.checked_add(ALIGN - 1).ok_or_else(too_large)? & !(ALIGN - 1);
    let mut ranges = Vec::with_capacity(2 * SECTION_COUNT);
    let sides = std::iter::once(&header.source).chain(header.target.iter());
    for sections in sides {
        for section in sections {
            let length = usize::try_from(section.length).map_err(|_| too_large())?;
            let end = cursor.checked_add(length).ok_or_else(too_large)?;
            ranges.push(cursor..end);
            cursor = end.checked_add(ALIGN - 1).ok_or_else(too_large)? & !(ALIGN - 1);
        }
    }
    let length = ranges.last().map_or(cursor, |range| range.end);
    Ok(Layout {
        ranges,
        header_len,
        file_length: length as u64,
    })
}

/// `open` has checked every range and cast. The empty fallback exists only because
/// `view` cannot return an error; for an opened file it is never taken.
fn cast<'a, T: Pod>(map: &'a [u8], range: &Range<usize>) -> &'a [T] {
    let bytes = map.get(range.clone()).unwrap_or_default();
    bytemuck::try_cast_slice(bytes).unwrap_or_default()
}

/// Builds a view from ranges that `open` has already checked. Every caller passes
/// exactly `SECTION_COUNT` spans, so the indexing below cannot fail.
fn side_view<'a>(map: &'a [u8], ranges: &Spans) -> SideView<'a> {
    SideView {
        grams: cast(map, &ranges[0]),
        offsets: cast(map, &ranges[1]),
        postings: cast(map, &ranges[2]),
        gram_counts: cast(map, &ranges[3]),
        fingerprints: cast(map, &ranges[4]),
        text: map.get(ranges[5].clone()).unwrap_or_default(),
        ends: cast(map, &ranges[6]),
    }
}

impl MappedIndex {
    /// Opens a file and checks everything except section contents that need a full scan.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_file(path).map_err(|error| match error {
            Error::Format(message) => Error::Format(format!("{}: {message}", path.display())),
            other => other,
        })
    }

    fn open_file(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(io_err(path))?;
        let size = file.metadata().map_err(io_err(path))?.len();
        check(size != 0, "not a TAME-MT index")?;
        let map = map_file(&file).map_err(io_err(path))?;
        let (header_len, header) = parse_header(&map)?;
        let spans = layout(header_len, &header)?;
        let matches = map.len() as u64 == spans.file_length;
        check(matches, "index length does not match its sections")?;
        let source = &spans.ranges[..SECTION_COUNT];
        check_casts(&map, source, "source")?;
        let rows = check_lengths(&side_view(&map, source), "source")?;
        if let Some(target) = spans.target() {
            check_casts(&map, target, "target")?;
            let target_rows = check_lengths(&side_view(&map, target), "target")?;
            check(target_rows == rows, "index sides have different row counts")?;
        }
        Ok(Self { map, header, spans })
    }

    pub fn view(&self) -> IndexView<'_> {
        let source = &self.spans.ranges[..SECTION_COUNT];
        IndexView {
            settings: &self.header.settings,
            source: side_view(&self.map, source),
            target: self.spans.target().map(|spans| side_view(&self.map, spans)),
        }
    }

    /// Checks every checksum, every padding byte, and every structural rule.
    pub fn verify(&self) -> Result<()> {
        let source = &self.spans.ranges[..SECTION_COUNT];
        let source_start = PREAMBLE + self.spans.header_len;
        let target_start = source[SECTION_COUNT - 1].end;
        let (source, target) = rayon::join(
            || self.verify_side(&self.header.source, source, source_start, "source"),
            || match (&self.header.target, self.spans.target()) {
                (Some(sections), Some(spans)) => {
                    self.verify_side(sections, spans, target_start, "target")
                }
                _ => Ok(()),
            },
        );
        source.and(target)
    }

    /// Checks one side's padding, checksums, and contents.
    fn verify_side(
        &self,
        sections: &Sections,
        spans: &Spans,
        mut at: usize,
        side: &str,
    ) -> Result<()> {
        for (index, span) in spans.iter().enumerate() {
            let gap = self.map.get(at..span.start);
            if gap.is_none_or(|gap| gap.iter().any(|&byte| byte != 0)) {
                return Err(Error::Format(format!(
                    "padding before {side} {} is not zero",
                    NAMES[index]
                )));
            }
            at = span.end;
        }
        (0..SECTION_COUNT).into_par_iter().try_for_each(|index| {
            let what = NAMES[index];
            let expected = blake3::Hash::from_hex(&sections[index].hash);
            let expected = expected
                .map_err(|_| Error::Format(format!("{side} {what} checksum is not valid")))?;
            if expected != blake3::hash(self.map.get(spans[index].clone()).unwrap_or_default()) {
                return Err(Error::Format(format!(
                    "{side} {what} checksum does not match"
                )));
            }
            Ok(())
        })?;
        let view = side_view(&self.map, spans);
        let increasing = view.grams.windows(2).all(|pair| pair[0] < pair[1]);
        check(increasing, format!("{side} grams are not increasing"))?;
        verify_postings(&view, side)?;
        verify_text(&view, side)
    }
}

/// Parses the preamble and header from the start of a mapped, non-empty file.
fn parse_header(map: &[u8]) -> Result<(usize, Header)> {
    let pk = "made by TAME-MT 0.x; rebuild it with `tame-mt index build`";
    check(!map.starts_with(b"PK"), pk)?;
    check(map.starts_with(MAGIC), "not a TAME-MT index")?;
    let truncated = "index file is truncated";
    check(map.len() >= PREAMBLE, truncated)?;
    let version = u32::from_le_bytes([map[8], map[9], map[10], map[11]]);
    let msg = format!("unsupported index version {version}; rebuild it with `tame-mt index build`");
    check(version == VERSION, msg)?;
    let raw = u32::from_le_bytes([map[12], map[13], map[14], map[15]]);
    let header_len = usize::try_from(raw).map_err(|_| too_large())?;
    let msg = "index header is larger than 1 MiB";
    check(header_len <= MAX_HEADER, msg)?;
    let header_end = header_len.checked_add(PREAMBLE).ok_or_else(too_large)?;
    check(header_end <= map.len(), truncated)?;
    let header_bytes = &map[PREAMBLE..header_end];
    let actual = blake3::hash(header_bytes);
    let msg = "index header checksum mismatch";
    check(actual.as_bytes().as_slice() == &map[16..PREAMBLE], msg)?;
    let header: Header = serde_json::from_slice(header_bytes)
        .map_err(|error| Error::Format(format!("index header is invalid: {error}")))?;
    let unicode = header.unicode_version == UNICODE_VERSION;
    let version = &header.unicode_version;
    let msg = format!(
        "index uses Unicode {version} but this version needs {UNICODE_VERSION}; \
         rebuild it with `tame-mt index build`"
    );
    check(unicode, msg)?;
    let settings = header.settings.validate();
    settings.map_err(|e| Error::Format(format!("index settings: {e}")))?;
    Ok((header_len, header))
}

/// Proves that every cast `side_view` performs will succeed. The layout guarantees
/// alignment, so only a length that is not a whole number of elements can fail.
fn check_casts(map: &[u8], ranges: &Spans, side: &str) -> Result<()> {
    for (index, range) in ranges.iter().enumerate() {
        let ok = match index {
            0 => castable::<Gram>(map, range),
            1 | 6 => castable::<u64>(map, range),
            2 | 3 => castable::<u32>(map, range),
            4 => castable::<Fingerprint>(map, range),
            _ => true,
        };
        check(ok, format!("{side} {} has a bad length", NAMES[index]))?;
    }
    Ok(())
}

fn castable<T: Pod>(map: &[u8], range: &Range<usize>) -> bool {
    let bytes = map.get(range.clone()).unwrap_or_default();
    bytes.is_empty() || bytemuck::try_cast_slice::<u8, T>(bytes).is_ok()
}

/// Checks the length relationships that make the per-row sections safe to index.
fn check_lengths(side: &SideView<'_>, name: &str) -> Result<usize> {
    let rows = side.gram_counts.len();
    let ok = side.grams.len().checked_add(1) == Some(side.offsets.len())
        && side.fingerprints.len() == rows
        && side.ends.len() == rows;
    check(ok, format!("{name} section lengths disagree"))?;
    Ok(rows)
}

fn side_sections<'a>(view: SideView<'a>) -> [&'a [u8]; SECTION_COUNT] {
    [
        bytemuck::cast_slice(view.grams),
        bytemuck::cast_slice(view.offsets),
        bytemuck::cast_slice(view.postings),
        bytemuck::cast_slice(view.gram_counts),
        bytemuck::cast_slice(view.fingerprints),
        view.text,
        bytemuck::cast_slice(view.ends),
    ]
}

/// Pairs section lengths with their hashes for the header.
fn make_sections(parts: &[&[u8]], hashes: &[blake3::Hash]) -> Result<Sections> {
    let sections: Vec<Section> = parts
        .iter()
        .zip(hashes)
        .map(|(part, hash)| Section {
            length: part.len() as u64,
            hash: hash.to_hex().to_string(),
        })
        .collect();
    sections
        .try_into()
        .map_err(|_| Error::Format("wrong section count".into()))
}

#[allow(unsafe_code)]
fn map_file(file: &File) -> io::Result<Mmap> {
    // SAFETY: the mapping is read only, and this crate never changes a saved file in
    // place. The remaining risk is another process changing or truncating the file while
    // it is mapped. That cannot be prevented here and could return wrong data or crash.
    unsafe { Mmap::map(file) }
}

/// Writes an index. The destination is replaced only after a complete write.
pub fn save(index: &IndexView<'_>, path: &Path) -> Result<()> {
    let rows = check_lengths(&index.source, "source")?;
    if let Some(target) = index.target {
        let target_rows = check_lengths(&target, "target")?;
        check(target_rows == rows, "index sides have different row counts")?;
    }
    let mut parts = side_sections(index.source).to_vec();
    parts.extend(index.target.map(side_sections).unwrap_or_default());
    let hashes: Vec<blake3::Hash> = parts.par_iter().map(|part| blake3::hash(part)).collect();
    let target = index
        .target
        .map(|_| make_sections(&parts[SECTION_COUNT..], &hashes[SECTION_COUNT..]))
        .transpose()?;
    let source = make_sections(&parts[..SECTION_COUNT], &hashes[..SECTION_COUNT])?;
    write_index(path, index.settings, source, target, |at, file| {
        file.write_all(parts[at])
    })
}

/// A merged side written to a temporary file as its sections in order, without padding.
/// Dropping it deletes the file.
pub struct Spilled {
    path: PathBuf,
    sections: Vec<Section>,
}

impl Drop for Spilled {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Writes the grams, offsets and postings of one side to a temporary file as they are
/// merged, so that the side never has to be in memory whole.
pub(crate) struct SpillWriter {
    spilled: Spilled,
    file: File,
    /// Where each of the three sections starts, and where its next bytes go.
    starts: [u64; 3],
    cursors: [u64; 3],
    hashers: [blake3::Hasher; 3],
}

impl SpillWriter {
    /// Creates the temporary file next to `near`.
    pub(crate) fn create(near: &Path) -> Result<Self> {
        let path = temp_path(near, "spill")?;
        let file = File::create_new(&path).map_err(io_err(near))?;
        Ok(Self {
            spilled: Spilled {
                path,
                sections: Vec::new(),
            },
            file,
            starts: [0; 3],
            cursors: [0; 3],
            hashers: std::array::from_fn(|_| blake3::Hasher::new()),
        })
    }

    /// Writes the per-row sections and returns the finished spill.
    pub(crate) fn finish(
        mut self,
        gram_counts: &[u32],
        fingerprints: &[Fingerprint],
        lines: &Lines,
    ) -> Result<Spilled> {
        let path = self.spilled.path.clone();
        let io = io_err(&path);
        let mut sections: Vec<Section> = (0..3)
            .map(|index| Section {
                length: self.cursors[index] - self.starts[index],
                hash: self.hashers[index].finalize().to_hex().to_string(),
            })
            .collect();
        let small: [&[u8]; 4] = [
            bytemuck::cast_slice(gram_counts),
            bytemuck::cast_slice(fingerprints),
            lines.text().as_bytes(),
            bytemuck::cast_slice(lines.ends()),
        ];
        self.file
            .seek(SeekFrom::Start(self.cursors[2]))
            .map_err(&io)?;
        for part in small {
            self.file.write_all(part).map_err(&io)?;
            sections.push(Section {
                length: part.len() as u64,
                hash: blake3::hash(part).to_hex().to_string(),
            });
        }
        self.spilled.sections = sections;
        Ok(self.spilled)
    }
}

impl Sink for SpillWriter {
    fn begin(&mut self, grams: usize, _postings: u64) -> Result<()> {
        let grams = grams as u64;
        let offsets = grams * size_of::<Gram>() as u64;
        let postings = offsets + (grams + 1) * size_of::<u64>() as u64;
        self.starts = [0, offsets, postings];
        self.cursors = self.starts;
        Ok(())
    }

    fn emit(&mut self, grams: &[Gram], offsets: &[u64], postings: &[u32]) -> Result<()> {
        let parts: [&[u8]; 3] = [
            bytemuck::cast_slice(grams),
            bytemuck::cast_slice(offsets),
            bytemuck::cast_slice(postings),
        ];
        for (index, part) in parts.into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            let io = io_err(&self.spilled.path);
            self.file
                .seek(SeekFrom::Start(self.cursors[index]))
                .map_err(&io)?;
            self.file.write_all(part).map_err(&io)?;
            self.hashers[index].update(part);
            self.cursors[index] += part.len() as u64;
        }
        Ok(())
    }
}

/// Saves spilled sides as one index file, which is the same file `save` writes for the
/// same sides.
pub fn save_spilled(
    settings: &Settings,
    source: &Spilled,
    target: Option<&Spilled>,
    path: &Path,
) -> Result<()> {
    let sides: Vec<&Spilled> = std::iter::once(source).chain(target).collect();
    let sections = |side: &Spilled| {
        Sections::try_from(side.sections.clone())
            .map_err(|_| Error::Format("wrong section count".into()))
    };
    let target_sections = target.map(sections).transpose()?;
    let mut readers = Vec::with_capacity(sides.len());
    for side in &sides {
        readers.push(File::open(&side.path).map_err(io_err(path))?);
    }
    let mut buffer = vec![0u8; COPY_BUFFER];
    write_index(
        path,
        settings,
        sections(source)?,
        target_sections,
        |at, file| {
            let (side, part) = (at / SECTION_COUNT, at % SECTION_COUNT);
            let mut left = sides[side].sections[part].length;
            while left > 0 {
                let size = buffer
                    .len()
                    .min(usize::try_from(left).unwrap_or(usize::MAX));
                readers[side].read_exact(&mut buffer[..size])?;
                file.write_all(&buffer[..size])?;
                left -= size as u64;
            }
            Ok(())
        },
    )
}

/// Writes the header and then every section, which `section` writes by position.
fn write_index(
    path: &Path,
    settings: &Settings,
    source: Sections,
    target: Option<Sections>,
    section: impl FnMut(usize, &mut File) -> io::Result<()>,
) -> Result<()> {
    let header = Header {
        unicode_version: UNICODE_VERSION.to_string(),
        settings: settings.clone(),
        source,
        target,
    };
    let header_bytes = serde_json::to_vec(&header)
        .map_err(|error| Error::Format(format!("cannot encode index header: {error}")))?;
    let msg = "index header is larger than 1 MiB";
    check(header_bytes.len() <= MAX_HEADER, msg)?;
    let layout = layout(header_bytes.len(), &header)?;
    write_atomically(path, &header_bytes, &layout, section)
}

fn temp_path(path: &Path, kind: &str) -> Result<PathBuf> {
    let Some(file_name) = path.file_name() else {
        return Err(io_err(path)(io::ErrorKind::InvalidInput.into()));
    };
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = file_name.to_string_lossy();
    Ok(path.with_file_name(format!(".{file_name}.{pid}.{unique}.{kind}")))
}

fn write_atomically(
    path: &Path,
    header: &[u8],
    layout: &Layout,
    mut section: impl FnMut(usize, &mut File) -> io::Result<()>,
) -> Result<()> {
    let temp = temp_path(path, "tmp")?;
    let io = io_err(path);
    let written = (|| -> Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        let mut file = options.open(&temp).map_err(&io)?;
        let put = |file: &mut File, bytes: &[u8]| file.write_all(bytes).map_err(&io);
        put(&mut file, MAGIC)?;
        put(&mut file, &VERSION.to_le_bytes())?;
        let header_len = u32::try_from(header.len()).map_err(|_| too_large())?;
        put(&mut file, &header_len.to_le_bytes())?;
        put(&mut file, blake3::hash(header).as_bytes())?;
        put(&mut file, header)?;
        let mut cursor = header.len().checked_add(PREAMBLE).ok_or_else(too_large)?;
        for (index, range) in layout.ranges.iter().enumerate() {
            let gap = range.start.checked_sub(cursor).ok_or_else(too_large)?;
            put(&mut file, ZEROS.get(..gap).ok_or_else(too_large)?)?;
            section(index, &mut file).map_err(&io)?;
            cursor = range.end;
        }
        file.flush().map_err(&io)?;
        file.sync_all().map_err(&io)
    })();
    if let Err(error) = written {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    std::fs::rename(&temp, path).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        io(error)
    })
}

fn verify_postings(side: &SideView<'_>, name: &str) -> Result<()> {
    let postings = side.postings.len() as u64;
    let span = side.offsets.first() == Some(&0) && side.offsets.last() == Some(&postings);
    check(span, format!("{name} offsets do not span the postings"))?;
    let rows = side.gram_counts.len();
    let mut counts = Vec::new();
    let reserved = counts.try_reserve_exact(rows).is_ok();
    check(reserved, format!("{name} has too many rows"))?;
    counts.resize(rows, 0);
    // open checked offsets.len() == grams.len() + 1.
    for pair in side.offsets.windows(2) {
        let start = usize::try_from(pair[0]).map_err(|_| too_large())?;
        let end = usize::try_from(pair[1]).map_err(|_| too_large())?;
        let Some(rows_here) = side.postings.get(start..end).filter(|_| start < end) else {
            return Err(Error::Format(format!("{name} offsets are invalid")));
        };
        if rows_here.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Error::Format(format!("{name} postings are not increasing")));
        }
        for &row in rows_here {
            let index = usize::try_from(row).map_err(|_| too_large())?;
            let Some(count) = counts.get_mut(index) else {
                return Err(Error::Format(format!("{name} row {row} is out of range")));
            };
            *count += 1;
        }
    }
    let wrong = (0..rows).find(|&row| counts[row] != u64::from(side.gram_counts[row]));
    if let Some(row) = wrong {
        return Err(Error::Format(format!(
            "{name} n-gram count for row {row} is wrong"
        )));
    }
    Ok(())
}

fn verify_text(side: &SideView<'_>, name: &str) -> Result<()> {
    let text = side.text.len() as u64;
    let ends = side.ends.last().is_some_and(|&last| last == text);
    let empty = side.ends.is_empty() && side.text.is_empty();
    let msg = format!("{name} ends do not end at the text length");
    check(ends || empty, msg)?;
    let mut start = 0;
    for &end in side.ends {
        let end = usize::try_from(end).map_err(|_| too_large())?;
        let line = side.text.get(start..end);
        let line = line.ok_or_else(|| Error::Format(format!("{name} ends decrease")))?;
        if std::str::from_utf8(line).is_err() {
            return Err(Error::Format(format!("{name} text is not UTF-8")));
        }
        start = end;
    }
    Ok(())
}
