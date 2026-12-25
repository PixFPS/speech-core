//! What Symphonia 0.6 leaves out of MP4 files: when each track starts, the times that
//! fragments carry, and how to get past a cut-off end or a damaged fragment.
//!
//! OBS and other recorders write fragments (a `moof` index and its `mdat` data) so that a
//! crash costs only the last one. Symphonia drops a last section that is cut off, stops at
//! the first damaged fragment and counts times up without looking at them.
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::view::View;

const CHUNK: usize = 64 * 1024;
/// More than any index needs, so a damaged size can't ask for all the memory.
const MAX_INDEX: u64 = 1 << 30;
const TOP_LEVEL: [&[u8; 4]; 16] = [
    b"ftyp", b"moov", b"moof", b"mdat", b"free", b"skip", b"wide", b"udta", b"meta", b"uuid", b"sidx", b"ssix", b"styp",
    b"mfra", b"prft", b"emsg",
];

#[derive(Default)]
struct TrackTimes {
    timescale: u32,
    /// Seconds before the track starts.
    delay: f64,
    /// Seconds of encoder lead-in before the track's real start.
    lead_in: f64,
    edits: Vec<Edit>,
    kind: [u8; 4],
    default_duration: u32,
    /// The first fragment's time.
    first: Option<u64>,
    /// Where Symphonia's count is after the last fragment, and the same in the file's time.
    counted: u64,
    actual: u64,
    /// Starts of fragments whose time isn't what Symphonia counts: (counted, actual).
    jumps: Vec<(u64, u64)>,
    chunks: Option<Chunks>,
    /// Uncompressed audio with the first byte of a number first. Symphonia takes it for the other
    /// order, which turns it into noise.
    big_endian: bool,
}

/// A piece of a track that is played: where it begins in what was recorded, and where in the
/// file's time, all in seconds. Phones and editors cut like that and leave the rest in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct Edit {
    from: f64,
    pub length: f64,
    pub at: f64,
}

/// A cut takes away more than what an encoder adds at the end.
const CUT_SECS: f64 = 0.1;

/// The pieces of 16 kHz audio one after another, each in its place. All of it without any.
pub fn play(samples: Vec<f32>, edits: &[Edit]) -> Vec<f32> {
    if edits.is_empty() {
        return samples;
    }
    let at = |secs: f64| (secs.max(0.0) * f64::from(super::TARGET_SAMPLE_RATE)).round() as usize;
    let mut out = Vec::with_capacity(samples.len());
    for edit in edits {
        let from = at(edit.from).min(samples.len());
        // Without room for pauses that a damaged file only claims to have.
        if at(edit.at) > out.len() && edit.at < super::timeline::MAX_SILENCE_SECS + out.len() as f64 / 16e3 {
            out.resize(at(edit.at), 0.0);
        }
        out.extend_from_slice(&samples[from..at(edit.from + edit.length).clamp(from, samples.len())]);
    }
    out
}

/// Where the samples of a track are, if all are equally large and long, as in uncompressed audio.
#[derive(Clone)]
struct Chunks {
    sample_size: u32,
    sample_time: u32,
    samples: u64,
    /// Where each chunk begins.
    offsets: Vec<u64>,
    /// From which chunk on, counted from 0, there are so many samples in each.
    counts: Vec<(u64, u64)>,
}

/// Uncompressed audio read many samples at a time. Symphonia looks each one up on its own, which
/// takes longer than the recording in long files and in those with several tracks.
pub struct Blocks {
    file: File,
    chunks: Chunks,
    chunk: usize,
    /// Samples read, in all and of this chunk.
    done: u64,
    done_here: u64,
}

/// Samples in a block, at most.
const BLOCK: u64 = 16 * 1024;

impl Blocks {
    /// The time and length by the track's clock, and the audio. None at the end of the track or file.
    pub fn next_block(&mut self) -> Option<(u64, u64, Vec<u8>)> {
        let c = &self.chunks;
        let count = loop {
            let count = c.counts[c.counts.partition_point(|(from, _)| *from <= self.chunk as u64).checked_sub(1)?].1;
            if self.done_here < count {
                break count;
            }
            (self.chunk, self.done_here) = (self.chunk + 1, 0);
        };
        let size = u64::from(c.sample_size);
        let samples = (count - self.done_here).min(c.samples - self.done).min(BLOCK);
        let at = c.offsets.get(self.chunk)?.checked_add(self.done_here * size)?;
        let mut data = Vec::new();
        self.file.seek(SeekFrom::Start(at)).ok()?;
        self.file.by_ref().take(samples * size).read_to_end(&mut data).ok()?;
        let whole = data.len() as u64 / size;
        data.truncate((whole * size) as usize);
        if whole == 0 {
            return None;
        }
        let time = self.done * u64::from(c.sample_time);
        (self.done, self.done_here) = (self.done + whole, self.done_here + whole);
        if whole < samples {
            // The file ends here.
            self.done = c.samples;
        }
        Some((time, whole * u64::from(c.sample_time), data))
    }
}

fn chunks(stbl: &[u8]) -> Option<Chunks> {
    let table = |kind: &[u8; 4], width: usize| Some(inner(stbl, &[kind])?.get(8..)?.chunks_exact(width));
    let (stsz, stts) = (inner(stbl, &[b"stsz"])?, table(b"stts", 8)?);
    let (sample_size, samples) = (u32_at(stsz, 4)?, u32_at(stsz, 8)?);
    let [(_, sample_time)] = stts.map(|e| (be(&e[..4]), be(&e[4..]) as u32)).collect::<Vec<_>>()[..] else { return None };
    let offsets: Vec<u64> = table(b"stco", 4).or_else(|| table(b"co64", 8))?.map(be).collect();
    let counts: Vec<_> = table(b"stsc", 12)?.map(|e| (be(&e[..4]).saturating_sub(1), be(&e[4..8]))).collect();
    let rising = counts.windows(2).all(|pair| pair[0].0 < pair[1].0);
    let good = sample_size > 0 && samples > 0 && rising && counts.first()?.0 == 0 && counts.iter().all(|(_, n)| *n > 0);
    good.then_some(Chunks { sample_size, sample_time, samples: samples.into(), offsets, counts })
}

/// These are big-endian unless an `enda` box says otherwise.
fn big_endian(stbl: &[u8]) -> Option<bool> {
    let entry = inner(stbl, &[b"stsd"])?.get(8..)?;
    let either = [b"in24", b"in32", b"fl32", b"fl64"].iter().any(|kind| entry.get(4..8) == Some(&kind[..]));
    let little = entry.windows(6).any(|w| w[..4] == *b"enda" && w[4..] == [0, 1]);
    Some(either && !little)
}

pub struct Layout {
    path: PathBuf,
    tracks: HashMap<u32, TrackTimes>,
    /// Bytes to read differently, in file order.
    patches: Vec<(u64, Vec<u8>)>,
    /// Where the readable part of the file ends.
    end: u64,
    len: u64,
    /// Seconds into the file of the first damaged fragment, if good ones follow.
    pub damaged_at: Option<f64>,
    /// About how many seconds the unreadable end of the file would hold.
    pub unread_secs: f64,
}

/// A track's time zero and lead-in, in seconds.
pub struct TrackStart {
    pub file_start: f64,
    pub lead_in: f64,
}

fn be(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0, |v, b| v << 8 | *b as u64)
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(be(bytes.get(at..at + 4)?) as u32)
}

/// The boxes directly inside `data`. Stops at the first that doesn't fit.
fn boxes(mut data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut found = Vec::new();
    while data.len() >= 8 {
        let kind = [data[4], data[5], data[6], data[7]];
        let (size, header) = match be(&data[..4]) {
            1 if data.len() >= 16 => (be(&data[8..16]), 16),
            0 => (data.len() as u64, 8),
            size => (size, 8),
        };
        if size < header || size > data.len() as u64 {
            break;
        }
        found.push((kind, &data[header as usize..size as usize]));
        data = &data[size as usize..];
    }
    found
}

fn inner<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    path.iter().try_fold(data, |data, kind| boxes(data).into_iter().find(|(k, _)| k == *kind).map(|(_, d)| d))
}

/// A header field after the version: 4 bytes, or 8 in version 1, with as many bytes of two
/// dates before it.
fn timescale(header: &[u8]) -> Option<u32> {
    u32_at(header, if *header.first()? == 1 { 20 } else { 12 }).filter(|t| *t > 0)
}

fn track_times(trak: &[u8], movie_scale: u32) -> Option<(u32, TrackTimes)> {
    let tkhd = inner(trak, &[b"tkhd"])?;
    let id = u32_at(tkhd, if *tkhd.first()? == 1 { 20 } else { 12 })?;
    let mut times = TrackTimes { timescale: timescale(inner(trak, &[b"mdia", b"mdhd"])?)?, ..Default::default() };
    times.kind = inner(trak, &[b"mdia", b"hdlr"]).and_then(|h| h.get(8..12)?.try_into().ok()).unwrap_or_default();
    // Edits without media at the start are the time before the track begins.
    let mut edits = Vec::new();
    if let Some(elst) = inner(trak, &[b"edts", b"elst"]) {
        let wide = *elst.first()? == 1;
        let mut at = 0.0;
        for entry in elst.get(8..)?.chunks_exact(if wide { 20 } else { 12 }) {
            let (duration, media_time) = if wide { (be(&entry[..8]), be(&entry[8..16]) as i64) } else { (be(&entry[..4]), be(&entry[4..8]) as i32 as i64) };
            let (length, from) = (duration as f64 / movie_scale as f64, media_time.max(0) as f64 / times.timescale as f64);
            if media_time != -1 {
                if edits.is_empty() {
                    (times.delay, times.lead_in) = (at, from);
                }
                edits.push(Edit { from, length, at });
            }
            at += length;
        }
    }
    if let Some(stts) = inner(trak, &[b"mdia", b"minf", b"stbl", b"stts"]) {
        let total = stts.get(8..)?.chunks_exact(8).map(|e| be(&e[..4]) * be(&e[4..])).sum();
        (times.counted, times.actual) = (total, total);
        // One piece up to the end is the whole track. A length of 0 means the same.
        let end = total as f64 / f64::from(times.timescale);
        let whole = matches!(&edits[..], [] | [_]) && edits.iter().all(|e| e.length == 0.0 || e.from + e.length + CUT_SECS > end);
        if !whole && (total > 0 || edits.len() > 1) {
            times.edits = edits;
        }
    }
    let stbl = inner(trak, &[b"mdia", b"minf", b"stbl"]);
    times.chunks = stbl.and_then(chunks);
    times.big_endian = stbl.and_then(big_endian).unwrap_or(false);
    Some((id, times))
}

/// Track, start time and length of each part of a fragment. None if its index is damaged.
fn fragment(moof: &[u8], tracks: &HashMap<u32, TrackTimes>) -> Option<Vec<(u32, Option<u64>, u64)>> {
    let mut parts = Vec::new();
    for (_, traf) in boxes(moof).iter().filter(|(kind, _)| kind == b"traf") {
        let tfhd = inner(traf, &[b"tfhd"])?;
        let (flags, id) = (u32_at(tfhd, 0)?, u32_at(tfhd, 4)?);
        let at = 8 + if flags & 1 > 0 { 8 } else { 0 } + if flags & 2 > 0 { 4 } else { 0 };
        let default = if flags & 8 > 0 { u32_at(tfhd, at)? } else { tracks.get(&id)?.default_duration };
        let start = inner(traf, &[b"tfdt"]).and_then(|t| if *t.first()? == 1 { Some(be(t.get(4..12)?)) } else { u32_at(t, 4).map(u64::from) });
        let mut length = 0;
        for (_, trun) in boxes(traf).iter().filter(|(kind, _)| kind == b"trun") {
            let (flags, count) = (u32_at(trun, 0)?, u32_at(trun, 4)? as usize);
            let fields = |mask: u32| (flags & mask).count_ones() as usize * 4;
            let samples = trun.get(8 + fields(0x5)..)?;
            let width = fields(0xF00);
            if samples.len() < count.checked_mul(width)? {
                return None;
            }
            length += match flags & 0x100 {
                0 => count as u64 * default as u64,
                _ => samples.chunks_exact(width).take(count).map(|s| be(&s[..4])).sum(),
            };
        }
        parts.push((id, start, length));
    }
    (!parts.is_empty()).then_some(parts)
}

struct Top {
    kind: [u8; 4],
    size: u64,
    /// The size field takes 8 more bytes.
    wide: bool,
}

fn read_at(file: &mut File, at: u64, len: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0; len];
    file.seek(SeekFrom::Start(at)).ok()?;
    file.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn top(file: &mut File, at: u64, len: u64) -> Option<Top> {
    let head = read_at(file, at, 8)?;
    let kind = [head[4], head[5], head[6], head[7]];
    let (size, wide) = match be(&head[..4]) {
        0 => (len - at, false),
        1 => (be(&read_at(file, at + 8, 8)?), true),
        size => (size, false),
    };
    (TOP_LEVEL.contains(&&kind) && size >= if wide { 16 } else { 8 }).then_some(Top { kind, size, wide })
}

/// The next fragment after damage.
fn next_fragment(file: &mut File, mut from: u64) -> Option<u64> {
    let mut buf = vec![0; CHUNK + 16];
    loop {
        file.seek(SeekFrom::Start(from)).ok()?;
        let mut got = 0;
        while let Ok(n @ 1..) = file.read(&mut buf[got..]) {
            got += n;
        }
        let found = buf[..got].windows(16).position(|w| &w[4..8] == b"moof" && &w[12..] == b"mfhd");
        if let Some(i) = found {
            return Some(from + i as u64);
        }
        if got < buf.len() {
            return None;
        }
        from += CHUNK as u64;
    }
}

impl Layout {
    /// None if this isn't an MP4 file with a readable index.
    pub fn read(path: &Path) -> Option<Self> {
        let mut file = File::open(path).ok()?;
        let len = file.metadata().ok()?.len();
        if top(&mut file, 0, len)?.kind != *b"ftyp" {
            return None;
        }
        let mut layout =
            Self { path: path.into(), tracks: HashMap::new(), patches: Vec::new(), end: len, len, damaged_at: None, unread_secs: 0.0 };
        let mut fragmented = false;
        let mut pos = 0;
        let mut reached = 0f64;
        while pos + 8 <= len {
            let next = top(&mut file, pos, len);
            let fits = next.as_ref().and_then(|t| pos.checked_add(t.size)).filter(|end| *end <= len);
            let good = match (&next, fits) {
                (Some(t), Some(end)) if &t.kind == b"moov" && t.size < MAX_INDEX => {
                    fragmented = layout.read_index(&read_at(&mut file, pos, (end - pos) as usize)?)?;
                    true
                }
                (Some(t), Some(end)) if &t.kind == b"moof" && fragmented => {
                    let data = if t.size < MAX_INDEX { read_at(&mut file, pos, (end - pos) as usize) } else { None };
                    let moof = data.as_deref().and_then(|d| inner(d, &[b"moof"]));
                    match moof.and_then(|m| fragment(m, &layout.tracks)) {
                        Some(parts) => {
                            reached = reached.max(layout.add_fragment(&parts));
                            true
                        }
                        None => false,
                    }
                }
                (_, fits) => fits.is_some(),
            };
            if good {
                pos = fits.unwrap_or(len);
                continue;
            }
            // Damaged, or cut off here.
            if let Some(resume) = if fragmented { next_fragment(&mut file, pos + 1) } else { None } {
                layout.damaged_at.get_or_insert(reached);
                layout.hide(pos, resume);
                pos = resume;
                continue;
            }
            match next {
                Some(t) if &t.kind == b"mdat" && t.wide => layout.patches.push((pos + 8, (len - pos).to_be_bytes().to_vec())),
                Some(t) if &t.kind == b"mdat" => layout.patches.push((pos, ((len - pos) as u32).to_be_bytes().to_vec())),
                _ if fragmented => {
                    layout.end = pos;
                    layout.unread_secs = reached * (len - pos) as f64 / pos.max(1) as f64;
                }
                _ => {}
            }
            break;
        }
        (!layout.tracks.is_empty()).then_some(layout)
    }

    /// Whether the file has fragments, or None if the index can't be read.
    fn read_index(&mut self, data: &[u8]) -> Option<bool> {
        let moov = inner(data, &[b"moov"])?;
        let movie_scale = timescale(inner(moov, &[b"mvhd"])?)?;
        for (_, trak) in boxes(moov).iter().filter(|(kind, _)| kind == b"trak") {
            self.tracks.extend(track_times(trak, movie_scale));
        }
        let Some(mvex) = inner(moov, &[b"mvex"]) else { return Some(false) };
        for (_, trex) in boxes(mvex).iter().filter(|(kind, _)| kind == b"trex") {
            if let Some(track) = u32_at(trex, 4).and_then(|id| self.tracks.get_mut(&id)) {
                track.default_duration = u32_at(trex, 12)?;
            }
        }
        Some(true)
    }

    /// Returns the time the fragment reaches, in seconds.
    fn add_fragment(&mut self, parts: &[(u32, Option<u64>, u64)]) -> f64 {
        let mut reached = 0f64;
        for (id, start, length) in parts {
            let Some(track) = self.tracks.get_mut(id) else { continue };
            let start = start.unwrap_or(track.actual);
            track.first.get_or_insert(if track.counted > 0 { 0 } else { start });
            if start != track.actual {
                track.jumps.push((track.counted, start));
            }
            track.counted += length;
            track.actual = start.saturating_add(*length);
            reached = reached.max(track.actual as f64 / track.timescale as f64);
        }
        reached
    }

    /// Makes a damaged part look like free space.
    fn hide(&mut self, from: u64, to: u64) {
        let size = to - from;
        let header = match u32::try_from(size) {
            Ok(size) => [&size.to_be_bytes()[..], b"free"].concat(),
            Err(_) => [&1u32.to_be_bytes()[..], b"free", &size.to_be_bytes()].concat(),
        };
        self.patches.push((from, header));
    }

    /// Reads uncompressed audio of which each sample, with all channels, has this many bytes.
    pub fn blocks(&self, track: u32, sample_size: u32) -> Option<Blocks> {
        let chunks = self.tracks.get(&track)?.chunks.clone().filter(|c| c.sample_size == sample_size)?;
        Some(Blocks { file: File::open(&self.path).ok()?, chunks, chunk: 0, done: 0, done_here: 0 })
    }

    /// Whether there is a picture or a second sound track.
    pub fn has_more_than_sound(&self) -> bool {
        self.tracks.values().any(|t| t.kind == *b"vide") || self.tracks.values().filter(|t| t.kind == *b"soun").count() > 1
    }

    /// Whether everything is there and every track simply plays from its start to its end, the
    /// sound from the start of the file on.
    pub fn is_plain(&self) -> bool {
        let start = self.file_start();
        let begins_late = |t: &TrackTimes| t.kind == *b"soun" && t.delay + t.first.unwrap_or(0) as f64 / t.timescale as f64 - start > 0.001;
        !self.tracks.values().any(begins_late) && self.damaged_at.is_none() && self.patches.is_empty() && self.end == self.len && self.tracks.values().all(|t| t.jumps.is_empty() && t.edits.is_empty())
    }

    /// How long all of its sound tracks go on, in seconds. A track without any sound doesn't count.
    pub fn sound_secs(&self) -> f64 {
        let ends = self.tracks.values().filter(|t| t.kind == *b"soun" && t.actual > 0).map(|t| t.delay + t.actual as f64 / t.timescale as f64);
        (ends.fold(f64::MAX, f64::min) - self.file_start()).max(0.0)
    }

    /// The pieces of a track to play, by the time since the start of the file. Empty if that is
    /// all of it.
    pub fn edits(&self, track: u32) -> Vec<Edit> {
        let start = self.file_start();
        self.tracks.get(&track).into_iter().flat_map(|t| &t.edits).map(|e| Edit { at: (e.at - start).max(0.0), ..e.clone() }).collect()
    }

    pub fn is_big_endian(&self, track: u32) -> bool {
        self.tracks.get(&track).is_some_and(|t| t.big_endian)
    }

    /// Turns a time Symphonia counted into the file's time, in seconds.
    pub fn time(&self, track: u32, counted: i64) -> Option<f64> {
        let times = self.tracks.get(&track)?;
        let at = times.jumps.partition_point(|(from, _)| *from as i64 <= counted);
        let shift = at.checked_sub(1).map_or(0, |i| times.jumps[i].1 as i64 - times.jumps[i].0 as i64);
        let delay = if times.edits.is_empty() { times.delay } else { 0.0 };
        Some(delay + (counted + shift) as f64 / times.timescale as f64)
    }

    /// Seconds of audio in the track's fragments, by their indexes.
    pub fn length(&self, track: u32) -> Option<f64> {
        self.tracks.get(&track).filter(|t| t.counted > 0).map(|t| t.counted as f64 / t.timescale as f64)
    }

    /// When the file starts on its own clock, and how much of the track comes before its start.
    pub fn start(&self, track: u32) -> Option<TrackStart> {
        Some(TrackStart { file_start: self.file_start(), lead_in: self.tracks.get(&track)?.lead_in })
    }

    fn file_start(&self) -> f64 {
        self.tracks.values().map(|t| t.delay + t.first.unwrap_or(0) as f64 / t.timescale as f64).fold(f64::MAX, f64::min)
    }

    /// The file as Symphonia should see it. None if it can be read as it is.
    pub fn patched(&self, path: &Path) -> Option<View> {
        if self.patches.is_empty() && self.end == self.len {
            return None;
        }
        View::new(path, 0..self.end, self.patches.clone()).ok()
    }
}
