//! Reads around damage in Matroska and WebM files.
//!
//! Symphonia 0.6 can't get past a damaged part: where an element doesn't belong it goes back
//! to that element's start, so every retry fails at the same byte. This walks the file's
//! clusters and blocks itself, looks for the next sound block after a damaged part, and hands
//! Symphonia a stream of only the sound ones.
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use symphonia::core::io::{MediaSource, ReadOnlySource};

const EBML: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const INFO: u32 = 0x1549_A966;
const TIMESTAMP_SCALE: u32 = 0x2A_D7B1;
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const TRACK_TYPE: u32 = 0x83;
const AUDIO: u64 = 2;
const CLUSTER: u32 = 0x1F43_B675;
const TIMESTAMP: u32 = 0xE7;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const CRC: u32 = 0xBF;
const VOID: u32 = 0xEC;
const POSITION: u32 = 0xA7;
const PREV_SIZE: u32 = 0xAB;
/// Silent tracks, seek head, cues, chapters, tags and attachments: skipped by their size.
const SKIPPED: [u32; 6] = [0x5854, 0x114D_9B74, 0x1C53_BB6B, 0x1043_A770, 0x1254_C367, 0x1941_A469];

/// Bytes that decide whether an element is plausible: two headers and a block's track and time.
const HEAD: usize = 32;
const CHUNK: usize = 64 * 1024;

pub struct SoundParts {
    pub source: Box<dyn MediaSource>,
    /// Seconds into the file where the first damaged part is, if sound blocks follow it.
    pub damaged_at: Option<f64>,
    /// About how many seconds the unreadable end of the file would hold.
    pub unread_secs: f64,
}

#[derive(Clone, Copy)]
struct Element {
    id: u32,
    data: u64,
    /// None when the file leaves the size open, as live recorders do.
    end: Option<u64>,
}

/// A variable-length number and its length. `keep_marker` is for element IDs.
fn vint(bytes: &[u8], max_len: usize, keep_marker: bool) -> Option<(u64, usize)> {
    let first = *bytes.first()?;
    let len = first.leading_zeros() as usize + 1;
    if len > max_len || bytes.len() < len {
        return None;
    }
    let start = if keep_marker { first as u64 } else { first as u64 & ((1 << (8 - len)) - 1) };
    Some((bytes[1..len].iter().fold(start, |v, b| v << 8 | *b as u64), len))
}

fn element(at: u64, head: &[u8]) -> Option<Element> {
    let (id, id_len) = vint(head, 4, true)?;
    let (size, size_len) = vint(&head[id_len..], 8, false)?;
    let data = at + (id_len + size_len) as u64;
    let end = if size == (1 << (7 * size_len)) - 1 { None } else { Some(data.checked_add(size)?) };
    Some(Element { id: id as u32, data, end })
}

struct Walker {
    file: BufReader<File>,
    pos: u64,
    /// End of the file, or of the segment if that comes first.
    end: u64,
    tracks: Vec<u64>,
    audio_tracks: Vec<u64>,
}

/// Audio after a lost cluster start. Its time is a guess until the next cluster gives one.
struct Guess {
    piece: usize,
    track: u64,
    /// The last block's time by the guess, and its distance from the one before.
    last: i64,
    step: i64,
}

impl Walker {
    /// Fills as much of `buf` as the file has from `at` on.
    fn read<'b>(&mut self, at: u64, buf: &'b mut [u8]) -> &'b [u8] {
        let mut got = 0;
        if self.file.seek_relative(at as i64 - self.pos as i64).is_ok() {
            self.pos = at;
            let room = buf.len().min(self.end.saturating_sub(at) as usize);
            while let Ok(n @ 1..) = self.file.read(&mut buf[got..room]) {
                got += n;
            }
            self.pos += got as u64;
        }
        &buf[..got]
    }

    fn element(&mut self, at: u64) -> Option<Element> {
        element(at, self.read(at, &mut [0; HEAD]))
    }

    fn uint(&mut self, el: &Element) -> Option<u64> {
        let len = el.end?.checked_sub(el.data).filter(|n| *n <= 8)? as usize;
        let mut buf = [0; 8];
        let bytes = self.read(el.data, &mut buf[..len]);
        (bytes.len() == len).then(|| bytes.iter().fold(0, |v, b| v << 8 | *b as u64))
    }

    fn children(&mut self, parent: &Element) -> Vec<Element> {
        let (mut at, mut found) = (parent.data, Vec::new());
        while parent.end.is_some_and(|end| at < end) {
            let Some(el) = self.element(at) else { break };
            let Some(end) = el.end else { break };
            found.push(el);
            at = end;
        }
        found
    }

    /// The element at `at`, if it can be one that belongs in a segment or cluster.
    fn plausible(&self, at: u64, head: &[u8]) -> Option<Element> {
        let el = element(at, head)?;
        let inner = head.get((el.data - at) as usize..)?;
        let size = el.end.map(|end| end - el.data);
        let fits = el.end.is_some_and(|end| end <= self.end);
        let ok = match el.id {
            CLUSTER => matches!(element(0, inner)?.id, TIMESTAMP | CRC | VOID | POSITION | PREV_SIZE),
            SIMPLE_BLOCK => fits && size > Some(3) && self.tracks.contains(&vint(inner, 8, false)?.0),
            // Starts with its block, or with one of the block's properties.
            BLOCK_GROUP => fits && matches!(element(0, inner)?.id, BLOCK | 0x9B | 0xFA | 0xFB | 0xA2 | 0xA4 | 0x75A1),
            TIMESTAMP | POSITION | PREV_SIZE => fits && matches!(size, Some(1..=8)),
            CRC => size == Some(4),
            id => fits && (matches!(id, VOID | INFO | TRACKS) || SKIPPED.contains(&id)),
        };
        ok.then_some(el)
    }

    fn sound(&mut self, at: u64) -> Option<Element> {
        let mut buf = [0; HEAD];
        let len = self.read(at, &mut buf).len();
        self.plausible(at, &buf[..len])
    }

    /// The next place after damage where a cluster or block starts and another element follows it.
    fn resume(&mut self, mut from: u64) -> Option<u64> {
        let mut buf = vec![0; CHUNK + HEAD];
        while from < self.end {
            let len = self.read(from, &mut buf).len();
            for i in 0..len.min(CHUNK) {
                if !matches!(buf[i], 0x1F | 0xA3 | 0xA0 | 0xE7) {
                    continue;
                }
                let at = from + i as u64;
                let Some(el) = self.plausible(at, &buf[i..len.min(i + HEAD)]) else { continue };
                let next = if el.id == CLUSTER { el.data } else { el.end? };
                if next == self.end || self.sound(next).is_some() {
                    return Some(at);
                }
            }
            if len < CHUNK {
                return None;
            }
            from += CHUNK as u64;
        }
        None
    }

    /// A block's track, and its time within its cluster.
    fn block_time(&mut self, el: &Element) -> Option<(u64, i64)> {
        let block = match el.id {
            BLOCK_GROUP => self.children(el).into_iter().find(|c| c.id == BLOCK)?,
            _ => *el,
        };
        let mut buf = [0; 10];
        let head = self.read(block.data, &mut buf);
        let (track, len) = vint(head, 8, false)?;
        Some((track, i16::from_be_bytes([*head.get(len)?, *head.get(len + 1)?]) as i64))
    }
}

/// None if this isn't a Matroska file whose track list can be read. `start_only` leaves out all
/// but the first cluster, for when only the tracks matter.
pub fn sound_parts(path: &Path, start_only: bool) -> Option<SoundParts> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let mut start = vec![0; CHUNK];
    let read = file.read(&mut start).ok()?;
    let at = start[..read].windows(4).position(|w| w == EBML.to_be_bytes())? as u64;
    file.rewind().ok()?;
    let mut w = Walker { file: BufReader::with_capacity(CHUNK, file), pos: 0, end: len, tracks: Vec::new(), audio_tracks: Vec::new() };

    let header = w.element(at)?;
    let segment = w.element(header.end?).filter(|el| el.id == SEGMENT)?;
    w.end = segment.end.unwrap_or(len).min(len);

    let mut pieces = Pieces { file: File::open(path).ok()?, todo: VecDeque::new() };
    pieces.file(at, header.end?);
    pieces.made_up(open_ended(SEGMENT));
    let mut scale = 1_000_000;
    let mut pos = segment.data;
    while w.tracks.is_empty() {
        let el = w.sound(pos)?;
        let end = el.end?;
        match el.id {
            INFO => {
                let found = w.children(&el).into_iter().find(|c| c.id == TIMESTAMP_SCALE);
                scale = found.and_then(|c| w.uint(&c)).filter(|s| *s > 0).unwrap_or(scale);
                pieces.file(pos, end);
            }
            TRACKS => {
                for entry in w.children(&el) {
                    if entry.id == TRACK_ENTRY {
                        let fields = w.children(&entry);
                        let mut field = |id| fields.iter().find(|c| c.id == id).and_then(|c| w.uint(c));
                        let (number, kind) = (field(TRACK_NUMBER), field(TRACK_TYPE));
                        w.tracks.extend(number);
                        w.audio_tracks.extend(number.filter(|_| kind == Some(AUDIO)));
                    }
                }
                if w.tracks.is_empty() {
                    return None;
                }
                pieces.file(pos, end);
            }
            CLUSTER => return None,
            _ => {}
        }
        pos = end;
    }

    let secs = |ticks: i64| ticks as f64 * scale as f64 / 1e9;
    let second = (1_000_000_000 / scale) as i64;
    let (mut cluster_time, mut last) = (0i64, 0i64);
    let mut damaged_at = None;
    // After damage, whether a cluster start is among what was lost.
    let mut time_unsure = false;
    let mut lost_bytes = 0;
    let mut in_cluster = false;
    // The cluster piece whose time is a guess, until its first audio block.
    let mut guessing: Option<usize> = None;
    let mut guess: Option<Guess> = None;
    while pos < w.end {
        let Some(el) = w.sound(pos) else {
            let Some(next) = w.resume(pos + 1) else { break };
            damaged_at.get_or_insert(secs(last));
            lost_bytes = next - pos;
            guess = None;
            (pos, time_unsure, in_cluster) = (next, true, false);
            continue;
        };
        let end = el.end.unwrap_or(el.data);
        match el.id {
            CLUSTER => {
                pos = el.data;
                continue;
            }
            TIMESTAMP => {
                cluster_time = w.uint(&el).unwrap_or(0) as i64;
                (time_unsure, in_cluster) = (false, false);
                if start_only && last > 0 {
                    break;
                }
            }
            SIMPLE_BLOCK | BLOCK_GROUP => {
                let mut unsure = false;
                if let Some((track, time)) = w.block_time(&el) {
                    if time_unsure && cluster_time + time < last - second {
                        // Another cluster's: the time that the lost bytes would have taken.
                        cluster_time = last - time + (last as f64 * lost_bytes as f64 / pos as f64) as i64;
                    }
                    unsure = std::mem::take(&mut time_unsure);
                    let now = cluster_time + time;
                    if let Some(g) = guess.as_mut().filter(|g| g.track == track) {
                        if in_cluster {
                            (g.step, g.last) = (now - g.last, now);
                        } else {
                            // The first block of the next cluster follows right after the last one.
                            let off = now - (g.last + g.step);
                            if off.abs() > second / 10 {
                                pieces.move_cluster(g.piece, off);
                            }
                            guess = None;
                        }
                    }
                    last = last.max(now);
                }
                if !in_cluster {
                    pieces.cluster(cluster_time);
                    in_cluster = true;
                    guessing = unsure.then(|| pieces.todo.len() - 1);
                }
                // The first audio block of a cluster whose start is lost begins the guess.
                if let Some(piece) = guessing {
                    if let Some((track, time)) = w.block_time(&el).filter(|(t, _)| w.audio_tracks.contains(t)) {
                        guess = Some(Guess { piece, track, last: cluster_time + time, step: 0 });
                        guessing = None;
                    }
                }
                pieces.file(pos, end);
            }
            _ => {}
        }
        pos = end;
    }
    let unread_secs = secs(last) * w.end.saturating_sub(pos) as f64 / pos.max(1) as f64;
    Some(SoundParts { source: Box::new(ReadOnlySource::new(pieces)), damaged_at, unread_secs })
}

/// The start of an element whose size is left open.
fn open_ended(id: u32) -> Vec<u8> {
    [&id.to_be_bytes()[..], &[0x01], &[0xFF; 7]].concat()
}

enum Piece {
    /// A cluster's start, with its time.
    Cluster(i64),
    Bytes(Vec<u8>),
    File(u64, u64),
}

/// Parts of a file and made-up headers, read as one stream.
struct Pieces {
    file: File,
    todo: VecDeque<Piece>,
}

impl Pieces {
    fn made_up(&mut self, bytes: Vec<u8>) {
        self.todo.push_back(Piece::Bytes(bytes));
    }

    fn cluster(&mut self, time: i64) {
        self.todo.push_back(Piece::Cluster(time));
    }

    fn move_cluster(&mut self, piece: usize, by: i64) {
        if let Some(Piece::Cluster(time)) = self.todo.get_mut(piece) {
            *time += by;
        }
    }

    fn file(&mut self, from: u64, to: u64) {
        match self.todo.back_mut() {
            Some(Piece::File(_, end)) if *end == from => *end = to,
            _ => self.todo.push_back(Piece::File(from, to)),
        }
    }
}

impl Read for Pieces {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while let Some(piece) = self.todo.front_mut() {
            if let Piece::Cluster(time) = piece {
                let time = (*time).max(0) as u64;
                *piece = Piece::Bytes([open_ended(CLUSTER), vec![TIMESTAMP as u8, 0x88], time.to_be_bytes().to_vec()].concat());
            }
            let n = match piece {
                Piece::Cluster(_) => 0,
                Piece::Bytes(bytes) => {
                    let n = bytes.len().min(buf.len());
                    buf[..n].copy_from_slice(&bytes[..n]);
                    bytes.drain(..n);
                    n
                }
                Piece::File(from, to) => {
                    let room = buf.len().min((*to - *from) as usize);
                    self.file.seek(SeekFrom::Start(*from))?;
                    let n = self.file.read(&mut buf[..room])?;
                    *from += n as u64;
                    n
                }
            };
            if n > 0 || buf.is_empty() {
                return Ok(n);
            }
            self.todo.pop_front();
        }
        Ok(0)
    }
}
