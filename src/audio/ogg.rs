//! Finds what is missing in a damaged Ogg file. Every page says where its audio ends and has a
//! number and a checksum. Symphonia leaves out damaged pages, but takes the next good one for
//! the direct continuation, and doesn't open a file with anything behind its last page.
use super::view::View;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const HEADER: usize = 27;
const MAX_PAGE: usize = HEADER + 255 + 255 * 255;

pub struct Layout {
    /// Just behind the last good page.
    pub end: u64,
    pub len: u64,
    /// Where pages are missing.
    pub breaks: Vec<Break>,
    /// The end of the audio was behind there, and is damaged.
    pub end_lost: bool,
    /// The streams as they come in the file.
    pub order: Vec<u32>,
    /// When the picture begins, in seconds.
    pub picture_start: Option<f64>,
    /// There is something else, and nobody here can tell when it begins.
    pub unknown_start: bool,
    largest: u64,
    /// Where damaged pages begin. Symphonia trusts their length, and gives up when that is
    /// behind the end of the file.
    damaged: Vec<u64>,
}

/// Pages are missing between two good ones of a stream.
pub struct Break {
    pub stream: u32,
    /// The time at the end of the page before, and of the one after, as the file counts it.
    pub before: u64,
    pub after: u64,
}

struct Page {
    size: usize,
    stream: u32,
    number: u32,
    /// `None` if no packet ends in it.
    time: Option<u64>,
    last: bool,
    /// How many packets end in it.
    packets: u32,
}

/// How a Theora picture counts its time.
struct Theora {
    frames_per_sec: f64,
    shift: u32,
}

/// What the first page of a stream says about it.
enum Kind {
    Theora(Theora),
    /// Its start is known elsewhere, or doesn't matter.
    Other,
    Unknown,
}

fn kind(first: &[u8]) -> Kind {
    if let (true, Some(head)) = (first.starts_with(b"\x80theora"), first.get(..42)) {
        let number = |at: usize| f64::from(u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]));
        let frames_per_sec = number(22) / number(26);
        if frames_per_sec.is_finite() && frames_per_sec > 0.0 {
            return Kind::Theora(Theora { frames_per_sec, shift: u32::from(u16::from_be_bytes([head[40], head[41]]) >> 5 & 31) });
        }
    }
    let known: [&[u8]; 6] = [b"\x01vorbis", b"OpusHead", b"\x7FFLAC", b"fLaC", b"fishead\0", b"\x80kate"];
    if known.iter().any(|k| first.starts_with(k)) { Kind::Other } else { Kind::Unknown }
}

/// A stream so far.
struct Stream {
    id: u32,
    number: u32,
    time: u64,
    broken: bool,
    ended: bool,
}

impl Layout {
    /// `None` for anything but an Ogg file.
    pub fn read(path: &Path) -> Option<Self> {
        let mut file = File::open(path).ok()?;
        let mut head = [0; 4];
        file.read_exact(&mut head).ok()?;
        if &head != b"OggS" {
            return None;
        }
        file.rewind().ok()?;
        let mut layout = Self { end: 0, len: file.metadata().ok()?.len(), breaks: Vec::new(), end_lost: false, order: Vec::new(), picture_start: None, unknown_start: false, largest: 0, damaged: Vec::new() };
        let mut streams: Vec<Stream> = Vec::new();
        let mut pictures: Vec<(u32, Theora)> = Vec::new();
        let (mut buf, mut at, mut start) = (Vec::with_capacity(1 << 20), 0, 0u64);
        loop {
            if buf.len() - at < MAX_PAGE {
                buf.drain(..at);
                start += at as u64;
                at = 0;
                let more = (1 << 20) - buf.len() as u64;
                file.by_ref().take(more).read_to_end(&mut buf).ok()?;
            }
            let Some(found) = buf[at..].windows(4).position(|w| w == b"OggS") else {
                if start + buf.len() as u64 >= layout.len {
                    break;
                }
                at = buf.len().saturating_sub(3).max(at);
                continue;
            };
            if found > 0 && buf.len() - at - found < MAX_PAGE && start + (buf.len() as u64) < layout.len {
                at += found;
                continue;
            }
            at += found;
            let Some(page) = read_page(&buf[at..]) else {
                layout.damaged.push(start + at as u64);
                at += 1;
                continue;
            };
            if page.number == 0 {
                match kind(&buf[at + HEADER + usize::from(buf[at + 26])..at + page.size]) {
                    Kind::Theora(theora) => pictures.push((page.stream, theora)),
                    Kind::Unknown => layout.unknown_start = true,
                    Kind::Other => {}
                }
            }
            // The first page with a time says when its last picture ends.
            if let Some(n) = pictures.iter().position(|(id, _)| *id == page.stream && page.time.is_some_and(|t| t > 0)) {
                let (theora, time) = (pictures.remove(n).1, page.time.unwrap_or(0));
                let last = (time >> theora.shift) + (time & ((1 << theora.shift) - 1));
                let start = last.saturating_sub(page.packets.into()) as f64 / theora.frames_per_sec;
                layout.picture_start = Some(layout.picture_start.map_or(start, |s| s.min(start)));
            }
            at += page.size;
            layout.end = start + at as u64;
            layout.largest = layout.largest.max(page.size as u64);
            layout.add(&mut streams, &page);
        }
        layout.order = streams.iter().map(|s| s.id).collect();
        layout.end_lost = streams.iter().any(|s| !s.ended) && layout.something_behind(&mut file).unwrap_or(false);
        Some(layout)
    }

    /// The file without its damaged pages and what is behind the last one, if there is any.
    pub fn repaired(&self, path: &Path) -> Option<View> {
        let whole = self.end == self.len && self.damaged.is_empty();
        if whole || self.end == 0 {
            return None;
        }
        View::new(path, 0..self.end, self.damaged.iter().map(|&at| (at, vec![0; 4])).collect()).ok()
    }

    fn add(&mut self, streams: &mut Vec<Stream>, page: &Page) {
        let Some(stream) = streams.iter_mut().find(|s| s.id == page.stream) else {
            streams.push(Stream { id: page.stream, number: page.number, time: page.time.unwrap_or(0), broken: false, ended: page.last });
            return;
        };
        stream.broken |= page.number > stream.number.saturating_add(1);
        stream.number = page.number;
        stream.ended |= page.last;
        if let Some(time) = page.time {
            if std::mem::take(&mut stream.broken) {
                self.breaks.push(Break { stream: page.stream, before: stream.time, after: time });
            }
            stream.time = time;
        }
    }

    /// Whether there is data behind the last good page. Not zeros, which recorders reserve, and
    /// not the start of a page that the file was cut off in: nobody knows what came after.
    fn something_behind(&self, file: &mut File) -> Option<bool> {
        file.seek(SeekFrom::Start(self.end)).ok()?;
        let mut head = Vec::new();
        file.by_ref().take(MAX_PAGE as u64).read_to_end(&mut head).ok()?;
        let begun = b"OggS".starts_with(&head[..head.len().min(4)]) && size_of_page(&head).is_none_or(|size| size > head.len());
        if begun && self.len - self.end < 2 * self.largest {
            return Some(false);
        }
        let mut buf = [0; 64 * 1024];
        let mut data = head.iter().any(|b| *b != 0);
        while !data {
            match file.read(&mut buf).ok()? {
                0 => break,
                n => data = buf[..n].iter().any(|b| *b != 0),
            }
        }
        Some(data)
    }
}

/// The tracks of an Ogg file that lie side by side, in order: the first page of each comes before
/// all else. In joined files, the next one only begins later.
pub fn tracks(path: &Path) -> Vec<u32> {
    let mut head = Vec::new();
    let _ = File::open(path).and_then(|file| file.take(4 * MAX_PAGE as u64).read_to_end(&mut head));
    let (mut tracks, mut at) = (Vec::new(), 0);
    while let Some(page) = read_page(&head[at..]).filter(|page| page.number == 0) {
        tracks.push(page.stream);
        at += page.size;
    }
    tracks
}

/// `None` if it isn't one, or not all of its table is there.
fn size_of_page(data: &[u8]) -> Option<usize> {
    let table = HEADER + usize::from(*data.get(26)?);
    (data.starts_with(b"OggS") && data[4] == 0 && data[5] & 0xF8 == 0).then_some(())?;
    Some(table + data.get(HEADER..table)?.iter().map(|&n| usize::from(n)).sum::<usize>())
}

fn read_page(data: &[u8]) -> Option<Page> {
    let size = size_of_page(data)?;
    let page = data.get(..size)?;
    let number = |at: usize| u32::from_le_bytes([page[at], page[at + 1], page[at + 2], page[at + 3]]);
    // The checksum counts itself as zeros.
    let sum = checksum(checksum(checksum(0, &page[..22]), &[0; 4]), &page[26..]);
    if sum != number(22) {
        return None;
    }
    let time = u64::from(number(6)) | u64::from(number(10)) << 32;
    let packets = page[HEADER..HEADER + usize::from(page[26])].iter().filter(|&&n| n < 255).count() as u32;
    Some(Page { packets, size, stream: number(14), number: number(18), time: Some(time).filter(|t| *t != u64::MAX), last: page[5] & 4 != 0 })
}

const TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut value, mut bit) = ((i as u32) << 24, 0);
        while bit < 8 {
            value = if value & 0x8000_0000 == 0 { value << 1 } else { value << 1 ^ 0x04C1_1DB7 };
            bit += 1;
        }
        table[i] = value;
        i += 1;
    }
    table
};

fn checksum(sum: u32, data: &[u8]) -> u32 {
    data.iter().fold(sum, |sum, &b| sum << 8 ^ TABLE[((sum >> 24) as u8 ^ b) as usize])
}
