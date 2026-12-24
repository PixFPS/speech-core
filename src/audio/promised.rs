//! How long the audio of an AVI, Flash or Windows Media file is meant to be. FFmpeg reads one that
//! was cut off to its end, takes that for the whole length and says nothing.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const ASF_HEADER: [u8; 16] = *b"\x30\x26\xB2\x75\x8E\x66\xCF\x11\xA6\xD9\x00\xAA\x00\x62\xCE\x6C";
const ASF_DATA: [u8; 16] = *b"\x36\x26\xB2\x75\x8E\x66\xCF\x11\xA6\xD9\x00\xAA\x00\x62\xCE\x6C";
const ASF_FILE: [u8; 16] = *b"\xA1\xDC\xAB\x8C\x47\xA9\xCF\x11\x8E\xE4\x00\xC0\x0C\x20\x53\x65";
/// The descriptions at the start are never this long.
const MOST: u64 = 16 << 20;

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(data.get(at..at + 8)?.try_into().ok()?))
}

/// Seconds the file states for this audio track, if the file is shorter than it says itself.
pub fn length_if_cut_off(path: &Path, track_index: usize) -> Option<f64> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let head = read_at(&mut file, 0, 24)?;
    if head.starts_with(&ASF_HEADER) {
        asf(&mut file, len)
    } else if is_avi(&head) {
        avi(&mut file, len, track_index)
    } else if head.starts_with(b"FLV") {
        flv(&read_at(&mut file, 0, 64 << 10)?, len)
    } else {
        None
    }
}

/// Whether a transport stream stops in the middle of a packet or of a piece of audio. Each piece
/// is spread over several packets and says how long it is.
pub fn ends_inside_audio(path: &Path) -> Option<bool> {
    let mut file = File::open(path).ok()?;
    let head = read_at(&mut file, 0, 600)?;
    let packets = |first: usize, size: usize| (0..3).all(|n| head.get(first + n * size) == Some(&0x47));
    let (first, size) = [(0, 188), (4, 192)].into_iter().find(|(first, size)| packets(*first, *size))?;
    let from = file.metadata().ok()?.len().saturating_sub(4 << 20) / size as u64 * size as u64;
    // Bytes that each track's last piece still lacks.
    let mut lacks = std::collections::HashMap::new();
    for packet in read_at(&mut file, from, 5 << 20)?.chunks(size).map(|p| p.get(first..).unwrap_or_default()) {
        if packet.first() != Some(&0x47) {
            break;
        }
        if packet.len() < 188 {
            return Some(true);
        }
        let (track, extra) = (u16::from_be_bytes([packet[1] & 0x1F, packet[2]]), if packet[3] & 0x20 != 0 { 1 + packet[4] as usize } else { 0 });
        let data = if packet[3] & 0x10 != 0 { packet.get(4 + extra..).unwrap_or_default() } else { &[] };
        if packet[1] & 0x40 != 0 {
            match data {
                [0, 0, 1, 0xBD | 0xC0..=0xDF | 0xFD, a, b, ..] if [*a, *b] != [0, 0] => lacks.insert(track, 6 + i64::from(u16::from_be_bytes([*a, *b]))),
                _ => lacks.remove(&track),
            };
        }
        if let Some(lacks) = lacks.get_mut(&track) {
            *lacks -= data.len() as i64;
        }
    }
    Some(lacks.values().any(|bytes| *bytes > 0))
}

/// The facts at the start are names with a number each.
fn flv(head: &[u8], len: u64) -> Option<f64> {
    let fact = |name: &str| {
        let named: Vec<u8> = [&(name.len() as u16).to_be_bytes()[..], name.as_bytes(), &[0]].concat();
        let at = head.windows(named.len()).position(|w| w == named)? + named.len();
        Some(f64::from_be_bytes(head.get(at..at + 8)?.try_into().ok()?))
    };
    fact("duration").filter(|secs| secs.is_finite() && *secs > 0.0 && fact("filesize").is_some_and(|size| size > len as f64))
}

fn read_at(file: &mut File, at: u64, size: u64) -> Option<Vec<u8>> {
    file.seek(SeekFrom::Start(at)).ok()?;
    let mut data = Vec::new();
    file.take(size.min(MOST)).read_to_end(&mut data).ok()?;
    Some(data)
}

fn is_avi(head: &[u8]) -> bool {
    head.starts_with(b"RIFF") && head.get(8..11) == Some(b"AVI")
}

fn avi(file: &mut File, len: u64, track_index: usize) -> Option<f64> {
    // One of more than a gigabyte has several parts. The last byte of an odd one may be missing.
    let mut end = 0;
    while end + 12 <= len {
        let head = read_at(file, end, 12)?;
        if !is_avi(&head) {
            break;
        }
        let size = u64::from(u32_at(&head, 4)?);
        end += 8 + size + size % 2;
    }
    if end <= len + 1 {
        return None;
    }
    let list = read_at(file, 12, 12)?;
    if !list.starts_with(b"LIST") || &list[8..] != b"hdrl" {
        return None;
    }
    let described = read_at(file, 24, u64::from(u32_at(&list, 4)?).checked_sub(4)?)?;
    let sound = chunks(&described)
        .filter(|(kind, data)| *kind == *b"LIST" && data.starts_with(b"strl"))
        .filter_map(|(_, data)| chunks(&data[4..]).find(|(kind, _)| *kind == *b"strh").map(|(_, data)| data))
        .filter(|header| header.starts_with(b"auds"))
        .nth(track_index)?;
    let number = |at| u32_at(sound, at).map(f64::from);
    let secs = number(32)? * number(20)? / number(24)?;
    (secs.is_finite() && secs > 0.0).then_some(secs)
}

fn chunks(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let kind = data.get(..4)?.try_into().ok()?;
        let size = u32_at(data, 4)? as usize;
        let content = data.get(8..8usize.checked_add(size)?)?;
        data = data.get(8 + size + size % 2..).unwrap_or_default();
        Some((kind, content))
    })
}

fn asf(file: &mut File, len: u64) -> Option<f64> {
    let header = u64_at(&read_at(file, 0, 24)?, 16)?;
    let data = read_at(file, header, 24)?;
    if !data.starts_with(&ASF_DATA) || header.checked_add(u64_at(&data, 16)?)? <= len {
        return None;
    }
    let described = read_at(file, 30, header.checked_sub(30)?)?;
    let mut rest = &described[..];
    while !rest.starts_with(&ASF_FILE) {
        rest = rest.get(usize::try_from(u64_at(rest, 16)?).ok()?.max(24)..)?;
    }
    // In 100 nanoseconds, with the milliseconds that players wait first.
    let secs = u64_at(rest, 64)? as f64 / 1e7 - u64_at(rest, 80)? as f64 / 1e3;
    (secs > 0.0).then_some(secs)
}
