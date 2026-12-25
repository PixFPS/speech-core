//! WAV files, including ones a crashed recorder left unfinished and ones joined end to end.
use super::decode::TooSlow;
use super::timeline::Audio;
use super::view::View;
use anyhow::{bail, Context, Result};
use hound::{Sample, SampleFormat, WavReader};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

/// One complete WAV file, usually the only one.
struct Part {
    range: Range<u64>,
    patches: Vec<(u64, Vec<u8>)>,
    /// The length in seconds the header promises, if that is more than there is.
    cut_off_from: Option<f64>,
}

/// Adds the file's audio to `audio`. Returns the full length in seconds if the end is missing.
pub fn read(path: &Path, audio: &mut Audio) -> Result<Option<f64>> {
    let mut promised = None;
    for part in parts(path)? {
        let before = audio.secs;
        let reader = WavReader::new(BufReader::with_capacity(64 * 1024, View::new(path, part.range, part.patches)?))?;
        let spec = reader.spec();
        TooSlow::check(spec.sample_rate)?;
        match (spec.sample_format, spec.bits_per_sample) {
            (SampleFormat::Float, 32) => mix(reader, audio, |s: f32| s),
            (SampleFormat::Float, bits) => bail!("{bits}-bit float WAV"),
            (SampleFormat::Int, 16) => mix(reader, audio, |s: i16| s as f32 / 32768.0),
            (SampleFormat::Int, bits) => {
                let full_scale = ((1i64 << bits.saturating_sub(1)) as f32).max(1.0);
                mix(reader, audio, move |s: i32| s as f32 / full_scale)
            }
        }
        .with_context(|| format!("Couldn't read all of {}", path.display()))?;
        promised = part.cut_off_from.map(|secs| before + secs);
    }
    Ok(promised)
}

/// About the highest number: a recorder that wrote to a pipe or crashed never learned the size.
pub fn is_placeholder(size: u64) -> bool {
    size % 0x8000_0000 >= 0x7FFF_F000
}

fn mix<R: Read, S: Sample>(reader: WavReader<R>, audio: &mut Audio, to_f32: impl Fn(S) -> f32) -> Result<()> {
    let (rate, channels) = (reader.spec().sample_rate, reader.spec().channels.max(1) as usize);
    let mut mono = Vec::with_capacity(16 * 1024);
    let (mut sum, mut count) = (0.0, 0);
    for sample in reader.into_samples::<S>() {
        sum += to_f32(sample?);
        count += 1;
        if count == channels {
            mono.push(if channels == 1 { sum } else { sum / channels as f32 });
            (sum, count) = (0.0, 0);
            if mono.len() == mono.capacity() {
                audio.push(&mono, rate);
                mono.clear();
            }
        }
    }
    audio.push(&mono, rate);
    Ok(())
}

fn parts(path: &Path) -> Result<Vec<Part>> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut read = |at: u64| {
        let mut head = [0u8; 16];
        file.seek(SeekFrom::Start(at)).ok()?;
        let room = len.saturating_sub(at).min(16) as usize;
        file.read_exact(&mut head[..room]).ok()?;
        Some(head)
    };
    let size_at = |head: &[u8; 16], at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]) as u64;
    let is_riff = |head: &[u8; 16]| head.starts_with(b"RIFF") && &head[8..12] == b"WAVE";

    let mut parts = Vec::new();
    let mut base = 0;
    while let Some(riff) = read(base).filter(is_riff) {
        let (mut at, mut format) = (base + 12, None);
        let (start, size) = loop {
            let Some(head) = read(at).filter(|_| at + 8 <= len) else { bail!("No audio data in the WAV file") };
            let size = size_at(&head, 4);
            match &head[..4] {
                b"data" => break (at + 8, size),
                b"fmt " => format = read(at + 16).map(|f| (size_at(&f, 0), u16::from_le_bytes([f[4], f[5]]).max(1) as u64)),
                _ => {}
            }
            at += 8 + size + size % 2;
        };
        let Some((byte_rate, frame)) = format else { bail!("No format in the WAV file") };
        let there = len - start;
        // Other chunks right up to the end mean that the audio really is empty.
        let mut chunks_follow = || {
            let mut at = start;
            while let Some(head) = read(at).filter(|h| at + 8 <= len && h[..4].iter().all(|b| (0x20..0x7F).contains(b))) {
                at += 8 + size_at(&head, 4).next_multiple_of(2);
            }
            at >= len
        };
        // A recorder that crashed or wrote to a pipe left 0 or about the highest number.
        let unknown = size == 0 && there > 0 && !chunks_follow() || is_placeholder(size) && size > there;
        let mut part = Part { range: base..len, patches: Vec::new(), cut_off_from: None };
        if !unknown && size <= there {
            let end = start + size.next_multiple_of(2);
            let riff_end = base + 8 + size_at(&riff, 4).next_multiple_of(2);
            let next = [riff_end, end].into_iter().find(|at| *at >= end && read(*at).as_ref().is_some_and(is_riff));
            part.range.end = next.unwrap_or(len);
        } else {
            let whole = there / frame * frame;
            let Ok(size) = u32::try_from(whole) else { bail!("A WAV file over 4 GB without its size") };
            part.patches.push((start - 4, size.to_le_bytes().to_vec()));
        }
        if !unknown && size > there {
            part.cut_off_from = Some(size as f64 / byte_rate.max(1) as f64);
        }
        base = part.range.end;
        parts.push(part);
    }
    if parts.is_empty() {
        bail!("Not a WAV file");
    }
    Ok(parts)
}
