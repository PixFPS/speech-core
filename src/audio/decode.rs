//! Reads a file's audio track into 16 kHz mono, with FFmpeg or without, and keeps track of
//! what could not be read.
use super::media_check::refuse_playlist;
use super::timeline::{MAX_SILENCE_SECS, place, Audio, Mark, Placement};
use super::view::View;
use super::{find_ffmpeg, mkv, mp4, ogg, promised, symphonia_audio_tracks, wav};
use anyhow::{anyhow, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::ops::Range;
use std::path::{Path, PathBuf};
use crate::program;
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_PCM_F32BE, CODEC_ID_PCM_F32LE, CODEC_ID_PCM_F64BE, CODEC_ID_PCM_F64LE, CODEC_ID_PCM_S24BE, CODEC_ID_PCM_S24LE, CODEC_ID_PCM_S32BE, CODEC_ID_PCM_S32LE, CODEC_ID_VORBIS,
};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::well_known::{FORMAT_ID_ADTS, FORMAT_ID_FLAC, FORMAT_ID_MKV, FORMAT_ID_MP1, FORMAT_ID_MP2, FORMAT_ID_MP3};
use symphonia::core::formats::{FormatId, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream, ReadBytes, ReadOnlySource};
use symphonia::core::packet::Packet;
use symphonia::core::units::{Duration, TimeBase, Timestamp};

/// Damaged data can fail once per byte. Past this the reader isn't getting anywhere.
const MAX_ERRORS_IN_A_ROW: u32 = 100_000;

/// Losing less than this isn't worth a warning. Lengths in good files are off by less too.
const MEANINGFUL_SECS: f64 = 2.0;

/// Slower audio has no speech in it. A header that says so is damaged, and would turn an hour
/// into days that don't fit in memory.
const SLOWEST_RATE: u32 = 1000;

/// The file claims so few samples a second. FFmpeg would believe it too.
#[derive(Debug)]
pub struct TooSlow(u32);

impl TooSlow {
    pub fn check(rate: u32) -> Result<()> {
        if rate < SLOWEST_RATE { Err(Self(rate).into()) } else { Ok(()) }
    }
}

impl std::fmt::Display for TooSlow {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "The file is damaged: it says that it has {} a second", crate::errors::count(self.0.into(), "sample"))
    }
}

impl std::error::Error for TooSlow {}

pub struct DecodedAudio {
    /// 16 kHz mono.
    pub samples: Vec<f32>,
    /// Set when a meaningful part of the audio is missing because the file is damaged or cut
    /// off: a sentence for the user, without the final period.
    pub warning: Option<String>,
    /// Seconds of audio that came from the file, without the silence that keeps times right.
    real_secs: f64,
    /// FFmpeg reported a problem with the file.
    complained: bool,
}

impl std::ops::Deref for DecodedAudio {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.samples
    }
}

/// The track is there but holds nothing, unlike one that is damaged. A silent recording does
/// have audio.
#[derive(Debug)]
pub struct NoAudio(pub PathBuf);

impl std::fmt::Display for NoAudio {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "There is no audio in {}", self.0.display())
    }
}

impl std::error::Error for NoAudio {}

/// Decodes any audio or video file's chosen audio track into 16 kHz mono f32 samples.
/// Uses pure Rust when possible, and FFmpeg for videos, further tracks and other codecs.
pub fn decode_audio_to_16k_mono(path: &Path, track_index: usize, ffmpeg_override: &str) -> Result<Vec<f32>> {
    Ok(decode_audio_checked(path, track_index, ffmpeg_override)?.samples)
}

/// `decode_audio_to_16k_mono`, plus a warning when part of the audio could not be read.
pub fn decode_audio_checked(path: &Path, track_index: usize, ffmpeg_override: &str) -> Result<DecodedAudio> {
    refuse_playlist(path)?;
    let audio = decode_best(path, track_index, ffmpeg_override)?;
    // Never pass off a file that gave nothing as a recording of silence.
    if audio.samples.is_empty() {
        return Err(NoAudio(path.to_path_buf()).into());
    }
    Ok(audio)
}

fn decode_best(path: &Path, track_index: usize, ffmpeg_override: &str) -> Result<DecodedAudio> {
    // By what is in the file. Its name can say anything.
    if track_index == 0 && matches!(start_of(path)[..], [b'R', b'I' | b'F', b'F' | b'6', b'F' | b'4', _, _, _, _, b'W', b'A', b'V', b'E', ..]) {
        match decode_wav(path) {
            Err(e) if !e.is::<TooSlow>() => {}
            read => return read,
        }
    }
    let ffmpeg = find_ffmpeg(ffmpeg_override);
    let built_in = || decode_via_symphonia(path, track_index);
    let without_ffmpeg = |advice: String| {
        built_in().map_err(|e| match e.is::<TooSlow>() {
            // FFmpeg wouldn't help.
            true => e,
            false => e.context(format!("Can't read the audio in {} without FFmpeg. {advice}", path.display())),
        })
    };
    if let Some(Err(damaged)) = ffmpeg.as_deref().map(|ffmpeg| program::check(ffmpeg, program::FFMPEG_ADVICE)) {
        return without_ffmpeg(format!("{damaged:#}"));
    }
    let mp4_is_damaged = || mp4::Layout::read(path).is_some_and(|l| l.damaged_at.is_some());
    match ffmpeg {
        Some(ffmpeg) if track_index > 0 || has_more_than_sound(path) => {
            let with_ffmpeg = || decode_via_ffmpeg(&ffmpeg, path, track_index);
            match decode_in_parts(&ffmpeg, path, track_index).map_or_else(with_ffmpeg, Ok) {
                // It can also stop at a damaged fragment without a word, or leave one out.
                Ok(audio) if !audio.complained
                    && !mp4_is_damaged()
                    && ogg::Layout::read(path).is_none_or(|l| l.breaks.is_empty() && !l.end_lost) => Ok(audio),
                // FFmpeg lost something. The built-in reader often gets more out of a damaged file.
                first => fuller(first, with_ffmpeg, built_in, 0.1),
            }
        }
        Some(ffmpeg) => {
            let with_ffmpeg = || decode_via_ffmpeg(&ffmpeg, path, track_index);
            match built_in() {
                Ok(audio) if !audio.samples.is_empty() && audio.warning.is_none() => Ok(audio),
                Err(e) if e.is::<TooSlow>() => Err(e),
                // An MP4 file lists its parts. If they are all there, and FFmpeg gets as much and
                // has no complaint, then only something after the end is odd.
                Ok(audio) if mp4::Layout::read(path).is_some() && !mp4_is_damaged() => {
                    let real_secs = audio.real_secs;
                    drop(audio);
                    match with_ffmpeg() {
                        Ok(audio) if !audio.complained && audio.warning.is_none() && audio.real_secs + 0.1 >= real_secs => Ok(audio),
                        second => fuller(second, with_ffmpeg, built_in, 1.0),
                    }
                }
                first => fuller(first, built_in, with_ffmpeg, -1.0),
            }
        }
        None => without_ffmpeg(format!("{}, then try again.", crate::models::install_hint("FFmpeg"))),
    }
}

/// Whether the file has a picture or several tracks. FFmpeg reads those better.
fn has_more_than_sound(path: &Path) -> bool {
    start_of(path).starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
        || only_for_ffmpeg(path).is_some()
        || ogg::tracks(path).len() > 1
        || mp4::Layout::read(path).is_some_and(|l| l.has_more_than_sound())
}

/// The result with more real audio. The second may have `allowance` seconds less and still win,
/// Only one is in memory at a time: long recordings are large.
fn fuller(
    first: Result<DecodedAudio>,
    again: impl Fn() -> Result<DecodedAudio>,
    second: impl Fn() -> Result<DecodedAudio>,
    allowance: f64,
) -> Result<DecodedAudio> {
    let real_secs = match first {
        Ok(audio) => audio.real_secs,
        Err(e) => return second().map_err(|_| e),
    };
    match second() {
        Ok(audio) if audio.real_secs + allowance >= real_secs => Ok(audio),
        _ => again(),
    }
}

pub fn extract_track_to_wav(src: &Path, track_index: usize, dest_wav: &Path, ffmpeg_override: &str) -> Result<DecodedAudio> {
    let audio = decode_audio_checked(src, track_index, ffmpeg_override)?;
    super::write_wav_16k(dest_wav, &audio.samples)?;
    Ok(audio)
}

pub fn decode_wav_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    Ok(decode_wav(path)?.samples)
}

fn decode_wav(path: &Path) -> Result<DecodedAudio> {
    let mut audio = Audio::default();
    let promised = wav::read(path, &mut audio)?;
    let real_secs = audio.real_secs;
    let warning = promised.filter(|secs| secs - real_secs > MEANINGFUL_SECS).map(|secs| ends_early(real_secs, secs));
    Ok(DecodedAudio { samples: audio.finish(&[]), warning, real_secs, complained: false })
}

/// One audio track, or the part of it that one of several joined files holds.
#[derive(Default)]
struct TrackRead {
    audio: Audio,
    marks: Vec<Mark>,
    /// Time zero of the file, and the part of the track before its real start.
    file_start: f64,
    lead_in: f64,
    /// How long the container says the file is.
    length: Option<f64>,
    any_packet: bool,
    /// Seconds the file should still have after the last packet.
    missing_end: f64,
    /// Times are only counted up, as in MP3, so they say nothing about gaps.
    counted_times: bool,
    /// Lost audio always shows as a gap in the times.
    exact_times: bool,
    damaged: bool,
    /// Seconds of silence that stand in for packets the decoder couldn't read.
    unreadable: f64,
    /// The reader stopped at damage with about this many seconds of file left.
    gave_up_before: f64,
    /// Where the container is first damaged, in seconds from the file's start.
    damaged_at: Option<f64>,
    /// Seconds of audio before the first packet that failed.
    stumbled_at: Option<f64>,
    /// Set once files are joined, for all of them.
    joined: Option<Placement>,
    /// The pieces to play, if that isn't the whole track.
    edits: Vec<mp4::Edit>,
}

impl TrackRead {
    /// Adds a file joined to this one. Each is placed by its own times.
    fn append(&mut self, next: TrackRead) {
        let (mut all, own) = (self.place(), next.place());
        let (before, shown_before) = (self.audio.secs, self.audio.secs + all.added());
        all.changes.extend(own.changes.iter().map(|(at, by)| (before + at, *by)));
        all.gaps += own.gaps;
        all.first_gap = all.first_gap.or(own.first_gap.map(|at| shown_before + at));
        all.unsure_from = all.unsure_from.or(own.unsure_from.map(|at| shown_before + at));
        self.damaged_at = self.damaged_at.or(next.damaged_at.map(|at| shown_before + at));
        self.stumbled_at = self.stumbled_at.or(next.stumbled_at.map(|at| before + at));
        self.joined = Some(all);
        self.audio.append(next.audio);
        self.any_packet |= next.any_packet;
        self.damaged |= next.damaged;
        self.unreadable += next.unreadable;
        self.missing_end = self.missing_end.max(0.0) + next.missing_end.max(0.0);
        self.gave_up_before = next.gave_up_before;
    }

    fn note_damage(&mut self) {
        self.damaged = true;
        self.stumbled_at.get_or_insert(self.audio.secs);
    }

    fn place(&self) -> Placement {
        if let Some(all) = &self.joined {
            return all.clone();
        }
        // MP3 and bare AAC have nothing to place by except the encoder's lead-in.
        let marks = if self.counted_times { &self.marks[..self.marks.len().min(1)] } else { &self.marks };
        place(marks, self.file_start, self.lead_in, self.length, self.damaged)
    }

    fn finish(self) -> DecodedAudio {
        let placement = self.place();
        let secs = self.audio.secs + placement.added();
        let lost = self.unreadable + if self.damaged || self.exact_times { placement.gaps } else { 0.0 };
        let stumbled_at = self.stumbled_at.map(|at| placement.shown_at(at));
        let damaged_at = [self.damaged_at, stumbled_at, placement.first_gap].into_iter().flatten().reduce(f64::min);
        DecodedAudio {
            warning: self.warning(secs, lost, damaged_at, &placement),
            real_secs: self.audio.real_secs,
            samples: mp4::play(self.audio.finish(&placement.changes), &self.edits),
            complained: false,
        }
    }

    /// How long the track is meant to be.
    fn whole_secs(&self) -> f64 {
        let secs = self.audio.secs + self.place().added() + self.missing_end.max(0.0);
        self.edits.last().map_or(secs, |e| e.at + e.length)
    }

    fn warning(&self, secs: f64, lost: f64, damaged_at: Option<f64>, placement: &Placement) -> Option<String> {
        if self.missing_end > MEANINGFUL_SECS {
            let expected = secs + self.missing_end;
            return Some(if self.counted_times { partly_read(secs, expected) } else { ends_early(secs, expected) });
        }
        if self.gave_up_before > MEANINGFUL_SECS {
            return Some(format!("Audio stops at {}: the file is damaged and the rest can't be read", clock(secs)));
        }
        if let Some(at) = placement.unsure_from {
            return Some(format!("Times after {} may be too early: the file is damaged", clock(at)));
        }
        if lost <= MEANINGFUL_SECS {
            return None;
        }
        let place = damaged_at.map(|at| format!(" around {}", clock(at))).unwrap_or_default();
        Some(format!("About {} of audio are missing{place}: the file is damaged", crate::errors::count(lost.round() as u64, "second")))
    }
}

fn ends_early(secs: f64, expected: f64) -> String {
    format!("Audio stops at {} of about {}: the file is damaged or cut off", clock(secs), clock(expected))
}

fn partly_read(secs: f64, expected: f64) -> String {
    format!("Only {} of about {} of audio could be read: the file is damaged or cut off", clock(secs), clock(expected))
}

fn clock(secs: f64) -> String {
    let secs = secs.round() as u64;
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

struct Media {
    format: Box<dyn FormatReader>,
    /// Set for MP4 files.
    layout: Option<mp4::Layout>,
    /// Set for Ogg files.
    ogg: Option<ogg::Layout>,
}

impl From<Box<dyn FormatReader>> for Media {
    fn from(format: Box<dyn FormatReader>) -> Self {
        Self { format, layout: None, ogg: None }
    }
}

fn open(source: Box<dyn MediaSource>) -> Result<Box<dyn FormatReader>> {
    let stream = MediaSourceStream::new(source, Default::default());
    Ok(symphonia::default::get_probe().probe(&Hint::new(), stream, Default::default(), Default::default())?)
}

fn start_of(path: &Path) -> Vec<u8> {
    let mut head = Vec::new();
    let _ = File::open(path).and_then(|file| file.take(600).read_to_end(&mut head));
    head
}

/// Symphonia mistakes these for bare MPEG audio and finds noise in them.
fn only_for_ffmpeg(path: &Path) -> Option<&'static str> {
    let head = start_of(path);
    // Transport streams are packets of 188 bytes that begin with 0x47. Cameras put 4 bytes before each.
    let packets = |first: usize, size: usize| (0..3).all(|n| head.get(first + n * size) == Some(&0x47));
    match head[..] {
        [b'R', b'I', b'F', b'F', _, _, _, _, b'A', b'V', b'I', b' ', ..] => Some("AVI"),
        [0, 0, 1, 0xBA, ..] => Some("MPEG"),
        [b'F', b'L', b'V', 1, ..] => Some("Flash"),
        [b'#', b'!', b'A', b'M', b'R', ..] => Some("AMR"),
        [0x0B, 0x77, ..] | [0x77, 0x0B, ..] => Some("Dolby Digital"),
        [0x06, 0x0E, 0x2B, 0x34, ..] => Some("MXF"),
        [b'w', b'v', b'p', b'k', ..] => Some("WavPack"),
        [b'M', b'A', b'C', b' ', ..] => Some("Monkey's Audio"),
        [b'T', b'T', b'A', b'1' | b'2', ..] => Some("True Audio"),
        [b'.', b's', b'n', b'd', ..] => Some("AU"),
        [0x30, 0x26, 0xB2, 0x75, ..] => Some("Windows Media"),
        [0x7F, 0xFE, 0x80, 1, ..] => Some("DTS"),
        _ if packets(0, 188) || packets(4, 192) => Some("MPEG"),
        _ => None,
    }
}

fn open_media(path: &Path, part: Option<Range<u64>>) -> Result<Media> {
    let file = File::open(path)?;
    if let Some(other) = only_for_ffmpeg(path) {
        return Err(anyhow!("{other} files need FFmpeg"));
    }
    let layout = mp4::Layout::read(path);
    let ogg = ogg::Layout::read(path);
    let better = layout.as_ref().and_then(|l| l.patched(path)).or_else(|| ogg.as_ref()?.repaired(path));
    let source: Box<dyn MediaSource> = match (part, better) {
        (Some(part), _) => Box::new(View::new(path, part, Vec::new())?),
        (None, Some(view)) => Box::new(view),
        (None, None) => Box::new(file),
    };
    Ok(Media { format: open(source)?, layout, ogg })
}

/// For listing a file's tracks. Also opens Matroska files that were cut off.
pub fn open_via_symphonia(path: &Path) -> Result<Box<dyn FormatReader>> {
    match open_media(path, None) {
        Ok(media) => Ok(media.format),
        Err(e) => mkv::sound_parts(path, true).and_then(|parts| open(parts.source).ok()).ok_or(e),
    }
}

pub fn decode_via_symphonia(path: &Path, track_index: usize) -> Result<DecodedAudio> {
    let read = |media: Media| read_track(media, track_index, true);
    let context = || format!("Can't read audio track {} of {}", track_index + 1, path.display());
    let mut parts = flac_parts(path);
    if parts.is_empty() {
        parts = aac_parts(path);
    }
    if parts.len() > 1 {
        let mut joined = TrackRead { counted_times: true, any_packet: true, ..Default::default() };
        for part in parts {
            joined.append(read(open_media(path, Some(part))?).with_context(context)?);
        }
        return Ok(joined.finish());
    }

    let media = open_media(path, None);
    let is_mkv = media.as_ref().map_or(true, |m| m.format.format_info().format == FORMAT_ID_MKV);
    let mut first = media.and_then(read);
    // Symphonia's own reader stops at damage in Matroska files, or skips it without a word,
    // and doesn't open one that was cut off.
    let suspicious = |r: &TrackRead| r.damaged || r.place().gaps > 0.0;
    if is_mkv && first.as_ref().map_or(true, suspicious) {
        let real_secs = first.as_ref().map_or(0.0, |r| r.audio.real_secs);
        // One at a time: long recordings are large.
        if let Ok(first) = &mut first {
            first.audio = Audio::default();
        }
        first = match read_around_damage(path, track_index, true) {
            Some(around) if around.audio.real_secs >= real_secs => Ok(around),
            _ if first.is_ok() => read(open_media(path, None)?),
            _ => first,
        };
    }
    let read = first.with_context(context)?;
    // A damaged or cut-off file, not a silent track.
    if !read.any_packet || read.damaged && read.audio.real_secs == 0.0 {
        return Err(anyhow!("No audio could be read from {}", path.display()));
    }
    Ok(read.finish())
}

/// Reads a Matroska or WebM file's track with the damaged parts left out.
fn read_around_damage(path: &Path, track_index: usize, decode: bool) -> Option<TrackRead> {
    let parts = mkv::sound_parts(path, false)?;
    let format = open(parts.source).ok()?;
    let mut read = read_track(format.into(), track_index, decode).ok()?;
    if let Some(at) = parts.damaged_at {
        read.damaged = true;
        read.damaged_at = Some((at - read.file_start).max(0.0));
    }
    read.gave_up_before = parts.unread_secs;
    Some(read)
}

/// FLAC files joined end to end. Symphonia stops after the first.
fn flac_parts(path: &Path) -> Vec<Range<u64>> {
    // The marker, and the fixed-size block that has to follow it.
    const START: &[u8] = b"fLaC\0\0\0\x22";
    let Ok(mut file) = File::open(path) else { return Vec::new() };
    let mut head = [0; START.len()];
    if file.read_exact(&mut head).is_err() || head != START {
        return Vec::new();
    }
    let mut starts = vec![0];
    let (mut buf, mut kept, mut at) = (vec![0; 256 * 1024], 0, START.len() as u64);
    while let Ok(n @ 1..) = file.read(&mut buf[kept..]) {
        let len = kept + n;
        starts.extend(buf[..len].windows(START.len()).enumerate().filter(|(_, w)| *w == START).map(|(i, _)| at + i as u64));
        kept = len.min(START.len() - 1);
        buf.copy_within(len - kept..len, 0);
        at += (len - kept) as u64;
    }
    let ends = starts[1..].iter().copied().chain([at + kept as u64]);
    starts.iter().copied().zip(ends).map(|(start, end)| start..end).collect()
}

/// Bare AAC cut where its rate or channels change. Symphonia reads it all the way it begins.
fn aac_parts(path: &Path) -> Vec<Range<u64>> {
    let Ok(file) = File::open(path) else { return Vec::new() };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = BufReader::new(file);
    // The rate and channels at a position, and the frame's length.
    let mut frame = |at: u64| {
        let mut head = [0; 6];
        let pos = file.stream_position().ok()?;
        file.seek_relative(at as i64 - pos as i64).ok()?;
        file.read_exact(&mut head).ok()?;
        let [a, b, c, d, e, f] = head.map(u64::from);
        let size = (d & 3) << 11 | e << 3 | f >> 5;
        (a == 0xFF && b & 0xF6 == 0xF0 && size > 7).then_some(((c >> 2 & 15, (c & 1) << 2 | d >> 6), size))
    };
    let (mut starts, mut now, mut at) = (vec![0], None, 0);
    if frame(0).is_none() {
        return Vec::new();
    }
    while at < len {
        let Some((kind, size)) = frame(at) else {
            at += 1;
            continue;
        };
        // Chance bytes in damaged data don't have a frame like them right after.
        if now != Some(kind) && frame(at + size).is_some_and(|(next, _)| next == kind) {
            if now.is_some() {
                starts.push(at);
            }
            now = Some(kind);
        }
        at += size;
    }
    let ends = starts[1..].iter().copied().chain([len]);
    starts.iter().copied().zip(ends).map(|(start, end)| start..end).collect()
}

fn is_mpeg(format: FormatId) -> bool {
    matches!(format, FORMAT_ID_MP1 | FORMAT_ID_MP2 | FORMAT_ID_MP3 | FORMAT_ID_ADTS)
}

fn secs(ticks: f64, base: Option<TimeBase>) -> f64 {
    base.map_or(0.0, |b| ticks * b.numer.get() as f64 / b.denom.get() as f64)
}

fn length(duration: Option<Duration>, base: Option<TimeBase>) -> Option<f64> {
    duration.map(|d| secs(d.get() as f64, base)).filter(|s| *s > 0.0)
}

/// Reads one track to the end. Without `decode`, only its times.
fn read_track(media: Media, track_index: usize, decode: bool) -> Result<TrackRead> {
    let Media { mut format, layout, ogg } = media;
    let kind = format.format_info().format;
    let mut read = TrackRead {
        counted_times: is_mpeg(kind),
        exact_times: kind == FORMAT_ID_FLAC,
        ..Default::default()
    };
    let media = format.media_info();
    read.length = length(media.duration, media.time_base).filter(|_| kind == FORMAT_ID_MKV);
    // Joined Ogg files start over with new tracks.
    while let Next::File = read_file(format.as_mut(), layout.as_ref(), ogg.as_ref(), track_index, decode, &mut read)? {}

    let stream = format.into_inner();
    let (pos, len) = (stream.pos(), stream.byte_len().unwrap_or(0));
    if read.gave_up_before > 0.0 {
        read.gave_up_before *= len.saturating_sub(pos) as f64 / pos.max(1) as f64;
    }
    // An element with a damaged size can send the reader past everything after it.
    read.damaged |= kind == FORMAT_ID_MKV && pos > len && len > 0;
    if let Some(layout) = layout {
        if let Some(at) = layout.damaged_at {
            read.damaged = true;
            read.damaged_at = Some(read.damaged_at.map_or(at, |d| d.min(at)));
        }
        read.gave_up_before = read.gave_up_before.max(layout.unread_secs);
    }
    if let Some(ogg) = ogg.filter(|ogg| ogg.end_lost) {
        let behind = (ogg.len - ogg.end) as f64 / ogg.end as f64;
        read.gave_up_before = read.gave_up_before.max((read.audio.secs + read.place().added()) * behind);
    }
    Ok(read)
}

enum Next {
    File,
    End,
}

fn read_file(
    format: &mut dyn FormatReader,
    layout: Option<&mp4::Layout>,
    ogg: Option<&ogg::Layout>,
    track_index: usize,
    decode: bool,
    whole: &mut TrackRead,
) -> Result<Next> {
    let kind = format.format_info().format;
    let tracks = symphonia_audio_tracks(format, ogg.map_or(&[], |ogg| &ogg.order));
    let (track, params) = *tracks.get(track_index).ok_or_else(|| anyhow!("The track isn't there"))?;
    let mut blocks = layout.and_then(|l| super::blocks(l, track, params));
    if blocks.is_none() && layout.is_some_and(|l| super::takes_forever(l, &tracks)) {
        return Err(anyhow!("this uncompressed audio needs FFmpeg"));
    }
    let (track_id, time_base, delay) = (track.id, track.time_base, track.delay);
    let mut params = params.clone();
    if layout.is_some_and(|l| l.is_big_endian(track_id)) {
        let pairs = [(CODEC_ID_PCM_S24LE, CODEC_ID_PCM_S24BE), (CODEC_ID_PCM_S32LE, CODEC_ID_PCM_S32BE), (CODEC_ID_PCM_F32LE, CODEC_ID_PCM_F32BE), (CODEC_ID_PCM_F64LE, CODEC_ID_PCM_F64BE)];
        params.codec = pairs.iter().find(|(little, _)| *little == params.codec).map_or(params.codec, |(_, big)| *big);
    }
    // Without a frame count in its header, an MP3 or AAC file's length is only a guess.
    let track_secs = length(track.duration, time_base).filter(|_| !is_mpeg(kind) || delay.is_some());
    let mut time_bases: Vec<_> = format.tracks().iter().map(|t| (t.id, t.time_base, false)).collect();

    // Trim only Vorbis, as symphonia 0.5 did: the lead-in of the others is under 50 ms at
    // usual rates and has always been part of the audio.
    let options = AudioDecoderOptions::default().gapless(params.codec == CODEC_ID_VORBIS);
    let new_decoder = || symphonia::default::get_codecs().make_audio_decoder(&params, &options);
    let mut decoder = if decode { Some(new_decoder()?) } else { None };

    let mut read = TrackRead { length: whole.length, file_start: f64::MAX, ..Default::default() };
    if let Some(start) = layout.and_then(|l| l.start(track_id)) {
        read.edits = layout.map(|l| l.edits(track_id)).unwrap_or_default();
        // Pieces are counted from the start of the track, and put in their place later.
        (read.file_start, read.lead_in) = if read.edits.is_empty() { (start.file_start, start.lead_in) } else { (0.0, 0.0) };
    } else if is_mpeg(kind) {
        read.lead_in = delay.map_or(0.0, |frames| secs(frames as f64, time_base));
    }
    let mut buffers = Buffers::default();
    let mut errors_in_a_row = 0;
    let (mut last_of_any, mut track_end) = (0f64, 0f64);
    // Seconds of packets the decoder couldn't read since the last good one.
    let mut unreadable = 0.0;
    let mut next = Next::End;

    loop {
        let packet = match &mut blocks {
            Some(blocks) => Ok(blocks.next_block().map(|(time, length, data)| Packet::new(track_id, Timestamp::new(time as i64), Duration::new(length), data.into_boxed_slice()))),
            None => format.next_packet(),
        };
        let packet = match packet {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => {
                next = Next::File;
                break;
            }
            // The reader can often pick up again after a damaged part.
            Err(SymphoniaError::DecodeError(_) | SymphoniaError::Unsupported(_)) if errors_in_a_row < MAX_ERRORS_IN_A_ROW => {
                errors_in_a_row += 1;
                read.note_damage();
                continue;
            }
            // In an MP4, another track may still have data before the point where the file is cut.
            Err(SymphoniaError::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof && layout.is_some() && errors_in_a_row < MAX_ERRORS_IN_A_ROW =>
            {
                errors_in_a_row += 1;
                continue;
            }
            // Files from live recorders end like this. Whether anything is missing shows below.
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(_) => {
                read.note_damage();
                read.gave_up_before = last_of_any;
                break;
            }
        };
        read.any_packet = true;
        errors_in_a_row = 0;
        let Some((_, base, seen)) = time_bases.iter_mut().find(|(id, ..)| *id == packet.track_id) else { continue };
        let (counted, length) = (packet.pts.get(), secs(packet.dur.get() as f64, *base));
        let time = layout.and_then(|l| l.time(packet.track_id, counted)).unwrap_or(secs(counted as f64, *base));
        if !std::mem::replace(seen, true) && layout.is_none() {
            read.file_start = read.file_start.min(time);
        }
        if whole.length.is_none_or(|total| time <= total + 1.0) {
            last_of_any = last_of_any.max(time + length);
        }
        if packet.track_id != track_id {
            continue;
        }
        track_end = track_end.max(secs(counted as f64, *base) + length);
        read.marks.push(Mark { time, at: read.audio.secs + unreadable });
        let Some(current) = &mut decoder else {
            read.audio.skip(length);
            continue;
        };
        let mut decoded = buffers.decode(current.as_mut(), &packet);
        // MP3 and AAC streams may change their rate or channels, which needs a new decoder.
        if decoded.is_none() && is_mpeg(kind) {
            let mut fresh = new_decoder()?;
            decoded = buffers.decode(fresh.as_mut(), &packet);
            if decoded.is_some() {
                *current = fresh;
            }
        }
        if let Some(rate) = decoded {
            if read.audio.real_secs == 0.0 {
                TooSlow::check(rate)?;
            }
            if unreadable > 0.0 {
                read.audio.push_silence(unreadable);
                read.unreadable += std::mem::take(&mut unreadable);
            }
            read.audio.push(&buffers.mono, rate);
            continue;
        }
        // A damaged packet can fail in any way. The ones after it are often fine. One at the
        // very start of an MP3 only means that the file was cut out of a longer one.
        if !is_mpeg(kind) || read.audio.real_secs > 0.0 {
            read.note_damage();
            unreadable += length;
        }
    }
    if read.file_start == f64::MAX {
        read.file_start = 0.0;
    }
    // Symphonia doesn't know a picture in an Ogg file.
    if let Some(ogg) = ogg.filter(|_| !whole.any_packet) {
        if ogg.unknown_start && read.marks.first().is_some_and(|m| m.time > 0.1) {
            return Err(anyhow!("this kind of video needs FFmpeg"));
        }
        read.file_start = ogg.picture_start.map_or(read.file_start, |at| at.min(read.file_start));
    }
    // The reader takes a page behind missing ones for the direct continuation. Only the end of
    // that page has the right time, so count back from there.
    for lost in ogg.iter().flat_map(|ogg| &ogg.breaks).filter(|lost| lost.stream == track_id) {
        const SAME: f64 = 1e-6;
        let (before, after) = (secs(lost.before as f64, time_base), secs(lost.after as f64, time_base));
        let first = read.marks.partition_point(|m| m.time < before - SAME);
        let next = read.marks.partition_point(|m| m.time < after - SAME);
        let Some(from) = read.marks.get(first).filter(|_| first < next).copied() else { continue };
        let page_secs = read.marks.get(next).map_or(read.audio.secs + unreadable, |m| m.at) - from.at;
        let late = after - page_secs - from.time;
        if late > 0.0 {
            read.marks[first..next].iter_mut().for_each(|m| m.time += late);
            read.damaged = true;
            if next == read.marks.len() {
                track_end += late;
            }
        }
    }
    // A Matroska file only knows its whole length, and its audio may rightly end before its video.
    let track_secs = track_secs.or(layout.and_then(|l| l.length(track_id)));
    read.missing_end = match (track_secs, whole.length) {
        (_, Some(total)) => total - last_of_any,
        (Some(total), None) => total - track_end,
        (None, None) => 0.0,
    } + unreadable;
    if whole.any_packet {
        whole.append(read);
    } else {
        let (counted_times, exact_times) = (whole.counted_times, whole.exact_times);
        *whole = TrackRead { counted_times, exact_times, ..read };
    }
    Ok(next)
}

/// Reused from packet to packet.
#[derive(Default)]
struct Buffers {
    interleaved: Vec<f32>,
    mono: Vec<f32>,
}

impl Buffers {
    /// Mixes the packet down into `mono`. Returns its sample rate.
    fn decode(&mut self, decoder: &mut dyn AudioDecoder, packet: &Packet) -> Option<u32> {
        let decoded = decoder.decode(packet).ok()?;
        // The rate that the audio really has. Containers can say something else.
        let (channels, rate) = (decoded.num_planes().max(1), decoded.spec().rate());
        decoded.copy_to_vec_interleaved(&mut self.interleaved);
        self.mono.clear();
        self.mono.extend(self.interleaved.chunks(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32));
        Some(rate)
    }
}

pub fn decode_via_ffmpeg(ffmpeg: &Path, path: &Path, track_index: usize) -> Result<DecodedAudio> {
    // FFmpeg counts from the first piece of what it is asked for, and where joined files start over,
    // it goes on from there. So it is asked for everything, and has one clock for all tracks. An
    // MP4 file has its clock in the index, and most of it needn't be read.
    if mp4::Layout::read(path).is_some() {
        return run_ffmpeg(ffmpeg, path, track_index, &[], &[]);
    }
    let all = ["-map", "0:V?", "-map", "0:a", "-c", "copy", "-f", "null", "-"];
    // It only looks at the first seconds to learn what the tracks are. One that starts later
    // needs a longer look, and one that is always empty can't be asked for.
    let unknown = |read: &Result<DecodedAudio>| read.as_ref().is_err_and(|e| e.to_string().contains("sample rate not set"));
    let mut read = run_ffmpeg(ffmpeg, path, track_index, &[], &all);
    if unknown(&read) {
        read = run_ffmpeg(ffmpeg, path, track_index, &["-analyzeduration", "3600000000", "-probesize", "200000000"], &all);
    }
    if unknown(&read) {
        read = run_ffmpeg(ffmpeg, path, track_index, &[], &["-map", "0:V?", "-map", &format!("0:a:{track_index}"), "-c:v", "copy", "-f", "null", "-"]);
    }
    read
}

/// Reads a long track of an MP4 file with several FFmpegs at once, each a part of it: decoding
/// sound keeps only one core busy, and two hours take ten seconds. The parts overlap, and that has
/// to sound the same in both. `None` if anything is unusual. Then one has to read it from start to end.
fn decode_in_parts(ffmpeg: &Path, path: &Path, track_index: usize) -> Option<DecodedAudio> {
    const SHORTEST_SECS: f64 = 120.0;
    let layout = mp4::Layout::read(path).filter(|l| l.is_plain())?;
    let secs = layout.sound_secs();
    let parts = ((secs / SHORTEST_SECS) as usize).min((crate::compute::max_threads() / 2).clamp(1, 6));
    if parts < 2 {
        return None;
    }
    let length = (secs / parts as f64).ceil() as usize;
    let read = |n: usize| {
        let (from, to) = ((n * length).saturating_sub(OVERLAP_SECS), (n + 1) * length);
        let (from, length) = (from.to_string(), (to - from).to_string());
        // The last one reads whatever is left.
        let look = ["-ss", &from, "-t", &length];
        run_ffmpeg(ffmpeg, path, track_index, &look[..if n + 1 < parts { 4 } else { 2 }], &[])
    };
    let read = std::thread::scope(|s| {
        let readers: Vec<_> = (0..parts).map(|n| s.spawn(move || read(n))).collect();
        readers.into_iter().map(|r| r.join().ok()?.ok()).collect::<Option<Vec<_>>>()
    })?;
    let whole = join_parts(read, length);
    if whole.is_none() {
        tracing::info!("The parts of {} don't fit together. Reading it in one go", path.display());
    }
    whole
}

const OVERLAP_SECS: usize = 1;

/// Parts of `length` seconds, each but the first with the last second of the one before it.
fn join_parts(parts: Vec<DecodedAudio>, length: usize) -> Option<DecodedAudio> {
    const RATE: usize = super::TARGET_SAMPLE_RATE as usize;
    let last = parts.len().checked_sub(1)?;
    let mut whole = DecodedAudio { samples: Vec::with_capacity(parts.iter().map(|p| p.samples.len()).sum()), warning: None, real_secs: 0.0, complained: false };
    for (n, part) in parts.into_iter().enumerate() {
        let overlap = if n > 0 { OVERLAP_SECS * RATE } else { 0 };
        let fits = if n < last { part.samples.len() == length * RATE + overlap } else { part.samples.len() > overlap };
        if !fits || part.complained || part.warning.is_some() {
            return None;
        }
        let (again, new) = part.samples.split_at(overlap);
        if !same_sound(&whole.samples[whole.samples.len() - overlap..], again) {
            return None;
        }
        whole.samples.extend_from_slice(new);
        whole.real_secs += part.real_secs - overlap as f64 / RATE as f64;
    }
    Some(whole)
}

/// Not to the last bit: a decoder makes up the noise that AAC only describes, and needs a moment
/// to get going.
fn same_sound(a: &[f32], b: &[f32]) -> bool {
    let from = a.len() / 10;
    let (mut off, mut size) = (0f64, 0f64);
    for (a, b) in a[from..].iter().zip(&b[from..]) {
        off += f64::from(a - b).powi(2);
        size += f64::from(*a).powi(2);
    }
    off <= size * 0.05 + 1e-7 * a.len() as f64
}

#[test]
fn parts_are_only_joined_where_they_fit() {
    let sound: Vec<f32> = (0..35 * 16_000_i64).map(|i| (i as f32 * 0.05).sin() * 0.3 + ((i * 7919) % 2000) as f32 / 20_000.0).collect();
    let part = |from: usize, to: usize| DecodedAudio { samples: sound[from..to].to_vec(), warning: None, real_secs: (to - from) as f64 / 16e3, complained: false };
    let s = 16_000;
    let good = || vec![part(0, 10 * s), part(9 * s, 20 * s), part(19 * s, 35 * s)];
    let whole = join_parts(good(), 10).unwrap();
    assert!(whole.samples == sound && (whole.real_secs - 35.0).abs() < 1e-9);
    let spoiled = |spoil: &dyn Fn(&mut Vec<DecodedAudio>)| { let mut p = good(); spoil(&mut p); join_parts(p, 10).is_none() };
    assert!(spoiled(&|p| p[1] = part(9 * s + 8, 20 * s + 8)), "half a millisecond late");
    assert!(spoiled(&|p| p[0] = part(0, 10 * s - 1)), "one sample short");
    assert!(spoiled(&|p| p[2] = part(19 * s, 20 * s)), "nothing new in the last one");
    assert!(spoiled(&|p| p[1].complained = true));
    assert!(spoiled(&|p| p[1].warning = Some("It is damaged".into())));
}

/// A long recording comes out the same in parts as in one go.
#[test]
#[ignore = "needs FFmpeg in SPEECH_MODELS_DIR and MEASURE_VIDEO, an MP4 of more than 4 minutes"]
fn a_real_recording_is_the_same_in_parts() {
    let (path, ffmpeg) = (std::path::PathBuf::from(std::env::var_os("MEASURE_VIDEO").unwrap()), find_ffmpeg("").unwrap());
    for track in 0..2 {
        let started = std::time::Instant::now();
        let parts = decode_in_parts(&ffmpeg, &path, track).expect("the parts fit together");
        let fast = started.elapsed().as_secs_f64();
        let whole = decode_via_ffmpeg(&ffmpeg, &path, track).unwrap();
        let slow = started.elapsed().as_secs_f64() - fast;
        let (a, b) = (&parts.samples, &whole.samples);
        assert_eq!(a.len(), b.len());
        let differ = a.iter().zip(b).filter(|(a, b)| (*a - *b).abs() > 2.0 / 32768.0).count();
        println!("track {track}: {:.0} s of audio, in parts {fast:.2} s, in one go {slow:.2} s, {differ} of {} samples differ", a.len() as f64 / 16e3, a.len());
        assert!(a.chunks(16_000).zip(b.chunks(16_000)).all(|(a, b)| same_sound(a, b)));
        assert!((parts.real_secs - whole.real_secs).abs() < 0.1);
    }
}

/// With options for the input, and what else to read from it.
fn run_ffmpeg(ffmpeg: &Path, path: &Path, track_index: usize, look: &[&str], beside: &[&str]) -> Result<DecodedAudio> {
    // Matroska keeps the time of every piece of audio, which a WAV can't.
    let map = format!("0:a:{track_index}");
    let mut cmd = program::command(ffmpeg, program::FFMPEG_ADVICE)?;
    // In MPEG and Ogg files it cuts out any pause of more than 10 seconds, unless told otherwise.
    cmd.args(["-loglevel", "error", "-nostdin", "-dts_delta_threshold", &MAX_SILENCE_SECS.to_string()]);
    cmd.args(look);
    super::give_input(&mut cmd, path)?;
    cmd.args(["-map", &map, "-map_metadata", "-1", "-map_chapters", "-1", "-ar", "16000", "-ac", "1"])
        .args(["-c:a", "pcm_s16le", "-f", "matroska", "-"])
        .args(beside);
    let mut running = cmd.start()?;
    let read = open(Box::new(ReadOnlySource::new(running.output()?)))
        .and_then(|format| read_track(format.into(), 0, true));
    let (status, messages) = running.finish()?;
    let messages = String::from_utf8_lossy(&messages).trim().to_string();
    if !status.success() {
        return Err(anyhow!("FFmpeg failed to extract audio: {messages}"));
    }
    // What is only read beside the track may have flaws of its own.
    let messages: Vec<_> = messages.lines().filter(|line| !line.starts_with("[null @")).collect();
    let mut read = read?;
    // FFmpeg already counts from the start of the file.
    read.file_start = 0.0;
    // It reads on after damage and still reports success. Only its messages tell.
    let complained = !messages.is_empty();
    // Of a part nothing else is used then, and the rest of this is about the whole file.
    anyhow::ensure!(!complained || !look.contains(&"-ss"), "FFmpeg read a part with flaws: {}", messages[0]);
    let decoded_secs = read.audio.secs + read.place().added();
    read.damaged = complained;
    if complained {
        read.missing_end = missing_after(ffmpeg, path, track_index, decoded_secs);
    }
    // It takes the end of a file that was cut off for the end of the audio.
    if let Some(secs) = promised::length_if_cut_off(path, track_index) {
        read.missing_end = read.missing_end.max(secs - decoded_secs);
    }
    let mut audio = DecodedAudio { complained, ..read.finish() };
    // A transport stream doesn't say how long it should be.
    if audio.warning.is_none() && promised::ends_inside_audio(path) == Some(true) {
        audio.warning = Some(format!("The file was cut off at {}, so the rest of the audio may be missing", clock(audio.samples.len() as f64 / 16e3)));
    }
    Ok(audio)
}

/// Seconds the file has or promises after what FFmpeg decoded.
fn missing_after(ffmpeg: &Path, path: &Path, track_index: usize, decoded_secs: f64) -> f64 {
    let read = read_around_damage(path, track_index, false).or_else(|| {
        let media = open_media(path, None).ok()?;
        // Symphonia takes a transport stream or a WMA file for bare MPEG audio.
        if is_mpeg(media.format.format_info().format) { None } else { read_track(media, track_index, false).ok() }
    });
    let expected = match read.filter(|r| r.any_packet) {
        Some(read) => read.whole_secs(),
        None => ffmpeg_duration(ffmpeg, path).unwrap_or(0.0),
    };
    expected - decoded_secs
}

/// The length FFmpeg reports for a file, unless it is only guessing.
fn ffmpeg_duration(ffmpeg: &Path, path: &Path) -> Option<f64> {
    let mut cmd = program::command(ffmpeg, program::FFMPEG_ADVICE).ok()?;
    cmd.args(["-hide_banner", "-nostdin"]).answers_within(std::time::Duration::from_secs(30));
    super::give_input(&mut cmd, path).ok()?;
    let output = program::output(&mut cmd).ok()?;
    let text = String::from_utf8_lossy(&output.stderr);
    if text.contains("Estimating duration from bitrate") {
        return None;
    }
    let value = text.split("Duration: ").nth(1)?.split(',').next()?;
    value.split(':').try_fold(0.0, |total, part| Some(total * 60.0 + part.trim().parse::<f64>().ok()?))
}

/// Windows would show a window of its own when such a file is started.
#[cfg(windows)]
#[test]
fn a_damaged_ffmpeg_is_named_and_only_missed_where_it_is_needed() {
    let dir = crate::test_server::tempdir("damaged_ffmpeg");
    let (ffmpeg, wav, other) = (dir.join("ffmpeg.exe"), dir.join("call.wav"), dir.join("call.mkv"));
    super::write_wav_16k(&wav, &[0.1; 16_000]).unwrap();
    std::fs::write(&other, b"not media").unwrap();
    for (what, bytes) in program::damaged_programs() {
        std::fs::write(&ffmpeg, &bytes).unwrap();
        std::fs::write(dir.join("ffprobe.exe"), &bytes).unwrap();
        let chosen = ffmpeg.to_str().unwrap();
        assert_eq!(decode_audio_to_16k_mono(&wav, 0, chosen).unwrap().len(), 16_000, "{what}");
        assert_eq!(super::probe_audio_tracks(&wav, chosen).len(), 1, "{what}");
        assert!(super::container_creation_time(&wav, chosen).is_none());
        let error = crate::errors::explain(&decode_audio_checked(&other, 0, chosen).err().unwrap());
        assert!(error.contains(r"\ffmpeg.exe is damaged or not a program for this PC") && error.contains("Install FFmpeg again"), "{what}: {error}");
        assert!(decode_via_ffmpeg(&ffmpeg, &wav, 0).err().unwrap().to_string().contains("is damaged"), "{what}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
