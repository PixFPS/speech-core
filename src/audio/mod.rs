#[cfg(test)]
mod damaged_tests;
#[cfg(test)]
mod found_tests;
#[cfg(test)]
mod found2_tests;
#[cfg(test)]
mod found3_tests;
#[cfg(test)]
mod starts_tests;
mod decode;
pub mod media_check;
mod mkv;
mod mp4;
mod ogg;
mod promised;
pub mod resample;
#[cfg(test)]
mod sync_tests;
mod timeline;
pub mod vad;
mod view;
mod wav;

use self::media_check::FFMPEG_INPUT_LIMITS;
use anyhow::Result;
use hound::{SampleFormat, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use crate::program::{self, Program};
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::Mutex;
use std::time::SystemTime;
pub use decode::{decode_audio_checked, decode_audio_to_16k_mono, decode_wav_to_16k_mono, extract_track_to_wav, DecodedAudio, NoAudio};
use decode::open_via_symphonia;
#[cfg(test)]
use decode::{decode_via_ffmpeg, decode_via_symphonia};
pub use resample::resample;
pub use wav::is_placeholder as is_placeholder_wav_size;
use symphonia::core::codecs::audio::{AudioCodecParameters, CODEC_ID_NULL_AUDIO};
use symphonia::core::formats::{FormatReader, Track};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTrackInfo {
    pub index: usize,
    pub title: String,
    pub codec: String,
    pub channels: u32,
    pub bitrate_kbps: u32,
    /// ISO 639 language tag from the container, if any (e.g. "jpn", "eng").
    #[serde(default)]
    pub language: String,
    /// Whether the container marks this as the default audio track.
    #[serde(default)]
    pub is_default: bool,
}

/// Use the container default until the user chooses the tracks and mic.
pub fn default_track_selection(tracks: &[AudioTrackInfo]) -> Option<usize> {
    tracks.iter().find(|t| t.is_default).or_else(|| tracks.first()).map(|t| t.index)
}

#[test]
fn builtin_decoder_support_is_reported_per_track() {
    let dir = std::env::temp_dir().join(format!("verbatim-test-{}", std::process::id()));
    let wav = dir.join("tone.wav");
    write_wav_16k(&wav, &vec![0.0; 1600]).unwrap();
    assert_eq!(builtin_decodable_tracks(&wav), vec![true]);
    let junk = dir.join("not-media.mkv");
    std::fs::write(&junk, b"not a media file").unwrap();
    assert!(builtin_decodable_tracks(&junk).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

impl AudioTrackInfo {
    pub fn display_label(&self) -> String {
        let mut parts = vec![format!("Track {}", self.index + 1)];
        if !self.title.trim().is_empty() {
            parts.push(self.title.trim().to_string());
        }
        let lang = self.language.trim();
        if !lang.is_empty() && !lang.eq_ignore_ascii_case("und") {
            parts.push(lang.to_uppercase());
        }
        if !self.codec.is_empty() {
            parts.push(self.codec.to_uppercase());
        }
        if self.bitrate_kbps > 0 {
            parts.push(format!("{} kbps", self.bitrate_kbps));
        }
        parts.join(" · ")
    }
}

/// Looks for a program in the folders of `PATH`. Unlike `where` and Windows itself, it never looks in
/// the current folder, which is wherever the opened file lies: a program there could be anyone's.
pub fn find_on_path(program: &str) -> Option<PathBuf> {
    find_in(&std::env::var_os("PATH")?, program)
}

fn find_in(folders: &std::ffi::OsStr, program: &str) -> Option<PathBuf> {
    // Empty and relative entries also mean the current folder.
    std::env::split_paths(folders).filter(|folder| folder.is_absolute()).map(|folder| folder.join(program)).find(|p| p.is_file())
}

pub fn find_ffmpeg(override_path: &str) -> Option<PathBuf> {
    // Accept what Explorer gives: a quoted path (Copy as path) or the folder.
    let chosen = override_path.trim().trim_matches('"').trim();
    if !chosen.is_empty() {
        let path = PathBuf::from(chosen);
        let path = if path.is_dir() { path.join("ffmpeg.exe") } else { path };
        if path.is_absolute() && path.is_file() {
            return Some(path);
        }
    }
    if let Some(p) = crate::models::managed_ffmpeg() {
        return Some(p);
    }
    if let Some(p) = find_on_path("ffmpeg.exe") {
        return Some(p);
    }
    let buzz = PathBuf::from(r"C:\Program Files (x86)\Buzz\_internal\ffmpeg.exe");
    if buzz.exists() {
        return Some(buzz);
    }
    None
}

pub fn find_ffprobe(override_ffmpeg: &str) -> Option<PathBuf> {
    if let Some(ff) = find_ffmpeg(override_ffmpeg) {
        let sibling = ff.with_file_name("ffprobe.exe");
        if sibling.exists() {
            return Some(sibling);
        }
    }
    if let Some(p) = find_on_path("ffprobe.exe") {
        return Some(p);
    }
    let buzz = PathBuf::from(r"C:\Program Files (x86)\Buzz\_internal\ffprobe.exe");
    if buzz.exists() {
        return Some(buzz);
    }
    None
}

/// To run FFprobe. The built-in reader does without a damaged one.
fn ffprobe(override_ffmpeg: &str) -> Option<Program> {
    let found = find_ffprobe(override_ffmpeg)?;
    let mut cmd = program::command(&found, program::FFMPEG_ADVICE).inspect_err(|e| tracing::warn!("{e:#}")).ok()?;
    cmd.answers_within(program::QUICK);
    Some(cmd)
}

/// What FFprobe says about the file. The built-in reader also does without one that hangs.
fn ask_ffprobe(cmd: &mut Program, path: &Path) -> Option<Output> {
    give_input(cmd, path).and_then(|()| program::output(cmd)).inspect_err(|e| tracing::warn!("{e:#}")).ok()
}

/// Gives FFmpeg or FFprobe the file to read. On its own it opens a file so that nobody can
/// rename, move or delete it meanwhile. One that is opened here and handed over stays free.
/// Old versions can't take that and get the path.
fn give_input(cmd: &mut Program, path: &Path) -> Result<()> {
    let program = cmd.path().to_path_buf();
    match takes_open_files(&program)?.then(|| std::fs::File::open(path)) {
        Some(Ok(file)) => {
            cmd.args(["-protocol_whitelist", "fd"]).args(&FFMPEG_INPUT_LIMITS[2..]).args(["-i", "fd:"]).stdin(file);
        }
        _ => {
            cmd.args(FFMPEG_INPUT_LIMITS).arg("-i").arg(path);
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Has FFmpeg open the files itself, to compare.
    static BY_PATH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn takes_open_files(exe: &Path) -> Result<bool> {
    #[cfg(test)]
    if BY_PATH.get() {
        return Ok(false);
    }
    // Another version can take its place while the app runs.
    type Version = (PathBuf, u64, Option<SystemTime>);
    static ASKED: Mutex<Vec<(Version, bool)>> = Mutex::new(Vec::new());
    let file = std::fs::metadata(exe).ok();
    let version = (exe.to_path_buf(), file.as_ref().map_or(0, |m| m.len()), file.and_then(|m| m.modified().ok()));
    let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, takes)) = asked.iter().find(|(v, _)| *v == version) {
        return Ok(*takes);
    }
    let mut cmd = program::command(exe, program::FFMPEG_ADVICE)?;
    let out = program::output(cmd.args(["-hide_banner", "-protocols"]).answers_within(program::QUICK))?;
    let takes = String::from_utf8_lossy(&out.stdout).lines().any(|line| line.trim() == "fd");
    asked.push((version, takes));
    Ok(takes)
}

pub fn probe_audio_tracks(path: &Path, ffmpeg_override: &str) -> Vec<AudioTrackInfo> {
    if media_check::refuse_playlist(path).is_err() {
        return Vec::new();
    }
    if let Some(mut cmd) = ffprobe(ffmpeg_override) {
        cmd.args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_name,channels,bit_rate:stream_tags=title,language:stream_disposition=default",
            "-of",
            "json",
        ]);
        if let Some(out) = ask_ffprobe(&mut cmd, path) {
            if out.status.success() {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                    if let Some(streams) = val.get("streams").and_then(|s| s.as_array()) {
                        let mut tracks = Vec::new();
                        for (idx, s) in streams.iter().enumerate() {
                            let title = s
                                .get("tags")
                                .and_then(|t| t.get("title"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let codec = s
                                .get("codec_name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let channels =
                                s.get("channels").and_then(|v| v.as_u64()).unwrap_or(2) as u32;
                            let bitrate = s
                                .get("bit_rate")
                                .and_then(|v| {
                                    v.as_str()
                                        .and_then(|x| x.parse::<u64>().ok())
                                        .or_else(|| v.as_u64())
                                })
                                .unwrap_or(0)
                                / 1000;
                            let language = s
                                .get("tags")
                                .and_then(|t| t.get("language"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let is_default = s
                                .get("disposition")
                                .and_then(|d| d.get("default"))
                                .and_then(|v| v.as_u64())
                                == Some(1);
                            tracks.push(AudioTrackInfo {
                                index: idx,
                                title,
                                codec,
                                channels,
                                bitrate_kbps: bitrate as u32,
                                language,
                                is_default,
                            });
                        }
                        return tracks;
                    }
                }
            }
        }
    }

    // Without FFprobe, list the tracks the built-in decoder can read.
    probe_tracks_via_symphonia(path).unwrap_or_default()
}

/// When the file says it was recorded: the `creation_time` its container carries, as RFC 3339
/// text. `None` without FFprobe or without that tag.
pub fn container_creation_time(path: &Path, ffmpeg_override: &str) -> Option<String> {
    media_check::refuse_playlist(path).ok()?;
    let mut cmd = ffprobe(ffmpeg_override)?;
    cmd.args(["-v", "error", "-show_entries", "format_tags=creation_time", "-of", "json"]);
    let out = ask_ffprobe(&mut cmd, path)?;
    let found: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    Some(found["format"]["tags"]["creation_time"].as_str()?.to_string())
}

/// The tracks this module lists, in container order: audio with a known codec and sample rate.
/// Symphonia sorts those of an Ogg file by their random numbers, so `ogg_order` has the real order.
fn symphonia_audio_tracks<'a>(format: &'a dyn FormatReader, ogg_order: &[u32]) -> Vec<(&'a Track, &'a AudioCodecParameters)> {
    let mut tracks: Vec<_> = format
        .tracks()
        .iter()
        .filter_map(|t| Some((t, t.codec_params.as_ref()?.audio()?)))
        .filter(|(_, p)| p.codec != CODEC_ID_NULL_AUDIO && p.sample_rate.is_some())
        .collect();
    tracks.sort_by_key(|(t, _)| ogg_order.iter().position(|id| *id == t.id).unwrap_or(usize::MAX));
    tracks
}

fn uncompressed(p: &AudioCodecParameters) -> bool {
    symphonia::default::get_codecs().get_audio_decoder(p.codec).is_some_and(|d| d.codec.info.short_name.starts_with("pcm"))
}

/// A quick way to read this track of an MP4 or MOV file, if it is uncompressed.
fn blocks(layout: &mp4::Layout, track: &Track, p: &AudioCodecParameters) -> Option<mp4::Blocks> {
    let size = p.bits_per_coded_sample? / 8 * p.channels.as_ref()?.count() as u32;
    uncompressed(p).then(|| layout.blocks(track.id, size))?
}

/// Whether Symphonia would have to look up uncompressed samples one by one for minutes.
fn takes_forever(layout: &mp4::Layout, tracks: &[(&Track, &AudioCodecParameters)]) -> bool {
    let long = |t: &Track| layout.length(t.id).is_none_or(|secs| secs > 300.0);
    tracks.iter().any(|(t, p)| uncompressed(p) && (tracks.len() > 1 || long(t)))
}

/// For each track `decode_via_symphonia` can index, whether the built-in decoder
/// can read it without FFmpeg. Empty when the container itself isn't supported.
pub fn builtin_decodable_tracks(path: &Path) -> Vec<bool> {
    let Ok(format) = open_via_symphonia(path) else {
        return Vec::new();
    };
    let codecs = symphonia::default::get_codecs();
    let tracks = symphonia_audio_tracks(format.as_ref(), &ogg::tracks(path));
    let layout = mp4::Layout::read(path);
    let too_slow = |t: &Track, p: &AudioCodecParameters| layout.as_ref().is_some_and(|l| blocks(l, t, p).is_none() && takes_forever(l, &tracks));
    tracks.iter().map(|(t, p)| codecs.get_audio_decoder(p.codec).is_some() && !too_slow(t, p)).collect()
}

/// Lists audio tracks in the same order `decode_via_symphonia` indexes them.
fn probe_tracks_via_symphonia(path: &Path) -> Result<Vec<AudioTrackInfo>> {
    let format = open_via_symphonia(path)?;
    let codecs = symphonia::default::get_codecs();
    Ok(symphonia_audio_tracks(format.as_ref(), &ogg::tracks(path))
        .into_iter()
        .enumerate()
        .map(|(index, (t, p))| AudioTrackInfo {
            index,
            title: String::new(),
            codec: codecs
                .get_audio_decoder(p.codec)
                .map(|d| d.codec.info.short_name.to_string())
                .unwrap_or_default(),
            channels: p.channels.as_ref().map(|c| c.count() as u32).unwrap_or(2),
            bitrate_kbps: 0,
            language: t.language.clone().unwrap_or_default(),
            is_default: index == 0,
        })
        .collect())
}

/// The longest 16 kHz mono recording a WAV file can hold, about 37 hours: its lengths have
/// 32 bits.
pub const MAX_WAV_SAMPLES: usize = (u32::MAX as usize - 36) / 2;

/// Writes the whole file or, on an error, nothing.
pub fn write_wav_16k(path: &Path, samples: &[f32]) -> Result<()> {
    anyhow::ensure!(samples.len() <= MAX_WAV_SAMPLES, "The audio is longer than 37 hours, too long for one WAV file");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let tmp = path.with_extension("part.wav");
    let written = (|| -> Result<()> {
        let mut writer = WavWriter::create(&tmp, spec)?;
        for &s in samples {
            let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer.write_sample(clamped)?;
        }
        writer.finalize()?;
        std::fs::OpenOptions::new().write(true).open(&tmp)?.sync_all()?;
        Ok(std::fs::rename(&tmp, path)?)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// A save that fails must not leave its half-written copy behind, least of all on a full disk.
#[test]
fn a_failed_wav_save_leaves_nothing_behind() {
    let dir = std::env::temp_dir().join(format!("speech-core-failed-save-{}", std::process::id()));
    let dest = dir.join("audio.wav");
    std::fs::create_dir_all(&dest).unwrap(); // The final rename can't work.
    assert!(write_wav_16k(&dest, &[0.1; 16_000]).is_err());
    let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(left, ["audio.wav"]);
}

pub fn mix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let mut mono = Vec::with_capacity(interleaved.len() / channels);
    for frame in interleaved.chunks(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / frame.len() as f32);
    }
    mono
}

/// Seeded property test: any WAV layout decodes to 16 kHz mono at the right
/// length and level, and cut-off files return promptly without a crash.
#[test]
fn any_wav_layout_decodes_at_the_right_length_and_level() {
    use hound::{SampleFormat, WavSpec, WavWriter};
    let dir = std::env::temp_dir().join(format!("verbatim-wavprop-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut seed: u64 = 0x94D0_49BB_1331_11EB;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let rates = [8_000u32, 11_025, 16_000, 22_050, 44_100, 48_000, 96_000];
    let formats = [(SampleFormat::Int, 8u16), (SampleFormat::Int, 16), (SampleFormat::Int, 24), (SampleFormat::Int, 32), (SampleFormat::Float, 32)];
    for case in 0..300 {
        let rate = rates[(next() % rates.len() as u64) as usize];
        let channels = 1 + (next() % 6) as u16;
        let (fmt, bits) = formats[(next() % formats.len() as u64) as usize];
        let frames = (next() % 6000) as usize;
        let path = dir.join(format!("case{case}.wav"));
        let spec = WavSpec { channels, sample_rate: rate, bits_per_sample: bits, sample_format: fmt };
        let mut w = WavWriter::create(&path, spec).unwrap();
        for i in 0..frames {
            // 0.5 square wave, same on every channel, so the mono mix keeps the level.
            let v = if (i / 20) % 2 == 0 { 0.5f32 } else { -0.5 };
            for _ in 0..channels {
                match fmt {
                    SampleFormat::Float => w.write_sample(v).unwrap(),
                    SampleFormat::Int => w.write_sample((v * ((1i64 << (bits - 1)) - 1) as f32) as i32).unwrap(),
                }
            }
        }
        w.finalize().unwrap();
        let ctx = format!("case {case}: {rate} Hz, {channels} ch, {fmt:?} {bits}-bit, {frames} frames");
        let samples = decode_wav_to_16k_mono(&path).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let expected = (frames as f64 * 16_000.0 / rate as f64).ceil() as usize;
        assert!(samples.len().abs_diff(expected) <= 2, "{ctx}: {} samples, expected {expected}", samples.len());
        let peak = samples.iter().fold(0f32, |m, s| m.max(s.abs()));
        assert!(peak <= 1.0, "{ctx}: peak {peak}");
        if frames > 2000 {
            // Without what is too high for 16 kHz, the edges of a square wave overshoot.
            assert!((0.4..=0.62).contains(&peak), "{ctx}: peak {peak}, expected about 0.5");
        }
        // Cut the file short anywhere: must return quickly, never more audio than the full file.
        let bytes = std::fs::read(&path).unwrap();
        let cut = (next() as usize) % bytes.len();
        std::fs::write(&path, &bytes[..cut]).unwrap();
        let p = path.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| decode_wav_to_16k_mono(&p).map(|s| s.len()));
            let _ = tx.send(r.is_ok());
        });
        let no_panic = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap_or_else(|_| panic!("{ctx}: cut at {cut} of {} hung", bytes.len()));
        assert!(no_panic, "{ctx}: cut at {cut} panicked");
        let _ = std::fs::remove_file(&path);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The built-in decoder has no AVI reader. Naming a wrong codec here would hide the FFmpeg hint.
#[test]
fn avi_and_damaged_files_are_errors_not_silence() {
    let dir = std::env::temp_dir().join(format!("verbatim-badmedia-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // An AVI header followed by MPEG audio frames, which Symphonia would otherwise pick up.
    let mut avi = b"RIFF\0\x10\0\0AVI LIST".to_vec();
    for _ in 0..40 {
        avi.extend([0xFF, 0xFB, 0x90, 0x00]); // MP3, 128 kbps, 44.1 kHz: 417 bytes a frame
        avi.resize(avi.len() + 413, 0);
    }
    let path = dir.join("clip.avi");
    std::fs::write(&path, &avi).unwrap();
    assert!(builtin_decodable_tracks(&path).is_empty());
    assert!(decode_via_symphonia(&path, 0).is_err());
    // The same frames without the AVI header do decode.
    let mp3 = dir.join("clip.mp3");
    std::fs::write(&mp3, &avi[16..]).unwrap();
    assert_eq!(builtin_decodable_tracks(&mp3), vec![true]);
    assert!(decode_via_symphonia(&mp3, 0).unwrap().samples.len() > 10_000);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn programs_are_only_found_in_absolute_path_folders() {
    let dir = crate::test_server::tempdir("on-path");
    std::fs::write(dir.join("tool.exe"), "x").unwrap();
    // The same folder, written relative to the current one.
    let here = std::env::current_dir().unwrap();
    let up: PathBuf = here.ancestors().skip(1).map(|_| "..").collect();
    let relative = up.join(dir.strip_prefix(dir.ancestors().last().unwrap()).unwrap());
    let path = |folders: &[&Path]| std::env::join_paths(folders).unwrap();
    if relative.join("tool.exe").is_file() {
        assert_eq!(find_in(&path(&[Path::new(""), Path::new("."), &relative]), "tool.exe"), None);
    }
    assert_eq!(find_in(&path(&[Path::new(""), &relative, &dir]), "tool.exe"), Some(dir.join("tool.exe")));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Explorer starts the app in the folder of a double-clicked project or recording.
#[test]
#[ignore = "changes the current folder: run alone"]
fn ffmpeg_beside_a_double_clicked_file_is_not_run() {
    use crate::test_server::{models_folder, tempdir};
    models_folder();
    let folder = tempdir("planted");
    let me = std::env::var("SystemRoot").unwrap() + r"\System32\whoami.exe";
    for name in ["ffmpeg.exe", "ffprobe.exe"] {
        std::fs::copy(&me, folder.join(name)).unwrap();
    }
    let before = std::env::current_dir().unwrap();
    std::env::set_current_dir(&folder).unwrap();
    let found = [crate::audio::find_ffmpeg(""), crate::audio::find_ffprobe("")];
    std::env::set_current_dir(before).unwrap();
    for tool in found.iter().flatten() {
        assert!(!tool.starts_with(&folder), "would run {}", tool.display());
    }
}
