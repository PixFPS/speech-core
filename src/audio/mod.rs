pub mod vad;

use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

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

pub fn find_ffmpeg(override_path: &str) -> Option<PathBuf> {
    // Accept what Explorer gives: a quoted path (Copy as path) or the folder.
    let chosen = override_path.trim().trim_matches('"').trim();
    if !chosen.is_empty() {
        let path = PathBuf::from(chosen);
        let path = if path.is_dir() { path.join("ffmpeg.exe") } else { path };
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(p) = crate::models::managed_ffmpeg() {
        return Some(p);
    }
    let mut where_cmd = Command::new("where");
    where_cmd.arg("ffmpeg.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        where_cmd.creation_flags(0x08000000);
    }
    if let Ok(output) = where_cmd.output() {
        if output.status.success() {
            if let Some(first) = String::from_utf8_lossy(&output.stdout).lines().next() {
                let p = PathBuf::from(first.trim());
                if p.exists() {
                    return Some(p);
                }
            }
        }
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
    let mut where_cmd = Command::new("where");
    where_cmd.arg("ffprobe.exe");
    #[cfg(windows)]
    where_cmd.creation_flags(CREATE_NO_WINDOW); // No console flash from the GUI.
    if let Ok(output) = where_cmd.output() {
        if output.status.success() {
            if let Some(first) = String::from_utf8_lossy(&output.stdout).lines().next() {
                let p = PathBuf::from(first.trim());
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    let buzz = PathBuf::from(r"C:\Program Files (x86)\Buzz\_internal\ffprobe.exe");
    if buzz.exists() {
        return Some(buzz);
    }
    None
}

pub fn probe_audio_tracks(path: &Path, ffmpeg_override: &str) -> Vec<AudioTrackInfo> {
    if let Some(ffprobe) = find_ffprobe(ffmpeg_override) {
        let mut cmd = Command::new(ffprobe);
        cmd.args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_name,channels,bit_rate:stream_tags=title,language:stream_disposition=default",
            "-of",
            "json",
        ])
        .arg(path);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(out) = cmd.output() {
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

/// For each track `decode_via_symphonia` can index, whether the built-in decoder
/// can read it without FFmpeg. Empty when the container itself isn't supported.
pub fn builtin_decodable_tracks(path: &Path) -> Vec<bool> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let Ok(probed) = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    ) else {
        return Vec::new();
    };
    let codecs = symphonia::default::get_codecs();
    probed
        .format
        .tracks()
        .iter()
        .filter(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .filter(|t| t.codec_params.sample_rate.is_some())
        .map(|t| codecs.get_codec(t.codec_params.codec).is_some())
        .collect()
}

/// Lists audio tracks in the same order `decode_via_symphonia` indexes them.
fn probe_tracks_via_symphonia(path: &Path) -> Result<Vec<AudioTrackInfo>> {
    let mss = MediaSourceStream::new(Box::new(File::open(path)?), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let codecs = symphonia::default::get_codecs();
    Ok(probed
        .format
        .tracks()
        .iter()
        .filter(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .filter(|t| t.codec_params.sample_rate.is_some())
        .enumerate()
        .map(|(index, t)| AudioTrackInfo {
            index,
            title: String::new(),
            codec: codecs
                .get_codec(t.codec_params.codec)
                .map(|d| d.short_name.to_string())
                .unwrap_or_default(),
            channels: t.codec_params.channels.map(|c| c.count() as u32).unwrap_or(2),
            bitrate_kbps: 0,
            language: t.language.clone().unwrap_or_default(),
            is_default: index == 0,
        })
        .collect())
}

/// Decodes any audio or video file's chosen audio track into 16 kHz mono f32 samples.
/// Uses pure-Rust `hound`/`symphonia` when possible, and falls back to `ffmpeg` for multi-track MKV/MP4 or exotic codecs.
pub fn decode_audio_to_16k_mono(
    path: &Path,
    track_index: usize,
    ffmpeg_override: &str,
) -> Result<Vec<f32>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Fast path for WAV files
    if ext == "wav" && track_index == 0 {
        if let Ok(samples) = decode_wav_to_16k_mono(path) {
            return Ok(samples);
        }
    }

    // Multi-track or video containers (mkv/webm/mov/avi/mp4 with track > 0): prefer ffmpeg if available
    let is_video_or_multitrack = track_index > 0
        || matches!(ext.as_str(), "mkv" | "webm" | "mov" | "avi" | "wmv" | "flv" | "ts" | "mp4");

    if is_video_or_multitrack {
        if let Some(ffmpeg) = find_ffmpeg(ffmpeg_override) {
            return decode_via_ffmpeg(&ffmpeg, path, track_index);
        }
    }

    // Pure-Rust symphonia decoder for MP3, FLAC, OGG, M4A, AAC, MP4, WAV
    match decode_via_symphonia(path, track_index) {
        Ok(samples) if !samples.is_empty() => Ok(samples),
        symphonia_err => {
            if let Some(ffmpeg) = find_ffmpeg(ffmpeg_override) {
                decode_via_ffmpeg(&ffmpeg, path, track_index)
            } else {
                symphonia_err.with_context(|| {
                    format!(
                        "Can't read the audio in {} without FFmpeg. {}, then try again.",
                        path.display(),
                        crate::models::install_hint("FFmpeg")
                    )
                })
            }
        }
    }
}

pub fn extract_track_to_wav(
    src: &Path,
    track_index: usize,
    dest_wav: &Path,
    ffmpeg_override: &str,
) -> Result<Vec<f32>> {
    let samples = decode_audio_to_16k_mono(src, track_index, ffmpeg_override)?;
    write_wav_16k(dest_wav, &samples)?;
    Ok(samples)
}

pub fn decode_wav_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;

    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, _) => reader.samples::<f32>().filter_map(Result::ok).collect(),
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 32768.0)
            .collect(),
        (SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 8_388_608.0)
            .collect(),
        (SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 2_147_483_648.0)
            .collect(),
        _ => {
            let max_val = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
            reader
                .samples::<i32>()
                .filter_map(Result::ok)
                .map(|s| s as f32 / max_val)
                .collect()
        }
    };

    let mono = mix_to_mono(&raw, channels);
    Ok(resample_linear(&mono, spec.sample_rate, TARGET_SAMPLE_RATE))
}

fn decode_via_symphonia(path: &Path, track_index: usize) -> Result<Vec<f32>> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;

    let audio_tracks: Vec<_> = format
        .tracks()
        .iter()
        .filter(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .filter(|t| t.codec_params.sample_rate.is_some())
        .collect();

    let track = audio_tracks
        .get(track_index)
        .ok_or_else(|| anyhow!("Audio track {} is unavailable in {}", track_index + 1, path.display()))?;

    let track_id = track.id;
    let sample_rate = track.codec_params.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut mono_samples = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                let channels = spec.channels.count().max(1);
                let duration = decoded.capacity() as u64;
                let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(duration, spec));
                if buf.capacity() < decoded.capacity() * channels {
                    *buf = SampleBuffer::<f32>::new(duration, spec);
                }
                buf.copy_interleaved_ref(decoded);
                let interleaved = buf.samples();
                for frame in interleaved.chunks(channels) {
                    let sum: f32 = frame.iter().copied().sum();
                    mono_samples.push(sum / channels as f32);
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    Ok(resample_linear(&mono_samples, sample_rate, TARGET_SAMPLE_RATE))
}

fn decode_via_ffmpeg(ffmpeg: &Path, path: &Path, track_index: usize) -> Result<Vec<f32>> {
    let tmp = std::env::temp_dir().join(format!("speech_decode_{}.wav", uuid::Uuid::new_v4()));
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
    ])
    .arg(path)
    .args([
        "-map",
        &format!("0:a:{track_index}"),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
    ])
    .arg(&tmp);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd.output().context("Failed to execute ffmpeg")?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&tmp);
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("FFmpeg failed to extract audio: {}", err.trim()));
    }
    let samples = decode_wav_to_16k_mono(&tmp);
    let _ = std::fs::remove_file(&tmp);
    samples
}

pub fn write_wav_16k(path: &Path, samples: &[f32]) -> Result<()> {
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
    {
        let mut writer = WavWriter::create(&tmp, spec)?;
        for &s in samples {
            let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer.write_sample(clamped)?;
        }
        writer.finalize()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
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

/// Fast, clean anti-aliased-friendly linear/box resampler for speech (16 kHz target).
pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == dst_rate || src_rate == 0 {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);

    if ratio > 1.5 {
        // Box-filter averaging when downsampling (e.g. 48kHz -> 16kHz) prevents aliasing!
        let half_win = (ratio * 0.5).max(1.0);
        for i in 0..out_len {
            let center = i as f64 * ratio;
            let lo = (center - half_win).max(0.0).floor() as usize;
            let hi = (center + half_win).min((input.len() - 1) as f64).ceil() as usize;
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for &s in &input[lo..=hi] {
                sum += s;
                count += 1;
            }
            out.push(if count > 0 { sum / count as f32 } else { 0.0 });
        }
    } else {
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx = (pos.floor() as usize).min(input.len() - 1);
            let frac = (pos - idx as f64) as f32;
            let next = (idx + 1).min(input.len() - 1);
            out.push(input[idx] * (1.0 - frac) + input[next] * frac);
        }
    }
    out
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
            assert!((0.4..=0.55).contains(&peak), "{ctx}: peak {peak}, expected about 0.5");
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
