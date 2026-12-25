//! Damaged, cut-off and unusual files. A decode that lost speech must say so; a good file must not.
use super::*;

/// Element with an 8-byte size.
fn el(id: &[u8], data: &[u8]) -> Vec<u8> {
    let size = (data.len() as u64 | 1 << 56).to_be_bytes();
    [id, &size, data].concat()
}

fn uint(id: &[u8], v: u64) -> Vec<u8> {
    el(id, &v.to_be_bytes())
}

/// A test recording: 16-bit PCM audio at 16 kHz, plus a second track standing in for video.
#[derive(Clone)]
struct Mkv {
    /// Unknown sizes and no duration, as a live recorder writes them.
    live: bool,
    duration_secs: Option<f64>,
    /// Second the audio starts and ends.
    audio: (usize, usize),
    video_secs: usize,
    /// Seconds added to every time from the middle on, as after a paused recording.
    jump: usize,
}

impl Mkv {
    fn live(secs: usize) -> Self {
        Self { live: true, duration_secs: None, audio: (0, secs), video_secs: secs, jump: 0 }
    }

    fn finished(secs: usize) -> Self {
        Self { live: false, duration_secs: Some(secs as f64), ..Self::live(secs) }
    }

    fn bytes(&self) -> Vec<u8> {
        let audio = [
            uint(&[0xD7], 1), uint(&[0x73, 0xC5], 1), uint(&[0x83], 2), el(&[0x86], b"A_PCM/INT/LIT"),
            el(&[0xE1], &[el(&[0xB5], &16000f64.to_be_bytes()), uint(&[0x9F], 1), uint(&[0x62, 0x64], 16)].concat()),
        ];
        let video = [uint(&[0xD7], 2), uint(&[0x73, 0xC5], 2), uint(&[0x83], 0x11), el(&[0x86], b"S_TEXT/UTF8")];
        let mut info = [uint(&[0x2A, 0xD7, 0xB1], 1_000_000), el(&[0x4D, 0x80], b"t"), el(&[0x57, 0x41], b"t")].concat();
        if let Some(secs) = self.duration_secs {
            info.extend(el(&[0x44, 0x89], &(secs * 1000.0).to_be_bytes()));
        }
        let mut body = [
            el(&[0x15, 0x49, 0xA9, 0x66], &info),
            el(&[0x16, 0x54, 0xAE, 0x6B], &[el(&[0xAE], &audio.concat()), el(&[0xAE], &video.concat())].concat()),
        ]
        .concat();
        for sec in 0..self.audio.1.max(self.video_secs) {
            let shift = if sec >= self.video_secs / 2 { self.jump } else { 0 };
            let mut cluster = uint(&[0xE7], (sec + shift) as u64 * 1000);
            for block in 0..50u16 {
                let time = (block * 20).to_be_bytes();
                if sec < self.video_secs {
                    cluster.extend(el(&[0xA3], &[&[0x82, time[0], time[1], 0x80], &[0x55u8; 200][..]].concat()));
                }
                if (self.audio.0..self.audio.1).contains(&sec) {
                    let pcm = 8000i16.to_le_bytes().repeat(320);
                    cluster.extend(el(&[0xA3], &[&[0x81, time[0], time[1], 0x80], &pcm[..]].concat()));
                }
            }
            body.extend(self.wrap(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
        }
        let header = [uint(&[0x42, 0x86], 1), el(&[0x42, 0x82], b"matroska"), uint(&[0x42, 0x87], 4), uint(&[0x42, 0x85], 2)];
        [el(&[0x1A, 0x45, 0xDF, 0xA3], &header.concat()), self.wrap(&[0x18, 0x53, 0x80, 0x67], &body)].concat()
    }

    fn wrap(&self, id: &[u8], data: &[u8]) -> Vec<u8> {
        if self.live { [id, &[0x01], &[0xFF; 7], data].concat() } else { el(id, data) }
    }
}

/// Decodes without FFmpeg: seconds of audio, and the warning.
fn decode(name: &str, bytes: &[u8]) -> (f64, Option<String>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).unwrap();
    let audio = decode_via_symphonia(&path, 0).unwrap();
    (audio.samples.len() as f64 / 16_000.0, audio.warning)
}

fn with_hole(mut bytes: Vec<u8>, from: f64, to: f64, fill: impl Fn(usize) -> u8) -> Vec<u8> {
    let n = bytes.len() as f64;
    for i in (n * from) as usize..(n * to) as usize {
        bytes[i] = fill(i);
    }
    bytes
}

fn noise(i: usize) -> u8 {
    ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as u8
}

#[test]
fn a_small_hole_in_a_recording_costs_only_what_it_covers() {
    for kind in [Mkv::live(20), Mkv::finished(20)] {
        for from in [0.2, 0.41, 0.73] {
            for fill in [(|_| 0) as fn(usize) -> u8, noise] {
                let (secs, warning) = decode("a.mkv", &with_hole(kind.bytes(), from, from + 0.005, fill));
                assert!(secs > 19.5 && secs <= 20.0, "live {}, hole at {from}: {secs} s", kind.live);
                assert_eq!(warning, None);
            }
        }
    }
}

/// One damaged byte in the header made 128 samples a second of 16,000, and an hour of audio
/// became five days of it: more than fits in memory, which ended the app.
#[test]
fn a_damaged_sample_rate_is_an_error_and_not_days_of_audio() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.wav");
    write_wav_16k(&path, &[0.1; 32_000]).unwrap();
    let good = std::fs::read(&path).unwrap();
    assert_eq!(good[24..28], 16_000u32.to_le_bytes());
    let no_ffmpeg = dir.path().join("ffmpeg.exe");
    std::fs::write(&no_ffmpeg, "a web page").unwrap();
    for rate in [999u32, 128, 1] {
        let mut bytes = good.clone();
        bytes[24..28].copy_from_slice(&rate.to_le_bytes());
        // First only the rate, then also the bytes a second, which the WAV reader compares.
        for fits in [false, true] {
            if fits {
                bytes[28..32].copy_from_slice(&(rate * 2).to_le_bytes());
                std::fs::write(&path, &bytes).unwrap();
                let error = decode_wav_to_16k_mono(&path).err().unwrap_or_else(|| panic!("{rate} is taken for the truth as WAV"));
                assert!(error.to_string().starts_with("The file is damaged"), "{error:#}");
            }
            std::fs::write(&path, &bytes).unwrap();
            for read in [decode_audio_checked(&path, 0, ""), decode_audio_checked(&path, 0, no_ffmpeg.to_str().unwrap()), decode_via_symphonia(&path, 0)] {
                let error = format!("{:#}", read.err().unwrap_or_else(|| panic!("{rate} is taken for the truth")));
                assert!(error.contains(&format!("{rate} samples a second")) || error.contains("1 sample a second"), "{error}");
                assert!(!error.contains("FFmpeg"), "it wouldn't help: {error}");
            }
        }
    }
    let mut bytes = good;
    bytes[24..28].copy_from_slice(&4_000u32.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(decode_audio_checked(&path, 0, "").unwrap().samples.len(), 128_000);
}

#[test]
fn a_large_hole_is_skipped_and_reported() {
    for kind in [Mkv::live(40), Mkv::finished(40)] {
        for fill in [(|_| 0) as fn(usize) -> u8, noise] {
            let (secs, warning) = decode("a.mkv", &with_hole(kind.bytes(), 0.5, 0.75, fill));
            // The lost part is silent, so that what follows keeps its time.
            assert!((secs - 40.0).abs() < 0.3, "live {}: {secs} s", kind.live);
            let warning = warning.expect("ten lost seconds need a warning");
            assert!(warning.contains("around 0:") && warning.starts_with("About 10 seconds"), "{warning}");
        }
    }
}

/// The hole takes the start of the last cluster, so nothing after it says what time it is.
#[test]
fn audio_after_a_lost_cluster_start_is_kept() {
    let bytes = Mkv::live(10).bytes();
    let start = bytes.windows(4).rposition(|w| w == [0x1F, 0x43, 0xB6, 0x75]).unwrap() as f64 / bytes.len() as f64;
    let (secs, _) = decode("a.mkv", &with_hole(bytes, start - 0.01, start + 0.01, |_| 0));
    assert!(secs > 9.6, "{secs} s");
}

#[test]
fn a_recording_that_ends_early_says_where() {
    // Cut in half, but its header still promises 60 seconds.
    let long = Mkv { duration_secs: Some(60.0), ..Mkv::live(60) }.bytes();
    let (secs, warning) = decode("a.mkv", &long[..long.len() / 2]);
    assert!((29.0..31.0).contains(&secs), "{secs} s");
    let warning = warning.unwrap();
    assert!(warning.contains("stops at 0:") && warning.contains("of about 1:00"), "{warning}");
    // No length to compare with, but the second half is there and can't be read.
    let (_, warning) = decode("a.mkv", &with_hole(Mkv::live(60).bytes(), 0.5, 1.0, |_| 0));
    assert!(warning.unwrap().contains("stops at 0:"));
}

#[test]
fn good_recordings_give_no_warning() {
    let live = Mkv::live(20).bytes();
    let cases = [
        ("live", live.clone(), 20.0),
        ("live, closed in the middle of a block", live[..live.len() / 2].to_vec(), 10.0),
        ("live, with data after it", [&live[..], &(0..5000).map(noise).collect::<Vec<_>>()].concat(), 20.0),
        ("finished", Mkv::finished(20).bytes(), 20.0),
        ("finished, with data after it", [Mkv::finished(20).bytes(), vec![7; 200_000]].concat(), 20.0),
        ("audio shorter than video", Mkv { audio: (0, 8), ..Mkv::finished(20) }.bytes(), 8.0),
        ("audio starts late", Mkv { audio: (12, 20), ..Mkv::finished(20) }.bytes(), 20.0),
        ("paused while recording", Mkv { jump: 30, ..Mkv::live(20) }.bytes(), 50.0),
    ];
    for (name, bytes, expected) in cases {
        let (secs, warning) = decode("a.mkv", &bytes);
        assert!((secs - expected).abs() < 0.3, "{name}: {secs} s");
        assert_eq!(warning, None, "{name}");
    }
}

#[test]
fn a_cut_off_wav_is_reported_and_a_streamed_one_is_not() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.wav");
    write_wav_16k(&path, &vec![0.1; 16_000 * 10]).unwrap();
    let whole = std::fs::read(&path).unwrap();
    let check = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        let audio = decode_audio_checked(&path, 0, "").unwrap();
        (audio.samples.len() / 16_000, audio.warning)
    };
    assert_eq!(check(&whole), (10, None));
    let (secs, warning) = check(&whole[..whole.len() / 2]);
    assert_eq!(secs, 4);
    assert!(warning.unwrap().contains("of about 0:10"));
    // Written to a pipe: the size was never filled in.
    let mut streamed = whole.clone();
    streamed[4..8].fill(0xFF);
    streamed[40..44].fill(0xFF);
    assert_eq!(check(&streamed), (10, None));
}

/// Runs only where FFmpeg is installed or named in VERBATIM_TEST_FFMPEG.
#[test]
fn what_ffmpeg_skips_is_reported_too() {
    let Some(ffmpeg) = find_ffmpeg(&std::env::var("VERBATIM_TEST_FFMPEG").unwrap_or_default()) else {
        eprintln!("skipped: no FFmpeg");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.mkv");
    let run = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        decode_via_ffmpeg(&ffmpeg, &path, 0).unwrap().warning
    };
    assert_eq!(run(&Mkv::live(40).bytes()), None);
    assert_eq!(run(&Mkv { audio: (0, 8), ..Mkv::finished(40) }.bytes()), None);
    let holed = with_hole(Mkv::live(40).bytes(), 0.5, 0.75, noise);
    assert!(run(&holed).unwrap().contains("seconds of audio"));
    let long = Mkv::finished(40).bytes();
    assert!(run(&long[..long.len() / 2]).unwrap().contains("of about 0:40"));
}

/// A bad packet in the middle used to end the whole track.
#[test]
fn a_bad_packet_costs_only_itself() {
    // 16 kHz mono AAC, 1024 samples a frame: silent frames, and one that breaks off.
    let frame = |data: &[u8]| {
        let len = data.len() + 7;
        let header = [0xFF, 0xF1, 0x60, 0x40 | (len >> 11) as u8, (len >> 3) as u8, (len << 5) as u8 | 0x1F, 0xFC];
        [&header[..], data].concat()
    };
    let good = frame(&[0x00, 0xC8, 0x00, 0x80, 0x23, 0x80]).repeat(100);
    let (all, _) = decode("a.aac", &good.repeat(2));
    let (secs, warning) = decode("a.aac", &[&good[..], &frame(&[0x00, 0xC8]), &good].concat());
    assert!(all > 12.0 && secs > all - 0.2, "{secs} of {all} s");
    assert_eq!(warning, None);
}
