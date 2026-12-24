//! Sounds land at the same time in every track of a file, whatever was lost.
use super::*;
use std::process::Command;

/// Element with an 8-byte size.
fn el(id: &[u8], data: &[u8]) -> Vec<u8> {
    [id, &(data.len() as u64 | 1 << 56).to_be_bytes(), data].concat()
}

/// A Matroska file with two 16-bit PCM tracks at 16 kHz, 40 seconds long, in 20 ms blocks.
/// Both have the same short tone every 5 seconds. `edit` may change a block, given its track
/// and time in seconds.
fn two_tracks(edit: impl Fn(u8, f64, &mut Vec<u8>)) -> Vec<u8> {
    let track = |number: u8| {
        let audio = [el(&[0xB5], &16000f64.to_be_bytes()), el(&[0x9F], &[1]), el(&[0x62, 0x64], &[16])].concat();
        let fields = [el(&[0xD7], &[number]), el(&[0x73, 0xC5], &[number]), el(&[0x83], &[2]), el(&[0x86], b"A_PCM/INT/LIT"), el(&[0xE1], &audio)];
        el(&[0xAE], &fields.concat())
    };
    let info = [el(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes()), el(&[0x4D, 0x80], b"t"), el(&[0x57, 0x41], b"t")].concat();
    let mut body = [el(&[0x15, 0x49, 0xA9, 0x66], &info), el(&[0x16, 0x54, 0xAE, 0x6B], &[track(1), track(2)].concat())].concat();
    for sec in 0..40u32 {
        let mut cluster = el(&[0xE7], &(sec * 1000).to_be_bytes());
        for block in 0..50u16 {
            for number in [1u8, 2] {
                let pcm = (0..320).flat_map(|i| {
                    let loud = sec % 5 == 0 && block < 10;
                    (if loud { ((i as f32 * 0.6).sin() * 16_000.0) as i16 } else { 0 }).to_le_bytes()
                });
                let time = (block * 20).to_be_bytes();
                let mut data = el(&[0xA3], &[0x80 | number, time[0], time[1], 0x80].into_iter().chain(pcm).collect::<Vec<_>>());
                edit(number, sec as f64 + block as f64 * 0.02, &mut data);
                cluster.extend(data);
            }
        }
        body.extend(el(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
    }
    [el(&[0x1A, 0x45, 0xDF, 0xA3], &el(&[0x42, 0x82], b"matroska")), el(&[0x18, 0x53, 0x80, 0x67], &body)].concat()
}

/// Seconds at which each tone begins.
fn tones(samples: &[f32]) -> Vec<f64> {
    let (mut out, mut last) = (Vec::new(), f64::MIN);
    for (i, _) in samples.iter().enumerate().filter(|(_, s)| s.abs() > 0.1) {
        let at = i as f64 / 16_000.0;
        if at - last > 1.0 {
            out.push(at);
        }
        last = at;
    }
    out
}

fn assert_near(got: &[f64], want: &[f64], what: &str) {
    let near = got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.05);
    assert!(near, "{what}: {got:?}, expected {want:?}");
}

fn every_five(until: u32) -> Vec<f64> {
    (0..until).step_by(5).map(f64::from).collect()
}

/// The FFmpeg to test with, if there is one.
fn ffmpeg() -> Option<PathBuf> {
    find_ffmpeg(&std::env::var("VERBATIM_TEST_FFMPEG").unwrap_or_default())
}

fn run(args: &[&str]) {
    let output = Command::new(ffmpeg().expect("FFmpeg")).args(["-nostdin", "-v", "error", "-y"]).args(args).output().unwrap();
    assert!(output.status.success(), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
}

/// Two microphones in one file, and the second loses some seconds. What it says afterwards must
/// still line up with the first.
#[test]
fn a_loss_in_one_track_keeps_both_in_step() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.mkv");
    let lost = |t: f64| (11.0..18.5).contains(&t);
    let cases = [
        ("blocks missing", two_tracks(|n, t, data| if n == 2 && lost(t) { data.clear() })),
        ("blocks zeroed", two_tracks(|n, t, data| if n == 2 && lost(t) { data.fill(0) })),
        ("many small losses", two_tracks(|n, t, data| if n == 2 && (26..32).contains(&((t * 50.0).round() as u32 % 50)) { data.fill(0xFF) })),
        ("starts late", two_tracks(|n, t, data| if n == 2 && t < 7.0 { data.clear() })),
    ];
    let ffmpeg = ffmpeg();
    for (name, bytes) in cases {
        std::fs::write(&path, bytes).unwrap();
        let expected = match name {
            "many small losses" => every_five(40),
            "starts late" => every_five(40)[2..].to_vec(),
            _ => every_five(40).into_iter().filter(|t| !lost(*t)).collect(),
        };
        let mut readers: Vec<(_, Box<dyn Fn(usize) -> Result<DecodedAudio>>)> = vec![("built-in", Box::new(|t| decode_via_symphonia(&path, t)))];
        if let Some(ffmpeg) = &ffmpeg {
            readers.push(("FFmpeg", Box::new(|t| decode_via_ffmpeg(ffmpeg, &path, t))));
            readers.push(("app", Box::new(|t| decode_audio_checked(&path, t, &ffmpeg.to_string_lossy()))));
        }
        for (reader, read) in readers {
            let (first, second) = (read(0).unwrap(), read(1).unwrap());
            assert_near(&tones(&first), &every_five(40), &format!("{name}, {reader}, whole track"));
            assert_near(&tones(&second), &expected, &format!("{name}, {reader}, damaged track"));
            // FFmpeg gives up the rest of a damaged cluster.
            assert!(reader == "FFmpeg" || first.len() == 640_000, "{name}, {reader}: {}", first.len());
        }
    }
}

/// A recorder that crashed leaves a file shorter than its header says.
#[test]
fn a_cut_off_recording_opens_without_ffmpeg() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.mkv");
    let whole = two_tracks(|_, _, _| ());
    std::fs::write(&path, &whole[..whole.len() * 6 / 10]).unwrap();
    assert_eq!(builtin_decodable_tracks(&path), [true, true]);
    for track in [0, 1] {
        assert_near(&tones(&decode_via_symphonia(&path, track).unwrap()), &every_five(24), "cut off");
    }
}

#[test]
fn joined_wavs_are_read_to_the_end_and_empty_ones_are_not_silence() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.wav");
    let wav = |rate: u32, secs: u32, float: bool| {
        let (bits, sample_format) = if float { (32, SampleFormat::Float) } else { (16, SampleFormat::Int) };
        let mut writer = WavWriter::create(&path, WavSpec { channels: 1, sample_rate: rate, bits_per_sample: bits, sample_format }).unwrap();
        for _ in 0..rate * secs {
            if float { writer.write_sample(0.5f32) } else { writer.write_sample(16_384i16) }.unwrap();
        }
        writer.finalize().unwrap();
        std::fs::read(&path).unwrap()
    };
    let (one, two) = (wav(48_000, 3, false), wav(8_000, 2, true));
    std::fs::write(&path, [one, two].concat()).unwrap();
    let audio = decode_audio_checked(&path, 0, "").unwrap();
    assert_eq!((audio.len(), &audio.warning), (5 * 16_000, &None));
    assert!(audio.iter().all(|s| (s - 0.5).abs() < 0.001));

    // Nothing recorded, with a chunk after the audio that must not be read as sound.
    let empty = [&wav(16_000, 0, false)[..], b"LIST\x04\0\0\0INFO"].concat();
    std::fs::write(&path, empty).unwrap();
    assert!(decode_wav_to_16k_mono(&path).unwrap().is_empty());
    assert!(decode_audio_checked(&path, 0, "").is_err());
}

#[test]
#[ignore = "needs FFmpeg"]
fn joined_files_may_change_their_rate() {
    let dir = tempfile::tempdir().unwrap();
    for (ext, codec) in [("aac", "aac"), ("mp3", "libmp3lame"), ("flac", "flac"), ("ogg", "libvorbis"), ("wav", "pcm_s24le")] {
        let parts = [("48000", "2"), ("22050", "1"), ("44100", "2")].map(|(rate, channels)| {
            let part = dir.path().join(format!("{rate}.{ext}"));
            run(&["-f", "lavfi", "-i", "sine=600:d=5:r=48000,volume=6,volume=0:enable='gt(t,0.3)'", "-ar", rate, "-ac", channels, "-c:a", codec, part.to_str().unwrap()]);
            std::fs::read(part).unwrap()
        });
        let path = dir.path().join(format!("joined.{ext}"));
        std::fs::write(&path, parts.concat()).unwrap();
        let audio = decode_audio_checked(&path, 0, "").unwrap();
        let got = tones(&audio);
        assert!(got.len() == 3 && got.iter().zip([0.0, 5.0, 10.0]).all(|(a, b)| (a - b).abs() < 0.2), "{ext}: {got:?}");
        assert_eq!(audio.warning, None, "{ext}");
    }
}

/// What OBS writes: video and two AAC tracks in fragments, damaged or cut off in the middle.
#[test]
#[ignore = "needs FFmpeg"]
fn damaged_recordings_in_fragments_keep_their_times() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("obs.mp4");
    let tone = "aevalsrc='0.7*sin(1500*2*PI*t)*lt(mod(t,5),0.2)':s=48000:d=40";
    run(&[
        "-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=40", "-f", "lavfi", "-i", tone, "-f", "lavfi", "-i", tone, "-map", "0", "-map", "1", "-map", "2",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "60", "-c:a", "aac", "-movflags", "frag_keyframe+empty_moov+default_base_moof", path.to_str().unwrap(),
    ]);
    let whole = std::fs::read(&path).unwrap();
    let mut holed = whole.clone();
    holed[whole.len() * 4 / 10..whole.len() / 2].fill(0);
    let ffmpeg = ffmpeg().unwrap();
    for (name, bytes) in [("whole", &whole[..]), ("holed", &holed), ("cut off", &whole[..whole.len() * 6 / 10])] {
        std::fs::write(&path, bytes).unwrap();
        for track in [0, 1] {
            for (reader, audio) in [
                ("built-in", decode_via_symphonia(&path, track).unwrap()),
                ("app", decode_audio_checked(&path, track, &ffmpeg.to_string_lossy()).unwrap()),
            ] {
                let got = tones(&audio);
                let what = format!("{name}, track {track}, {reader}");
                match name {
                    "whole" => assert_near(&got, &every_five(40), &what),
                    // A tone inside the hole is lost or not. All others are at their time.
                    _ => assert!(got.iter().all(|t| (t - (t / 5.0).round() * 5.0).abs() < 0.05), "{what}: {got:?}"),
                }
                // FFmpeg alone stops at the first damaged fragment.
                assert!(name != "holed" || got.last().is_some_and(|t| *t > 34.0) && audio.warning.is_some(), "{what}: {got:?}");
                assert!(name != "cut off" || got.len() >= 4, "{what}: {got:?}");
            }
        }
    }
}
