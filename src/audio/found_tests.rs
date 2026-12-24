//! Files that once came out too early, too short or empty. They need FFmpeg to make the files.
use super::*;
use std::process::Command;

fn ff(args: &[&str]) {
    let exe = find_ffmpeg("").expect("FFmpeg");
    let out = Command::new(exe).args(["-nostdin", "-v", "error", "-y"]).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
}
/// Seconds at which each loud stretch begins (quiet for at least 0.3 s before it).
fn onsets(s: &[f32]) -> Vec<f64> {
    let (mut out, mut quiet) = (vec![], 100);
    for (i, f) in s.chunks(160).enumerate() {
        let loud = f.iter().any(|v| v.abs() > 0.03);
        if loud && quiet >= 30 { out.push((i as f64) / 100.0); }
        quiet = if loud { 0 } else { quiet + 1 };
    }
    out
}
fn near(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.15)
}
/// 4 seconds, tone from 2 to 3.
const BURST: &str = "aevalsrc='0.5*sin(880*PI*t)*between(t,2,3)':s=48000:d=4";

#[test]
#[ignore = "needs FFmpeg"]
fn a_track_that_starts_late_keeps_its_time() {
    let d = tempdir();
    let mut bad = vec![];
    for (name, codec) in [("a.mkv", "libopus"), ("a.mkv", "pcm_s16le"), ("a.mp4", "aac"), ("a.mov", "aac")] {
        let p = d.join(format!("{codec}-{name}"));
        ff(&["-f", "lavfi", "-i", BURST, "-itsoffset", "3", "-f", "lavfi", "-i", BURST, "-map", "0:a", "-map", "1:a", "-c:a", codec, p.to_str().unwrap()]);
        for (track, want) in [(0, 2.0), (1, 5.0)] {
            let got = onsets(&decode_audio_to_16k_mono(&p, track, "").unwrap());
            eprintln!("{codec} {name} track {track}: ffmpeg {got:?}, want {want}; builtin {:?}", decode_via_symphonia(&p, track).map(|s| onsets(&s)).map_err(|e| e.to_string()));
            if !near(&got, &[want]) { bad.push((codec, name, track, got)); }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Audio that starts after the video, one track.
#[test]
#[ignore = "needs FFmpeg"]
fn audio_that_starts_after_the_video_keeps_its_time() {
    let d = tempdir();
    let mut bad = vec![];
    for name in ["v.mkv", "v.mp4"] {
        let p = d.join(name);
        ff(&["-f", "lavfi", "-i", "color=s=64x64:r=10:d=8", "-itsoffset", "3", "-f", "lavfi", "-i", BURST, "-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-c:a", "aac", p.to_str().unwrap()]);
        let got = onsets(&decode_audio_to_16k_mono(&p, 0, "").unwrap());
        if !near(&got, &[5.0]) { bad.push((name, got)); }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
#[ignore = "needs FFmpeg"]
fn a_gap_in_the_middle_keeps_later_times() {
    let d = tempdir();
    let p = d.join("gap.mkv");
    let src = "aevalsrc='0.5*sin(880*PI*t)*(between(t,1,2)+between(t,12,13))':s=48000:d=14,aselect='lt(t,3)+gt(t,11)'";
    ff(&["-f", "lavfi", "-i", src, "-c:a", "libopus", p.to_str().unwrap()]);
    let got = onsets(&decode_audio_to_16k_mono(&p, 0, "").unwrap());
    assert!(near(&got, &[1.0, 12.0]), "{got:?}");
}

#[test]
#[ignore = "needs FFmpeg"]
fn joined_files_are_read_to_the_end() {
    let d = tempdir();
    let mut bad = vec![];
    for (ext, codec) in [("ogg", "libvorbis"), ("ogg", "flac"), ("opus", "libopus"), ("mp3", "libmp3lame"), ("aac", "aac"), ("flac", "flac")] {
        let one = d.join(format!("one-{codec}.{ext}"));
        ff(&["-f", "lavfi", "-i", BURST, "-c:a", codec, one.to_str().unwrap()]);
        let bytes = std::fs::read(&one).unwrap();
        let two = d.join(format!("two-{codec}.{ext}"));
        std::fs::write(&two, [bytes.clone(), bytes].concat()).unwrap();
        let got = decode_audio_to_16k_mono(&two, 0, "").map(|s| onsets(&s)).map_err(|e| e.to_string());
        let ffm = decode_via_ffmpeg(&find_ffmpeg("").unwrap(), &two, 0).map(|s| onsets(&s)).map_err(|e| e.to_string());
        eprintln!("{codec}.{ext}: {got:?}; ffmpeg alone {ffm:?}");
        if got.as_ref().map_or(0, |g| g.len()) != 2 { bad.push((codec, ext, got)); }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// A recorder that died never wrote the data size. Players and FFmpeg read such files.
#[test]
#[ignore = "needs FFmpeg"]
fn a_wav_whose_size_was_never_written_is_read() {
    let d = tempdir();
    let good = d.join("good.wav");
    ff(&["-f", "lavfi", "-i", BURST, "-c:a", "pcm_s16le", "-bitexact", good.to_str().unwrap()]);
    let mut bytes = std::fs::read(&good).unwrap();
    let at = bytes.windows(4).position(|w| w == b"data").unwrap() + 4;
    for size in [0u32, u32::MAX] {
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        bytes[at..at + 4].copy_from_slice(&size.to_le_bytes());
        let p = d.join(format!("cut-{size}.wav"));
        std::fs::write(&p, &bytes).unwrap();
        let ffm = decode_via_ffmpeg(&find_ffmpeg("").unwrap(), &p, 0).map(|s| s.len()).map_err(|e| e.to_string());
        let t = std::time::Instant::now();
        let got = decode_audio_to_16k_mono(&p, 0, "").map(|s| s.len()).map_err(|e| e.to_string());
        eprintln!("size {size}: {got:?} in {:?}, ffmpeg alone {ffm:?}", t.elapsed());
        assert!(got.as_ref().is_ok_and(|n| n.abs_diff(64_000) < 200), "size {size}: {got:?}, ffmpeg {ffm:?}");
    }
}

/// Every format, rate and layout: right length, tone at the right place and pitch.
#[test]
#[ignore = "needs FFmpeg"]
fn formats_rates_and_layouts_keep_time() {
    let d = tempdir();
    let bad = std::sync::Mutex::new(vec![]);
    std::thread::scope(|scope| for (ext, codec, rates) in [
        ("mp3", "libmp3lame", &[8000, 22050, 44100, 48000][..]), ("m4a", "aac", &[8000, 11025, 44100, 96000]),
        ("m4a", "alac", &[44100, 96000]), ("flac", "flac", &[8000, 37800, 96000]), ("ogg", "libvorbis", &[11025, 44100]),
        ("opus", "libopus", &[48000]), ("wav", "pcm_f64le", &[44100]), ("wav", "pcm_mulaw", &[8000]), ("wav", "adpcm_ms", &[22050]),
        ("wma", "wmav2", &[44100]), ("avi", "libmp3lame", &[44100]), ("webm", "libopus", &[48000]), ("aac", "aac", &[44100]), ("wav", "pcm_u8", &[8000]),
    ] {
        let (d, bad) = (&d, &bad);
        scope.spawn(move || {
        for &rate in rates {
            for ch in [1, 2, 6] {
                if ch == 6 && !matches!(codec, "aac" | "flac" | "libvorbis" | "libopus" | "pcm_f64le") { continue; }
                let p = d.join(format!("{codec}-{rate}-{ch}.{ext}"));
                let r = rate.to_string(); let c = ch.to_string();
                let layout = if ch == 6 { "pan=5.1|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0|c5=c0" } else { "anull" };
                ff(&["-f", "lavfi", "-i", BURST, "-af", layout, "-ar", &r, "-ac", &c, "-c:a", codec, p.to_str().unwrap()]);
                let got = decode_audio_to_16k_mono(&p, 0, "");
                match got {
                    Ok(s) if near(&onsets(&s), &[2.0]) && (s.len() as f64 / 16000.0 - 4.0).abs() < 0.2 => {}
                    Ok(s) => bad.lock().unwrap().push(format!("{} -> {:?} len {:.2}", p.file_name().unwrap().to_string_lossy(), onsets(&s), s.len() as f64 / 16000.0)),
                    Err(e) => bad.lock().unwrap().push(format!("{} -> {e}", p.file_name().unwrap().to_string_lossy())),
                }
            }
        }
        });
    });
    let bad = bad.into_inner().unwrap();
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The rate in the MP4 box is not always the rate the AAC data decodes at: FFmpeg writes
/// 48000 for 96 kHz, and HE-AAC files give the doubled rate there.
#[test]
#[ignore = "needs FFmpeg"]
fn m4a_uses_the_rate_the_audio_decodes_at() {
    let d = tempdir();
    let mut bad = vec![];
    for (rate, patch) in [("96000", None), ("88200", None), ("22050", Some(44_100u32))] {
        let p = d.join(format!("{rate}.m4a"));
        ff(&["-f", "lavfi", "-i", BURST, "-ar", rate, "-c:a", "aac", p.to_str().unwrap()]);
        if let Some(new) = patch {
            let mut b = std::fs::read(&p).unwrap();
            let at = b.windows(4).position(|w| w == b"mp4a").unwrap() + 28;
            assert_eq!(b[at..at + 4], (22_050u32 << 16).to_be_bytes());
            b[at..at + 4].copy_from_slice(&(new << 16).to_be_bytes());
            std::fs::write(&p, b).unwrap();
        }
        let s = decode_audio_to_16k_mono(&p, 0, "").unwrap();
        let f = decode_via_ffmpeg(&find_ffmpeg("").unwrap(), &p, 0).unwrap();
        if !near(&onsets(&s), &[2.0]) { bad.push((rate, onsets(&s), s.len() as f64 / 16e3, "ffmpeg", onsets(&f))); }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
#[ignore = "needs FFmpeg"]
fn a_wav_with_the_streaming_size_is_read() {
    let d = tempdir();
    let good = d.join("good.wav");
    ff(&["-f", "lavfi", "-i", BURST, "-bitexact", good.to_str().unwrap()]);
    let mut b = std::fs::read(&good).unwrap();
    let at = b.windows(4).position(|w| w == b"data").unwrap() + 4;
    b[4..8].fill(255);
    b[at..at + 4].fill(255);
    std::fs::write(&good, b).unwrap();
    let t = std::time::Instant::now();
    let n = decode_audio_to_16k_mono(&good, 0, "").unwrap().len();
    eprintln!("streaming size: {n} in {:?}", t.elapsed());
    assert!(n.abs_diff(64_000) < 200);
}

/// Cut anywhere: an error, or the audio up to there at the right times. Never a hang or panic.
#[test]
#[ignore = "needs FFmpeg"]
fn cut_and_damaged_files_end_cleanly() {
    let d = tempdir();
    std::thread::scope(|scope| for (ext, codec) in [("mp3", "libmp3lame"), ("flac", "flac"), ("ogg", "libvorbis"), ("m4a", "aac"), ("wav", "pcm_s24le"), ("mp4", "aac"), ("opus", "libopus")] {
        let d = &d;
        scope.spawn(move || {
            let p = d.join(format!("full.{ext}"));
            ff(&["-f", "lavfi", "-i", BURST, "-c:a", codec, p.to_str().unwrap()]);
            let bytes = std::fs::read(&p).unwrap();
            for (i, cut) in [0, 1, 11, 60, bytes.len() / 4, bytes.len() * 7 / 8, bytes.len() - 1].into_iter().enumerate() {
                let c = d.join(format!("cut{i}.{ext}"));
                std::fs::write(&c, &bytes[..cut]).unwrap();
                if let Ok(s) = decode_audio_to_16k_mono(&c, 0, "") {
                    let on = onsets(&s);
                    assert!(on.is_empty() || near(&on, &[2.0]), "{ext} cut at {cut}: {on:?}");
                    if cut < 100 { assert!(s.is_empty(), "{ext} cut at {cut}"); }
                }
            }
            let t = d.join(format!("text.{ext}"));
            std::fs::write(&t, "just some text ".repeat(500)).unwrap();
            eprintln!("{ext} holding text: {:?}", decode_audio_to_16k_mono(&t, 0, "").map(|s| s.len()).map_err(|e| e.to_string().chars().take(80).collect::<String>()));
        });
    });
}

#[test]
#[ignore = "memory: run alone and read the peak"]
fn twenty_minutes_of_stereo_wav() {
    let p = tempdir().join("long.wav");
    ff(&["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=1200", "-c:a", "pcm_s16le", p.to_str().unwrap()]);
    assert_eq!(decode_wav_to_16k_mono(&p).unwrap().len(), 1200 * 16_000);
    std::fs::remove_file(p).unwrap();
}

fn tempdir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("ti-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}
