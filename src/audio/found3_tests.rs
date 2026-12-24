//! Third test round: files as recorders, phones and editors write them. A tone of its own in
//! every burst of every track, so any piece of sound can be found again with its time and track.
use super::*;

const BURSTS: usize = 38;

fn hz(track: usize, k: usize) -> f64 { 300.0 + 60.0 * k as f64 + 20.0 * track as f64 }
fn at(k: usize) -> f64 { 1.0 + 1.5 * k as f64 }

fn level(s: &[f32], from: usize, len: usize, hz: f64) -> f64 {
    let w = hz * std::f64::consts::TAU / 16_000.0;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, v) in s.iter().skip(from).take(len).enumerate() {
        re += *v as f64 * (w * i as f64).cos();
        im += *v as f64 * (w * i as f64).sin();
    }
    (re * re + im * im).sqrt() * 2.0 / len as f64
}

/// Every place where this burst is heard, to about 10 ms.
fn heard(s: &[f32], hz: f64, loud: f64) -> Vec<f64> {
    let (step, len) = (3200, 1600);
    let mut found = Vec::new();
    let mut n = 0;
    while n < s.len() {
        if level(s, n, len, hz) > loud {
            // Half as loud as in the middle of the burst: half of the window is in it.
            let full = level(s, n + 3200, len, hz).max(loud);
            let from = n.saturating_sub(4000);
            let start = (from..n + 1600).step_by(40).find(|&m| level(s, m, len, hz) >= full / 2.0).unwrap_or(n);
            found.push((start + len / 2) as f64 / 16_000.0);
            n += 9600;
        } else {
            n += step;
        }
    }
    found
}

/// "track B: 0-17 +0.00, 18-37 +5.00", with what is missing left out.
fn describe(s: &[f32]) -> String {
    // Half as loud as the loudest tone, so what an encoder smears into the others does not count.
    let loud = s.iter().fold(0f32, |a, v| a.max(v.abs())) as f64 * 0.45;
    let mut out = Vec::new();
    for track in 0..3 {
        let mut runs: Vec<(usize, usize, f64)> = Vec::new();
        for k in 0..BURSTS {
            for t in heard(s, hz(track, k), loud) {
                let by = t - at(k);
                match runs.iter_mut().find(|(_, to, last)| (*last - by).abs() < 0.03 && *to + 1 == k) {
                    Some((_, to, _)) => *to = k,
                    _ => runs.push((k, k, by)),
                }
            }
        }
        if !runs.is_empty() {
            let runs: Vec<_> = runs.iter().map(|(a, b, by)| format!("{a}-{b} {by:+.2}")).collect();
            out.push(format!("{}: {}", ["A", "B", "C"][track], runs.join(", ")));
        }
    }
    out.join(" | ")
}

/// Writes the three sources to T3A_DIR\src, or says for each file in T3A_DIR what is heard when.
#[test]
#[ignore = "a tool: T3A_DIR"]
fn table() {
    let dir = PathBuf::from(std::env::var("T3A_DIR").unwrap());
    if !dir.join("src/C.wav").exists() {
        for track in 0..3 {
            let mut s = vec![0.0f32; 60 * 16_000];
            for k in 0..BURSTS {
                let from = (at(k) * 16_000.0) as usize;
                for i in 0..8000 {
                    s[from + i] = 0.5 * (i as f64 / 16_000.0 * hz(track, k) * std::f64::consts::TAU).sin() as f32;
                }
            }
            write_wav_16k(&dir.join("src").join(format!("{}.wav", ["A", "B", "C"][track])), &s).unwrap();
        }
    }
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    files.sort();
    let (next, all) = (std::sync::atomic::AtomicUsize::new(0), std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| for _ in 0..6 {
        scope.spawn(|| while let Some(p) = files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let said = look(p, &dir);
            all.lock().unwrap().push(said);
        });
    });
    let mut all = all.into_inner().unwrap();
    all.sort();
    println!("{}", all.concat());
}

fn look(p: &Path, dir: &Path) -> String {
    use std::fmt::Write;
    let started = std::time::Instant::now();
    let tracks = probe_audio_tracks(p, "");
    let mut out = format!("== {} tracks {} builtin {:?}\n", p.file_name().unwrap().to_string_lossy(), tracks.len(), builtin_decodable_tracks(p));
    for track in 0..tracks.len().max(1) {
        for (way, got) in [("app", decode_audio_checked(p, track, "")), ("own", decode_via_symphonia(p, track))] {
            let _ = match got {
                Ok(a) => writeln!(out, "  {track} {way} {:6.2}s {} {}", a.samples.len() as f64 / 16e3, describe(&a.samples), a.warning.map(|w| format!("!! {w}")).unwrap_or_default()),
                Err(e) => writeln!(out, "  {track} {way} error {}", format!("{e:#}").replace(&dir.display().to_string(), "").chars().take(150).collect::<String>()),
            };
        }
    }
    if started.elapsed().as_secs() > 15 { let _ = writeln!(out, "  9 slow: {:.0} s", started.elapsed().as_secs_f64()); }
    out
}

pub(super) fn ff(args: &[&str]) -> bool {
    let exe = find_ffmpeg("").expect("FFmpeg on PATH");
    let out = std::process::Command::new(exe).args(["-nostdin", "-v", "error", "-y"]).args(args).output().unwrap();
    if !out.status.success() { println!("{args:?}: {}", String::from_utf8_lossy(&out.stderr)); }
    out.status.success()
}

fn make(args: &[&str]) {
    assert!(ff(args), "{args:?}");
}

/// A source file with this track's bursts, `secs` long.
pub(super) fn source(dir: &Path, track: usize, secs: usize) -> String {
    let mut s = vec![0.0f32; secs * 16_000];
    for k in (0..BURSTS).filter(|&k| at(k) + 0.5 < secs as f64) {
        let from = (at(k) * 16_000.0) as usize;
        for i in 0..8000 {
            s[from + i] = 0.5 * (i as f64 / 16_000.0 * hz(track, k) * std::f64::consts::TAU).sin() as f32;
        }
    }
    let p = dir.join(format!("source{track}-{secs}.wav"));
    write_wav_16k(&p, &s).unwrap();
    p.to_string_lossy().into_owned()
}

/// How much later than in its source the first burst of a track is heard.
pub(super) fn first_heard(s: &[f32], track: usize) -> Option<f64> {
    let loud = s.iter().fold(0f32, |a, v| a.max(v.abs())) as f64 * 0.45;
    (0..BURSTS).find_map(|k| heard(s, hz(track, k), loud).first().map(|t| t - at(k)))
}

fn late(p: &Path, index: usize, track: usize) -> f64 {
    first_heard(&decode_audio_checked(p, index, "").unwrap().samples, track).expect("nothing heard")
}

#[test]
#[ignore = "needs FFmpeg"]
fn a_late_opus_track_in_an_ogg_file_keeps_its_time() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (source(dir.path(), 0, 60), source(dir.path(), 1, 60));
    let mut wrong = Vec::new();
    for codec in ["libvorbis", "flac", "libopus"] {
        for by in ["0.4", "3.7", "20"] {
            let p = dir.path().join(format!("{codec}-{by}.ogg"));
            make(&["-i", &a, "-itsoffset", by, "-i", &b, "-map", "0:a", "-map", "1:a", "-ar", "48000", "-c:a", codec, p.to_str().unwrap()]);
            for (index, expected) in [(0, 0.0), (1, by.parse::<f64>().unwrap())] {
                let got = late(&p, index, index);
                if (got - expected).abs() > 0.1 { wrong.push(format!("{codec} track {} is {got:+.2} s late, not {expected:+.2}", index + 1)); }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
#[ignore = "needs FFmpeg"]
fn opus_sound_that_starts_after_the_picture_of_an_ogv_keeps_its_time() {
    let dir = tempfile::tempdir().unwrap();
    let (a, p) = (source(dir.path(), 0, 60), dir.path().join("late.ogv"));
    make(&["-f", "lavfi", "-i", "color=s=64x64:r=10:d=64", "-itsoffset", "3.7", "-i", &a, "-map", "0:v", "-map", "1:a", "-ar", "48000", "-c:v", "libtheora", "-c:a", "libopus", p.to_str().unwrap()]);
    let got = late(&p, 0, 0);
    assert!((got - 3.7).abs() < 0.1, "{got:+.2} s late, not +3.70");
}

#[test]
#[ignore = "needs FFmpeg"]
fn joined_ts_files_keep_their_tracks_together_when_one_is_shorter() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (source(dir.path(), 0, 60), source(dir.path(), 1, 40));
    let (one, two) = (dir.path().join("one.ts"), dir.path().join("two.ts"));
    make(&["-i", &a, "-i", &b, "-map", "0:a", "-map", "1:a", "-ar", "48000", "-c:a", "aac", one.to_str().unwrap()]);
    let part = std::fs::read(&one).unwrap();
    std::fs::write(&two, [&part[..], &part[..]].concat()).unwrap();
    let second = |index: usize| {
        let s = decode_audio_checked(&two, index, "").unwrap().samples;
        let loud = s.iter().fold(0f32, |a, v| a.max(v.abs())) as f64 * 0.45;
        heard(&s, hz(index, 3), loud).last().unwrap() - at(3)
    };
    let (first, other) = (second(0), second(1));
    assert!((first - other).abs() < 0.3, "the second part starts at {first:.2} s in track 1 and at {other:.2} s in track 2");
}

#[test]
#[ignore = "needs FFmpeg"]
fn an_amr_recording_opens() {
    let dir = tempfile::tempdir().unwrap();
    let (a, p) = (source(dir.path(), 0, 10), dir.path().join("call.amr"));
    make(&["-i", &a, "-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", p.to_str().unwrap()]);
    let got = decode_audio_checked(&p, 0, "").map(|a| a.samples.len()).map_err(|e| format!("{e:#}"));
    assert!(got.as_ref().is_ok_and(|n| *n > 9 * 16_000), "{got:?}");
}

/// Puts these (length, start) pieces, in seconds, in place of the one edit the sound has.
fn with_edits(bytes: &[u8], edits: &[(f64, f64)]) -> Vec<u8> {
    let find = |name: &[u8], from: usize| from + bytes[from..].windows(4).position(|w| w == name).unwrap() - 4;
    let u32_at = |p: usize| u32::from_be_bytes(bytes[p..p + 4].try_into().unwrap());
    let moov = find(b"moov", 0);
    assert!(moov > find(b"mdat", 0), "the index must be last");
    let (trak, edts) = (find(b"trak", moov), find(b"edts", moov));
    let elst = find(b"elst", edts);
    let movie = u32_at(find(b"mvhd", moov) + 20) as f64;
    let media = u32_at(find(b"mdhd", moov) + 20) as f64;
    let mut elst_new = Vec::from(&[0u8, 0, 0, 0][..]);
    elst_new.extend((edits.len() as u32).to_be_bytes());
    for (len, start) in edits {
        elst_new.extend(((len * movie) as u32).to_be_bytes());
        elst_new.extend(((start * media) as u32).to_be_bytes());
        elst_new.extend(0x0001_0000u32.to_be_bytes());
    }
    let mut edts_new = ((elst_new.len() + 16) as u32).to_be_bytes().to_vec();
    edts_new.extend_from_slice(b"edts");
    edts_new.extend(((elst_new.len() + 8) as u32).to_be_bytes());
    edts_new.extend_from_slice(b"elst");
    edts_new.extend(elst_new);
    assert_eq!(elst, edts + 8);
    let old = u32_at(edts) as usize;
    let mut out = [&bytes[..edts], &edts_new[..], &bytes[edts + old..]].concat();
    for at in [moov, trak] {
        let size = u32_at(at) as usize + edts_new.len() - old;
        out[at..at + 4].copy_from_slice(&(size as u32).to_be_bytes());
    }
    out
}

/// A phone's or editor's cut that leaves the sound in the file and only names the pieces to play.
#[test]
#[ignore = "needs FFmpeg"]
fn pieces_cut_out_of_an_m4a_are_not_heard_and_the_rest_moves_up() {
    let dir = tempfile::tempdir().unwrap();
    let a = source(dir.path(), 0, 60);
    let whole = dir.path().join("whole.m4a");
    make(&["-i", &a, "-ar", "48000", "-c:a", "aac", whole.to_str().unwrap()]);
    let film = dir.path().join("film.mp4");
    make(&["-i", &a, "-f", "lavfi", "-i", "testsrc=s=128x96:r=5:d=60", "-map", "0:a", "-map", "1:v", "-ar", "48000", "-c:a", "aac", "-c:v", "mpeg4", film.to_str().unwrap()]);
    let (bytes, film) = (std::fs::read(&whole).unwrap(), std::fs::read(&film).unwrap());
    let mut said = Vec::new();
    for (name, edits) in [("middle cut", &[(10.0, 0.0), (20.0, 40.0)][..]), ("end cut", &[(30.0, 0.0)][..])] {
        for (ext, bytes) in [("m4a", &bytes), ("mp4", &bytes), ("film.mp4", &film)] {
            let p = dir.path().join(format!("{}.{ext}", name.replace(' ', "-")));
            std::fs::write(&p, with_edits(bytes, edits)).unwrap();
            let line = |got: Result<DecodedAudio>| got.map_or_else(|e| format!("{e:#}"), |a| format!("{:.1} s, {}", a.samples.len() as f64 / 16e3, describe(&a.samples)));
            let played = dir.path().join("played.wav");
            make(&["-i", p.to_str().unwrap(), "-ar", "16000", "-ac", "1", played.to_str().unwrap()]);
            said.push(format!("{name} {ext}: app {} | FFmpeg {}", line(decode_audio_checked(&p, 0, "")), line(decode_via_symphonia(&played, 0))));
            said.push(format!("{name} {ext}, no FFmpeg: app {} | FFmpeg {}", line(decode_via_symphonia(&p, 0)), line(decode_via_symphonia(&played, 0))));
        }
    }
    println!("{said:#?}");
    // FFmpeg drops whole packets at a cut, so its times are off by up to 21 ms.
    let same = |a: &str, b: &str| a.split(' ').count() == b.split(' ').count() && a.split(' ').zip(b.split(' ')).all(|(a, b)| {
        let number = |s: &str| s.trim_end_matches(',').parse::<f64>();
        a == b || number(a).ok().zip(number(b).ok()).is_some_and(|(a, b)| (a - b).abs() < 0.025)
    });
    let differ: Vec<_> = said.iter().filter(|s| { let (a, b) = s.split_once(": app ").unwrap().1.split_once(" | FFmpeg ").unwrap(); !same(a, b) }).collect();
    assert!(differ.is_empty(), "{differ:#?}");
}

/// FFmpeg only makes the file. It is read the way it is on a PC without FFmpeg.
#[test]
#[ignore = "needs FFmpeg"]
fn without_ffmpeg_late_sound_of_an_ogv_keeps_its_time() {
    let dir = tempfile::tempdir().unwrap();
    let (a, p) = (source(dir.path(), 0, 60), dir.path().join("late.ogv"));
    make(&["-f", "lavfi", "-i", "color=s=64x64:r=10:d=64", "-itsoffset", "3.7", "-i", &a, "-map", "0:v", "-map", "1:a", "-ar", "48000", "-c:v", "libtheora", "-c:a", "libvorbis", p.to_str().unwrap()]);
    let first = |s: &[f32]| (0..BURSTS).find_map(|k| heard(s, hz(0, k), 0.2).first().map(|t| t - at(k))).expect("nothing heard");
    let with = first(&decode_via_ffmpeg(&find_ffmpeg("").unwrap(), &p, 0).unwrap().samples);
    let without = first(&decode_via_symphonia(&p, 0).unwrap().samples);
    assert!((with - 3.7).abs() < 0.1 && (without - 3.7).abs() < 0.1, "with FFmpeg {with:+.2} s late, without {without:+.2} s, not +3.70");
}
