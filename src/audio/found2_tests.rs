//! Second test round: every container with a different tone in every burst, so any piece of
//! audio can be found again and its time checked. Whole, damaged, cut and joined files.
use super::*;
use std::process::Command;

const BURSTS: usize = 38;
const EVERY: f64 = 1.5;
const SECS: f64 = 60.0;

fn hz(k: usize) -> f64 { 300.0 + 60.0 * k as f64 }
fn at(k: usize) -> f64 { 1.0 + EVERY * k as f64 }

fn exe() -> PathBuf { find_ffmpeg("").expect("FFmpeg on PATH") }

fn ff(args: &[&str]) {
    let out = Command::new(exe()).args(["-nostdin", "-v", "error", "-y"]).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

fn source(dir: &Path) -> PathBuf {
    let mut s = vec![0.0f32; (SECS * 16_000.0) as usize];
    for k in 0..BURSTS {
        let from = (at(k) * 16_000.0) as usize;
        for i in 0..8000 {
            s[from + i] = 0.5 * (i as f64 / 16_000.0 * hz(k) * std::f64::consts::TAU).sin() as f32;
        }
    }
    let p = dir.join("source.wav");
    write_wav_16k(&p, &s).unwrap();
    p
}

/// Where each burst is in the decoded audio, to a tenth of a second.
fn found(s: &[f32]) -> Vec<Option<f64>> {
    let step = 1600;
    (0..BURSTS).map(|k| {
        let w = hz(k) * std::f64::consts::TAU / 16_000.0;
        let level = |from: usize| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in s[from..(from + step).min(s.len())].iter().enumerate() {
                re += *v as f64 * (w * i as f64).cos();
                im += *v as f64 * (w * i as f64).sin();
            }
            (re * re + im * im).sqrt() * 2.0 / step as f64
        };
        (0..s.len() / step).map(|n| n * step).find(|&n| level(n) > 0.3).map(|n| n as f64 / 16_000.0)
    }).collect()
}

/// What is wrong with this result, if anything: bursts at a wrong time, or many missing
/// without a word. `shift` is how much later everything should be.
fn verdict(audio: &DecodedAudio, shift: f64) -> Option<String> {
    let got = found(&audio.samples);
    let wrong: Vec<_> = got.iter().enumerate().filter_map(|(k, t)| t.map(|t| (k, t - at(k) - shift))).filter(|(_, by)| by.abs() > 0.25)
        .map(|(k, by)| format!("{k}:{by:+.1}")).collect();
    let missing = got.iter().filter(|t| t.is_none()).count();
    let mut out = String::new();
    if !wrong.is_empty() { out += &format!("{} at a wrong time ({}…) ", wrong.len(), wrong.iter().take(3).cloned().collect::<Vec<_>>().join(" ")); }
    if missing > 2 && audio.warning.is_none() { out += &format!("{missing} bursts missing without a warning "); }
    if missing == 0 && audio.warning.is_some() { out += "a warning for nothing "; }
    (!out.is_empty()).then(|| format!("{out}[warning {:?}, {:.1} s, missing {missing}]", audio.warning, audio.samples.len() as f64 / 16e3))
}

const KINDS: &[(&str, &[&str])] = &[
    ("cbr.mp3", &["-c:a", "libmp3lame", "-b:a", "64k"]),
    ("vbr.mp3", &["-c:a", "libmp3lame", "-q:a", "4"]),
    ("a.m4a", &["-c:a", "aac"]),
    ("alac.m4a", &["-c:a", "alac"]),
    ("frag.mp4", &["-c:a", "aac", "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "1000000"]),
    ("a.mov", &["-c:a", "pcm_s16le"]),
    ("opus.mkv", &["-c:a", "libopus"]),
    ("aac.mkv", &["-c:a", "aac"]),
    ("pcm.mkv", &["-c:a", "pcm_s16le"]),
    ("flac.mkv", &["-c:a", "flac"]),
    ("vorbis.webm", &["-c:a", "libvorbis"]),
    ("opus.webm", &["-c:a", "libopus"]),
    ("vorbis.ogg", &["-c:a", "libvorbis"]),
    ("opus.opus", &["-c:a", "libopus"]),
    ("flac.ogg", &["-c:a", "flac"]),
    ("a.flac", &["-c:a", "flac"]),
    ("a.aac", &["-c:a", "aac"]),
    ("a.wav", &["-c:a", "pcm_s16le"]),
    ("f32.wav", &["-c:a", "pcm_f32le"]),
    ("ima.wav", &["-c:a", "adpcm_ima_wav"]),
    ("a.wma", &["-c:a", "wmav2"]),
    ("mp3.avi", &["-c:a", "libmp3lame"]),
    ("pcm.avi", &["-c:a", "pcm_s16le"]),
    ("a.ts", &["-c:a", "aac"]),
    ("a.wmv", &["-c:a", "wmav2"]),
    ("a.flv", &["-c:a", "aac"]),
];

/// What went wrong with a file, as a line of `known_damage.rs`: "refused", or how many bursts are
/// at a wrong time and how many are missing, and whether that was said.
#[derive(Clone, Copy, Default, PartialEq)]
struct Row { refused: bool, wrong: usize, missing: usize, warned: bool }

impl Row {
    fn of(got: &Result<DecodedAudio>) -> Self {
        let Ok(audio) = got else { return Self { refused: true, ..Self::default() } };
        let times = found(&audio.samples);
        let wrong = times.iter().enumerate().filter(|(k, t)| t.is_some_and(|t| (t - at(*k)).abs() > 0.25)).count();
        Self { refused: false, wrong, missing: times.iter().filter(|t| t.is_none()).count(), warned: audio.warning.is_some() }
    }

    fn read(line: &str) -> (String, Self) {
        let [label, way, rest] = line.split(" | ").map(str::trim).collect::<Vec<_>>()[..] else { panic!("{line}") };
        let number = |what: &str| rest.split(", ").find_map(|r| r.strip_suffix(what)).map_or(0, |n| n.trim().parse().unwrap());
        (format!("{label} | {way}"), Self { refused: rest == "refused", wrong: number("wrong"), missing: number("missing"), warned: rest.ends_with("with a warning") })
    }

    fn line(&self) -> String {
        if self.refused { return "refused".into() }
        format!("{} wrong, {} missing, {} a warning", self.wrong, self.missing, if self.warned { "with" } else { "without" })
    }

    fn worse_than(&self, known: &Self) -> bool {
        let silent = |r: &Self| !r.warned && r.wrong + r.missing > 0;
        let for_nothing = |r: &Self| r.warned && r.wrong + r.missing == 0;
        match (self.refused, known.refused) {
            (true, _) => !known.refused,
            (false, true) => silent(self),
            _ => self.wrong > known.wrong || self.missing > known.missing || silent(self) && !silent(known) || for_nothing(self) && !for_nothing(known),
        }
    }
}

#[test]
fn a_row_that_got_worse_is_seen() {
    let row = |text: &str| Row::read(&format!("a.mp3 cut 0.6 | without | {text}")).1;
    let known = row("1 wrong, 3 missing, with a warning");
    assert_eq!(row(&known.line()).line(), "1 wrong, 3 missing, with a warning");
    for worse in ["refused", "2 wrong, 3 missing, with a warning", "1 wrong, 4 missing, with a warning", "1 wrong, 3 missing, without a warning", "0 wrong, 0 missing, with a warning"] {
        assert!(row(worse).worse_than(&known), "{worse}");
    }
    for fine in ["1 wrong, 3 missing, with a warning", "0 wrong, 2 missing, with a warning", "0 wrong, 0 missing, without a warning"] {
        assert!(!row(fine).worse_than(&known), "{fine}");
    }
    assert!(row("0 wrong, 2 missing, without a warning").worse_than(&row("refused")) && !known.worse_than(&row("refused")));
}

type Table = std::sync::Mutex<std::collections::BTreeMap<String, Row>>;

fn check(label: &str, p: &Path, table: &Table) {
    let ways = [("with FFmpeg", decode_audio_checked(p, 0, "")), ("without", decode_via_symphonia(p, 0))];
    for (way, got) in ways { table.lock().unwrap().insert(format!("{label} | {way}"), Row::of(&got)); }
}

/// Nothing may get worse than in `known_damage.rs`, which leaves out what comes out right. With
/// `KNOWN_DAMAGE=<file>` it writes a new one.
#[test]
#[ignore = "needs FFmpeg"]
fn every_kind_of_file_whole_and_damaged() {
    let dir = tempfile::tempdir().unwrap();
    let src = source(dir.path());
    let bad = Table::default();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| for _ in 0..6 {
        scope.spawn(|| while let Some((name, args)) = KINDS.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let ext = name.rsplit('.').next().unwrap();
            let whole = dir.path().join(name);
            let mut all = vec!["-i", src.to_str().unwrap(), "-ar", "48000"];
            all.extend(*args);
            all.push(whole.to_str().unwrap());
            ff(&all);
            check(&format!("{name} whole"), &whole, &bad);
            let bytes = std::fs::read(&whole).unwrap();
            let n = bytes.len();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ n as u64;
            let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
            let mut variants: Vec<(String, Vec<u8>)> = Vec::new();
            for (at, len) in [(0.3, 0.02), (0.6, 0.10), (0.9, 0.05)] {
                let (a, l) = ((n as f64 * at) as usize, (n as f64 * len) as usize);
                let mut zero = bytes.clone();
                zero[a..a + l].fill(0);
                variants.push((format!("zeros {at}+{len}"), zero));
                let mut noise = bytes.clone();
                noise[a..a + l].iter_mut().for_each(|b| *b = rnd() as u8);
                variants.push((format!("noise {at}+{len}"), noise));
                variants.push((format!("removed {at}+{len}"), [&bytes[..a], &bytes[a + l..]].concat()));
            }
            variants.push(("cut 0.6".into(), bytes[..n * 6 / 10].to_vec()));
            variants.push(("cut 0.98".into(), bytes[..n * 98 / 100].to_vec()));
            variants.push(("junk after".into(), [&bytes[..], &(0..50_000).map(|_| rnd() as u8).collect::<Vec<_>>()].concat()));
            variants.push(("zeros after".into(), [&bytes[..], &vec![0; 200_000]].concat()));
            let p = dir.path().join(format!("damaged-{name}.{ext}"));
            for (what, data) in variants {
                std::fs::write(&p, data).unwrap();
                check(&format!("{name} {what}"), &p, &bad);
            }
        });
    });
    let now = bad.into_inner().unwrap();
    if let Some(file) = std::env::var_os("KNOWN_DAMAGE") {
        let lines: String = now.iter().filter(|(_, r)| **r != Row::default()).map(|(l, r)| format!("{l} | {}\n", r.line())).collect();
        return std::fs::write(file, format!("r\"\n{lines}\"\n")).unwrap();
    }
    let known: std::collections::BTreeMap<_, _> = include!("known_damage.rs").trim().lines().map(Row::read).collect();
    assert!(known.keys().all(|l| now.contains_key(l)), "a file of the table is no longer tried");
    let worse: Vec<_> = now.iter().filter_map(|(l, r)| {
        let before = known.get(l).copied().unwrap_or_default();
        r.worse_than(&before).then(|| format!("{l}: {}, was {}", r.line(), before.line()))
    }).collect();
    assert!(worse.is_empty(), "{}", worse.join("\n"));
}

/// Such a file doesn't say how long it should be, but often ends inside a piece of audio.
#[test]
#[ignore = "needs FFmpeg"]
fn a_cut_off_ts_file_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    for (name, codec, size) in [("a.ts", "aac", 188), ("b.ts", "mp2", 188), ("c.ts", "libopus", 188), ("a.m2ts", "ac3", 192)] {
        let (p, bytes) = encoded(dir.path(), name, &["-c:a", codec]);
        let warning = || decode_audio_checked(&p, 0, "").unwrap().warning;
        assert_eq!(warning(), None, "{name} {codec}");
        // Cut off after the first packet of a piece in the middle.
        let middle = bytes.len() / size / 2;
        let start = bytes.chunks_exact(size).skip(middle).position(|p| p.windows(4).any(|w| w[..3] == [0, 0, 1] && [0xBD, 0xC0, 0xFD].contains(&w[3])));
        let end = (middle + start.unwrap() + 1) * size;
        std::fs::write(&p, &bytes[..end]).unwrap();
        assert!(warning().is_some_and(|w| w.starts_with("The file was cut off at 0:")), "{name} {codec}: {:?}", warning());
        std::fs::write(&p, &bytes[..bytes.len() / size / 2 * size + 100]).unwrap();
        assert!(warning().is_some(), "{name} {codec} inside a packet");
    }
}

/// Symphonia alone needs far longer than the recording for some of these.
#[test]
#[ignore = "needs FFmpeg and 1.4 GB of disk"]
fn uncompressed_mov_files_are_read_quickly_without_ffmpeg() {
    let dir = tempfile::tempdir().unwrap();
    let src = source(dir.path());
    let src = src.to_str().unwrap();
    let wav = dir.path().join("same.wav");
    ff(&["-i", src, "-ar", "48000", "-ac", "2", wav.to_str().unwrap()]);
    let same = decode_via_symphonia(&wav, 0).unwrap();
    // Every way to store it, in two tracks.
    for (name, codec) in [("a.mov", "pcm_s16le"), ("b.mov", "pcm_s16be"), ("c.mov", "pcm_s24le"), ("d.mov", "pcm_s24be"), ("e.mov", "pcm_s32le"), ("f.mov", "pcm_f32le"), ("g.mov", "pcm_f64be"), ("h.mov", "pcm_mulaw"), ("i.mp4", "pcm_s16le"), ("j.mp4", "pcm_f32be")] {
        let p = dir.path().join(name);
        ff(&["-i", src, "-itsoffset", "3.7", "-i", src, "-map", "0:a", "-map", "1:a", "-ar", "48000", "-ac", "2", "-c:a", codec, p.to_str().unwrap()]);
        for (track, late) in [(0, 0.0), (1, 3.7)] {
            let audio = match decode_via_symphonia(&p, track) {
                Ok(audio) => audio,
                // It doesn't know these in such files, and says so.
                Err(_) if codec == "pcm_mulaw" || name.ends_with(".mp4") => continue,
                Err(e) => panic!("{name} {codec} track {track}: {e:#}"),
            };
            assert_eq!(verdict(&audio, late), None, "{name} {codec} track {track}");
            let sound = &audio.samples[(late * 16e3) as usize..];
            let most = sound.iter().zip(&same.samples).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            let allowed = if codec == "pcm_mulaw" { 0.03 } else { 0.001 };
            assert!(most < allowed && sound.len().abs_diff(same.samples.len()) < 16, "{name} {codec} track {track}: {most} away from the WAV file, {} and {} samples", sound.len(), same.samples.len());
        }
        std::fs::remove_file(&p).unwrap();
    }
    // Cut off, with the index in front: what is there is read, and the rest is reported.
    let cut = dir.path().join("cut.mov");
    ff(&["-i", src, "-ar", "48000", "-c:a", "pcm_s24le", "-movflags", "+faststart", cut.to_str().unwrap()]);
    let bytes = std::fs::read(&cut).unwrap();
    std::fs::write(&cut, &bytes[..bytes.len() * 6 / 10]).unwrap();
    let audio = decode_via_symphonia(&cut, 0).unwrap();
    assert!((35.0..37.0).contains(&(audio.samples.len() as f64 / 16e3)) && audio.warning.is_some(), "{:?}", audio.warning);
    // An hour, in two tracks.
    let hour = dir.path().join("hour.mov");
    ff(&["-stream_loop", "59", "-i", src, "-map", "0:a", "-map", "0:a", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", hour.to_str().unwrap()]);
    // Against the same sound in a WAV file, as another PC or a busy one takes longer for both.
    let plain = dir.path().join("hour.wav");
    ff(&["-stream_loop", "59", "-i", src, "-ar", "48000", "-ac", "2", plain.to_str().unwrap()]);
    let time = |path: &Path, track| {
        let start = std::time::Instant::now();
        (decode_via_symphonia(path, track).unwrap(), start.elapsed().as_secs_f64())
    };
    let ((audio, took), (_, plain)) = std::thread::scope(|s| {
        let plain = s.spawn(|| time(&plain, 0));
        (time(&hour, 1), plain.join().unwrap())
    });
    println!("an hour in {took:.1} s, as WAV in {plain:.1} s");
    assert!(took < plain * 3.0, "{took:.1} s, as WAV {plain:.1} s");
    assert!(audio.warning.is_none() && audio.samples.len().abs_diff(3600 * 16_000) < 16, "{:?}, {} samples", audio.warning, audio.samples.len());
    let last = &audio.samples[59 * 60 * 16_000..];
    assert!((0..BURSTS).all(|k| onset(last, k, at(k)).is_some_and(|t| (t - at(k)).abs() < 0.05)), "the last minute is at a wrong time");
}

/// When a burst begins, to a few milliseconds, if it does within 0.3 seconds of `near`.
fn onset(s: &[f32], k: usize, near: f64) -> Option<f64> {
    let (w, len) = (hz(k) * std::f64::consts::TAU / 16_000.0, 800);
    let from = ((near - 0.3) * 16_000.0).max(0.0) as usize;
    (from..from + 9600).step_by(80).find(|&n| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in s.iter().skip(n).take(len).enumerate() {
            re += *v as f64 * (w * i as f64).cos();
            im += *v as f64 * (w * i as f64).sin();
        }
        // Half as loud as the burst: half of what is looked at is in it.
        (re * re + im * im).sqrt() * 2.0 / len as f64 >= 0.25
    }).map(|n| (n + len / 2) as f64 / 16_000.0)
}

/// Two and three tracks, one of them late or with a pause, in every container that holds them.
/// Everything is where the file says, and the same whether FFmpeg opens the file or gets it.
/// Without FFmpeg it is right too, or refused.
#[test]
#[ignore = "needs FFmpeg"]
fn several_tracks_keep_their_times() {
    // Whether the file itself can say that a track starts late, and that it pauses. AVI has no
    // times at all, and uncompressed sound in MOV only has one for its start.
    const FILES: [(&str, &str, bool, bool); 14] = [
        ("a.mkv", "libopus", true, true), ("b.mkv", "aac", true, true), ("c.mkv", "flac", true, true), ("a.mp4", "aac", true, true),
        ("b.mp4", "libopus", true, true), ("a.mov", "pcm_s16le", true, false), ("b.mov", "aac", true, true), ("a.webm", "libopus", true, true),
        ("a.ts", "aac", true, true), ("a.m2ts", "ac3", true, true), ("a.mpg", "mp2", true, true), ("a.avi", "libmp3lame", false, false),
        ("a.wmv", "wmav2", true, true), ("a.ogg", "libvorbis", true, true),
    ];
    let dir = tempfile::tempdir().unwrap();
    let src = source(dir.path());
    let src = src.to_str().unwrap();
    let all: Vec<_> = FILES.iter().flat_map(|file| ["0", "0.4", "3.7"].map(|late| (file, late))).collect();
    let (next, bad) = (std::sync::atomic::AtomicUsize::new(0), std::sync::Mutex::new(Vec::new()));
    let try_one = |&(&(name, codec, says_start, says_pause), late): &(&(&str, &str, bool, bool), &str)| {
        let p = dir.path().join(format!("{late}-{name}"));
        // Track 3 pauses from 30 to 42 seconds. FFmpeg cuts out what is longer than 10 by itself.
        let hole = "aselect='between(t,0,30)+between(t,42,60)'";
        ff(&["-i", src, "-itsoffset", late, "-i", src, "-i", src, "-map", "0:a", "-map", "1:a", "-map", "2:a", "-filter:a:2", hole, "-ar", "48000", "-c:a", codec, p.to_str().unwrap()]);
        let late: f64 = late.parse().unwrap();
        for track in 0..3 {
            // An MPEG file has no list of tracks. They count in the order in which they are first heard.
            let sound = if name == "a.mpg" && late > 0.0 { [0, 2, 1][track] } else { track };
            let times: Vec<(usize, f64)> = (0..BURSTS).filter(|&k| sound < 2 || !(30.0..42.0).contains(&at(k))).map(|k| (k, at(k) + match sound {
                1 if says_start => late,
                2 if !says_pause && at(k) > 42.0 => -12.0,
                _ => 0.0,
            })).collect();
            let wrong = |audio: &DecodedAudio| {
                let wrong: Vec<_> = times.iter().filter_map(|&(k, t)| {
                    let by = onset(&audio.samples, k, t).map(|got| got - t);
                    by.is_none_or(|by| by.abs() > 0.05).then(|| format!("{k}:{by:.2?}"))
                }).collect();
                (!wrong.is_empty() || audio.warning.is_some()).then(|| format!("{} of {} at a wrong time ({}) {:?}", wrong.len(), times.len(), wrong.iter().take(3).cloned().collect::<Vec<_>>().join(" "), audio.warning))
            };
            let say = |way: &str, what: String| bad.lock().unwrap().push(format!("{name} {codec} late {late} track {track} {way}: {what}"));
            let given = decode_audio_checked(&p, track, "").unwrap();
            if let Some(what) = wrong(&given) { say("with FFmpeg", what); }
            BY_PATH.set(true);
            let direct = decode_audio_checked(&p, track, "").unwrap();
            BY_PATH.set(false);
            if direct.samples != given.samples { say("by path", "not the same as handed over".into()); }
            drop(direct);
            match decode_via_symphonia(&p, track) {
                Ok(audio) => if let Some(what) = wrong(&audio) { say("without FFmpeg", what) },
                Err(e) => { let e = format!("{e:#}"); if name == "a.mov" || !e.contains("need FFmpeg") && !e.contains("unsupported feature") { say("without FFmpeg", e) } }
            }
        }
    };
    std::thread::scope(|scope| for _ in 0..6 {
        scope.spawn(|| while let Some(one) = all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) { try_one(one) });
    });
    let mut bad = bad.into_inner().unwrap();
    bad.sort();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn encoded(dir: &Path, name: &str, args: &[&str]) -> (PathBuf, Vec<u8>) {
    let (src, p) = (source(dir), dir.join(name));
    let mut all = vec!["-i", src.to_str().unwrap(), "-ar", "48000"];
    all.extend(args);
    all.push(p.to_str().unwrap());
    ff(&all);
    let bytes = std::fs::read(&p).unwrap();
    (p, bytes)
}

fn noise(bytes: &mut [u8]) {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for b in bytes {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *b = seed as u8;
    }
}

/// These containers say how long they are, so losing a third of one is known. MP4, MOV and
/// Matroska already warn.
#[test]
#[ignore = "needs FFmpeg"]
fn a_cut_off_avi_wma_or_wmv_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let mut silent = Vec::new();
    for (name, codec) in [("a.avi", "pcm_s16le"), ("b.avi", "libmp3lame"), ("a.wma", "wmav2"), ("a.wmv", "wmav2"), ("a.flv", "aac")] {
        let (p, bytes) = encoded(dir.path(), name, &["-c:a", codec]);
        let whole = decode_audio_checked(&p, 0, "").unwrap();
        assert!(whole.warning.is_none(), "{name}: {:?}", whole.warning);
        std::fs::write(&p, &bytes[..bytes.len() * 6 / 10]).unwrap();
        let audio = decode_audio_checked(&p, 0, "").unwrap();
        if audio.warning.is_none() { silent.push(format!("{name} {codec}: {:.0} of 60 seconds", audio.samples.len() as f64 / 16e3)); }
    }
    assert!(silent.is_empty(), "read without a warning: {silent:?}");
}

/// Damage near the end of an Ogg file: what is behind it is lost, and nobody is told.
#[test]
#[ignore = "needs FFmpeg"]
fn damage_near_the_end_of_an_ogg_file_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let (p, bytes) = encoded(dir.path(), "a.ogg", &["-c:a", "libvorbis"]);
    let mut silent = Vec::new();
    for tenth in 1..10 {
        let mut bad = bytes.clone();
        let (from, len) = (bytes.len() * tenth / 10, bytes.len() / 20);
        noise(&mut bad[from..from + len]);
        std::fs::write(&p, bad).unwrap();
        let audio = decode_audio_checked(&p, 0, "").unwrap();
        let ffmpeg = decode_via_ffmpeg(&exe(), &p, 0).unwrap();
        let line = format!("damage at {tenth}0%: {:.1} s, {:?}; FFmpeg {:.1} s", audio.samples.len() as f64 / 16e3, audio.warning, ffmpeg.samples.len() as f64 / 16e3);
        println!("{line}");

        if audio.warning.is_none() { silent.push(line); }
    }
    assert!(silent.is_empty(), "{silent:#?}");
}

/// The silence that stands in for lost audio goes behind the first page after the damage, so
/// what is said there comes out as many seconds too early as were lost.
#[test]
#[ignore = "needs FFmpeg"]
fn speech_right_after_damage_in_an_ogg_file_keeps_its_time() {
    let dir = tempfile::tempdir().unwrap();
    let mut early = Vec::new();
    for (name, codec) in [("v.ogg", "libvorbis"), ("f.ogg", "flac"), ("o.opus", "libopus")] {
        let (p, bytes) = encoded(dir.path(), name, &["-c:a", codec]);
        for tenth in 2..8 {
            let mut bad = bytes.clone();
            let (from, len) = (bytes.len() * tenth / 10, bytes.len() / 10);
            noise(&mut bad[from..from + len]);
            std::fs::write(&p, bad).unwrap();
            let audio = decode_audio_checked(&p, 0, "").unwrap();
            for (k, t) in found(&audio.samples).into_iter().enumerate() {
                if let Some(t) = t.filter(|t| (t - at(k)).abs() > 0.6) { early.push(format!("{name} damage at {tenth}0%: spoken at {:.1}, shown at {t:.1}", at(k))); }
            }
        }
    }
    assert!(early.is_empty(), "{early:#?}");
}

/// A recorder that reserves space leaves zeros behind the audio. FFmpeg reads such files.
#[test]
#[ignore = "needs FFmpeg"]
fn an_ogg_file_with_zeros_behind_it_opens_without_ffmpeg() {
    let dir = tempfile::tempdir().unwrap();
    let mut bad = Vec::new();
    // Without FFmpeg, there is nothing that reads Opus, whatever is behind it.
    for (name, codec) in [("v.ogg", "libvorbis"), ("f.ogg", "flac")] {
        let (p, bytes) = encoded(dir.path(), name, &["-c:a", codec]);
        std::fs::write(&p, [&bytes[..], &[0; 200_000]].concat()).unwrap();
        match decode_via_symphonia(&p, 0) {
            Err(e) => bad.push(format!("{name}: {e:#}")),
            Ok(audio) => bad.extend(audio.warning.map(|w| format!("{name}: {w}"))),
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A recorder, a sync tool or a person can rename, move or delete a file while it is read.
#[cfg(windows)]
#[test]
#[ignore = "needs FFmpeg"]
fn reading_a_file_keeps_nobody_from_renaming_or_deleting_it() {
    use std::io::Read;
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.wav"), dir.path().join("b.wav"));
    write_wav_16k(&a, &[0.1; 4 * 16_000]).unwrap();
    let mut cmd = program::command(&exe(), "").unwrap();
    // As slowly as it was recorded.
    cmd.args(["-v", "error", "-nostdin", "-re"]);
    give_input(&mut cmd, &a).unwrap();
    let mut ffmpeg = cmd.args(["-f", "s16le", "-"]).start().unwrap();
    let mut out = ffmpeg.output().unwrap();
    let mut sound = vec![0; 1000];
    out.read_exact(&mut sound).unwrap();
    let renamed = std::fs::rename(&a, &b);
    let deleted = std::fs::remove_file(&b);
    out.read_to_end(&mut sound).unwrap();
    assert!(ffmpeg.finish().unwrap().0.success());
    renamed.unwrap();
    deleted.unwrap();
    assert_eq!(sound.len(), 4 * 16_000 * 2, "all of it was read");
}

/// Videos as people have them: the index in front or at the end, several tracks, letters
/// outside ASCII in the name, and an index behind the first 4 GB.
#[test]
#[ignore = "needs FFmpeg"]
fn a_video_that_is_handed_over_is_read_like_one_ffmpeg_opens() {
    use std::io::{Read, Seek, SeekFrom, Write};
    assert!(takes_open_files(&exe()).unwrap(), "this FFmpeg is too old to try it with");
    let dir = tempfile::tempdir().unwrap();
    let src = source(dir.path());
    let video = |name: &str, more: &[&str]| {
        let p = dir.path().join(name);
        let picture = ["-f", "lavfi", "-i", "testsrc=s=64x36:r=5:d=60"];
        let mut all = vec!["-i", src.to_str().unwrap(), "-itsoffset", "3.7", "-i", src.to_str().unwrap()];
        all.extend(picture);
        // The AAC encoder never ends with these tones at 16 kHz.
        all.extend(["-map", "2:v", "-map", "0:a", "-map", "1:a", "-c:v", "mpeg4", "-ar", "48000", "-c:a", "aac", "-metadata", "creation_time=2026-05-04T03:02:01Z"]);
        all.extend(more);
        all.push(p.to_str().unwrap());
        ff(&all);
        p
    };
    let behind = video("Gespräch größer 會議.mp4", &[]);
    let mut files = vec![video("Index vorn.mp4", &["-movflags", "+faststart"]), video("Zwei Spuren für später.mkv", &[])];

    // 5 GB of nothing between the picture and the index, without using the disk for it.
    let bytes = std::fs::read(&behind).unwrap();
    let (mut at, mut boxes) = (0, Vec::new());
    while at + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        boxes.push((bytes[at + 4..at + 8].to_vec(), at));
        at += len;
    }
    let (kind, index) = boxes.last().unwrap();
    assert_eq!(kind, b"moov", "the index is at the end");
    let huge = dir.path().join("Über 4 GB.mp4");
    let mut file = std::fs::File::create(&huge).unwrap();
    #[cfg(windows)]
    assert!(Command::new("fsutil").args(["sparse", "setflag"]).arg(&huge).stdout(std::process::Stdio::null()).status().unwrap().success());
    let nothing = 5u64 << 30;
    file.write_all(&bytes[..*index]).unwrap();
    file.write_all(&[&[0, 0, 0, 1][..], b"free", &nothing.to_be_bytes()].concat()).unwrap();
    file.seek(SeekFrom::Start(*index as u64 + nothing)).unwrap();
    file.write_all(&bytes[*index..]).unwrap();
    drop(file);
    assert!(std::fs::metadata(&huge).unwrap().len() > 5 << 30);
    files.extend([behind, huge]);

    for p in &files {
        assert_eq!(probe_audio_tracks(p, "").len(), 2, "{}", p.display());
        assert_eq!(container_creation_time(p, "").as_deref().map(|t| &t[..19]), Some("2026-05-04T03:02:01"), "{}", p.display());
        for (track, late) in [(0, 0.0), (1, 3.7)] {
            let audio = decode_via_ffmpeg(&exe(), p, track).unwrap();
            assert_eq!(verdict(&audio, late), None, "{} track {track}", p.display());
            // The same as when FFmpeg opens the file itself.
            let mut direct = Command::new(exe()).args(["-v", "error", "-nostdin", "-i"]).arg(p)
                .args(["-map", &format!("0:a:{track}"), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
                .stdout(std::process::Stdio::piped()).spawn().unwrap();
            let mut raw = Vec::new();
            direct.stdout.take().unwrap().read_to_end(&mut raw).unwrap();
            assert!(direct.wait().unwrap().success());
            let same: Vec<f32> = raw.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect();
            // Both start with the first sound, or with the silence before it.
            let sound = &audio.samples[audio.samples.len().saturating_sub(same.len())..];
            assert!(same.len() > 50 * 16_000 && sound.iter().zip(&same).all(|(a, b)| (a - b).abs() < 0.001), "{} track {track}", p.display());
        }
    }
}
