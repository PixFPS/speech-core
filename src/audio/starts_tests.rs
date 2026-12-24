//! A track keeps its place against the picture and the other tracks: every container with every
//! codec it can hold, one track or two, with FFmpeg and without. What can't be read right says so.
use super::found3_tests::{ff, first_heard, source};
use super::*;

/// Container, codecs, codec of the picture (if it can have one), whether it can have two tracks.
const KINDS: &[(&str, &[&str], &str, bool)] = &[
    ("mkv", &["aac", "libopus", "libvorbis", "flac", "libmp3lame", "ac3", "eac3", "pcm_s16le"], "mjpeg", true),
    ("webm", &["libopus", "libvorbis"], "libvpx", true),
    ("mp4", &["aac", "libmp3lame", "ac3", "alac", "libopus", "flac"], "mpeg4", true),
    ("m4a", &["aac", "alac"], "", true),
    ("mov", &["aac", "alac", "pcm_s16le", "pcm_s24be", "pcm_mulaw"], "mpeg4", true),
    ("frag.mp4", &["aac", "libopus", "flac"], "mpeg4", true),
    ("frag.mov", &["aac"], "mpeg4", true),
    ("3gp", &["aac", "libopencore_amrnb"], "mpeg4", true),
    ("ogg", &["libvorbis", "libopus", "flac"], "libtheora", true),
    ("ogv", &["libvorbis", "libopus", "flac"], "libtheora", true),
    ("avi", &["libmp3lame", "ac3", "pcm_s16le"], "mpeg4", true),
    ("wmv", &["wmav2", "libmp3lame"], "msmpeg4", true),
    ("wma", &["wmav2"], "", true),
    ("flv", &["aac", "libmp3lame"], "flv1", false),
    ("ts", &["aac", "mp2", "ac3", "libopus", "libmp3lame"], "mpeg2video", true),
    ("m2ts", &["aac", "ac3"], "mpeg2video", true),
    ("mpg", &["mp2", "ac3"], "mpeg2video", true),
    ("mxf", &["pcm_s16le"], "mpeg2video", true),
];

struct Case {
    name: String,
    path: PathBuf,
    /// What FFmpeg makes the file with.
    args: Vec<String>,
    /// How late each track is.
    late: Vec<f64>,
}

fn cases(dir: &Path) -> Vec<Case> {
    let only = std::env::var("ONLY").unwrap_or_default();
    let mut cases = Vec::new();
    // The picture's start, if there is one, and those of the tracks.
    let layouts: [(Option<f64>, &[f64]); 6] =
        [(Some(0.0), &[3.7]), (None, &[0.0, 3.7]), (Some(0.0), &[3.7, 0.0]), (Some(0.0), &[1.5, 14.0]), (Some(2.5), &[0.0]), (Some(0.0), &[0.0])];
    let sources: Vec<_> = (0..2).map(|track| source(dir, track, 20)).collect();
    for (ext, codecs, picture, two) in KINDS {
        for codec in *codecs {
            for (n, (image, tracks)) in layouts.iter().enumerate() {
                if image.is_some() && picture.is_empty() || tracks.len() > 1 && !two || !format!("{ext} {codec}").contains(&only) {
                    continue;
                }
                let path = dir.join(format!("{}-{codec}-{n}.{ext}", ext.replace('.', "")));
                let mut args: Vec<String> = Vec::new();
                let start = |at: &f64| vec!["-itsoffset".to_string(), at.to_string()];
                for (track, at) in tracks.iter().enumerate() {
                    args.extend(start(at));
                    args.extend(["-i".into(), sources[track].clone()]);
                }
                if let Some(at) = image {
                    args.extend(start(at));
                    args.extend(["-f", "lavfi", "-i", "testsrc=s=128x96:r=25:d=36"].map(String::from));
                    args.extend(["-map".into(), format!("{}:v", tracks.len()), "-c:v".into(), picture.to_string(), "-pix_fmt".into(), if *picture == "mjpeg" { "yuvj420p" } else { "yuv420p" }.into()]);
                }
                for track in 0..tracks.len() {
                    args.extend(["-map".into(), format!("{track}:a")]);
                }
                let rate = if codec.contains("amr") { "8000" } else { "48000" };
                args.extend(["-ar", rate, "-ac", "1", "-c:a", codec, "-strict", "-2"].map(String::from));
                if ext.starts_with("frag") {
                    args.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "1000000"].map(String::from));
                }
                args.push(path.to_string_lossy().into_owned());
                let late = tracks.iter().map(|at| at - tracks.iter().chain(image).copied().fold(f64::MAX, f64::min)).collect();
                cases.push(Case { name: format!("{ext} {codec} picture {image:?} sound {tracks:?}"), path, args, late });
            }
        }
    }
    cases
}

/// Set ONLY to a part of a name, like "mkv aac", for a quick look at some.
/// FFmpeg doesn't write how late a track is into these, or not always. So the time of the first
/// packets in the file is what counts. The very first may be an empty one long before the others.
const LOSE_IT: [&str; 4] = ["avi", "mxf", "frag.mp4", "frag.mov"];

fn first_packets(case: &Case) -> Vec<f64> {
    let probe = find_ffmpeg("").unwrap().with_file_name("ffprobe.exe");
    let first = |stream: &str| {
        let out = std::process::Command::new(&probe).args(["-v", "error", "-select_streams", stream, "-show_entries", "packet=pts_time", "-of", "csv=p=0"])
            .arg(&case.path).output().unwrap();
        let at: Vec<f64> = String::from_utf8_lossy(&out.stdout).lines().filter_map(|line| line.trim_end_matches(',').parse().ok()).collect();
        (at.len() > 4).then(|| at[3] - 3.0 * (at[4] - at[3]))
    };
    let sound: Vec<f64> = (0..case.late.len()).map(|track| first(&format!("a:{track}")).unwrap()).collect();
    // The picture starts at 0 in all of these but one, where it comes after the sound.
    let start = sound.iter().copied().chain(case.name.contains("Some(0.0)").then_some(0.0)).fold(f64::MAX, f64::min);
    sound.iter().map(|at| at - start).collect()
}

#[test]
#[ignore = "needs FFmpeg"]
fn every_track_starts_where_the_file_says() {
    let dir = tempfile::tempdir().unwrap();
    let ffmpeg = find_ffmpeg("").expect("FFmpeg on PATH");
    let cases = cases(dir.path());
    let (next, all, made) = (std::sync::atomic::AtomicUsize::new(0), Mutex::new(Vec::new()), Mutex::new(std::collections::BTreeSet::new()));
    std::thread::scope(|scope| for _ in 0..6 {
        scope.spawn(|| while let Some(case) = cases.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            if !ff(&case.args.iter().map(String::as_str).collect::<Vec<_>>()) {
                println!("this FFmpeg can't write {}", case.name);
                continue;
            }
            made.lock().unwrap().insert(case.name.split(" picture").next().unwrap());
            let mut late: Vec<(usize, f64)> = case.late.iter().copied().enumerate().collect();
            if LOSE_IT.iter().any(|ext| case.name.starts_with(&format!("{ext} "))) {
                late = first_packets(case).into_iter().enumerate().collect();
            } else if case.name.starts_with("mpg ") {
                // Its tracks have no list, so they are found in the order they start.
                late.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
            for (track, (voice, expected)) in late.into_iter().enumerate() {
                for (way, got) in [("app", decode_audio_checked(&case.path, track, "")), ("FFmpeg", decode_via_ffmpeg(&ffmpeg, &case.path, track)), ("own", decode_via_symphonia(&case.path, track))] {
                    let line = match got {
                        // It doesn't have to be possible without FFmpeg, but with it, it does.
                        Err(e) => (way != "own", format!("error {e:#}")),
                        Ok(audio) => match first_heard(&audio, voice) {
                            Some(late) => ((late - expected).abs() > 0.1 || audio.warning.is_some(), format!("{late:+.2} s, not {expected:+.2} {:?}", audio.warning)),
                            None => (true, "nothing heard".into()),
                        },
                    };
                    all.lock().unwrap().push((line.0, format!("{} track {} {way}: {}", case.name, track + 1, line.1)));
                }
            }
        });
    });
    let mut all = all.into_inner().unwrap();
    all.sort_by(|a, b| a.1.cmp(&b.1));
    for (wrong, line) in &all {
        println!("{} {line}", if *wrong { "WRONG" } else { "ok" });
    }
    // Codecs that this FFmpeg can't write are left out, but not many.
    let kinds = made.into_inner().unwrap();
    println!("{} files, {} kinds: {kinds:?}", cases.len(), kinds.len());
    assert!(kinds.len() >= 40 || std::env::var_os("ONLY").is_some(), "{}", kinds.len());
    let wrong: Vec<_> = all.iter().filter(|(wrong, _)| *wrong).map(|(_, line)| line).collect();
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// Recorders and people give files all kinds of names. What is in the file decides.
#[test]
#[ignore = "needs FFmpeg"]
fn the_name_of_a_file_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let sound = source(dir.path(), 0, 20);
    let mut wrong = Vec::new();
    for (ext, codec) in [("m4a", "aac"), ("mp3", "libmp3lame"), ("ogg", "libvorbis"), ("ogg", "libopus"), ("mkv", "aac"), ("ts", "aac"), ("wav", "pcm_s16le"), ("flac", "flac"), ("aac", "aac"), ("amr", "libopencore_amrnb")] {
        let real = dir.path().join(format!("{codec}.{ext}"));
        let rate = if ext == "amr" { "8000" } else { "48000" };
        assert!(ff(&["-itsoffset", "2.5", "-i", &sound, "-ar", rate, "-ac", "1", "-c:a", codec, real.to_str().unwrap()]));
        let read = |path: &Path| [decode_audio_checked(path, 0, ""), decode_via_symphonia(path, 0)].map(|got| got.ok().map(|a| a.samples));
        let as_named = read(&real);
        assert!(as_named[0].is_some(), "{ext} {codec}");
        for other in ["m4a", "mp4", "mp3", "ogg", "mkv", "ts", "wav", "wma"] {
            let named = dir.path().join(format!("other.{other}"));
            std::fs::copy(&real, &named).unwrap();
            for (way, (a, b)) in ["app", "own"].iter().zip(as_named.iter().zip(&read(&named))) {
                if a != b {
                    let secs = |s: &Option<Vec<f32>>| s.as_ref().map(|s| s.len() as f64 / 16e3);
                    wrong.push(format!("{ext} {codec} named .{other}, {way}: {:?} s, not {:?}", secs(b), secs(a)));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
