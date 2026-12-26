use crate::http::{self, Kind, Problem};
use crate::models::part_file::{Origin, PartFile};
use crate::models::{find_spec, model_file_present, models_dir, ModelSpec, FFMPEG_ID, REQUIRED_MODEL_IDS};
use anyhow::{anyhow, Context, Result};
use reqwest::blocking::Client;
use reqwest::header::{HeaderMap, CONTENT_RANGE, ETAG, IF_RANGE, LAST_MODIFIED, RANGE};
use reqwest::StatusCode;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub model_id: String,
    pub file_index: usize,
    pub file_count: usize,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
    pub speed_mb_s: f64,
}

/// The Parakeet files changed three times in one month under the same address.
#[test]
fn every_download_is_one_fixed_version() {
    let hex = |text: &str, length| text.len() == length && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    for model in crate::models::catalog().iter().filter(|m| m.id != crate::models::NVIDIA_PACK_ID) {
        for file in model.files {
            assert!(file.sha256.is_some_and(|hash| hex(hash, 64)), "{} has no SHA-256", file.relative_path);
            // A release has a name of its own. Anything else must name a commit, not a branch.
            let commit = ["/resolve/", "/raw/"].iter().find_map(|part| file.url.split_once(part)).and_then(|(_, rest)| rest.split('/').next());
            assert!(file.url.contains("/releases/download/") || commit.is_some_and(|commit| hex(commit, 40)), "{} can change", file.url);
        }
    }
}

/// Asks the servers, so run on request:
/// `cargo test -p speech-core every_fixed_version_is_still_there -- --ignored`
#[test]
#[ignore]
fn every_fixed_version_is_still_there() {
    let client = crate::http::client_builder().timeout(Duration::from_secs(60)).build().unwrap();
    let gone: Vec<_> = crate::models::catalog().iter().filter(|m| m.id != crate::models::NVIDIA_PACK_ID).flat_map(|m| m.files)
        .filter_map(|file| match client.head(file.url).send() {
            Ok(reply) if reply.status().is_success() => None,
            Ok(reply) => Some(format!("{}: {}", file.url, reply.status())),
            Err(e) => Some(format!("{}: {e}", file.url)),
        })
        .collect();
    assert!(gone.is_empty(), "{gone:#?}");
}

// The transcription model marks setup as complete, so install it last.
pub fn setup_downloads(
    asr_id: &str,
    include_ffmpeg: bool,
    installed: impl Fn(&ModelSpec) -> bool,
) -> VecDeque<ModelSpec> {
    REQUIRED_MODEL_IDS
        .into_iter()
        .chain(include_ffmpeg.then_some(FFMPEG_ID))
        .chain([asr_id])
        .map(|id| find_spec(id).expect("setup model must be in the catalog"))
        .filter(|model| !installed(model))
        .collect()
}

#[test]
fn first_setup_installs_both_packs_before_whisper() {
    use crate::models::{DIARIZATION_ID, RECOMMENDED_ASR_ID, SILERO_ID};
    let queue = setup_downloads(RECOMMENDED_ASR_ID, false, |_| false);
    assert_eq!(
        queue.iter().map(|m| m.id).collect::<Vec<_>>(),
        [DIARIZATION_ID, SILERO_ID, RECOMMENDED_ASR_ID]
    );
    // Diarization pack (Nemotron 3 + Pyannote + WeSpeaker) 430 + Silero 2 + Parakeet TDT 1410.
    assert_eq!(queue.iter().map(|m| m.size_mb).sum::<u64>(), 1842);
    assert_eq!(queue[0].files.len(), 5); // 3 Nemotron 3 files, Pyannote, WeSpeaker
}

#[test]
fn ffmpeg_is_optional_and_never_downloaded_twice() {
    use crate::models::RECOMMENDED_ASR_ID;
    let queue = setup_downloads(RECOMMENDED_ASR_ID, true, |_| false);
    assert_eq!(queue.len(), 4);
    assert_eq!(queue[2].id, FFMPEG_ID);
    assert_eq!(queue[3].id, RECOMMENDED_ASR_ID);
    assert_eq!(queue.iter().map(|m| m.size_mb).sum::<u64>(), 1842 + 114);
    let queue = setup_downloads(RECOMMENDED_ASR_ID, true, |m| m.id == FFMPEG_ID);
    assert!(!queue.iter().any(|m| m.id == FFMPEG_ID));
}

#[test]
fn setup_skips_installed_packs_and_keeps_the_chosen_model() {
    use crate::models::{DIARIZATION_ID, SILERO_ID};
    for (installed, remaining) in [(DIARIZATION_ID, SILERO_ID), (SILERO_ID, DIARIZATION_ID)] {
        let queue = setup_downloads("whisper-base", false, |m| m.id == installed);
        assert_eq!(
            queue.iter().map(|m| m.id).collect::<Vec<_>>(),
            [remaining, "whisper-base"]
        );
    }
    let queue = setup_downloads("whisper-base", false, |m| m.backend.is_none());
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].id, "whisper-base");
    assert!(setup_downloads("whisper-base", false, |_| true).is_empty());
}

pub fn download_model<F>(
    spec: &ModelSpec,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    if spec.id == crate::models::NVIDIA_PACK_ID {
        return crate::models::gpu_pack::install(cancel, on_progress);
    }
    let client = crate::http::client_builder()
        .user_agent(concat!("speech-core/", env!("CARGO_PKG_VERSION")))
        .https_only(true)
        .connect_timeout(Duration::from_secs(30))
        // A blocking client's timeout limits each read, not the whole download, so
        // this only ends a stalled connection.
        .timeout(Duration::from_secs(60))
        .build()?;
    // A cancel can surface as another error, so name it once here.
    download_with(&client, spec, &cancel, on_progress).map_err(|e| if cancel.load(Ordering::Relaxed) { anyhow!("Download canceled") } else { e })
}

fn download_with<F>(client: &Client, spec: &ModelSpec, cancel: &AtomicBool, mut on_progress: F) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    let root = models_dir();
    let total_files = spec.files.len();

    for (idx, file_spec) in spec.files.iter().enumerate() {
        let target = root.join(file_spec.relative_path);
        // An archive is never kept, so one that is here comes from an unfinished setup.
        if spec.archive_extract_dir.is_none() && model_file_present(&target) {
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).context("Could not create the models folder")?;
        }

        let mut last_emit = Instant::now();
        // What was here before says nothing about the speed.
        let mut began: Option<(u64, Instant)> = None;
        let mut progress = |bytes_done: u64, bytes_total| {
            let (before, started) = match began {
                Some(began) if began.0 <= bytes_done => began,
                _ => *began.insert((bytes_done, Instant::now())),
            };
            DownloadProgress {
                model_id: spec.id.to_string(),
                file_index: idx + 1,
                file_count: total_files,
                bytes_done,
                bytes_total,
                speed_mb_s: (bytes_done.saturating_sub(before) as f64 / (1024.0 * 1024.0)) / started.elapsed().as_secs_f64().max(0.001),
            }
        };
        let mut part = fetch_checked(client, file_spec.url, &target, file_spec.sha256, u64::MAX, cancel, |done, total| {
            let now = progress(done, total);
            if last_emit.elapsed().as_millis() >= 120 {
                on_progress(now);
                last_emit = Instant::now();
            }
        })?;
        let downloaded = part.size();
        if let Some(dir) = spec.archive_extract_dir {
            // Unpacked while nobody else can change the checked archive, which then goes.
            extract_named_files(part.path(), &root.join(dir), spec.archive_files)?;
            part.discard();
            let _ = fs::remove_file(&target);
        } else {
            part.install(&target)?;
        }
        on_progress(progress(downloaded, Some(downloaded)));
    }
    Ok(())
}

/// Downloads one file of up to `limit` bytes and gives it its name once it was checked. If it is
/// interrupted, the next call goes on where it stopped. A canceled one leaves nothing.
pub fn download_file(
    client: &Client,
    url: &str,
    target: &Path,
    sha256: &str,
    limit: u64,
    cancel: &AtomicBool,
    on_data: impl FnMut(u64, Option<u64>),
) -> Result<()> {
    fetch_checked(client, url, target, Some(sha256), limit, cancel, on_data)?.install(target)
}

fn fetch_checked(
    client: &Client,
    url: &str,
    target: &Path,
    sha256: Option<&str>,
    limit: u64,
    cancel: &AtomicBool,
    on_data: impl FnMut(u64, Option<u64>),
) -> Result<PartFile> {
    let mut part = PartFile::open(target, url, cancel).context(WRITE)?;
    let total = match fetch(client, url, &mut part, limit, cancel, on_data) {
        Ok(total) => total,
        Err(e) => {
            // On a full disk it gives its space back, or nothing else could be saved either.
            if cancel.load(Ordering::Relaxed) || disk_full(&e) {
                part.discard();
            }
            return Err(e);
        }
    };
    if part.size() <= 1024 || total.is_some_and(|len| len != part.size()) {
        part.discard();
        return Err(anyhow!("The download is incomplete"));
    }
    part.check(sha256)?;
    Ok(part)
}

fn disk_full(error: &anyhow::Error) -> bool {
    use std::io::ErrorKind::{QuotaExceeded, StorageFull};
    error.chain().any(|e| e.downcast_ref::<std::io::Error>().is_some_and(|e| matches!(e.kind(), StorageFull | QuotaExceeded)))
}

#[test]
fn a_full_disk_is_told_from_other_errors() {
    let failed = |code| Err::<(), _>(std::io::Error::from_raw_os_error(code)).context(WRITE).unwrap_err();
    // ERROR_DISK_FULL, ERROR_HANDLE_DISK_FULL and ERROR_ACCESS_DENIED
    assert_eq!([112, 39, 5].map(|code| disk_full(&failed(code))), [true, true, false]);
}

/// How often a download may fail without getting further.
pub(super) const TRIES: u32 = 7;

/// How long to wait after a number of failures. Together it is a minute, enough for Wi-Fi or a
/// router to come back.
pub(super) fn wait_after(failed: u32) -> Duration {
    Duration::from_millis(if cfg!(test) { 20 } else { 1000 } << (failed - 1))
}

/// Fetches the file and returns its size, if the server says. After a lost connection it goes on
/// where it stopped.
fn fetch(client: &Client, url: &str, part: &mut PartFile, limit: u64, cancel: &AtomicBool, mut on_data: impl FnMut(u64, Option<u64>)) -> Result<Option<u64>> {
    if let Some(total) = part.origin().map(|origin| origin.total) {
        on_data(part.size(), Some(total));
        if part.size() == total {
            return Ok(Some(total));
        }
    }
    let (mut arrived, mut failed, mut reached) = (false, 0, part.size());
    loop {
        let error = match fetch_rest(client, url, part, limit, &mut arrived, cancel, &mut on_data) {
            Err(e) if e.downcast_ref::<Problem>().is_some_and(|p| p.kind == Kind::Passing) => e,
            done => return done,
        };
        if part.size() > reached + (1 << 20) {
            (failed, reached) = (0, part.size());
        }
        failed += 1;
        if failed == TRIES {
            return Err(error);
        }
        tracing::warn!("{error:#}. Going on at {} bytes", part.size());
        http::pause(wait_after(failed), cancel);
    }
}

/// Fetches what is still missing. Another try can help if the error is a [`Kind::Passing`] one.
fn fetch_rest(
    client: &Client,
    url: &str,
    part: &mut PartFile,
    limit: u64,
    arrived: &mut bool,
    cancel: &AtomicBool,
    on_data: &mut impl FnMut(u64, Option<u64>),
) -> Result<Option<u64>> {
    let from = part.size();
    let rest = part.origin().cloned().filter(|_| from > 0);
    let mut request = client.get(url);
    if let Some(origin) = &rest {
        // The server sends the whole file if it is another one by now.
        request = request.header(RANGE, format!("bytes={from}-")).header(IF_RANGE, &origin.mark);
    }
    // Something has arrived just now, so a connection is possible.
    let lost = |p: Problem| if *arrived && p.kind == Kind::Unreachable { Problem { kind: Kind::Passing, ..p } } else { p };
    let mut reply = http::send(request, cancel).map_err(lost)?;
    let fits = rest.as_ref().is_some_and(|origin| reply.status == StatusCode::PARTIAL_CONTENT && continues(&reply.headers, from, origin));
    if !fits && (reply.status == StatusCode::RANGE_NOT_SATISFIABLE || reply.status == StatusCode::PARTIAL_CONTENT) && rest.is_some() {
        part.restart(None).context(WRITE)?;
        return Err(Problem { kind: Kind::Passing, text: "The file on the server changed during the download".into() }.into());
    }
    reply = reply.ok()?;
    if !fits {
        let origin = mark(&reply.headers).zip(reply.length).map(|(mark, total)| Origin { url: url.into(), mark, total });
        part.restart(origin).context(WRITE)?;
    }
    let total = if fits { rest.map(|origin| origin.total) } else { reply.length };
    loop {
        if total.unwrap_or(0).max(part.size()) > limit {
            part.discard();
            return Err(anyhow!("The file is unexpectedly large"));
        }
        // Whatever broke off here may work the next time, also a server that fell silent.
        let next = reply.next(cancel).map_err(|p| if p.kind == Kind::Canceled { p } else { Problem { kind: Kind::Passing, ..p } })?;
        let Some(data) = next else { return Ok(total) };
        *arrived = true;
        part.write_all(&data).context(WRITE)?;
        part.save_now_and_then();
        on_data(part.size(), total);
    }
}

const WRITE: &str = "Could not write the downloaded file";

/// What tells this version of a file from another one.
fn mark(headers: &HeaderMap) -> Option<String> {
    let exact = headers.get(ETAG).filter(|tag| tag.as_bytes().starts_with(b"\""));
    exact.or(headers.get(LAST_MODIFIED)).and_then(|mark| mark.to_str().ok()).map(str::to_string)
}

/// Whether the answer is the rest of the same file, from exactly there on. Hugging Face and
/// GitHub send the rest whatever `If-Range` says, so the mark has to be there and the same.
fn continues(headers: &HeaderMap, from: u64, origin: &Origin) -> bool {
    let range = headers.get(CONTENT_RANGE).and_then(|v| v.to_str().ok()).unwrap_or_default();
    range.starts_with(&format!("bytes {from}-")) && range.ends_with(&format!("/{}", origin.total)) && mark(headers).as_ref() == Some(&origin.mark)
}

/// Downloads real files, so run on request:
/// `cargo test -p speech-core failed_downloads_leave_no_partial_files -- --ignored`
#[test]
#[ignore]
fn failed_downloads_leave_no_partial_files() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("speech-core-dl-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    std::env::set_var("SPEECH_MODELS_DIR", &dir);
    let parts = || {
        walk(&dir).into_iter().filter(|p| p.extension().is_some_and(|e| e == "part")).count()
    };
    fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
        fs::read_dir(dir).into_iter().flatten().flatten().flat_map(|e| {
            let p = e.path();
            if p.is_dir() { walk(&p) } else { vec![p] }
        }).collect()
    }

    let silero = find_spec(crate::models::SILERO_ID).unwrap();
    download_model(&silero, Arc::new(AtomicBool::new(false)), |_| {})?;
    assert!(crate::models::is_model_installed(&silero));

    // Archive: verified, unpacked, and the zip removed.
    let ffmpeg = find_spec(FFMPEG_ID).unwrap();
    download_model(&ffmpeg, Arc::new(AtomicBool::new(false)), |_| {})?;
    let tools = dir.join(ffmpeg.archive_extract_dir.unwrap());
    for name in ffmpeg.archive_files {
        assert!(tools.join(name).is_file(), "{name} was not unpacked");
    }
    assert!(!dir.join(ffmpeg.files[0].relative_path).exists());

    let cancel = Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    let whisper = find_spec("whisper-base").unwrap();
    let err = download_model(&whisper, cancel, move |p| {
        if p.bytes_done > 2 << 20 { flag.store(true, Ordering::Relaxed) }
    }).unwrap_err();
    assert!(err.to_string().contains("canceled"));
    assert!(!crate::models::is_model_installed(&whisper));

    static MISSING: [crate::models::ModelFileSpec; 1] = [crate::models::ModelFileSpec {
        relative_path: "whisper/missing.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/does-not-exist.bin",
        sha256: None,
    }];
    let mut missing = whisper.clone();
    missing.files = &MISSING;
    assert!(download_model(&missing, Arc::new(AtomicBool::new(false)), |_| {}).is_err());
    assert_eq!(parts(), 0);
    std::env::remove_var("SPEECH_MODELS_DIR");
    fs::remove_dir_all(&dir)?;
    Ok(())
}

pub fn sha256_of(source: &mut impl std::io::Read) -> std::io::Result<String> {
    super::part_file::hash(source).map(|(hash, _)| hash)
}

pub fn verify_sha256(path: &Path, expected_hex: &str) -> Result<()> {
    let actual = sha256_of(&mut File::open(path)?)?;
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(anyhow!("Downloaded file failed its SHA-256 check and was deleted"));
    }
    Ok(())
}

/// Unpacks only entries whose file name is in `keep`, flattened into `dest`.
/// Using the bare file name means archive paths can never escape `dest`.
fn extract_named_files(archive: &Path, dest: &Path, keep: &[&str]) -> Result<()> {
    let mut zip = zip::ZipArchive::new(File::open(archive)?).context("Could not open the downloaded archive")?;
    fs::create_dir_all(dest)?;
    // Nothing gets its real name until everything is there, so a failed or incomplete
    // unpack leaves no tools that look installed, and any older ones stay.
    let mut unpacked: Vec<(&str, PartFile)> = Vec::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = entry.name()?.rsplit('/').next().and_then(|name| keep.iter().find(|k| **k == name)) else {
            continue;
        };
        if unpacked.iter().any(|(found, _)| found == name) {
            continue;
        }
        let mut part = PartFile::create(&dest.join(name)).with_context(|| format!("Could not unpack {name}"))?;
        std::io::copy(&mut entry, &mut part).with_context(|| format!("Could not unpack {name}"))?;
        part.check(None)?;
        unpacked.push((name, part));
    }
    if unpacked.len() != keep.len() {
        return Err(anyhow!("The downloaded archive is missing expected files"));
    }
    for (name, part) in unpacked {
        part.install(&dest.join(name))?;
    }
    Ok(())
}

#[test]
fn incomplete_archives_leave_nothing_that_looks_installed() -> Result<()> {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("verbatim-unzip-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let make = |name: &str, entries: &[&str]| -> Result<std::path::PathBuf> {
        let path = dir.join(name);
        let mut zip = zip::ZipWriter::new(File::create(&path)?);
        for entry in entries {
            zip.start_file(*entry, zip::write::SimpleFileOptions::default())?;
            zip.write_all(entry.as_bytes())?;
        }
        zip.finish()?;
        Ok(path)
    };
    let keep = ["ffmpeg.exe", "ffprobe.exe", "LICENSE"];
    let tools = dir.join("tools");
    // Missing LICENSE, and a repeated entry that must not count twice.
    for (name, entries) in [
        ("missing.zip", &["bin/ffmpeg.exe", "bin/ffprobe.exe"][..]),
        ("repeated.zip", &["bin/ffmpeg.exe", "x/ffmpeg.exe", "LICENSE"][..]),
    ] {
        let archive = make(name, entries)?;
        assert!(extract_named_files(&archive, &tools, &keep).is_err(), "{name}");
        let left: Vec<_> = fs::read_dir(&tools)?.flatten().map(|e| e.file_name()).collect();
        assert!(left.is_empty(), "{name} left {left:?}");
    }
    let good = make("good.zip", &["bin/ffmpeg.exe", "bin/ffprobe.exe", "LICENSE"])?;
    extract_named_files(&good, &tools, &keep)?;
    assert_eq!(fs::read_dir(&tools)?.count(), 3);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(test)]
#[path = "download_tests.rs"]
mod download_tests;
