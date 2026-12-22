use crate::models::{find_spec, model_file_present, models_dir, ModelSpec, FFMPEG_ID, REQUIRED_MODEL_IDS};
use anyhow::{anyhow, Context, Result};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub model_id: String,
    pub file_index: usize,
    pub file_count: usize,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
    pub speed_mb_s: f64,
}

/// SHA-256 pins for single-file downloads, by catalog path.
const PINNED: &[(&str, &str)] = &[
    ("diarize/pyannote-seg-3.0.onnx", "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"),
    ("diarize/wespeaker-resnet34.onnx", "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"),
    ("diarize/sepformer.onnx", "759a0326c99b6fc695bebb7ac9c8037c3d15d44ecf277c07d8d6edfb44db0084"),
];

#[test]
fn pins_name_catalog_files() {
    let files: Vec<&str> = crate::models::catalog()
        .iter()
        .flat_map(|m| m.files.iter().map(|f| f.relative_path))
        .collect();
    for (path, hash) in PINNED {
        assert!(files.contains(path), "{path} is not in the catalog");
        assert_eq!(hash.len(), 64);
    }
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
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    if spec.id == crate::models::NVIDIA_PACK_ID {
        return crate::models::gpu_pack::install(cancel, on_progress);
    }
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("speech-core/", env!("CARGO_PKG_VERSION")))
        .https_only(true)
        .connect_timeout(std::time::Duration::from_secs(30))
        // A blocking client's timeout limits each read, not the whole download, so
        // this only ends a stalled connection (and lets Cancel take effect) sooner.
        .timeout(std::time::Duration::from_secs(60))
        .build()?;

    let root = models_dir();
    let total_files = spec.files.len();

    for (idx, file_spec) in spec.files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Download canceled"));
        }

        let target = root.join(file_spec.relative_path);
        if model_file_present(&target) {
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }

        let tmp = target.with_extension("part");
        let mut resp = client
            .get(file_spec.url)
            .send()
            .with_context(|| format!("Failed to request {}", file_spec.url))?;

        if !resp.status().is_success() {
            return Err(anyhow!(
                "Server returned HTTP {} for {}",
                resp.status(),
                file_spec.url
            ));
        }

        let total_bytes = resp.content_length();
        let started = Instant::now();
        // Any failure (cancel, dropped connection, full disk, bad hash) removes the
        // partial file, so a large failed download doesn't stay in the models folder.
        let fetched = (|| -> Result<u64> {
            let mut out = File::create(&tmp)?;
            let mut buf = vec![0u8; 64 * 1024];
            let mut downloaded: u64 = 0;
            let mut last_emit = Instant::now();
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err(anyhow!("Download canceled"));
                }
                let n = resp.read(&mut buf).context("The download was interrupted")?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n]).context("Could not write the model file")?;
                downloaded += n as u64;

                if last_emit.elapsed().as_millis() >= 120 {
                    let elapsed = started.elapsed().as_secs_f64().max(0.001);
                    let speed = (downloaded as f64 / (1024.0 * 1024.0)) / elapsed;
                    on_progress(DownloadProgress {
                        model_id: spec.id.to_string(),
                        file_index: idx + 1,
                        file_count: total_files,
                        bytes_done: downloaded,
                        bytes_total: total_bytes,
                        speed_mb_s: speed,
                    });
                    last_emit = Instant::now();
                }
            }
            out.sync_all().context("Could not write the model file")?;
            drop(out);
            if downloaded <= 1024 || total_bytes.is_some_and(|len| len != downloaded) {
                return Err(anyhow!("Incomplete model download"));
            }
            if let Some((_, expected)) = PINNED.iter().find(|(path, _)| *path == file_spec.relative_path) {
                verify_sha256(&tmp, expected)?;
            }
            fs::rename(&tmp, &target)?;
            Ok(downloaded)
        })();
        let downloaded = match fetched {
            Ok(n) => n,
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
        };

        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        on_progress(DownloadProgress {
            model_id: spec.id.to_string(),
            file_index: idx + 1,
            file_count: total_files,
            bytes_done: downloaded,
            bytes_total: Some(downloaded),
            speed_mb_s: (downloaded as f64 / (1024.0 * 1024.0)) / elapsed,
        });
    }

    if let Some(dir) = spec.archive_extract_dir {
        for file_spec in spec.files {
            let archive = root.join(file_spec.relative_path);
            if let Some(expected) = spec.archive_sha256 {
                if let Err(e) = verify_sha256(&archive, expected) {
                    let _ = fs::remove_file(&archive);
                    return Err(e);
                }
            }
            let unpacked = extract_named_files(&archive, &root.join(dir), spec.archive_files);
            let _ = fs::remove_file(&archive);
            unpacked?;
        }
    }

    Ok(())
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
    }];
    let mut missing = whisper.clone();
    missing.files = &MISSING;
    assert!(download_model(&missing, Arc::new(AtomicBool::new(false)), |_| {}).is_err());
    assert_eq!(parts(), 0);
    std::env::remove_var("SPEECH_MODELS_DIR");
    fs::remove_dir_all(&dir)?;
    Ok(())
}

pub fn verify_sha256(path: &Path, expected_hex: &str) -> Result<()> {
    let mut file = File::open(path)?;
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    let actual: String = ctx
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(anyhow!("Downloaded file failed its SHA-256 check and was deleted"));
    }
    Ok(())
}

/// Unpacks only entries whose file name is in `keep`, flattened into `dest`.
/// Using the bare file name means archive paths can never escape `dest`.
fn extract_named_files(archive: &Path, dest: &Path, keep: &[&str]) -> Result<()> {
    let unpacked = unpack_named_files(archive, dest, keep);
    if unpacked.is_err() {
        // Any failure, including a bad entry midway, leaves nothing that looks installed.
        for name in keep {
            let _ = fs::remove_file(dest.join(name));
        }
    }
    unpacked
}

fn unpack_named_files(archive: &Path, dest: &Path, keep: &[&str]) -> Result<()> {
    let mut zip = zip::ZipArchive::new(File::open(archive)?)
        .with_context(|| format!("Could not open {}", archive.display()))?;
    fs::create_dir_all(dest)?;
    let mut found = std::collections::HashSet::new();
    // A failed or incomplete unpack must not leave tools that look installed.
    let clean_up = || {
        for name in keep {
            let _ = fs::remove_file(dest.join(name));
        }
    };
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = entry.name()?.rsplit('/').next().map(str::to_string) else {
            continue;
        };
        if !keep.contains(&name.as_str()) || found.contains(&name) {
            continue;
        }
        let target = dest.join(&name);
        let tmp = target.with_extension("part");
        let written = File::create(&tmp).and_then(|mut out| {
            std::io::copy(&mut entry, &mut out)?;
            out.sync_all()
        });
        if let Err(e) = written.and_then(|_| fs::rename(&tmp, &target)) {
            let _ = fs::remove_file(&tmp);
            clean_up();
            return Err(e).with_context(|| format!("Could not unpack {name}"));
        }
        found.insert(name);
    }
    if found.len() != keep.len() {
        clean_up();
        return Err(anyhow!("The downloaded archive is missing expected files"));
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
