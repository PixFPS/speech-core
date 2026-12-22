//! One audio track from samples to speaker-labeled rows, and regrouping those
//! speakers later without running speech recognition again.
//!
//! Each track is processed on its own: audio from one track never reaches the
//! recognizer or the speaker model of another. A track writes its words, its
//! speaker cache and (in Detailed mode) its overlap repairs next to the project,
//! named after `source`, so it can be regrouped later.
use crate::{
    compute::Separation,
    diarize::{DEFAULT_VOICE_DISTANCE, cluster_from_cache, diarize_audio, one_voice, DiarizeCache, SpeakerSpan},
    engines::{transcribe_audio, whisper::estimate_word_timings, TranscriptionConfig},
    types::{TranscriptRow, WordTiming},
};
use anyhow::Result;
use std::{
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};

/// What to do with a track after speech recognition.
#[derive(Debug, Clone, Copy)]
pub struct TrackOptions {
    /// Split the track into voices. Off for a track that holds one known speaker,
    /// such as the local microphone.
    pub identify: bool,
    /// Voices to find. 0 lets the clustering decide.
    pub speaker_count: usize,
    pub separation: Separation,
    pub cpu_threads: usize,
    pub use_gpu: bool,
}

pub struct TrackOutput {
    pub rows: Vec<TranscriptRow>,
    /// When each voice speaks, from diarization. Empty when the track was not split
    /// into voices.
    pub spans: Vec<SpeakerSpan>,
    pub model_label: String,
    pub detected_language: Option<String>,
    /// How many words the word packs replaced.
    pub corrected: usize,
}

pub fn words_path(dir: &Path, source: &str) -> PathBuf {
    dir.join(format!("{source}.words.json"))
}

/// What the word packs replaced in a track, so a wrong fix can be traced.
pub fn corrections_path(dir: &Path, source: &str) -> PathBuf {
    dir.join(format!("{source}.corrections.json"))
}

/// Where a track's speaker embeddings are cached for regrouping.
pub fn cache_path(dir: &Path, source: &str) -> PathBuf {
    if source == "audio" {
        dir.join("diarize_cache.json")
    } else {
        dir.join(format!("{source}.diarize_cache.json"))
    }
}

/// Recognizes speech in `samples` (16 kHz mono) and, when asked, labels voices.
/// `progress` receives this track's share of the work from 0 to 1.
pub fn process_track(
    samples: &[f32],
    cfg: &TranscriptionConfig,
    opts: &TrackOptions,
    dir: &Path,
    source: &str,
    cancel: Arc<AtomicBool>,
    progress: impl Fn(f32, &str) + Sync,
) -> Result<TrackOutput> {
    let asr_share = if opts.identify { 0.6 } else { 1.0 };
    let detailed = opts.separation == Separation::Detailed;
    let diarize_share = if detailed { 0.2 } else { 0.4 };

    // Run ASR (Vulkan) and diarization (DirectML/CPU) concurrently when speaker identification is enabled.
    let (out, diarized) = if opts.identify {
        std::thread::scope(|s| -> Result<_> {
            let cancel_d = cancel.clone();
            let progress_ref = &progress;
            let diarize_handle = s.spawn(move || {
                match diarize_audio(
                    samples,
                    opts.speaker_count,
                    opts.cpu_threads,
                    opts.use_gpu,
                    cancel_d,
                    |p, st| progress_ref(asr_share + p * diarize_share, st),
                ) {
                    Ok(found) => Ok(Some(found)),
                    Err(e) if e.is::<crate::diarize::NoSpeech>() => Ok(None),
                    Err(e) => Err(e),
                }
            });
            let asr_res = transcribe_audio(samples, cfg, cancel.clone(), |p, st| {
                progress(p * asr_share, st)
            });
            let diarize_res = diarize_handle.join().unwrap();
            Ok((asr_res?, diarize_res?))
        })?
    } else {
        let out = transcribe_audio(samples, cfg, cancel.clone(), |p, s| progress(p * asr_share, s))?;
        (out, None)
    };

    let words: Vec<WordTiming> = out
        .segments
        .iter()
        .flat_map(|s| {
            if s.words.is_empty() {
                estimate_word_timings(&s.text, s.start, s.end)
            } else {
                s.words.clone()
            }
        })
        .collect();
    std::fs::write(words_path(dir, source), serde_json::to_vec(&words)?)?;

    if !out.corrections.is_empty() {
        std::fs::write(corrections_path(dir, source), serde_json::to_vec_pretty(&out.corrections)?)?;
    }

    let mut voices = Vec::new();
    let diarized = if words.is_empty() { None } else { diarized };
    let flag_all = opts.identify && diarized.is_none();
    let rows = if let Some((spans, cache)) = diarized {
        if detailed {
            let repairs = crate::separation::refine(samples, &spans, cfg, cancel, |p, s| {
                progress(0.8 + 0.2 * p, s)
            })?;
            std::fs::write(
                dir.join(format!("{source}.overlap.json")),
                serde_json::to_vec(&repairs)?,
            )?;
        }
        cache.save(&cache_path(dir, source))?;
        let rows = crate::separation::rows(dir, source, &words, &spans, 0)?;
        voices = spans;
        rows
    } else {
        out.segments
            .into_iter()
            .map(|s| TranscriptRow {
                start: s.start,
                end: s.end,
                text: s.text,
                speaker: 0,
                source: source.to_string(),
                needs_review: flag_all,
                words: s.words,
            })
            .filter(|r| !r.text.trim().is_empty())
            .collect()
    };
    Ok(TrackOutput {
        rows,
        spans: voices,
        model_label: out.model_label,
        detected_language: out.detected_language,
        corrected: out.corrections.len(),
    })
}

/// Rebuilds a track's voices for a new speaker count from its saved words,
/// without speech recognition. Uses the cached embeddings when present;
/// otherwise reads the track's audio from `audio` once and caches it.
pub fn regroup_track(
    dir: &Path,
    source: &str,
    count: usize,
    cpu_threads: usize,
    use_gpu: bool,
    audio: impl FnOnce() -> Result<PathBuf>,
) -> Result<(Vec<TranscriptRow>, Vec<SpeakerSpan>)> {
    let words: Vec<WordTiming> = serde_json::from_slice(&std::fs::read(words_path(dir, source))?)?;
    if words.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let cache_file = cache_path(dir, source);
    let spans = if let Some(cache) = DiarizeCache::load(&cache_file) {
        cluster_from_cache(&cache, count, DEFAULT_VOICE_DISTANCE)?
    } else if count == 1 {
        one_voice()
    } else {
        let samples = crate::audio::decode_wav_to_16k_mono(&audio()?)?;
        match diarize_audio(
            &samples,
            count,
            cpu_threads,
            use_gpu,
            Arc::new(AtomicBool::new(false)),
            |_, _| {},
        ) {
            Ok((spans, cache)) => {
                cache.save(&cache_file)?;
                spans
            }
            // Same as process_track: a silent track keeps its lines as one voice, flagged.
            Err(e) if e.is::<crate::diarize::NoSpeech>() => {
                let mut rows = crate::diarize::group_words_with_speakers(&words, source, None, 0);
                rows.iter_mut().for_each(|r| r.needs_review = true);
                return Ok((rows, Vec::new()));
            }
            Err(e) => return Err(e),
        }
    };
    Ok((crate::separation::rows(dir, source, &words, &spans, 0)?, spans))
}

/// Runs `process_track` in Fast and Detailed mode on `VERBATIM_TEST_WAV` and
/// writes the rows to `VERBATIM_BASELINE_OUT`, to compare results across changes.
#[test]
#[ignore = "requires local models, GPU, VERBATIM_TEST_WAV and VERBATIM_BASELINE_OUT"]
fn pipeline_baseline() -> Result<()> {
    use crate::models::AsrBackend;
    let wav = std::env::var("VERBATIM_TEST_WAV")?;
    let out = PathBuf::from(std::env::var("VERBATIM_BASELINE_OUT")?);
    let audio = crate::audio::decode_wav_to_16k_mono(Path::new(&wav))?;
    let cfg = TranscriptionConfig {
        backend: AsrBackend::WhisperCpp,
        model_id: "whisper-distil-large-v3".into(),
        language: "en".into(),
        translate: false,
        initial_prompt: String::new(),
        use_vad: true,
        use_gpu: true,
        cpu_threads: crate::compute::default_threads(),
        word_timestamps: true,
        api_profile: None,
        vocabulary: Default::default(),
    };
    for separation in [Separation::Fast, Separation::Detailed] {
        let dir = out.join(format!("{separation:?}").to_lowercase());
        std::fs::create_dir_all(&dir)?;
        let opts = TrackOptions {
            identify: true,
            speaker_count: 0,
            separation,
            cpu_threads: cfg.cpu_threads,
            use_gpu: true,
        };
        let t = std::time::Instant::now();
        let rows = process_track(&audio, &cfg, &opts, &dir, "track_1", Arc::new(AtomicBool::new(false)), |_, _| {})?.rows;
        let total = t.elapsed().as_secs_f64();
        std::fs::write(dir.join("rows.json"), serde_json::to_vec_pretty(&rows)?)?;
        let speakers: std::collections::BTreeSet<_> = rows.iter().map(|r| r.speaker).collect();
        let summary = format!(
            "rows={} words={} speakers={} total={total:.1}s",
            rows.len(),
            rows.iter().map(|r| r.words.len()).sum::<usize>(),
            speakers.len()
        );
        eprintln!("{}: {summary}", dir.display());
        std::fs::write(dir.join("summary.txt"), summary)?;
    }
    Ok(())
}
