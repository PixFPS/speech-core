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
    safe_file,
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

/// When each voice of a track speaks, as the speaker model heard it. Finer than the lines,
/// which give every word to one person and bridge pauses.
pub fn spans_path(dir: &Path, source: &str) -> PathBuf {
    dir.join(format!("{source}.spans.json"))
}

/// The saved voice times of a track, numbered like the voices of a fresh grouping.
pub fn load_spans(dir: &Path, source: &str) -> Vec<SpeakerSpan> {
    std::fs::read(spans_path(dir, source)).ok()
        .and_then(|raw| serde_json::from_slice::<Vec<SpeakerSpan>>(&raw).ok())
        .unwrap_or_default()
}

/// Saves the times for [`load_spans`]. One voice for the whole track is a request, not
/// something heard, so it joins the times already saved.
pub fn save_spans(dir: &Path, source: &str, spans: &[SpeakerSpan]) -> Result<()> {
    spans_file(dir, source, spans)?.write()
}

/// A file that belongs to a new grouping, kept in memory until someone wants that grouping.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceFile {
    path: PathBuf,
    /// `None` when there must be no such file.
    content: Option<Vec<u8>>,
}

impl VoiceFile {
    pub fn write(&self) -> Result<()> {
        match &self.content {
            Some(content) => safe_file::write(&self.path, content)?,
            None if self.path.exists() => std::fs::remove_file(&self.path)?,
            None => {}
        }
        Ok(())
    }
}

/// What [`save_spans`] saves.
pub fn spans_file(dir: &Path, source: &str, spans: &[SpeakerSpan]) -> Result<VoiceFile> {
    let joined: Vec<_>;
    let spans = if spans.iter().any(|s| !s.end.is_finite()) {
        joined = load_spans(dir, source).into_iter().map(|s| SpeakerSpan { speaker: 0, ..s }).collect();
        &joined[..]
    } else {
        spans
    };
    let content = if spans.is_empty() { None } else { Some(serde_json::to_vec(spans)?) };
    Ok(VoiceFile { path: spans_path(dir, source), content })
}

/// The cache for the next regrouping, unless there is nothing to reuse.
pub fn cache_file(path: PathBuf, cache: &DiarizeCache) -> Result<Option<VoiceFile>> {
    if cache.embeddings.is_empty() {
        return Ok(None);
    }
    Ok(Some(VoiceFile { path, content: Some(serde_json::to_vec(cache)?) }))
}

/// A track with its voices found again. Nothing is saved: `files` are what to write once this
/// grouping is wanted.
#[derive(Debug, Default)]
pub struct Regrouped {
    pub rows: Vec<TranscriptRow>,
    pub spans: Vec<SpeakerSpan>,
    pub files: Vec<VoiceFile>,
}

#[test]
fn voice_times_survive_asking_for_one_voice() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("speech-core-spans-{}", std::process::id()));
    let dir = dir.as_path();
    std::fs::create_dir_all(dir)?;
    let span = |start, speaker| SpeakerSpan { start, end: start + 1.0, speaker };
    save_spans(dir, "track_2", &[span(0.0, 0), span(0.5, 1)])?;
    save_spans(dir, "track_2", &one_voice())?;
    let saved: Vec<_> = load_spans(dir, "track_2").iter().map(|s| (s.start, s.end, s.speaker)).collect();
    assert_eq!(saved, [(0.0, 1.0, 0), (0.5, 1.5, 0)]);
    assert!(load_spans(dir, "mic").is_empty());
    save_spans(dir, "mic", &one_voice())?;
    assert!(!spans_path(dir, "mic").exists(), "nothing was heard on this track");
    save_spans(dir, "track_2", &[])?;
    assert!(!spans_path(dir, "track_2").exists());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

/// Recognition and voices run at the same time and each says how far it is. Shown is what both
/// have done together, which never goes back, and the stage of the one with more left to do.
struct BothAtOnce<'a, F> {
    /// How much of the whole each is.
    shares: [f32; 2],
    state: std::sync::Mutex<[(f32, String); 2]>,
    show: &'a F,
}

impl<F: Fn(f32, &str)> BothAtOnce<'_, F> {
    fn at(&self, which: usize, part: f32, stage: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = state[which].0;
        state[which] = (part.clamp(before, 1.0), stage.to_string());
        let behind = usize::from(state[1].0 < state[0].0 && !state[1].1.is_empty() || state[0].1.is_empty());
        (self.show)(self.shares[0] * state[0].0 + self.shares[1] * state[1].0, &state[behind].1);
    }
}

#[test]
fn progress_never_goes_back() {
    let shown = std::sync::Mutex::new(Vec::new());
    let show = |p: f32, stage: &str| shown.lock().unwrap().push(((p * 100.0).round() as i32, stage.to_string()));
    let both = BothAtOnce { shares: [0.6, 0.4], state: Default::default(), show: &show };
    for (which, part, stage) in [(0, 0.1, "words"), (1, 0.5, "voices"), (0, 0.6, "words"), (0, 0.3, "words"), (0, 1.0, ""), (1, 1.0, "voices")] {
        both.at(which, part, stage);
    }
    let shown = shown.into_inner().unwrap();
    let expected = [(6, "words"), (26, "words"), (56, "voices"), (56, "voices"), (80, "voices"), (100, "voices")];
    assert_eq!(shown, expected.map(|(p, s)| (p, s.to_string())));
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

    let both = BothAtOnce { shares: [asr_share, diarize_share], state: Default::default(), show: &progress };
    // Run ASR (Vulkan) and diarization (DirectML/CPU) concurrently when speaker identification is enabled.
    let (out, diarized) = if opts.identify {
        std::thread::scope(|s| -> Result<_> {
            let cancel_d = cancel.clone();
            let both = &both;
            let diarize_handle = s.spawn(move || {
                match diarize_audio(
                    samples,
                    opts.speaker_count,
                    opts.cpu_threads,
                    opts.use_gpu,
                    cancel_d,
                    |p, st| both.at(1, p, st),
                ) {
                    Ok(found) => Ok(Some(found)),
                    Err(e) if e.is::<crate::diarize::NoSpeech>() => Ok(None),
                    Err(e) => Err(e),
                }
            });
            let asr_res = transcribe_audio(samples, cfg, cancel.clone(), |p, st| both.at(0, p, st));
            both.at(0, 1.0, "");
            let diarize_res = diarize_handle.join().unwrap();
            Ok((asr_res?, diarize_res?))
        })?
    } else {
        let out = transcribe_audio(samples, cfg, cancel.clone(), |p, s| progress(p * asr_share, s))?;
        (out, None)
    };

    // Another job may have the card, if this track can't have used it.
    if cfg.use_gpu && cfg.backend == crate::models::AsrBackend::ParakeetOnnx {
        crate::engines::track_is_recognized();
    }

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
    safe_file::write(&words_path(dir, source), &serde_json::to_vec(&words)?)?;

    if !out.corrections.is_empty() {
        safe_file::write(&corrections_path(dir, source), &serde_json::to_vec_pretty(&out.corrections)?)?;
    }

    let mut voices = Vec::new();
    let diarized = if words.is_empty() { None } else { diarized };
    let flag_all = opts.identify && diarized.is_none();
    let rows = if let Some((spans, cache)) = diarized {
        if detailed {
            let repairs = crate::separation::refine(samples, &spans, cfg, cancel, |p, s| {
                progress(0.8 + 0.2 * p, s)
            })?;
            safe_file::write(&dir.join(format!("{source}.overlap.json")), &serde_json::to_vec(&repairs)?)?;
        }
        cache.save(&cache_path(dir, source))?;
        save_spans(dir, source, &spans)?;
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
/// otherwise reads the track's audio from `audio`, and [`Regrouped::files`] has a new cache.
pub fn regroup_track(
    dir: &Path,
    source: &str,
    count: usize,
    cpu_threads: usize,
    use_gpu: bool,
    audio: impl FnOnce() -> Result<PathBuf>,
) -> Result<Regrouped> {
    let words: Vec<WordTiming> = serde_json::from_slice(&std::fs::read(words_path(dir, source))?)?;
    if words.is_empty() {
        return Ok(Regrouped::default());
    }
    let cached = cache_path(dir, source);
    let mut files = Vec::new();
    let spans = if let Some(cache) = DiarizeCache::load(&cached) {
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
                files.extend(cache_file(cached, &cache)?);
                spans
            }
            // Same as process_track: a silent track keeps its lines as one voice, flagged.
            Err(e) if e.is::<crate::diarize::NoSpeech>() => {
                let mut rows = crate::diarize::group_words_with_speakers(&words, source, None, 0);
                rows.iter_mut().for_each(|r| r.needs_review = true);
                return Ok(Regrouped { rows, ..Default::default() });
            }
            Err(e) => return Err(e),
        }
    };
    let rows = crate::separation::rows(dir, source, &words, &spans, 0)?;
    files.push(spans_file(dir, source, &spans)?);
    Ok(Regrouped { rows, spans, files })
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
        model_id: crate::models::installed_whisper().id.into(),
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

/// Third test round. A new grouping of a saved project: a crash or a full disk in the middle
/// must leave the old file whole. A second name for the old file shows whether it was written
/// over in place or replaced in one step.
#[test]
fn a_new_grouping_never_writes_over_the_old_files_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let span = |start, speaker| SpeakerSpan { start, end: start + 1.0, speaker };
    save_spans(dir.path(), "audio", &[span(0.0, 0), span(2.0, 1)]).unwrap();
    let (file, old) = (spans_path(dir.path(), "audio"), dir.path().join("old"));
    let before = std::fs::read(&file).unwrap();
    std::fs::hard_link(&file, &old).unwrap();
    spans_file(dir.path(), "audio", &[span(0.0, 0)]).unwrap().write().unwrap();
    assert_ne!(std::fs::read(&file).unwrap(), before);
    assert_eq!(std::fs::read(&old).unwrap(), before, "the only copy was cut to nothing and then written again");
}
