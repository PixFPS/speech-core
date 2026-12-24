use crate::audio::vad::{detect_speech_chunks, SpeechChunk};
use crate::audio::TARGET_SAMPLE_RATE;
use crate::engines::{AsrSegment, TranscriptionConfig, TranscriptionOutput};
use crate::types::{after_space, split_words, starts_word, WordTiming};
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

static WHISPER_CACHE: OnceLock<Mutex<Option<(PathBuf, bool, Arc<WhisperContext>)>>> = OnceLock::new();

fn load_cached_whisper(model_path: &Path, use_gpu: bool) -> Result<Arc<WhisperContext>> {
    let cache = WHISPER_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache
        .lock()
        .map_err(|_| anyhow!("Whisper model cache lock poisoned"))?;
    if let Some((cached_path, cached_gpu, ctx)) = guard.as_ref() {
        if cached_path == model_path && *cached_gpu == use_gpu {
            return Ok(Arc::clone(ctx));
        }
    }
    let path = model_path.to_str().ok_or_else(|| anyhow!("Invalid model path"))?;
    let load = |gpu| {
        let mut params = WhisperContextParameters::default();
        params.use_gpu(gpu);
        params.flash_attn(gpu);
        WhisperContext::new_with_params(path, params)
    };
    check_cpu(cpu_is_new_enough())?;
    let ctx = load(use_gpu)
        .or_else(|e| {
            if !use_gpu {
                return Err(e);
            }
            tracing::warn!("Whisper GPU initialization failed ({e}). Retrying on CPU.");
            load(false)
        })
        .with_context(|| format!("Failed to load Whisper GGML model {}", model_path.display()))?;
    let ctx = Arc::new(ctx);
    *guard = Some((model_path.to_path_buf(), use_gpu, Arc::clone(&ctx)));
    Ok(ctx)
}

/// Whisper is built for processors with AVX2, which makes it several times faster. On an older one
/// Windows would end the whole app at the first such instruction.
fn cpu_is_new_enough() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        has!("avx") && has!("avx2") && has!("fma") && has!("f16c") && has!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    true
}

fn check_cpu(new_enough: bool) -> Result<()> {
    anyhow::ensure!(new_enough, "Whisper needs a processor with AVX2, which this PC doesn't have. Choose another model, such as Parakeet.");
    Ok(())
}

#[test]
fn an_old_processor_gets_a_message_instead_of_a_crash() {
    assert!(check_cpu(true).is_ok());
    assert!(check_cpu(false).unwrap_err().to_string().contains("AVX2"));
}

pub fn transcribe_whisper<F>(
    audio_16k: &[f32],
    model_path: &Path,
    cfg: &TranscriptionConfig,
    cancel: Arc<AtomicBool>,
    on_progress: &mut F,
) -> Result<TranscriptionOutput>
where
    F: FnMut(f32, &str),
{
    if audio_16k.is_empty() {
        return Err(anyhow!("Audio is empty"));
    }

    let timing = std::env::var_os("SPEECH_TIMING").is_some();
    on_progress(0.02, "Loading Whisper model...");

    // Load Whisper model (GPU/disk) and run Silero VAD (1-thread CPU) concurrently.
    let (ctx, chunks, t_load, t_vad) = if cfg.use_vad {
        std::thread::scope(|s| -> Result<_> {
            let vad_handle = s.spawn(|| {
                let tv = std::time::Instant::now();
                let c = detect_speech_chunks(audio_16k, 28.0, 450, 250, cfg);
                (c, tv.elapsed())
            });
            let tl = std::time::Instant::now();
            let ctx = load_cached_whisper(model_path, cfg.use_gpu)?;
            let t_load = tl.elapsed();
            let (chunks, t_vad) = vad_handle.join().unwrap();
            Ok((ctx, chunks, t_load, t_vad))
        })?
    } else {
        let tl = std::time::Instant::now();
        let ctx = load_cached_whisper(model_path, cfg.use_gpu)?;
        let t_load = tl.elapsed();
        let chunks = vec![SpeechChunk {
            start_sample: 0,
            end_sample: audio_16k.len(),
        }];
        (ctx, chunks, t_load, std::time::Duration::ZERO)
    };

    let mut state = ctx.create_state().context("Failed to create Whisper state")?;
    let t_asr0 = std::time::Instant::now();

    let total_samples: usize = chunks
        .iter()
        .map(|c| c.end_sample.saturating_sub(c.start_sample))
        .sum::<usize>()
        .max(1);

    let mut processed_samples = 0usize;
    let mut all_segments = Vec::new();
    let mut detected_lang: Option<String> = None;

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }

        let slice = &audio_16k[chunk.start_sample..chunk.end_sample.min(audio_16k.len())];
        if slice.len() < TARGET_SAMPLE_RATE as usize / 10 {
            processed_samples += slice.len();
            continue;
        }

        let offset_secs = chunk.start_secs();
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(cfg.cpu_threads.clamp(1, crate::compute::max_threads()) as i32);
        params.set_translate(cfg.translate);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_token_timestamps(cfg.word_timestamps);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);

        if cfg.language == "auto" || cfg.language.is_empty() {
            params.set_language(None);
        } else {
            params.set_language(Some(cfg.language.as_str()));
        }

        if !cfg.initial_prompt.trim().is_empty() {
            params.set_initial_prompt(cfg.initial_prompt.trim());
        }

        // Note: whisper-rs 0.16.0's `set_abort_callback_safe` has an upstream double-box UB bug
        // that causes `whisper_full_with_state: failed to encode (-6)` on Vulkan GPUs.
        // We check `cancel` cleanly before and after each chunk instead.

        let frac_base = 0.08 + 0.88 * (processed_samples as f32 / total_samples as f32);
        on_progress(
            frac_base,
            &format!(
                "Transcribing chunk {}/{} ({:.0}%)",
                chunk_idx + 1,
                chunks.len(),
                frac_base * 100.0
            ),
        );

        state
            .full(params, slice)
            .map_err(|e| anyhow!("Whisper inference failed: {e}"))?;

        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }

        if detected_lang.is_none() {
            let lang_id = state.full_lang_id_from_state();
            if let Some(lang_str) = whisper_rs::get_lang_str(lang_id) {
                detected_lang = Some(lang_str.to_string());
            }
        }

        let num_segments = state.full_n_segments();
        for s_idx in 0..num_segments {
            let Some(seg) = state.get_segment(s_idx) else {
                continue;
            };
            let raw_text = seg.to_str_lossy().unwrap_or_default().trim().to_string();
            if raw_text.is_empty() || is_whisper_hallucination(&raw_text) {
                continue;
            }
            let start = offset_secs + seg.start_timestamp() as f64 / 100.0;
            let end = offset_secs + seg.end_timestamp() as f64 / 100.0;

            let mut words = Vec::new();
            if cfg.word_timestamps {
                let tokens = (0..seg.n_tokens()).filter_map(|i| {
                    let token = seg.get_token(i)?;
                    let data = token.token_data();
                    let t_start = data.t0 as f64 / 100.0;
                    let t_end = (data.t1 as f64 / 100.0).max(t_start + 0.02);
                    Some((token.to_bytes().unwrap_or_default(), offset_secs + t_start, offset_secs + t_end, data.p))
                });
                words = words_from_tokens(tokens);
            }

            if words.is_empty() {
                words = estimate_word_timings(&raw_text, start, end);
            }

            all_segments.push(AsrSegment {
                start,
                end: end.max(start + 0.05),
                text: raw_text,
                words,
            });
        }

        processed_samples += slice.len();
    }

    if timing {
        eprintln!(
            "[TIMING] whisper: load={:.3}s vad={:.3}s infer={:.3}s chunks={}",
            t_load.as_secs_f64(),
            t_vad.as_secs_f64(),
            t_asr0.elapsed().as_secs_f64(),
            chunks.len()
        );
    }
    on_progress(0.98, "Finalizing transcript...");
    let model_label = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Whisper")
        .to_string();

    Ok(TranscriptionOutput {
        segments: all_segments,
        detected_language: detected_lang,
        model_label,
        corrections: Vec::new(),
    })
}

/// Joins Whisper's tokens (text, start, end, probability) into timed words.
fn words_from_tokens<'a>(tokens: impl Iterator<Item = (&'a [u8], f64, f64, f32)>) -> Vec<WordTiming> {
    struct Word {
        // One character can span several tokens, so decode only complete words.
        text: Vec<u8>,
        start: f64,
        end: f64,
        probability: f32,
        tokens: usize,
    }
    let mut words: Vec<Word> = Vec::new();
    for (piece, start, end, probability) in tokens {
        if piece.starts_with(b"[_") || piece.starts_with(b"<|") {
            continue;
        }
        match words.last_mut() {
            Some(word) if !piece.starts_with(b" ") && !piece.starts_with(b"\t") && !splits_here(&word.text, piece) => {
                word.text.extend_from_slice(piece);
                word.end = word.end.max(end);
                word.probability += probability;
                word.tokens += 1;
            }
            _ => words.push(Word { text: piece.to_vec(), start, end, probability, tokens: 1 }),
        }
    }
    let mut out: Vec<WordTiming> = Vec::with_capacity(words.len());
    for word in words {
        let raw = String::from_utf8_lossy(&word.text);
        let text = raw.trim();
        if text.is_empty() {
            continue;
        }
        let before = out.last().map_or("", |w| w.text.as_str());
        let text = if raw.starts_with(char::is_whitespace) { after_space(before, text) } else { text.to_string() };
        out.push(WordTiming {
            start: word.start,
            end: word.end.max(word.start + 0.03),
            text,
            probability: Some(word.probability / word.tokens as f32),
        });
    }
    out
}

/// In scripts without spaces, Whisper's tokens are the words. Speakers are chosen per word, so
/// a whole sentence must not be one.
fn splits_here(before: &[u8], piece: &[u8]) -> bool {
    let (Ok(before), Ok(piece)) = (std::str::from_utf8(before), std::str::from_utf8(piece)) else { return false };
    matches!((before.chars().next_back(), piece.chars().next()), (Some(b), Some(p)) if starts_word(b, p))
}

#[test]
fn japanese_words_can_go_to_two_speakers() {
    let pieces = ["こん", "にち", "は", "。", "はい", "、", "元気", "です"];
    let tokens = pieces.iter().enumerate().map(|(i, p)| (p.as_bytes(), i as f64, i as f64 + 1.0, 0.9));
    let words = words_from_tokens(tokens);
    let span = |start, end, speaker| crate::diarize::SpeakerSpan { start, end, speaker };
    let rows = crate::diarize::group_words_with_speakers(&words, "audio", Some(&[span(0.0, 4.0, 0), span(4.0, 8.0, 1)]), 0);
    let got: Vec<_> = rows.iter().map(|r| (r.speaker, r.text.as_str())).collect();
    assert_eq!(rows.len(), 2, "{got:?}");
    assert_eq!(got, [(0, "こんにちは。"), (1, "はい、元気です")]);
}

/// Whisper splits one Japanese, Cyrillic or emoji character across several tokens.
#[test]
fn characters_split_across_tokens_stay_whole() {
    let mut tokens: Vec<(&[u8], f64, f64, f32)> = vec![(b"[_BEG_]", 0.0, 0.0, 1.0)];
    let text = " Привет 会議👍 ok";
    // The worst case: every byte is its own token.
    for (i, byte) in text.as_bytes().chunks(1).enumerate() {
        tokens.push((byte, i as f64, i as f64 + 1.0, 0.5));
    }
    tokens.push((b"<|endoftext|>", 99.0, 99.0, 1.0));
    let words = words_from_tokens(tokens.into_iter());
    // The space before a script without spaces is noted in the word.
    assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["Привет", " 会議👍", "ok"]);
    assert_eq!((words[0].start, words[2].end), (0.0, text.len() as f64));
    assert!(words.iter().all(|w| w.probability == Some(0.5)));
}

fn is_whisper_hallucination(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "[blank_audio]" | "(blank audio)" | "[silence]" | "(silence)" | "[music]"
    )
}

pub fn estimate_word_timings(text: &str, start: f64, end: f64) -> Vec<WordTiming> {
    let parts = split_words(text);
    if parts.is_empty() {
        return Vec::new();
    }
    let total_chars: usize = parts.iter().map(|w| w.trim().len()).sum();
    let dur = (end - start).max(0.05);
    let mut t = start;
    let mut out = Vec::with_capacity(parts.len());
    for w in parts {
        let frac = w.trim().len() as f64 / total_chars as f64;
        let w_end = (t + dur * frac).min(end.max(start + 0.05));
        out.push(WordTiming {
            start: t,
            end: w_end.max(t + 0.03),
            text: w,
            probability: None,
        });
        t = w_end;
    }
    out
}

#[test]
fn only_silence_markers_are_dropped() {
    for marker in ["[BLANK_AUDIO]", "(silence)", "(blank audio)", " [Music] "] {
        assert!(is_whisper_hallucination(marker), "{marker}");
    }
    for speech in ["Thank you.", "Silence!", "(laughs)"] {
        assert!(!is_whisper_hallucination(speech), "{speech}");
    }
}
