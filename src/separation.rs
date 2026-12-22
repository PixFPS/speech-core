//! Second pass over two-speaker overlap only. Keep the original words whenever
//! either voice is missing or both stems produced the same transcription.
use crate::{
    compute::Session,
    diarize::{group_words_with_speakers, SpeakerSpan},
    engines::{transcribe_audio, TranscriptionConfig},
    models::{resolve_separator, AsrBackend},
    types::{TranscriptRow, WordTiming},
};
use anyhow::{ensure, Result};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

const RATE: usize = 16000;
const WINDOW: usize = 10 * RATE;
const PAD: usize = RATE / 2;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Repair {
    start: f64,
    end: f64,
    // Diarization spans identify each side even when Change Count renumbers it.
    anchors: [(f64, f64); 2],
    words: [Vec<WordTiming>; 2],
}

fn overlaps(spans: &[SpeakerSpan]) -> Vec<Repair> {
    let mut pairs = Vec::new();
    for (i, a) in spans.iter().enumerate() {
        for b in &spans[i + 1..] {
            if b.start >= a.end {
                break;
            }
            let start = a.start.max(b.start);
            let end = a.end.min(b.end);
            if a.speaker == b.speaker || end - start < 0.25 {
                continue;
            }
            pairs.push(Repair {
                start,
                end,
                anchors: [(a.start, a.end), (b.start, b.end)],
                words: Default::default(),
            });
        }
    }
    pairs.sort_by(|a, b| a.start.total_cmp(&b.start));
    // Ambiguous three-way overlap cannot be resolved by a two-source model.
    let mut safe = Vec::new();
    let mut occupied: f64 = 0.;
    for (i, p) in pairs.iter().enumerate() {
        if p.start >= occupied && pairs.get(i + 1).is_none_or(|next| next.start >= p.end) {
            let mut start = p.start;
            while start < p.end {
                let end = (start + 8.).min(p.end);
                safe.push(Repair {
                    start,
                    end,
                    ..p.clone()
                });
                start = end;
            }
        }
        occupied = occupied.max(p.end);
    }
    safe
}

fn separate(net: &mut Session, audio: &[f32], region: &Repair) -> Result<([Vec<f32>; 2], f64)> {
    let base = ((region.start * RATE as f64) as usize)
        .saturating_sub(RATE)
        .min(audio.len());
    let mut input = ndarray::Array2::<f32>::zeros((1, WINDOW));
    let x = &audio[base..audio.len().min(base + WINDOW)];
    input.as_slice_mut().unwrap()[..x.len()].copy_from_slice(x);
    let output = net.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
    let (shape, data) = output[0].try_extract_tensor::<f32>()?;
    ensure!(
        shape.last() == Some(&2) && data.len() >= 2 * x.len(),
        "Unexpected SepFormer output shape"
    );
    let offset = base as f64 / RATE as f64;
    let mut evidence = 0.;
    for (i, frame) in data.chunks_exact(2).take(x.len()).enumerate() {
        let t = offset + i as f64 / RATE as f64;
        let [a, b] = region.anchors.map(|(start, end)| start <= t && t < end);
        if a != b {
            let diff = frame[0] * frame[0] - frame[1] * frame[1];
            evidence += if a { diff } else { -diff };
        }
    }
    // SepFormer output order is arbitrary. Match the louder stem in the
    // adjacent solo speech to that person's span. All repairs stay reviewable.
    let flip = usize::from(evidence < 0.);
    let start = ((region.start - offset) * RATE as f64).round() as usize;
    let end = ((region.end - offset) * RATE as f64).round() as usize;
    let from = start.saturating_sub(PAD).min(x.len());
    let to = (end + PAD).min(x.len());
    let mut stems = [Vec::new(), Vec::new()];
    for frame in data[from * 2..to * 2].chunks_exact(2) {
        stems[0].push(frame[flip]);
        stems[1].push(frame[1 - flip]);
    }
    for stem in &mut stems {
        let peak = stem.iter().fold(0.01_f32, |p, s| p.max(s.abs()));
        for value in stem {
            *value *= 0.85 / peak;
        }
    }
    Ok((stems, offset + from as f64 / RATE as f64))
}

fn midpoint(word: &WordTiming) -> f64 {
    (word.start + word.end) * 0.5
}

pub fn refine(
    samples: &[f32],
    spans: &[SpeakerSpan],
    cfg: &TranscriptionConfig,
    cancel: Arc<AtomicBool>,
    progress: impl Fn(f32, &str) + Sync,
) -> Result<Vec<Repair>> {
    ensure!(
        cfg.backend != AsrBackend::OpenAiApi,
        "Detailed voice separation requires a local transcription model."
    );
    let mut regions = overlaps(spans);
    if regions.is_empty() {
        return Ok(regions);
    }
    let mut net = Session::new(&resolve_separator(), cfg.cpu_threads, cfg.use_gpu)?;
    let total = regions.len();
    // Batch both stems to avoid reloading the ASR model for each interruption.
    for (batch, chunk) in regions.chunks_mut(32).enumerate() {
        let mut audio = Vec::new();
        let mut positions = Vec::new();
        let base = batch * 32;
        for (i, region) in chunk.iter().enumerate() {
            ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
            let device = if net.uses_gpu() { "DirectML" } else { "CPU" };
            progress(
                (base as f32 + i as f32 * 0.5) / total as f32,
                &format!("Separating voices · {device} · {}/{total}", base + i + 1),
            );
            let (stems, offset) = separate(&mut net, samples, region)?;
            for (side, stem) in stems.into_iter().enumerate() {
                let start = audio.len() as f64 / RATE as f64;
                audio.extend(stem);
                positions.push((start, audio.len() as f64 / RATE as f64, i, side, offset));
                audio.resize(audio.len() + PAD, 0.);
            }
        }
        let count = chunk.len() as f32;
        let decoded = transcribe_audio(&audio, cfg, cancel.clone(), |p, _| {
            progress(
                (base as f32 + count * (0.5 + 0.5 * p)) / total as f32,
                "Transcribing isolated voices",
            )
        })?;
        for seg in decoded.segments {
            let words = if seg.words.is_empty() {
                crate::engines::whisper::estimate_word_timings(&seg.text, seg.start, seg.end)
            } else {
                seg.words
            };
            for mut word in words {
                let mid = midpoint(&word);
                let Some(&(start, _, i, side, offset)) = positions
                    .iter()
                    .find(|&&(a, b, _, _, _)| a <= mid && mid < b)
                else {
                    continue;
                };
                let r = &mut chunk[i];
                let t = mid - start + offset;
                if t >= r.start && t < r.end && !word.text.trim().is_empty() {
                    word.start = (word.start - start + offset).max(r.start);
                    word.end = (word.end - start + offset).min(r.end);
                    r.words[side].push(word);
                }
            }
        }
    }
    regions.retain(|region| {
        let [a, b] = region.words.each_ref().map(|side| {
            side.iter()
                .flat_map(|w| w.text.chars())
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
                .to_lowercase()
        });
        !a.is_empty() && !b.is_empty() && a != b
    });
    Ok(regions)
}

pub fn rows(
    dir: &Path,
    source: &str,
    words: &[WordTiming],
    spans: &[SpeakerSpan],
    offset: usize,
) -> Result<Vec<TranscriptRow>> {
    let path = dir.join(format!("{source}.overlap.json"));
    let repairs: Vec<Repair> = if path.is_file() {
        serde_json::from_slice(&std::fs::read(path)?)?
    } else {
        vec![]
    };
    Ok(merge(words, source, spans, offset, &repairs))
}

fn merge(
    words: &[WordTiming],
    source: &str,
    spans: &[SpeakerSpan],
    offset: usize,
    repairs: &[Repair],
) -> Vec<TranscriptRow> {
    let mut result = Vec::new();
    let mut cursor = 0;
    for r in repairs {
        let mut ids = Vec::new();
        for (start, end) in r.anchors {
            let best = spans
                .iter()
                .filter(|s| s.start < r.end && s.end > r.start && !ids.contains(&s.speaker))
                .max_by(|a, b| {
                    let distance = |s: &SpeakerSpan| (s.start - start).abs() + (s.end - end).abs();
                    distance(b).total_cmp(&distance(a))
                });
            if let Some(s) = best {
                ids.push(s.speaker);
            }
        }
        if ids.len() != 2 {
            continue;
        }
        let first = cursor;
        while cursor < words.len() && midpoint(&words[cursor]) < r.start {
            cursor += 1;
        }
        result.extend(group_words_with_speakers(
            &words[first..cursor],
            source,
            Some(spans),
            offset,
        ));
        while cursor < words.len() && midpoint(&words[cursor]) < r.end {
            cursor += 1;
        }
        for (side, id) in ids.into_iter().enumerate() {
            let mut rows = group_words_with_speakers(&r.words[side], source, None, 0);
            for row in &mut rows {
                row.speaker = id + offset;
                row.needs_review = true;
            }
            result.extend(rows);
        }
    }
    result.extend(group_words_with_speakers(
        &words[cursor..],
        source,
        Some(spans),
        offset,
    ));
    result.sort_by(|a, b| a.start.total_cmp(&b.start));
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    fn word(t: f64, s: &str) -> WordTiming {
        WordTiming {
            start: t,
            end: t + 0.1,
            text: s.into(),
            probability: None,
        }
    }
    #[test]
    fn replace_only_overlap_and_preserve_both_speakers() {
        let spans = [
            SpeakerSpan {
                start: 0.,
                end: 2.,
                speaker: 0,
            },
            SpeakerSpan {
                start: 1.,
                end: 3.,
                speaker: 1,
            },
        ];
        let mut regions = overlaps(&spans);
        assert_eq!(regions.len(), 1);
        regions[0].words = [vec![word(1.2, "A")], vec![word(1.2, "B")]];
        let original = [word(0.5, "before"), word(1.2, "mix"), word(2.2, "after")];
        let rows = merge(&original, "audio", &spans, 2, &regions);
        assert_eq!(
            rows.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            ["before", "A", "B", "after"]
        );
        assert_eq!((rows[1].speaker, rows[2].speaker), (2, 3));
        assert!(rows[1].needs_review && rows[2].needs_review);
        assert_eq!(
            merge(&original, "audio", &spans[..1], 0, &regions)
                .iter()
                .map(|r| r.words.len())
                .sum::<usize>(),
            3
        );
    }
    #[test]
    fn skip_ambiguous_three_way_overlap() {
        let spans: Vec<_> = (0..3)
            .map(|speaker| SpeakerSpan {
                start: 0.,
                end: 2.,
                speaker,
            })
            .collect();
        assert!(overlaps(&spans).is_empty());
    }
}

#[test]
#[ignore = "requires local models, DirectML and VERBATIM_TEST_WAV"]
fn detailed_local_audio() -> Result<()> {
    let path = std::env::var("VERBATIM_TEST_WAV")?;
    let audio = crate::audio::decode_wav_to_16k_mono(Path::new(&path))?;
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
    let cancel = Arc::new(AtomicBool::new(false));
    let (spans, _) =
        crate::diarize::diarize_audio(&audio, 3, cfg.cpu_threads, true, cancel.clone(), |_, _| {})?;
    eprintln!("{} spans, {} overlaps", spans.len(), overlaps(&spans).len());
    assert!(!overlaps(&spans).is_empty());
    let repairs = refine(&audio, &spans, &cfg, cancel, |_, s| eprintln!("{s}"))?;
    eprintln!("{} usable repairs", repairs.len());
    assert!(!repairs.is_empty());
    for r in repairs {
        assert!(r
            .words
            .iter()
            .all(|w| !w.is_empty() && w.iter().all(|w| w.start >= r.start && w.end <= r.end)));
    }
    Ok(())
}

#[test]
#[ignore = "requires installed Parakeet, Silero, GPU and VERBATIM_TEST_WAV"]
fn parakeet_local_audio() -> Result<()> {
    let path = std::env::var("VERBATIM_TEST_WAV")?;
    let audio = crate::audio::decode_wav_to_16k_mono(Path::new(&path))?;
    let cfg = TranscriptionConfig {
        backend: AsrBackend::ParakeetOnnx,
        model_id: "parakeet-tdt-0.6b-v2".into(),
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
    let out = transcribe_audio(&audio, &cfg, Arc::new(AtomicBool::new(false)), |_, _| {})?;
    assert!(!out.segments.is_empty());
    Ok(())
}
