use crate::audio::TARGET_SAMPLE_RATE;
use crate::models::{create_ort_session, resolve_silero_vad};
use ndarray::Array2;
use ort::value::TensorRef;

#[derive(Debug, Clone, Copy)]
pub struct SpeechChunk {
    pub start_sample: usize,
    pub end_sample: usize,
}

impl SpeechChunk {
    pub fn start_secs(&self) -> f64 {
        self.start_sample as f64 / TARGET_SAMPLE_RATE as f64
    }
    pub fn end_secs(&self) -> f64 {
        self.end_sample as f64 / TARGET_SAMPLE_RATE as f64
    }
}

/// Detects speech segments in 16 kHz mono audio.
/// Uses Silero VAD v5 ONNX if installed, otherwise uses a fast pure-Rust adaptive energy VAD.
/// Merges nearby speech regions into chunks of up to `max_chunk_secs` for clean ASR decoding.
pub fn detect_speech_chunks(
    audio: &[f32],
    max_chunk_secs: f64,
    min_silence_ms: u64,
    speech_pad_ms: u64,
    cfg: &crate::engines::TranscriptionConfig,
) -> Vec<SpeechChunk> {
    if audio.is_empty() {
        return Vec::new();
    }

    let silero = resolve_silero_vad()
        .and_then(|model_path| run_silero_vad(audio, &model_path, min_silence_ms, speech_pad_ms, cfg).ok());
    let trusted = silero.is_some();
    let raw_spans =
        silero.unwrap_or_else(|| run_energy_vad(audio, min_silence_ms, speech_pad_ms));

    // When Silero hears no speech, there is none: decoding silence only makes the
    // recognizer invent text ("You know," on repeat). The rough energy fallback
    // can miss quiet speech, so without Silero the whole recording is still decoded.
    if raw_spans.is_empty() && trusted {
        return Vec::new();
    }
    if raw_spans.is_empty() {
        return vec![SpeechChunk {
            start_sample: 0,
            end_sample: audio.len(),
        }];
    }

    merge_into_asr_chunks(&raw_spans, audio, max_chunk_secs)
}

fn run_silero_vad(
    audio: &[f32],
    model_path: &std::path::Path,
    min_silence_ms: u64,
    speech_pad_ms: u64,
    _cfg: &crate::engines::TranscriptionConfig,
) -> anyhow::Result<Vec<SpeechChunk>> {
    // For long recordings (> 5 min), split into parallel CPU segments so Silero VAD
    // doesn't bottleneck on 1 CPU core.
    let min_parallel_samples = 5 * 60 * TARGET_SAMPLE_RATE as usize;
    if audio.len() >= min_parallel_samples {
        let n_workers = (crate::compute::max_threads() / 2).clamp(2, 8);
        let seg_len = audio.len().div_ceil(n_workers);
        let parts: Vec<anyhow::Result<Vec<SpeechChunk>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let start = w * seg_len;
                if start >= audio.len() {
                    break;
                }
                let end = (start + seg_len).min(audio.len());
                let slice = &audio[start..end];
                handles.push(s.spawn(move || {
                    let mut spans = run_silero_vad_single(slice, model_path, min_silence_ms, speech_pad_ms)?;
                    for sp in &mut spans {
                        sp.start_sample += start;
                        sp.end_sample += start;
                    }
                    Ok(spans)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let pad = (speech_pad_ms as f64 / 1000.0 * TARGET_SAMPLE_RATE as f64) as usize;
        return Ok(join_parts(parts.into_iter().collect::<anyhow::Result<_>>()?, seg_len, pad, audio.len()));
    }
    run_silero_vad_single(audio, model_path, min_silence_ms, speech_pad_ms)
}

/// Speech doesn't stop where one worker's part ends. What goes on in the next part is one piece,
/// and what begins or ends right there gets its room on the other side.
fn join_parts(parts: Vec<Vec<SpeechChunk>>, part_len: usize, pad: usize, total: usize) -> Vec<SpeechChunk> {
    let mut all: Vec<SpeechChunk> = Vec::new();
    for (n, part) in parts.into_iter().enumerate() {
        let (from, to) = (n * part_len, (n + 1) * part_len);
        for mut span in part {
            if n > 0 && span.start_sample == from {
                if let Some(last) = all.last_mut().filter(|last| last.end_sample >= from) {
                    last.end_sample = span.end_sample;
                    if span.end_sample == to { last.end_sample = (to + pad).min(total); }
                    continue;
                }
                span.start_sample = from.saturating_sub(pad);
            }
            if span.end_sample == to {
                span.end_sample = (to + pad).min(total);
            }
            all.push(span);
        }
    }
    all
}

fn run_silero_vad_single(
    audio: &[f32],
    model_path: &std::path::Path,
    min_silence_ms: u64,
    speech_pad_ms: u64,
) -> anyhow::Result<Vec<SpeechChunk>> {
    // Silero VAD is a tiny 2 MB recurrent model invoked per 32 ms frame.
    // Running it on DirectML pays per-frame GPU dispatch/sync overhead (50x slower than 1-thread CPU).
    let mut session = create_ort_session(model_path, 1, false)?;

    let window = 512usize; // 32 ms at 16 kHz
    let context_len = 64usize;
    let mut state = ndarray::Array3::<f32>::zeros((2, 1, 128));
    let mut input_arr = Array2::<f32>::zeros((1, context_len + window));
    let sr = ndarray::arr1(&[TARGET_SAMPLE_RATE as i64]);

    let threshold = 0.45f32;
    let min_silence_windows = ((min_silence_ms as f64 / 32.0).round() as usize).max(1);
    let pad_samples = ((speech_pad_ms as f64 / 1000.0) * TARGET_SAMPLE_RATE as f64) as usize;

    let mut spans = Vec::new();
    let mut in_speech = false;
    let mut speech_start = 0usize;
    let mut silence_count = 0usize;

    let mut pos = 0usize;
    while pos < audio.len() {
        let buf = input_arr.as_slice_mut().unwrap();
        if pos > 0 {
            buf.copy_within(window..window + context_len, 0);
        }
        let end = (pos + window).min(audio.len());
        let len = end - pos;
        buf[context_len..context_len + len].copy_from_slice(&audio[pos..end]);
        if len < window {
            buf[context_len + len..].fill(0.0);
        }

        let outputs = session.run(ort::inputs![
            "input" => TensorRef::from_array_view(&input_arr)?,
            "state" => TensorRef::from_array_view(&state)?,
            "sr" => TensorRef::from_array_view(&sr)?
        ])?;

        let (_, prob_slice) = outputs[0].try_extract_tensor::<f32>()?;
        let prob = prob_slice.first().copied().unwrap_or(0.0);
        let (_, new_state_slice) = outputs[1].try_extract_tensor::<f32>()?;
        if new_state_slice.len() == state.len() {
            state.as_slice_mut().unwrap().copy_from_slice(new_state_slice);
        }

        if prob >= threshold {
            if !in_speech {
                in_speech = true;
                speech_start = pos.saturating_sub(pad_samples);
            }
            silence_count = 0;
        } else if in_speech {
            silence_count += 1;
            if silence_count >= min_silence_windows {
                let end_sample = (pos + pad_samples).min(audio.len());
                spans.push(SpeechChunk {
                    start_sample: speech_start,
                    end_sample,
                });
                in_speech = false;
                silence_count = 0;
            }
        }
        pos += window;
    }

    if in_speech {
        spans.push(SpeechChunk {
            start_sample: speech_start,
            end_sample: audio.len(),
        });
    }

    Ok(spans)
}

fn run_energy_vad(
    audio: &[f32],
    min_silence_ms: u64,
    speech_pad_ms: u64,
) -> Vec<SpeechChunk> {
    let frame = 480usize; // 30 ms
    let mut energies = Vec::with_capacity(audio.len() / frame + 1);
    for chunk in audio.chunks(frame) {
        let rms = (chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len().max(1) as f32).sqrt();
        energies.push(rms);
    }
    if energies.is_empty() {
        return Vec::new();
    }

    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise_floor = sorted[sorted.len() / 5];
    let p90 = sorted[(sorted.len() * 9) / 10];
    // The last floor keeps digital silence (p90 == 0) from counting as speech.
    let threshold = (noise_floor * 2.4).max(0.006).min(p90 * 0.45).max(1e-4);

    let min_silence_frames = ((min_silence_ms as f64 / 30.0).round() as usize).max(1);
    let pad_samples = ((speech_pad_ms as f64 / 1000.0) * TARGET_SAMPLE_RATE as f64) as usize;

    let mut spans = Vec::new();
    let mut in_speech = false;
    let mut start = 0usize;
    let mut silence_frames = 0usize;

    for (i, &rms) in energies.iter().enumerate() {
        let sample_pos = i * frame;
        if rms >= threshold {
            if !in_speech {
                in_speech = true;
                start = sample_pos.saturating_sub(pad_samples);
            }
            silence_frames = 0;
        } else if in_speech {
            silence_frames += 1;
            if silence_frames >= min_silence_frames {
                spans.push(SpeechChunk {
                    start_sample: start,
                    end_sample: (sample_pos + pad_samples).min(audio.len()),
                });
                in_speech = false;
                silence_frames = 0;
            }
        }
    }
    if in_speech {
        spans.push(SpeechChunk {
            start_sample: start,
            end_sample: audio.len(),
        });
    }
    spans
}

/// How far before the limit to look for a place to cut.
const LOOK_BACK_SECS: usize = 5;

/// The middle of the quietest tenth of a second in the last seconds before `limit`, where a word is
/// least likely to be cut in two. Of equally quiet ones, the last.
fn quietest(audio: &[f32], from: usize, limit: usize) -> usize {
    const FRAME: usize = TARGET_SAMPLE_RATE as usize / 50;
    const FRAMES: usize = 5;
    let from = from.max(limit.saturating_sub(LOOK_BACK_SECS * TARGET_SAMPLE_RATE as usize));
    let energy: Vec<f32> = audio[from..limit].chunks_exact(FRAME).map(|f| f.iter().map(|s| s * s).sum()).collect();
    let mut best = (f32::MAX, limit);
    for (i, frames) in energy.windows(FRAMES).enumerate() {
        let sum = frames.iter().sum::<f32>();
        if sum <= best.0 {
            best = (sum, from + i * FRAME + FRAMES * FRAME / 2);
        }
    }
    best.1
}

fn merge_into_asr_chunks(spans: &[SpeechChunk], audio: &[f32], max_chunk_secs: f64) -> Vec<SpeechChunk> {
    let max_samples = (max_chunk_secs * TARGET_SAMPLE_RATE as f64) as usize;
    let mut merged: Vec<SpeechChunk> = Vec::new();

    for &sp in spans {
        let mut s = sp.start_sample;
        let e = sp.end_sample.min(audio.len());
        while e > s {
            if let Some(last) = merged.last_mut() {
                if e.saturating_sub(last.start_sample) <= max_samples
                    && s <= last.end_sample + TARGET_SAMPLE_RATE as usize * 2
                {
                    last.end_sample = last.end_sample.max(e);
                    break;
                }
            }
            let cur_end = if e - s > max_samples { quietest(audio, s + max_samples / 2, s + max_samples) } else { e };
            // Padded regions overlap at short pauses. Cut there, or both chunks repeat the word.
            if let Some(last) = merged.last_mut() {
                last.end_sample = last.end_sample.min(s);
            }
            merged.push(SpeechChunk {
                start_sample: s,
                end_sample: cur_end,
            });
            s = cur_end;
        }
    }
    merged
}

#[test]
fn energy_vad_hears_no_speech_in_silence_and_finds_a_burst() {
    let sr = TARGET_SAMPLE_RATE as usize;
    assert!(run_energy_vad(&vec![0.0; sr * 10], 450, 250).is_empty());
    // Mostly silent: one second of tone in ten.
    let mut audio = vec![0.0f32; sr * 10];
    for (n, s) in audio[sr * 4..sr * 5].iter_mut().enumerate() {
        *s = (n as f32 * 0.07).sin() * 0.2;
    }
    let spans = run_energy_vad(&audio, 450, 250);
    assert_eq!(spans.len(), 1, "{:?}", spans.iter().map(|c| (c.start_sample, c.end_sample)).collect::<Vec<_>>());
    assert!(spans[0].start_sample <= sr * 4 && spans[0].end_sample >= sr * 5);
    assert!(spans[0].end_sample - spans[0].start_sample < sr * 2);
}

/// Padded speech regions overlap at short pauses. Two chunks sharing that audio would
/// both transcribe a word spoken there.
#[test]
fn asr_chunks_never_share_audio() {
    let sr = TARGET_SAMPLE_RATE as usize;
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    let silence = vec![0.0; 12 * 40 * sr];
    for case in 0..500 {
        let (mut spans, mut at) = (Vec::new(), 0);
        for _ in 0..1 + next() % 12 {
            let end = at + sr / 2 + next() % (35 * sr);
            spans.push(SpeechChunk { start_sample: at, end_sample: end });
            // Up to 0.47 s of overlap, or a gap.
            at = end - 7_500 + next() % (4 * sr);
        }
        let total = spans.last().unwrap().end_sample;
        let chunks = merge_into_asr_chunks(&spans, &silence[..total], 28.0);
        for pair in chunks.windows(2) {
            assert!(pair[0].end_sample <= pair[1].start_sample, "case {case}: {pair:?}");
        }
        for chunk in &chunks {
            assert!(chunk.start_sample < chunk.end_sample && chunk.end_sample - chunk.start_sample <= 28 * sr, "case {case}: {chunk:?}");
        }
        for span in &spans {
            for sample in [span.start_sample, (span.start_sample + span.end_sample) / 2, span.end_sample - 1] {
                assert!(chunks.iter().any(|c| (c.start_sample..c.end_sample).contains(&sample)), "case {case}: lost {sample}");
            }
        }
    }
}

/// Someone reads aloud for eight minutes without a pause. Only between words is it a little
/// quieter. Each word must be in one piece whole, and in no other.
#[test]
fn speech_without_a_pause_is_cut_between_words() {
    let sr = TARGET_SAMPLE_RATE as usize;
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as usize % n
    };
    let mut audio = vec![0.0f32; 8 * 60 * sr];
    let (mut words, mut at) = (Vec::new(), 0);
    while at < audio.len() {
        let end = (at + sr / 5 + next(sr / 2)).min(audio.len());
        words.push(at..end);
        for (i, s) in audio[at..end].iter_mut().enumerate() {
            *s = (i as f32 * 0.09).sin() * 0.3;
        }
        // The breath between two words, 60 to 160 ms.
        let breath = end + sr * 6 / 100 + next(sr / 10);
        let breath = breath.min(audio.len());
        audio[end..breath].iter_mut().enumerate().for_each(|(i, s)| *s = (i as f32 * 0.4).sin() * 0.02);
        at = breath;
    }
    // One worker's part ends in the middle of it too.
    let part = audio.len() / 3 + 1;
    let parts = (0..3).map(|n| vec![SpeechChunk { start_sample: n * part, end_sample: ((n + 1) * part).min(audio.len()) }]).collect();
    let spans = join_parts(parts, part, sr / 4, audio.len());
    assert_eq!(spans.iter().map(|s| (s.start_sample, s.end_sample)).collect::<Vec<_>>(), [(0, audio.len())]);
    for longest in [20.0, 28.0, 30.0] {
        let chunks = merge_into_asr_chunks(&spans, &audio, longest);
        assert!(chunks.windows(2).all(|p| p[0].end_sample == p[1].start_sample));
        assert!(chunks.iter().all(|c| c.end_secs() - c.start_secs() <= longest));
        // A cut in a breath may take the edge of a word along, too short to hear.
        let slack = sr / 50;
        for word in &words {
            let whole = chunks.iter().filter(|c| c.start_sample <= word.start + slack && c.end_sample + slack >= word.end).count();
            assert_eq!(whole, 1, "{longest}: the word at {:.2} s is in {whole} pieces", word.start as f64 / sr as f64);
        }
    }
}

#[test]
fn speech_at_the_edge_of_a_workers_part_keeps_its_room() {
    let span = |start_sample, end_sample| SpeechChunk { start_sample, end_sample };
    let joined = |parts: Vec<Vec<SpeechChunk>>| join_parts(parts, 1000, 100, 3000).iter().map(|s| (s.start_sample, s.end_sample)).collect::<Vec<_>>();
    assert_eq!(joined(vec![vec![span(0, 300), span(500, 1000)], vec![span(1000, 1400)], vec![span(2000, 3000)]]), [(0, 300), (500, 1400), (1900, 3000)]);
    assert_eq!(joined(vec![vec![span(500, 1000)], vec![span(1000, 2000)], vec![span(2000, 2100)]]), [(500, 2100)]);
    assert_eq!(joined(vec![vec![span(500, 1000)], vec![], vec![span(2400, 3000)]]), [(500, 1100), (2400, 3000)]);
}
