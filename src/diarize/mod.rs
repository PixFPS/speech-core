pub mod nemotron;

use crate::features::{build_mel_filterbank, compute_kaldi_fbank_80, dot, l2_normalize};
use crate::models::{create_ort_session, resolve_diarization_models};
use crate::types::{push_word, TranscriptRow, WordTiming};
use anyhow::{anyhow, Result};

/// The segmentation model heard no speech at all, so there are no voices to group.
#[derive(Debug)]
pub struct NoSpeech;

impl std::fmt::Display for NoSpeech {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("No speech detected for speaker identification")
    }
}

impl std::error::Error for NoSpeech {}
use ndarray::Array3;
use ort::value::TensorRef;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerSpan {
    pub start: f64,
    pub end: f64,
    pub speaker: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiarizeCache {
    pub num_chunks: usize,
    pub num_frames: usize,
    pub num_local_speakers: usize,
    pub window_size: usize,
    pub window_shift: usize,
    pub receptive_field_size: usize,
    pub receptive_field_shift: usize,
    pub sample_rate: usize,
    pub audio_len: usize,
    pub has_last_chunk: bool,
    pub labels_flat: Vec<u8>, // (num_chunks * num_frames * num_local_speakers)
    pub speakers_per_frame: Vec<u8>,
    pub chunk_speaker_pairs: Vec<(usize, usize)>,
    pub embeddings: Vec<Vec<f32>>,
    /// The speaker model that made the embeddings. Those of different models can't be compared.
    #[serde(default = "first_voice_model")]
    pub model: String,
}

/// What made the embeddings of all files that don't say it. Stays, whatever the model is by now.
fn first_voice_model() -> String {
    "wespeaker-resnet34".into()
}

impl DiarizeCache {
    /// Reads a saved cache. `None` means the voices must be found again from the audio:
    /// the file is missing, damaged, or has no embeddings, as after automatic detection.
    pub fn load(path: &std::path::Path) -> Option<Self> {
        let cache: Self = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let labels = cache.num_chunks.checked_mul(cache.num_frames)?.checked_mul(cache.num_local_speakers)?;
        let dims = cache.embeddings.first()?.len();
        (cache.embeddings.len() == cache.chunk_speaker_pairs.len()
            && cache.embeddings.iter().all(|e| e.len() == dims)
            && cache.labels_flat.len() >= labels
            && cache.sample_rate > 0
            && cache.receptive_field_shift > 0)
            .then_some(cache)
    }

    /// Saves the cache for later regrouping, unless there is nothing to reuse.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        if !self.embeddings.is_empty() {
            crate::safe_file::write(path, &serde_json::to_vec(self)?)?;
        }
        Ok(())
    }
}

/// Starts to open the model that finds the voices, if that is one for the graphics card. Call it
/// before reading the audio, right after [`crate::engines::prepare`] and only if that returned
/// something, and keep what it returns until the tracks are done. `num_speakers` is as in
/// [`diarize_audio`]. Whatever goes wrong here, [`diarize_audio`] opens the model itself.
pub fn prepare(num_speakers: usize, threads: usize, gpu: bool) -> Option<nemotron::Ready> {
    (gpu && num_speakers == 0).then(|| nemotron::prepare(threads)).flatten()
}

/// Runs Pyannote Segmentation 3.0 + WeSpeaker ResNet34-LM in pure Rust via ONNX Runtime.
/// Returns both the clustered speaker spans and a reusable `DiarizeCache` for instant re-clustering!
pub fn diarize_audio<F>(
    audio_16k: &[f32],
    num_speakers: usize, // 0 = auto-detect via Nemotron 3 Diarization (if installed) or cosine threshold
    threads: usize,
    gpu: bool,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(Vec<SpeakerSpan>, DiarizeCache)>
where
    F: FnMut(f32, &str),
{
    if num_speakers == 0 {
        if let Some(nemotron_dir) = nemotron::resolve_nemotron_dir() {
            let spans = nemotron::diarize_nemotron(
                audio_16k,
                &nemotron_dir,
                threads,
                gpu,
                cancel,
                &mut on_progress,
            )?;
            let empty_cache = DiarizeCache {
                num_chunks: 0,
                num_frames: 0,
                num_local_speakers: 0,
                window_size: 160_000,
                window_shift: 24_000,
                receptive_field_size: 721,
                receptive_field_shift: 270,
                sample_rate: 16000,
                audio_len: audio_16k.len(),
                has_last_chunk: false,
                labels_flat: Vec::new(),
                speakers_per_frame: Vec::new(),
                chunk_speaker_pairs: Vec::new(),
                embeddings: Vec::new(),
                model: crate::profiles::VOICE_MODEL.into(),
            };
            return Ok((spans, empty_cache));
        }
    }

    let (seg_path, emb_path) = resolve_diarization_models().ok_or_else(|| {
        anyhow!(
            "Speaker Identification is not installed. {}.",
            crate::models::install_hint("Speaker Diarization Pack")
        )
    })?;

    let timing = std::env::var_os("SPEECH_TIMING").is_some();
    let t_d0 = std::time::Instant::now();
    on_progress(0.02, "Loading the voice models...");
    // Pyannote Segmentation 3.0 is a 6 MB BiLSTM model; DirectML pays ~1.9s shader-compile
    // overhead and executes recurrent layers slowly compared to multi-threaded CPU.
    let seg_threads = crate::compute::max_threads().min(16).max(threads);
    let mut seg_session = create_ort_session(&seg_path, seg_threads, false)?;
    let t_seg_load = t_d0.elapsed();
    let t_seg0 = std::time::Instant::now();

    let (sample_rate, window_size, window_shift, receptive_field_size, receptive_field_shift, num_local_speakers, powerset_max_classes, num_classes) = {
        let meta = seg_session.metadata()?;
        let get_meta_usize = |key: &str, default: usize| -> usize {
            meta.custom(key)
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default)
        };
        let sr = get_meta_usize("sample_rate", 16000);
        let ws = get_meta_usize("window_size", 160_000);
        (
            sr,
            ws,
            (0.15 * ws as f64) as usize,
            get_meta_usize("receptive_field_size", 721),
            get_meta_usize("receptive_field_shift", 270),
            get_meta_usize("num_speakers", 3),
            get_meta_usize("powerset_max_classes", 2),
            get_meta_usize("num_classes", 7),
        )
    };

    let mapping = powerset_mapping(num_classes, num_local_speakers, powerset_max_classes);

    // Prepare overlapping 10s chunks
    let mut chunks_data: Vec<Vec<f32>> = Vec::new();
    let has_last_chunk;
    if audio_16k.len() >= window_size {
        let num_full = (audio_16k.len() - window_size) / window_shift + 1;
        for i in 0..num_full {
            let start = i * window_shift;
            chunks_data.push(audio_16k[start..start + window_size].to_vec());
        }
        has_last_chunk = !(audio_16k.len() - window_size).is_multiple_of(window_shift);
        if has_last_chunk {
            let start = num_full * window_shift;
            let mut last = vec![0.0f32; window_size];
            let rem = audio_16k.len().saturating_sub(start).min(window_size);
            last[..rem].copy_from_slice(&audio_16k[start..start + rem]);
            chunks_data.push(last);
        }
    } else {
        has_last_chunk = true;
        let mut padded = vec![0.0f32; window_size];
        padded[..audio_16k.len()].copy_from_slice(audio_16k);
        chunks_data.push(padded);
    }

    let num_chunks = chunks_data.len();
    let batch_size = 8usize;
    let mut num_frames = 0usize;
    let mut labels_flat: Vec<u8> = Vec::new();

    for b_start in (0..num_chunks).step_by(batch_size) {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Speaker Identification was canceled"));
        }
        let b_end = (b_start + batch_size).min(num_chunks);
        let b_len = b_end - b_start;
        let pct = 0.05 + 0.40 * (b_start as f32 / num_chunks.max(1) as f32);
        on_progress(
            pct,
            &format!("Finding voices ({}/{})...", b_end, num_chunks),
        );

        let mut flat = Vec::with_capacity(b_len * window_size);
        for c in &chunks_data[b_start..b_end] {
            flat.extend_from_slice(c);
        }
        let input = Array3::from_shape_vec((b_len, 1, window_size), flat)?;
        let out = seg_session.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
        let (shape, logits) = out[0].try_extract_tensor::<f32>()?;
        // shape: (B, num_frames, num_classes)
        let nf = shape[1] as usize;
        let nc = shape[2] as usize;
        num_frames = nf;

        for bi in 0..b_len {
            for fi in 0..nf {
                let base = (bi * nf + fi) * nc;
                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for ci in 0..nc {
                    let v = logits[base + ci];
                    if v > best_v {
                        best_v = v;
                        best_c = ci;
                    }
                }
                let row = &mapping[best_c.min(mapping.len() - 1)];
                for &active in row {
                    labels_flat.push(active);
                }
            }
        }
    }

    let total_frames = ((window_size + (num_chunks.saturating_sub(1)) * window_shift) as f64
        / receptive_field_shift as f64) as usize
        + 1;
    let mut spk_sum = vec![0.0f64; total_frames];
    let mut spk_cnt = vec![0.0f64; total_frames];

    for ci in 0..num_chunks {
        let start_f = ((ci * window_shift) as f64 / receptive_field_shift as f64 + 0.5) as usize;
        for fi in 0..num_frames {
            let mut active = 0u8;
            let base = (ci * num_frames + fi) * num_local_speakers;
            for si in 0..num_local_speakers {
                active += labels_flat[base + si];
            }
            if start_f + fi < total_frames {
                spk_sum[start_f + fi] += active as f64;
                spk_cnt[start_f + fi] += 1.0;
            }
        }
    }

    let speakers_per_frame: Vec<u8> = spk_sum
        .iter()
        .zip(spk_cnt.iter())
        .map(|(&s, &c)| ((s / c.max(1e-12)) + 0.5) as u8)
        .collect();

    if speakers_per_frame.iter().copied().max().unwrap_or(0) == 0 {
        return Err(NoSpeech.into());
    }

    let t_seg_run = t_seg0.elapsed();
    let t_emb_load0 = std::time::Instant::now();
    // Extract speaker embeddings via WeSpeaker ResNet34-LM (`voice.onnx`).
    // Run exact-length (batch=1, zero padding) inference in parallel across CPU workers
    // so embeddings are 100% bit-faithful with no padding distortion while saturating all cores.
    on_progress(0.48, "Loading speaker embedding model...");
    let t_emb_load = t_emb_load0.elapsed();
    let t_emb_run0 = std::time::Instant::now();

    let mel_fb = build_mel_filterbank(80, 512, sample_rate as f32, 20.0, 7600.0);
    let mut fft_planner = FftPlanner::<f32>::new();
    let fft = fft_planner.plan_fft_forward(512);

    // Collect all active (chunk, local_speaker) audio segments first.
    let mut work_items: Vec<(usize, usize, Vec<f32>)> = Vec::new();
    for ci in 0..num_chunks {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Speaker Identification was canceled"));
        }
        let sample_offset = ci * window_shift;
        for si in 0..num_local_speakers {
            let mut active_count = 0usize;
            let mut active_mask = vec![false; num_frames];
            for fi in 0..num_frames {
                let base = (ci * num_frames + fi) * num_local_speakers;
                let this_on = labels_flat[base + si] != 0;
                let total_on: u8 = (0..num_local_speakers).map(|k| labels_flat[base + k]).sum();
                if this_on && total_on == 1 {
                    active_mask[fi] = true;
                    active_count += 1;
                }
            }
            if active_count < 10 {
                active_count = 0;
                for fi in 0..num_frames {
                    let base = (ci * num_frames + fi) * num_local_speakers;
                    let on = labels_flat[base + si] != 0;
                    active_mask[fi] = on;
                    if on {
                        active_count += 1;
                    }
                }
            }
            if active_count < 10 {
                continue;
            }

            let mut seg_audio = Vec::new();
            let mut run_start: Option<usize> = None;
            for fi in 0..=num_frames {
                let on = fi < num_frames && active_mask[fi];
                if on && run_start.is_none() {
                    run_start = Some(fi);
                } else if !on {
                    if let Some(st) = run_start.take() {
                        let s0 = ((st as f64 / num_frames as f64) * window_size as f64) as usize
                            + sample_offset;
                        let s1 = ((fi as f64 / num_frames as f64) * window_size as f64) as usize
                            + sample_offset;
                        if s0 < audio_16k.len() {
                            seg_audio.extend_from_slice(&audio_16k[s0..s1.min(audio_16k.len())]);
                        }
                    }
                }
            }

            if seg_audio.len() >= 3200 {
                work_items.push((ci, si, seg_audio));
            }
        }
    }

    let total_items = work_items.len();
    let max_cores = crate::compute::max_threads();
    let n_workers = (max_cores / 2).clamp(1, 8).min(total_items.max(1));
    let threads_per_worker = (max_cores / n_workers).clamp(1, 4);

    let results: Vec<Result<Vec<((usize, usize), Vec<f32>)>>> = std::thread::scope(|s| {
        if work_items.is_empty() {
            return Vec::new();
        }
        let chunk_sz = work_items.len().div_ceil(n_workers);
        let mut handles = Vec::new();
        for slice in work_items.chunks(chunk_sz) {
            let mel_ref = &mel_fb;
            let fft_ref = &fft;
            let emb_path_ref = &emb_path;
            let cancel_ref = &cancel;
            handles.push(s.spawn(move || -> Result<Vec<((usize, usize), Vec<f32>)>> {
                let mut session = create_ort_session(emb_path_ref, threads_per_worker, false)?;
                let mut local = Vec::with_capacity(slice.len());
                for (ci, si, seg_audio) in slice {
                    if cancel_ref.load(Ordering::Relaxed) {
                        return Err(anyhow!("Speaker Identification was canceled"));
                    }
                    let fbank = compute_kaldi_fbank_80(seg_audio, mel_ref, fft_ref);
                    if fbank.nrows() < 10 {
                        continue;
                    }
                    let input_3d = fbank.insert_axis(ndarray::Axis(0)); // (1, T, 80) exact length
                    let out = session.run(ort::inputs![TensorRef::from_array_view(&input_3d)?])?;
                    let (_, emb_slice) = out[0].try_extract_tensor::<f32>()?;
                    let mut emb = emb_slice.to_vec();
                    l2_normalize(&mut emb);
                    local.push(((*ci, *si), emb));
                }
                Ok(local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut chunk_speaker_pairs = Vec::with_capacity(total_items);
    let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(total_items);
    for res in results {
        for (pair, emb) in res? {
            chunk_speaker_pairs.push(pair);
            embeddings.push(emb);
        }
    }

    let cache = DiarizeCache {
        num_chunks,
        num_frames,
        num_local_speakers,
        window_size,
        window_shift,
        receptive_field_size,
        receptive_field_shift,
        sample_rate,
        audio_len: audio_16k.len(),
        has_last_chunk,
        labels_flat,
        speakers_per_frame,
        chunk_speaker_pairs,
        embeddings,
        model: crate::profiles::VOICE_MODEL.into(),
    };

    let t_emb_run = t_emb_run0.elapsed();
    let t_clust0 = std::time::Instant::now();
    on_progress(0.94, "Clustering speakers...");
    let spans = cluster_from_cache(&cache, num_speakers, DEFAULT_VOICE_DISTANCE)?;
    if timing {
        eprintln!(
            "[TIMING] diarize: seg_load={:.3}s seg_run={:.3}s emb_load={:.3}s emb_run={:.3}s (n_emb={}) cluster={:.3}s",
            t_seg_load.as_secs_f64(),
            t_seg_run.as_secs_f64(),
            t_emb_load.as_secs_f64(),
            t_emb_run.as_secs_f64(),
            cache.embeddings.len(),
            t_clust0.elapsed().as_secs_f64(),
        );
    }
    on_progress(1.0, "Voice identification complete");
    Ok((spans, cache))
}

/// Maximum cosine distance for merging voices in automatic mode.
/// Keep fresh transcription and cached regrouping consistent.
pub const DEFAULT_VOICE_DISTANCE: f32 = 0.50;

/// Everything said by one voice. Asking for a single voice needs no embeddings or audio.
pub fn one_voice() -> Vec<SpeakerSpan> {
    vec![SpeakerSpan { start: 0.0, end: f64::INFINITY, speaker: 0 }]
}

/// Instant re-clustering from a cached `DiarizeCache` (used both after diarization and for "Voice Count").
pub fn cluster_from_cache(
    cache: &DiarizeCache,
    num_speakers: usize,
    threshold: f32,
) -> Result<Vec<SpeakerSpan>> {
    if cache.embeddings.is_empty() {
        return Ok(vec![SpeakerSpan {
            start: 0.0,
            end: cache.audio_len as f64 / cache.sample_rate as f64,
            speaker: 0,
        }]);
    }

    let mut cluster_ids = if num_speakers == 1 {
        vec![0usize; cache.embeddings.len()]
    } else {
        agglomerative_cosine_clustering(&cache.embeddings, num_speakers, threshold)
    };

    // A second voice can be brief enough to fail the cluster size filter.
    // Keep it when segmentation independently sees sustained simultaneous speech.
    if num_speakers == 0
        && cluster_ids.iter().all(|&id| id == 0)
        && cache.speakers_per_frame.split(|&n| n < 2).any(|run| {
            run.len() * cache.receptive_field_shift >= cache.sample_rate.div_ceil(2)
        })
    {
        cluster_ids = agglomerative_cosine_clustering(&cache.embeddings, 2, threshold);
    }

    let mut chunk_spk_to_cluster: HashMap<(usize, usize), usize> = HashMap::new();
    let mut max_cluster = 0usize;
    for (&pair, &cid) in cache.chunk_speaker_pairs.iter().zip(cluster_ids.iter()) {
        chunk_spk_to_cluster.insert(pair, cid);
        max_cluster = max_cluster.max(cid);
    }
    let n_global = max_cluster + 1;

    let total_frames = cache.speakers_per_frame.len();
    let mut count = vec![vec![0.0f32; n_global]; total_frames];

    for ci in 0..cache.num_chunks {
        let start_f =
            ((ci * cache.window_shift) as f64 / cache.receptive_field_shift as f64 + 0.5) as usize;
        for fi in 0..cache.num_frames {
            if start_f + fi >= total_frames {
                break;
            }
            let base = (ci * cache.num_frames + fi) * cache.num_local_speakers;
            for si in 0..cache.num_local_speakers {
                if cache.labels_flat[base + si] != 0 {
                    if let Some(&global_id) = chunk_spk_to_cluster.get(&(ci, si)) {
                        count[start_f + fi][global_id] += 1.0;
                    }
                }
            }
        }
    }

    let stop_frame = if cache.has_last_chunk {
        (cache.audio_len / cache.receptive_field_shift).min(total_frames)
    } else {
        total_frames
    };

    let mut final_active = vec![vec![false; stop_frame]; n_global];
    for f in 0..stop_frame {
        let k_active = (cache.speakers_per_frame[f] as usize).min(n_global);
        if k_active == 0 {
            continue;
        }
        let mut order: Vec<usize> = (0..n_global).collect();
        order.sort_by(|&a, &b| {
            count[f][b]
                .partial_cmp(&count[f][a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &spk in order.iter().take(k_active) {
            if count[f][spk] > 0.0 {
                final_active[spk][f] = true;
            }
        }
    }

    let scale = cache.receptive_field_shift as f64 / cache.sample_rate as f64;
    let scale_offset = cache.receptive_field_size as f64 / cache.sample_rate as f64 * 0.5;
    let min_duration_on = 0.18;
    let min_duration_off = 0.32;

    let mut all_spans = Vec::new();
    for (spk, frames) in final_active.iter().enumerate() {
        let mut spk_spans: Vec<SpeakerSpan> = Vec::new();
        let mut active_start: Option<usize> = None;
        for (i, &on) in frames.iter().enumerate() {
            if on && active_start.is_none() {
                active_start = Some(i);
            } else if !on {
                if let Some(st) = active_start.take() {
                    spk_spans.push(SpeakerSpan {
                        start: st as f64 * scale + scale_offset,
                        end: i as f64 * scale + scale_offset,
                        speaker: spk,
                    });
                }
            }
        }
        if let Some(st) = active_start {
            spk_spans.push(SpeakerSpan {
                start: st as f64 * scale + scale_offset,
                end: (frames.len().saturating_sub(1)) as f64 * scale + scale_offset,
                speaker: spk,
            });
        }

        // Merge gaps shorter than min_duration_off
        let mut merged: Vec<SpeakerSpan> = Vec::new();
        for sp in spk_spans {
            if let Some(last) = merged.last_mut() {
                if sp.start - last.end <= min_duration_off {
                    last.end = last.end.max(sp.end);
                    continue;
                }
            }
            merged.push(sp);
        }

        for sp in merged {
            if sp.end - sp.start >= min_duration_on {
                all_spans.push(sp);
            }
        }
    }

    all_spans.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(all_spans)
}

/// Aligns word timestamps with speaker spans using VoiceDesk's proven overlap + uncertainty grouping!
/// Flags overlapping speech or unmapped speaker boundaries as `needs_review = true`.
pub fn group_words_with_speakers(
    words: &[WordTiming],
    source: &str,
    spans: Option<&[SpeakerSpan]>,
    speaker_offset: usize,
) -> Vec<TranscriptRow> {
    let mut rows: Vec<TranscriptRow> = Vec::new();
    let mut j = 0usize;

    for w in words {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        let a = w.start;
        let b = w.end.max(a + 0.03);
        let mut uncertain = false;

        let speaker_key = if let Some(spans) = spans {
            if spans.is_empty() {
                speaker_offset
            } else {
                while j + 1 < spans.len() && spans[j].end < a - 0.55 {
                    j += 1;
                }
                let mut hits: HashMap<usize, f64> = HashMap::new();
                let mut k = j.saturating_sub(1);
                while k < spans.len() {
                    let sp = &spans[k];
                    let ov = b.min(sp.end) - a.max(sp.start);
                    let entry = hits.entry(sp.speaker).or_insert(f64::NEG_INFINITY);
                    if ov > *entry {
                        *entry = ov;
                    }
                    if sp.start > b + 0.55 {
                        break;
                    }
                    k += 1;
                }

                // Overlapping voices often tie. Stay with the person already talking, so the
                // same call is always labeled the same way.
                let current = rows.last().map(|r| r.speaker);
                let rank = |spk: usize| (Some(spk + speaker_offset) == current, std::cmp::Reverse(spk));
                let best = hits.iter().max_by(|x, y| x.1.total_cmp(y.1).then_with(|| rank(*x.0).cmp(&rank(*y.0))));
                let (mut key, best_ov) = match best {
                    Some((&spk, &ov)) => (spk + speaker_offset, ov),
                    None => (speaker_offset, -1.0),
                };

                let overlapping_speakers = hits.values().filter(|&&v| v > 0.025).count();
                uncertain = best_ov < 0.0 || overlapping_speakers > 1;
                if best_ov < 0.0 {
                    if let Some(last) = rows.last() {
                        if (last.end - a).abs() < 0.22 {
                            key = last.speaker;
                        }
                    }
                }
                key
            }
        } else {
            0
        };

        let can_merge = if let Some(last) = rows.last() {
            let ends_sentence = last.text.ends_with(['.', '?', '!', '。', '？', '！']);
            last.speaker == speaker_key
                && a - last.end < 0.85
                && a - last.start < 14.0
                && !(ends_sentence && (a - last.start > 3.0 || a - last.end > 0.28))
        } else {
            false
        };

        if can_merge {
            let last = rows.last_mut().unwrap();
            last.end = last.end.max(b);
            // Words come from text split at its spaces, so ".5", ".NET" and "'em" keep theirs.
            // Only an API that lists punctuation and endings as words of their own needs none.
            if matches!(t, "," | "." | "!" | "?" | ";" | ":" | "'s" | "\u{2019}s") {
                last.text.push_str(t);
            } else {
                push_word(&mut last.text, &w.text);
            }
            last.needs_review = last.needs_review || uncertain;
            last.words.push(w.clone());
        } else {
            rows.push(TranscriptRow {
                start: a,
                end: b,
                text: t.to_string(),
                speaker: speaker_key,
                source: source.to_string(),
                needs_review: uncertain,
                words: vec![w.clone()],
            });
        }
    }

    rows
}

fn powerset_mapping(
    num_classes: usize,
    num_speakers: usize,
    powerset_max_classes: usize,
) -> Vec<Vec<u8>> {
    let mut mapping = vec![vec![0u8; num_speakers]; num_classes];
    let mut k = 1usize;
    for card in 1..=powerset_max_classes {
        if card == 1 {
            for j in 0..num_speakers {
                if k < num_classes {
                    mapping[k][j] = 1;
                    k += 1;
                }
            }
        } else if card == 2 {
            for j in 0..num_speakers {
                for m in (j + 1)..num_speakers {
                    if k < num_classes {
                        mapping[k][j] = 1;
                        mapping[k][m] = 1;
                        k += 1;
                    }
                }
            }
        }
    }
    mapping
}




/// Embeddings a cluster needs before it counts as a voice (pyannote uses 12).
const MIN_VOICE_EMBEDDINGS: usize = 12;

/// Fast Average-Linkage Agglomerative Hierarchical Cosine Clustering.
/// Works cleanly for both fixed `num_clusters > 0` and auto-detect (`num_clusters == 0` using `threshold`).
fn agglomerative_cosine_clustering(
    embeddings: &[Vec<f32>],
    num_clusters: usize,
    threshold: f32,
) -> Vec<usize> {
    let n = embeddings.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || num_clusters == 1 {
        return vec![0; n];
    }

    struct Cluster {
        members: Vec<usize>,
        centroid: Vec<f32>,
    }

    let mut clusters: Vec<Cluster> = embeddings
        .iter()
        .enumerate()
        .map(|(i, e)| Cluster {
            members: vec![i],
            centroid: e.clone(),
        })
        .collect();

    let target_k = if num_clusters > 0 {
        num_clusters.min(n)
    } else {
        1
    };

    // Pre-reduce if very large (>400 chunks) with fast leader pass at high cosine (0.88)
    if clusters.len() > 400 {
        let mut leaders: Vec<Cluster> = Vec::new();
        for c in clusters {
            let mut best_idx = None;
            let mut best_sim = 0.88f32;
            for (li, l) in leaders.iter().enumerate() {
                let sim = dot(&c.centroid, &l.centroid);
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = Some(li);
                }
            }
            if let Some(li) = best_idx {
                let l = &mut leaders[li];
                let old_w = l.members.len() as f32;
                l.members.extend_from_slice(&c.members);
                for (x, y) in l.centroid.iter_mut().zip(c.centroid.iter()) {
                    *x = *x * old_w + *y;
                }
                l2_normalize(&mut l.centroid);
            } else {
                leaders.push(c);
            }
        }
        clusters = leaders;
    }

    // Stray snippets (laughs, noise, crosstalk) sit far from every voice, so a plain
    // merge keeps them apart to the end and folds real voices together instead.
    // Clusters smaller than this are not voices yet: once there are no more real
    // voices than requested, never merge two of them; absorb the small ones instead.
    let min_size = ((n as f32 * 0.1).round() as usize).clamp(1, MIN_VOICE_EMBEDDINGS);

    // Pairwise centroid similarities, computed once and updated only for the merged
    // cluster. Recomputing every pair on every merge took minutes on long calls.
    let c = clusters.len();
    let mut sim = vec![0f32; c * c];
    for i in 0..c {
        for j in (i + 1)..c {
            let s = dot(&clusters[i].centroid, &clusters[j].centroid);
            sim[i * c + j] = s;
            sim[j * c + i] = s;
        }
    }
    let mut alive = vec![true; c];
    let mut is_large: Vec<bool> = clusters.iter().map(|x| x.members.len() >= min_size).collect();
    let mut large = is_large.iter().filter(|&&l| l).count();
    let mut remaining = c;

    while remaining > target_k {
        let keep_voices = num_clusters > 0 && large <= target_k;
        let mut best_pair = None;
        let mut best_sim = f32::NEG_INFINITY;
        for i in 0..c {
            if !alive[i] {
                continue;
            }
            let skip_large = keep_voices && is_large[i];
            let row = &sim[i * c..(i + 1) * c];
            for j in (i + 1)..c {
                if alive[j] && !(skip_large && is_large[j]) && row[j] > best_sim {
                    best_sim = row[j];
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else { break };

        // In auto mode (`num_clusters == 0`), stop merging when cosine distance exceeds `threshold`
        if num_clusters == 0 && 1.0 - best_sim > threshold {
            break;
        }

        let members_j = std::mem::take(&mut clusters[j].members);
        let centroid_j = std::mem::take(&mut clusters[j].centroid);
        let ci = &mut clusters[i];
        let wi = ci.members.len() as f32;
        let wj = members_j.len() as f32;
        for (x, y) in ci.centroid.iter_mut().zip(centroid_j.iter()) {
            *x = *x * wi + *y * wj;
        }
        l2_normalize(&mut ci.centroid);
        ci.members.extend_from_slice(&members_j);

        large -= is_large[i] as usize + is_large[j] as usize;
        is_large[i] = clusters[i].members.len() >= min_size;
        large += is_large[i] as usize;
        is_large[j] = false;
        alive[j] = false;
        remaining -= 1;
        for k in 0..c {
            if alive[k] && k != i {
                let s = dot(&clusters[i].centroid, &clusters[k].centroid);
                sim[i * c + k] = s;
                sim[k * c + i] = s;
            }
        }
    }
    let mut clusters: Vec<Cluster> = clusters
        .into_iter()
        .zip(alive)
        .filter_map(|(cluster, alive)| alive.then_some(cluster))
        .collect();

    // Sort clusters by size descending so Speaker 01 is the most frequent voice
    clusters.sort_by_key(|c| std::cmp::Reverse(c.members.len()));

    // Auto mode can leave isolated snippets beyond the distance threshold.
    // On short clips with no supported voice, retain the original partition.
    // Adjacent windows overlap heavily. A short run of them can all come
    // from one noisy phrase, especially at the edges of a recording.
    let support = min_size.max(5);
    if num_clusters == 0 && clusters[0].members.len() >= support {
        let supported = clusters.partition_point(|c| c.members.len() >= support);
        for stray in clusters.split_off(supported) {
            for member in stray.members {
                let nearest = clusters.iter().enumerate()
                    .max_by(|(_, a), (_, b)| {
                        dot(&embeddings[member], &a.centroid)
                            .total_cmp(&dot(&embeddings[member], &b.centroid))
                    }).unwrap().0;
                clusters[nearest].members.push(member);
            }
        }
        clusters.sort_by_key(|c| std::cmp::Reverse(c.members.len()));
    }

    let mut labels = vec![0usize; n];
    for (cid, c) in clusters.iter().enumerate() {
        for &member in &c.members {
            labels[member] = cid;
        }
    }
    labels
}

#[test]
fn stray_snippets_do_not_take_the_place_of_real_voices() {
    // Three voices that sound somewhat alike, plus two stray snippets unlike anything.
    let mut embeddings = Vec::new();
    for voice in 0..3 {
        for i in 0..30 {
            let mut e = vec![0f32; 8];
            e[voice] = 1.0;
            e[3] = 0.8;
            e[4] = 0.01 * (i % 7) as f32;
            l2_normalize(&mut e);
            embeddings.push(e);
        }
    }
    for dim in [5, 6] {
        let mut e = vec![0f32; 8];
        e[dim] = 1.0;
        embeddings.push(e);
    }
    let auto = agglomerative_cosine_clustering(&embeddings, 0, DEFAULT_VOICE_DISTANCE);
    assert_eq!(auto.iter().max(), Some(&2));
    let labels = agglomerative_cosine_clustering(&embeddings, 3, 0.55);
    let voice_labels: Vec<usize> = (0..3).map(|v| labels[v * 30]).collect();
    for v in 0..3 {
        assert!(labels[v * 30..(v + 1) * 30].iter().all(|&l| l == voice_labels[v]), "{labels:?}");
    }
    assert_ne!(voice_labels[0], voice_labels[1], "{labels:?}");
    assert_ne!(voice_labels[1], voice_labels[2], "{labels:?}");
    assert_ne!(voice_labels[0], voice_labels[2], "{labels:?}");
}

#[test]
fn short_edge_fragments_do_not_split_a_single_speaker() {
    let mut embeddings = vec![vec![1.0, 0.0]; 23];
    embeddings.extend(vec![vec![0.0, 1.0]; 4]);
    let labels = agglomerative_cosine_clustering(&embeddings, 0, DEFAULT_VOICE_DISTANCE);
    assert!(labels.iter().all(|&id| id == 0));
    // Keep distinct speakers when neither has enough data for pruning.
    let short = [vec![1.0, 0.0], vec![0.0, 1.0]];
    let labels = agglomerative_cosine_clustering(&short, 0, DEFAULT_VOICE_DISTANCE);
    assert_ne!(labels[0], labels[1]);
}

#[test]
fn sustained_overlap_keeps_a_brief_second_voice() -> Result<()> {
    let mut cache = DiarizeCache {
        num_chunks: 5, num_frames: 10, num_local_speakers: 2,
        window_size: 100, window_shift: 100, receptive_field_size: 10,
        receptive_field_shift: 10, sample_rate: 100, audio_len: 500,
        has_last_chunk: false, labels_flat: [1, 0].repeat(50),
        speakers_per_frame: vec![1; 50],
        chunk_speaker_pairs: (0..5).map(|i| (i, 0)).collect(),
        embeddings: vec![vec![1.0, 0.0]; 5],
        model: crate::profiles::VOICE_MODEL.into(),
    };
    cache.chunk_speaker_pairs.push((4, 1));
    cache.embeddings.push(vec![0.0, 1.0]);
    cache.labels_flat[80..].fill(1);
    cache.speakers_per_frame[40..].fill(2);
    let count = |cache: &DiarizeCache, requested| -> Result<usize> {
        Ok(cluster_from_cache(cache, requested, DEFAULT_VOICE_DISTANCE)?
            .iter().map(|s| s.speaker).collect::<std::collections::HashSet<_>>().len())
    };
    assert_eq!(count(&cache, 0)?, 2);
    assert_eq!(count(&cache, 1)?, 1);
    cache.speakers_per_frame[41..].fill(1);
    assert_eq!(count(&cache, 0)?, 1);
    Ok(())
}

/// VOICE_CACHE is a saved `*.diarize_cache.json`. Without one, VERBATIM_TEST_WAV is listened to: only
/// a set number of speakers leaves a cache.
#[test]
#[ignore = "requires VOICE_CACHE, or the speaker models and VERBATIM_TEST_WAV"]
fn replay_voice_cache() -> Result<()> {
    let cache: DiarizeCache = match std::env::var("VOICE_CACHE") {
        Ok(file) => serde_json::from_slice(&std::fs::read(file)?)?,
        Err(_) => {
            let audio = crate::audio::decode_wav_to_16k_mono(std::path::Path::new(&std::env::var("VERBATIM_TEST_WAV")?))?;
            diarize_audio(&audio, 2, crate::compute::default_threads(), true, Default::default(), |_, _| {})?.1
        }
    };
    let spans = cluster_from_cache(&cache, 0, DEFAULT_VOICE_DISTANCE)?;
    let voices: std::collections::HashSet<_> = spans.iter().map(|s| s.speaker).collect();
    eprintln!("Detected {} voices", voices.len());
    if let Ok(expected) = std::env::var("EXPECTED_VOICES") {
        assert_eq!(voices.len(), expected.parse::<usize>()?);
    }
    assert!(!voices.is_empty());
    Ok(())
}

#[test]
fn grouping_keeps_the_spaces_between_words() {
    let at = |t: f64, s: &str| WordTiming { start: t, end: t + 0.2, text: s.into(), probability: None };
    let mut bad = vec![];
    for text in ["tell 'em now", "back in the '90s", "just 'cause", "it costs .5 percent", "it is -5 outside", "I use .NET daily"] {
        let words: Vec<_> = text.split(' ').enumerate().map(|(i, w)| at(i as f64 * 0.3, w)).collect();
        let rows = group_words_with_speakers(&words, "audio", None, 0);
        if rows[0].text != text { bad.push((text, rows[0].text.clone())); }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn every_word_is_kept_once_with_a_speaker_who_is_talking() {
    let at = |t: f64, s: &str| WordTiming { start: t, end: t + 0.2, text: s.into(), probability: None };
    let mut seed: u64 = 0xDEAD_BEEF_1234_5677;
    let mut next = move |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    for case in 0..20_000 {
        let mut spans: Vec<SpeakerSpan> = (0..next(8)).map(|_| {
            let s = next(300) as f64 / 10.0;
            SpeakerSpan { start: s, end: s + 0.2 + next(100) as f64 / 10.0, speaker: next(4) }
        }).collect();
        spans.sort_by(|a, b| a.start.total_cmp(&b.start));
        let mut t = 0.0;
        let words: Vec<_> = (0..next(40)).map(|i| { t += next(15) as f64 / 10.0; at(t, &format!("w{i}")) }).collect();
        let rows = group_words_with_speakers(&words, "audio", Some(&spans), 0);
        let got: Vec<_> = rows.iter().flat_map(|r| &r.words).map(|w| w.text.clone()).collect();
        assert_eq!(got, words.iter().map(|w| w.text.clone()).collect::<Vec<_>>(), "case {case}");
        for r in &rows {
            for w in &r.words {
                let talking: Vec<_> = spans.iter().filter(|s| s.start + 1e-6 < w.end && s.end > w.start + 1e-6).map(|s| s.speaker).collect();
                assert!(talking.is_empty() || talking.contains(&r.speaker), "case {case}: {w:?} given to {} but {talking:?} talk; {spans:?}", r.speaker);
            }
        }
    }
}

/// Both voices cover the whole word when they talk over each other. The same call must
/// not be labeled differently each time it is regrouped.
#[test]
fn overlapping_voices_are_labeled_the_same_every_time() {
    let spans = [(0.0, 10.0, 1), (2.0, 6.0, 0)].map(|(start, end, speaker)| SpeakerSpan { start, end, speaker });
    let words: Vec<WordTiming> = (0..20)
        .map(|i| WordTiming { start: i as f64 * 0.4, end: i as f64 * 0.4 + 0.2, text: format!("w{i}"), probability: None })
        .collect();
    let labels = || -> Vec<(usize, String)> {
        group_words_with_speakers(&words, "audio", Some(&spans), 0).into_iter().map(|r| (r.speaker, r.text)).collect()
    };
    let first = labels();
    for _ in 0..40 {
        assert_eq!(labels(), first);
    }
    // The person already talking keeps the words both voices cover.
    assert!(first.iter().all(|(speaker, _)| *speaker == 1), "{first:?}");
}
