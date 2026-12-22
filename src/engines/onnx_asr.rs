use crate::audio::vad::detect_speech_chunks;
use crate::audio::TARGET_SAMPLE_RATE;
use crate::engines::whisper::estimate_word_timings;
use crate::engines::{AsrSegment, TranscriptionConfig, TranscriptionOutput};
use crate::models::create_ort_session;
use crate::features::build_mel_filterbank;
use crate::types::WordTiming;
use anyhow::{anyhow, Result};
use ndarray::{Array1, Array2, Array3, ArrayD, IxDyn};
use crate::compute::Session;
use ort::value::TensorRef;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Moonshine Tiny / Base ONNX inference (variable-length audio encoder-decoder).
pub fn transcribe_moonshine<F>(
    audio_16k: &[f32],
    model_dir: &Path,
    model_name: &str,
    cfg: &TranscriptionConfig,
    cancel: Arc<AtomicBool>,
    on_progress: &mut F,
) -> Result<TranscriptionOutput>
where
    F: FnMut(f32, &str),
{
    on_progress(0.03, &format!("Loading {model_name}..."));
    let threads = cfg.cpu_threads;

    let mut preprocess = create_ort_session(&model_dir.join("preprocess.onnx"), threads, cfg.use_gpu)?;
    let mut encode = create_ort_session(&model_dir.join("encode.int8.onnx"), threads, cfg.use_gpu)?;
    let mut uncached = create_ort_session(&model_dir.join("uncached_decode.int8.onnx"), threads, cfg.use_gpu)?;
    let mut cached = create_ort_session(&model_dir.join("cached_decode.int8.onnx"), threads, cfg.use_gpu)?;

    let vocab_vec = load_vocab_txt(&model_dir.join("tokens.txt"))?;
    let vocab: HashMap<i64, String> = vocab_vec
        .into_iter()
        .enumerate()
        .map(|(i, s)| (i as i64, s))
        .collect();

    on_progress(0.08, "Segmenting speech with VAD...");
    let chunks = detect_speech_chunks(audio_16k, 20.0, 400, 200, cfg);
    let mut segments = Vec::new();

    for (idx, chunk) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }
        let slice = &audio_16k[chunk.start_sample..chunk.end_sample.min(audio_16k.len())];
        if slice.len() < TARGET_SAMPLE_RATE as usize / 8 {
            continue;
        }
        let pct = 0.1 + 0.85 * (idx as f32 / chunks.len().max(1) as f32);
        on_progress(
            pct,
            &format!("Moonshine transcribing {}/{}", idx + 1, chunks.len()),
        );

        let text = run_moonshine_chunk(
            slice,
            &mut preprocess,
            &mut encode,
            &mut uncached,
            &mut cached,
            &vocab,
        )?;
        let text = text.trim().to_string();
        if !text.is_empty() {
            let start = chunk.start_secs();
            let end = chunk.end_secs();
            segments.push(AsrSegment {
                start,
                end,
                words: estimate_word_timings(&text, start, end),
                text,
            });
        }
    }

    on_progress(0.98, "Done");
    Ok(TranscriptionOutput {
        segments,
        detected_language: Some("en".to_string()),
        model_label: model_name.to_string(),
        corrections: Vec::new(),
    })
}

fn run_moonshine_chunk(
    audio: &[f32],
    preprocess: &mut Session,
    encode: &mut Session,
    uncached: &mut Session,
    cached: &mut Session,
    vocab: &HashMap<i64, String>,
) -> Result<String> {
    let audio_arr = Array2::from_shape_vec((1, audio.len()), audio.to_vec())?;
    let pre_out = preprocess.run(ort::inputs![TensorRef::from_array_view(&audio_arr)?])?;
    let (pre_shape, pre_data) = pre_out[0].try_extract_tensor::<f32>()?;
    let pre_dims: Vec<usize> = pre_shape.iter().map(|&d| d as usize).collect();
    let seq_len = *pre_dims.get(1).unwrap_or(&1) as i64;
    let pre_tensor = ArrayD::from_shape_vec(IxDyn(&pre_dims), pre_data.to_vec())?;
    let ctx_len = encode.int_input(1, &[1], &[seq_len])?;

    let enc_out = encode.run(ort::inputs![
        TensorRef::from_array_view(&pre_tensor)?,
        ctx_len
    ])?;
    let (enc_shape, enc_data) = enc_out[0].try_extract_tensor::<f32>()?;
    let enc_dims: Vec<usize> = enc_shape.iter().map(|&d| d as usize).collect();
    let enc_tensor = ArrayD::from_shape_vec(IxDyn(&enc_dims), enc_data.to_vec())?;

    let mut tokens: Vec<i64> = vec![1]; // BOS = 1, EOS = 2
    let max_tokens = ((audio.len() as f64 / TARGET_SAMPLE_RATE as f64) * 6.5).ceil() as usize + 8;

    let mut next_tok;
    let mut cache: Vec<ArrayD<f32>> = Vec::new();
    {
        let init_tok = uncached.int_input(0, &[1, 1], &[1])?;
        let init_seq = uncached.int_input(2, &[1], &[1])?;
        let step_out = uncached.run(ort::inputs![
            init_tok,
            TensorRef::from_array_view(&enc_tensor)?,
            init_seq
        ])?;

        next_tok = argmax_last_logit(&step_out[0])?;
        if next_tok == 2 {
            return Ok(String::new());
        }
        tokens.push(next_tok);

        for i in 1..step_out.len() {
            let (sh, data) = step_out[i].try_extract_tensor::<f32>()?;
            let dims: Vec<usize> = sh.iter().map(|&d| d as usize).collect();
            cache.push(ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec())?);
        }
    }

    for step in 2..max_tokens.min(384) {
        let tok_arr = cached.int_input(0, &[1, 1], &[next_tok])?;
        let seq_arr = cached.int_input(2, &[1], &[step as i64])?;
        let mut next_cache: Vec<ArrayD<f32>> = Vec::with_capacity(cache.len());
        {
            let mut dyn_inputs: Vec<ort::session::SessionInputValue<'_>> =
                Vec::with_capacity(3 + cache.len());
            dyn_inputs.push(tok_arr.into());
            dyn_inputs.push(TensorRef::from_array_view(&enc_tensor)?.into());
            dyn_inputs.push(seq_arr.into());
            for c in &cache {
                dyn_inputs.push(TensorRef::from_array_view(c)?.into());
            }

            let step_out = cached.run(dyn_inputs.as_slice())?;
            next_tok = argmax_last_logit(&step_out[0])?;
            if next_tok == 2 {
                break;
            }
            tokens.push(next_tok);

            for i in 1..step_out.len() {
                let (sh, data) = step_out[i].try_extract_tensor::<f32>()?;
                let dims: Vec<usize> = sh.iter().map(|&d| d as usize).collect();
                next_cache.push(ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec())?);
            }
        }
        cache = next_cache;
    }

    Ok(decode_sentencepiece_tokens(&tokens[1..], vocab))
}

fn argmax_last_logit(val: &ort::value::Value) -> Result<i64> {
    let (shape, data) = val.try_extract_tensor::<f32>()?;
    let vocab_size = *shape.last().ok_or_else(|| anyhow!("Empty logits"))? as usize;
    let start = data.len().saturating_sub(vocab_size);
    let slice = &data[start..];
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    Ok(best_i as i64)
}

fn decode_sentencepiece_tokens(ids: &[i64], vocab: &HashMap<i64, String>) -> String {
    let mut s = String::new();
    for id in ids {
        if let Some(piece) = vocab.get(id) {
            if piece.starts_with('<') && piece.ends_with('>') {
                continue;
            }
            s.push_str(piece);
        }
    }
    s.replace('\u{2581}', " ").trim().to_string()
}

/// NVIDIA Parakeet TDT 0.6B v2 ONNX inference (NeMo 128-mel log-filterbank + FastConformer + TDT decoder).
pub fn transcribe_parakeet<F>(
    audio_16k: &[f32],
    model_dir: &Path,
    model_name: &str,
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
    on_progress(0.03, &format!("Detecting speech chunks for {model_name}..."));
    let chunks = detect_speech_chunks(audio_16k, 30.0, 450, 250, cfg);
    if chunks.is_empty() {
        on_progress(0.98, "Done");
        return Ok(TranscriptionOutput {
            segments: Vec::new(),
            detected_language: Some("en".to_string()),
            model_label: model_name.to_string(),
            corrections: Vec::new(),
        });
    }

    let vocab = load_vocab_txt(&model_dir.join("vocab.txt"))?;
    let blank_id = (vocab.len().saturating_sub(1)) as i32;
    let vocab_size = vocab.len();
    let durations: [usize; 5] = [0, 1, 2, 3, 4];

    let fp16_enc = model_dir.join("encoder-model.fp16.onnx");
    let use_fp16 = cfg.use_gpu && fp16_enc.is_file();
    let enc_path = if use_fp16 {
        fp16_enc
    } else {
        model_dir.join("encoder-model.int8.onnx")
    };
    // Fan out independent VAD chunks across parallel workers (work-stealing).
    // Cap FP16 CUDA sessions to 2 per track (~5.5 GB total across 2 tracks) so VRAM never spills.
    let max_w = if use_fp16 { 2 } else { 4 };
    let n_workers = if chunks.len() >= 2 {
        (crate::compute::max_threads() / 4).clamp(1, max_w).min(chunks.len())
    } else {
        1
    };
    let enc_threads = (cfg.cpu_threads / n_workers).max(1);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let done_count = std::sync::atomic::AtomicUsize::new(0);
    let total_chunks = chunks.len();
    on_progress(
        0.10,
        &format!("Parakeet · {n_workers} parallel workers · 0/{total_chunks}"),
    );

    let enc_path_ref = &enc_path;
    let worker_results: Vec<Result<Vec<(usize, AsrSegment)>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let cancel_w = cancel.clone();
            let chunks_ref = &chunks;
            let vocab_ref = &vocab;
            let next_ref = &next_idx;
            let done_ref = &done_count;
            handles.push(s.spawn(move || -> Result<Vec<(usize, AsrSegment)>> {
                let mut encoder = create_ort_session(
                    enc_path_ref,
                    enc_threads,
                    cfg.use_gpu,
                )?;
                let mut decoder_joint =
                    create_ort_session(&model_dir.join("decoder_joint-model.int8.onnx"), 1, false)?;
                let mut local_segments = Vec::new();
                let frame_step_secs = 0.08; // 8x subsampling * 10ms hop

                loop {
                    if cancel_w.load(Ordering::Relaxed) {
                        return Err(anyhow!("Transcription canceled"));
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= chunks_ref.len() {
                        break;
                    }
                    let chunk = &chunks_ref[idx];
                    let slice = &audio_16k[chunk.start_sample..chunk.end_sample.min(audio_16k.len())];
                    if slice.len() < TARGET_SAMPLE_RATE as usize / 8 {
                        done_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    let feats = compute_nemo_log_mel_128(slice); // (128, T)
                    let t_frames = feats.ncols();
                    if t_frames < 4 {
                        done_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let feat_3d = feats.insert_axis(ndarray::Axis(0)); // (1, 128, T)
                    let len_arr = Array1::from_vec(vec![t_frames as i64]);

                    let enc_out = encoder.run(ort::inputs![
                        "audio_signal" => TensorRef::from_array_view(&feat_3d)?,
                        "length" => TensorRef::from_array_view(&len_arr)?
                    ])?;
                    let (enc_shape, enc_data) = enc_out[0].try_extract_tensor::<f32>()?;
                    let enc_dim = enc_shape[1] as usize;
                    let enc_len = enc_shape[2] as usize;

                    // TDT greedy decoding with 2-layer LSTM state (2, 1, 640)
                    let mut h = Array3::<f32>::zeros((2, 1, 640));
                    let mut c = Array3::<f32>::zeros((2, 1, 640));
                    let mut last_token = blank_id;
                    let mut t = 0usize;
                    let mut symbols_at_t = 0usize;
                    const MAX_SYMBOLS_PER_STEP: usize = 10;
                    let mut emitted: Vec<(usize, i32)> = Vec::new();

                    while t < enc_len {
                        if cancel_w.load(Ordering::Relaxed) {
                            return Err(anyhow!("Transcription canceled"));
                        }
                        let mut enc_frame = vec![0.0f32; enc_dim];
                        for d in 0..enc_dim {
                            enc_frame[d] = enc_data[d * enc_len + t];
                        }
                        let enc_t = Array3::from_shape_vec((1, enc_dim, 1), enc_frame)?;
                        let targets = Array2::from_shape_vec((1, 1), vec![last_token])?;
                        let target_len = Array1::from_vec(vec![1i32]);

                        let out = decoder_joint.run(ort::inputs![
                            "encoder_outputs" => TensorRef::from_array_view(&enc_t)?,
                            "targets" => TensorRef::from_array_view(&targets)?,
                            "target_length" => TensorRef::from_array_view(&target_len)?,
                            "input_states_1" => TensorRef::from_array_view(&h)?,
                            "input_states_2" => TensorRef::from_array_view(&c)?
                        ])?;

                        let (_, logits) = out[0].try_extract_tensor::<f32>()?;
                        let tok_logits = &logits[..vocab_size.min(logits.len())];
                        let dur_logits = if logits.len() >= vocab_size + durations.len() {
                            &logits[vocab_size..vocab_size + durations.len()]
                        } else {
                            &[]
                        };

                        let best_tok = tok_logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|(i, _)| i as i32)
                            .unwrap_or(blank_id);

                        let best_dur_idx = dur_logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                            .map(|(i, _)| i)
                            .unwrap_or(1);
                        let skip = durations.get(best_dur_idx).copied().unwrap_or(1);

                        if best_tok != blank_id {
                            emitted.push((t, best_tok));
                            last_token = best_tok;
                            if let Ok((_, h_new)) = out[2].try_extract_tensor::<f32>() {
                                if h_new.len() == h.len() {
                                    h.as_slice_mut().unwrap().copy_from_slice(h_new);
                                }
                            }
                            if let Ok((_, c_new)) = out[3].try_extract_tensor::<f32>() {
                                if c_new.len() == c.len() {
                                    c.as_slice_mut().unwrap().copy_from_slice(c_new);
                                }
                            }
                            if skip == 0 {
                                symbols_at_t += 1;
                                if symbols_at_t >= MAX_SYMBOLS_PER_STEP {
                                    t += 1;
                                    symbols_at_t = 0;
                                }
                            } else {
                                t += skip;
                                symbols_at_t = 0;
                            }
                        } else {
                            t += skip.max(1);
                            symbols_at_t = 0;
                        }
                    }

                    if !emitted.is_empty() {
                        let offset = chunk.start_secs();
                        let mut words: Vec<WordTiming> = Vec::new();
                        let mut full_text = String::new();
                        for (frame_t, tok_id) in emitted {
                            let piece = vocab_ref.get(tok_id as usize).map(String::as_str).unwrap_or("");
                            let w_start = offset + frame_t as f64 * frame_step_secs;
                            let w_end = w_start + 0.16;
                            if let Some(stripped) = piece.strip_prefix('\u{2581}') {
                                if !full_text.is_empty() {
                                    full_text.push(' ');
                                }
                                full_text.push_str(stripped);
                                words.push(WordTiming {
                                    start: w_start,
                                    end: w_end,
                                    text: stripped.to_string(),
                                    probability: None,
                                });
                            } else {
                                full_text.push_str(piece);
                                if let Some(last) = words.last_mut() {
                                    last.text.push_str(piece);
                                    last.end = w_end;
                                } else {
                                    words.push(WordTiming {
                                        start: w_start,
                                        end: w_end,
                                        text: piece.to_string(),
                                        probability: None,
                                    });
                                }
                            }
                        }
                        let text = full_text.trim().to_string();
                        if !text.is_empty() {
                            local_segments.push((
                                idx,
                                AsrSegment {
                                    start: chunk.start_secs(),
                                    end: chunk.end_secs(),
                                    text,
                                    words,
                                },
                            ));
                        }
                    }

                    done_ref.fetch_add(1, Ordering::Relaxed);
                }
                Ok(local_segments)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut indexed_segments: Vec<(usize, AsrSegment)> = Vec::new();
    for res in worker_results {
        indexed_segments.extend(res?);
    }
    indexed_segments.sort_by_key(|(idx, _)| *idx);
    let segments: Vec<AsrSegment> = indexed_segments.into_iter().map(|(_, s)| s).collect();

    on_progress(0.98, "Done");
    Ok(TranscriptionOutput {
        segments,
        detected_language: Some("en".to_string()),
        model_label: model_name.to_string(),
        corrections: Vec::new(),
    })
}

fn load_vocab_txt(path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)?;
    let mut entries: Vec<(usize, String)> = Vec::new();
    for line in raw.lines() {
        // Parakeet's vocab.txt separates with a space, Moonshine's tokens.txt with a tab.
        if let Some((tok, idx_str)) = line.rsplit_once([' ', '\t']) {
            if let Ok(idx) = idx_str.trim().parse::<usize>() {
                entries.push((idx, tok.to_string()));
            }
        }
    }
    entries.sort_by_key(|(i, _)| *i);
    Ok(entries.into_iter().map(|(_, t)| t).collect())
}

/// Computes NeMo-compatible 128-bin log-mel spectrogram with per-feature normalization, shape (128, T).
fn compute_nemo_log_mel_128(audio: &[f32]) -> Array2<f32> {
    let sr = TARGET_SAMPLE_RATE as f32;
    let n_fft = 512usize;
    let win_len = 400usize; // 25ms
    let hop_len = 160usize; // 10ms
    let n_mels = 128usize;

    // Pre-emphasis 0.97
    let mut pre = Vec::with_capacity(audio.len());
    for i in 0..audio.len() {
        let v = if i == 0 {
            audio[0]
        } else {
            audio[i] - 0.97 * audio[i - 1]
        };
        pre.push(v);
    }

    // Hann window
    let window: Vec<f32> = (0..win_len)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / win_len as f32).cos())
        .collect();

    let mel_fb = build_mel_filterbank(n_mels, n_fft, sr, 0.0, sr * 0.5);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);

    let pad = n_fft / 2;
    let n_frames = if pre.len() + 2 * pad >= win_len {
        (pre.len() + 2 * pad - win_len) / hop_len + 1
    } else {
        0
    };

    let mut out = Array2::<f32>::zeros((n_mels, n_frames));
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let n_bins = n_fft / 2 + 1;

    for frame_i in 0..n_frames {
        let start = frame_i * hop_len;
        for c in buf.iter_mut() {
            *c = Complex::new(0.0, 0.0);
        }
        for j in 0..win_len {
            let idx = start + j;
            let sample = if idx >= pad && idx - pad < pre.len() {
                pre[idx - pad]
            } else {
                0.0
            };
            buf[j] = Complex::new(sample * window[j], 0.0);
        }
        fft.process(&mut buf);

        let mut power = vec![0.0f32; n_bins];
        for k in 0..n_bins {
            power[k] = buf[k].norm_sqr();
        }
        for m in 0..n_mels {
            let mut sum = 0.0f32;
            let row = &mel_fb[m];
            for k in 0..n_bins {
                sum += row[k] * power[k];
            }
            out[(m, frame_i)] = (sum + 1e-5).ln();
        }
    }

    // Per-feature mean/std normalization (NeMo standard)
    if n_frames > 1 {
        for m in 0..n_mels {
            let mean: f32 = (0..n_frames).map(|t| out[(m, t)]).sum::<f32>() / n_frames as f32;
            let var: f32 = (0..n_frames)
                .map(|t| {
                    let d = out[(m, t)] - mean;
                    d * d
                })
                .sum::<f32>()
                / (n_frames - 1) as f32;
            let inv_std = 1.0 / (var.sqrt() + 1e-5);
            for t in 0..n_frames {
                out[(m, t)] = (out[(m, t)] - mean) * inv_std;
            }
        }
    }
    out
}


#[test]
fn vocab_reads_space_and_tab_separated_files() {
    let dir = std::env::temp_dir().join(format!("speech-core-vocab-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, text) in [("space.txt", "<unk> 0\n\u{2581}hi 1\n"), ("tab.txt", "<unk>\t0\n\u{2581}hi\t1\n")] {
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        assert_eq!(load_vocab_txt(&path).unwrap(), ["<unk>", "\u{2581}hi"], "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
