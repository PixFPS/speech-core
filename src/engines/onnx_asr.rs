use crate::audio::vad::{detect_speech_chunks, find_speech, quietest, Spare, SpeechChunk, SPEAKS, WINDOW};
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

#[path = "parakeet_on_card.rs"]
pub(super) mod parakeet_on_card;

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

    // Each word is one short run of a small model. A graphics card takes longer to start one than
    // the processor needs for it: 4 times as long per minute on DirectML, 3 times on CUDA.
    let mut preprocess = create_ort_session(&model_dir.join("preprocess.onnx"), threads, false)?;
    let mut encode = create_ort_session(&model_dir.join("encode.int8.onnx"), threads, false)?;
    let mut uncached = create_ort_session(&model_dir.join("uncached_decode.int8.onnx"), threads, false)?;
    let mut cached = create_ort_session(&model_dir.join("cached_decode.int8.onnx"), threads, false)?;

    let vocab_vec = load_vocab_txt(&model_dir.join("tokens.txt"))?;
    let vocab: HashMap<i64, String> = vocab_vec
        .into_iter()
        .enumerate()
        .map(|(i, s)| (i as i64, s))
        .collect();

    on_progress(0.08, "Finding speech...");
    let chunks = detect_speech_chunks(audio_16k, 20.0, 400, 200);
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

/// The features of 30 seconds, the longest chunk.
const PADDED_FRAMES: usize = 3001;

/// The encoder to use, and whether it is the fp16 one, which is what the app downloads. It
/// runs on the processor too. Someone who added the smaller int8 one gets that there.
fn parakeet_encoder(model_dir: &Path, use_gpu: bool) -> (std::path::PathBuf, bool) {
    let (fp16, int8) = (model_dir.join("encoder-model.fp16.onnx"), model_dir.join("encoder-model.int8.onnx"));
    if fp16.is_file() && (use_gpu || !int8.is_file()) { (fp16, true) } else { (int8, false) }
}

/// Runs the encoder on the features (128, T) of one chunk.
fn encode(encoder: &mut Session, mut feats: Array2<f32>) -> Result<Vec<ort::value::DynValue>> {
    let frames = feats.ncols();
    // DirectML prepares the whole model again for each new length, which takes seconds.
    if encoder.backend() == "DirectML" && frames < PADDED_FRAMES {
        let mut padded = Array2::zeros((feats.nrows(), PADDED_FRAMES));
        padded.slice_mut(ndarray::s![.., ..frames]).assign(&feats);
        feats = padded;
    }
    let feats = feats.insert_axis(ndarray::Axis(0)); // (1, 128, T)
    let frames = Array1::from_vec(vec![frames as i64]);
    encoder.run(ort::inputs![
        "audio_signal" => TensorRef::from_array_view(&feats)?,
        "length" => TensorRef::from_array_view(&frames)?
    ])
}

/// Gets the graphics card ready on a thread of its own. Nothing comes if the card can't do it,
/// and nobody has to wait: opening a model can't be stopped halfway.
fn ready_encoder(path: &Path, threads: usize, sample: Vec<f32>) -> std::sync::Mutex<std::sync::mpsc::Receiver<parakeet_on_card::Encoder>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let path = path.to_path_buf();
    std::thread::spawn(move || {
        let ready = Session::without_zero_sizes(&path, threads, true).and_then(|mut encoder| {
            // The first run takes as long as opening it.
            encode(&mut encoder, compute_nemo_log_mel_128(&sample))?;
            Ok(encoder)
        });
        match ready {
            Ok(encoder) if encoder.uses_gpu() => { let _ = tx.send(parakeet_on_card::Encoder::with_one_size(encoder, PADDED_FRAMES)); }
            Ok(_) => {}
            Err(e) => tracing::warn!("The graphics card did not get ready: {e:#}"),
        }
    });
    std::sync::Mutex::new(rx)
}

/// One chunk while its words are looked for.
struct Listening {
    /// Its place among the chunks that were asked for.
    row: usize,
    t: usize,
    symbols_at_t: usize,
    last_token: i32,
    /// Of the 2-layer LSTM, one layer after the other.
    h: Vec<f32>,
    c: Vec<f32>,
}

/// TDT greedy decoding. `steps` is how much the encoder made of each chunk, and `frame` writes its
/// output at a step of a chunk. Returns each chunk's tokens with the step they were heard at.
///
/// Every step reads all 10 MB of the model. For one chunk per thread that is more than the memory
/// can deliver, and ten threads are hardly faster than two. Chunks that go together share it.
fn decode_tdt(
    decoder_joint: &mut Session,
    steps: &[usize],
    enc_dim: usize,
    frame: impl Fn(usize, usize, &mut [f32]),
    vocab_size: usize,
    cancel: &AtomicBool,
) -> Result<Vec<Tokens>> {
    const MAX_SYMBOLS_PER_STEP: usize = 10;
    const DURATIONS: usize = 5; // 0 to 4 steps
    const HIDDEN: usize = 640;
    let blank_id = vocab_size.saturating_sub(1) as i32;
    let best = |scores: &[f32]| {
        scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
    };
    let mut emitted: Vec<Tokens> = vec![Vec::new(); steps.len()];
    let zeros = || vec![0.0f32; 2 * HIDDEN];
    let mut active: Vec<Listening> = (0..steps.len())
        .filter(|&row| steps[row] > 0)
        .map(|row| Listening { row, t: 0, symbols_at_t: 0, last_token: blank_id, h: zeros(), c: zeros() })
        .collect();

    while !active.is_empty() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }
        let n = active.len();
        let mut enc_t = Array3::<f32>::zeros((n, enc_dim, 1));
        let mut h = Array3::<f32>::zeros((2, n, HIDDEN));
        let mut c = Array3::<f32>::zeros((2, n, HIDDEN));
        for (i, chunk) in active.iter().enumerate() {
            frame(chunk.row, chunk.t, &mut enc_t.as_slice_mut().unwrap()[i * enc_dim..][..enc_dim]);
            for (all, own) in [(&mut h, &chunk.h), (&mut c, &chunk.c)] {
                for (layer, own) in own.chunks_exact(HIDDEN).enumerate() {
                    all.as_slice_mut().unwrap()[(layer * n + i) * HIDDEN..][..HIDDEN].copy_from_slice(own);
                }
            }
        }
        let targets = Array2::from_shape_vec((n, 1), active.iter().map(|chunk| chunk.last_token).collect())?;
        let target_len = Array1::from_vec(vec![1i32; n]);

        let out = decoder_joint.run(ort::inputs![
            "encoder_outputs" => TensorRef::from_array_view(&enc_t)?,
            "targets" => TensorRef::from_array_view(&targets)?,
            "target_length" => TensorRef::from_array_view(&target_len)?,
            "input_states_1" => TensorRef::from_array_view(&h)?,
            "input_states_2" => TensorRef::from_array_view(&c)?
        ])?;
        let (_, logits) = out[0].try_extract_tensor::<f32>()?;
        let (_, new_h) = out[2].try_extract_tensor::<f32>()?;
        let (_, new_c) = out[3].try_extract_tensor::<f32>()?;
        if logits.len() < n * vocab_size || new_h.len() != h.len() || new_c.len() != c.len() {
            return Err(anyhow!("Unexpected results of the model's decoder"));
        }

        for ((i, chunk), logits) in active.iter_mut().enumerate().zip(logits.chunks_exact(logits.len() / n)) {
            let best_tok = best(&logits[..vocab_size]).map_or(blank_id, |i| i as i32);
            let skip = logits.get(vocab_size..vocab_size + DURATIONS).and_then(best).unwrap_or(1);
            if best_tok == blank_id {
                chunk.t += skip.max(1);
                chunk.symbols_at_t = 0;
                continue;
            }
            emitted[chunk.row].push((chunk.t, best_tok));
            chunk.last_token = best_tok;
            for (new, own) in [(new_h, &mut chunk.h), (new_c, &mut chunk.c)] {
                for (layer, own) in own.chunks_exact_mut(HIDDEN).enumerate() {
                    own.copy_from_slice(&new[(layer * n + i) * HIDDEN..][..HIDDEN]);
                }
            }
            chunk.symbols_at_t = if skip == 0 { chunk.symbols_at_t + 1 } else { 0 };
            chunk.t += skip;
            if chunk.symbols_at_t >= MAX_SYMBOLS_PER_STEP {
                chunk.t += 1;
                chunk.symbols_at_t = 0;
            }
        }
        active.retain(|chunk| chunk.t < steps[chunk.row]);
    }
    Ok(emitted)
}

/// One step of the encoder, 80 ms.
const STEP: usize = TARGET_SAMPLE_RATE as usize * 8 / 100;

/// What was heard: tokens, each with the step it was heard at.
type Tokens = Vec<(usize, i32)>;

/// Something to listen to: a chunk, or a part of one in which the model heard nothing.
#[derive(Debug, Clone, Copy)]
struct Piece {
    /// Which chunk.
    chunk: usize,
    sound: SpeechChunk,
    /// How often this part of the chunk was listened to before.
    before: usize,
}

/// The longest part that is listened to again. If hardly anything would be left of it, that goes along.
const LONGEST_PART: usize = 7 * TARGET_SAMPLE_RATE as usize;
/// There is no room for a word in less.
const SHORTEST: usize = TARGET_SAMPLE_RATE as usize / 8;
/// How often something can be listened to again.
const ROUNDS: usize = 3;

/// What it takes to find the parts that are to be listened to again.
#[derive(Clone, Copy)]
struct Search<'a> {
    audio: &'a [f32],
    /// What speech detection found.
    probs: &'a [f32],
    vocab: &'a [String],
    /// How often something can be listened to again.
    rounds: usize,
}

/// Where the model heard nothing although someone speaks there. After another person takes over, the encoder sometimes finds no speech
/// at all until the chunk ends, although it understands the same words on their own. These parts
/// are to be listened to again, each so short that hardly any holds more than two people. What stays
/// silent even then is cut in two, up to twice.
fn unheard(search: &Search, piece: &Piece, emitted: &[(usize, i32)]) -> Vec<Piece> {
    let &Search { audio, probs, vocab, rounds } = search;
    const SECOND: usize = TARGET_SAMPLE_RATE as usize;
    let sound = &piece.sound;
    let end = sound.end_sample.min(audio.len());
    let length = end.saturating_sub(sound.start_sample);
    // Shorter ones are mostly an "um" or a word said twice, which the model leaves out on purpose.
    let (least, longest) = match piece.before {
        0 => (SECOND / WINDOW, LONGEST_PART),
        n if n < rounds => (SECOND * 3 / 2 / WINDOW, (length * 6 / 10).min(4 * SECOND)),
        _ => return Vec::new(),
    };
    let speech = |from: usize, to: usize| (from.div_ceil(WINDOW)..to / WINDOW).filter(|&i| probs.get(i).is_none_or(|&p| p >= SPEAKS)).count();
    let mut parts = Vec::new();
    let mut from = 0;
    // The encoder can add up to two steps at the end. A word in them belongs to the last real one.
    let last = (length / STEP).saturating_sub(1);
    let ends = emitted.iter().map(|&(step, _)| (step, sound.start_sample + step.min(last) * STEP)).chain([(0, end)]);
    for (i, (next, end)) in ends.enumerate() {
        let mut start_sample = sound.start_sample + from * STEP;
        if speech(start_sample, end) >= least && !goes_on(vocab, &emitted[i..]) {
            // Nearly the same again would bring nothing new.
            let longest = if end - start_sample > length * 9 / 10 { longest.min(length * 6 / 10) } else { longest };
            while start_sample < end {
                let mut end_sample = end;
                if end - start_sample > longest + SHORTEST {
                    let cut = quietest(audio, start_sample + longest / 2, start_sample + longest);
                    end_sample = start_sample + (cut - start_sample) / STEP * STEP;
                }
                if speech(start_sample, end_sample) > 0 {
                    parts.push(Piece { chunk: piece.chunk, sound: SpeechChunk { start_sample, end_sample }, before: piece.before + 1 });
                }
                start_sample = end_sample;
            }
        }
        // As long as the end of a word is taken to last.
        from = next + 2;
    }
    parts
}

fn text_of(vocab: &[String], token: i32) -> &str {
    vocab.get(token as usize).map_or("", String::as_str)
}

fn begins_word(vocab: &[String], token: i32) -> bool {
    text_of(vocab, token).starts_with('\u{2581}')
}

fn is_mark(vocab: &[String], token: i32) -> bool {
    matches!(text_of(vocab, token), "." | "," | "?" | "!" | ";" | ":")
}

/// Whether the word before these tokens is not over yet, as in a number that is said slowly. Other
/// words in the middle would break it.
fn goes_on(vocab: &[String], next: &[(usize, i32)]) -> bool {
    next.iter().find(|&&(_, token)| !is_mark(vocab, token)).is_some_and(|&(_, token)| !begins_word(vocab, token))
}

/// How many parts of each chunk were listened to again. Music with a voice in it can be speech to one
/// model and nothing to the other, and DirectML takes as long for a part as for a whole chunk.
#[derive(Default)]
struct Allowance(HashMap<usize, usize>);

impl Allowance {
    /// Nine were the most that speech needed.
    const MOST: usize = 12;

    fn allows(&mut self, part: &Piece) -> bool {
        let count = self.0.entry(part.chunk).or_default();
        *count += 1;
        *count <= Self::MOST
    }
}
/// Puts what was heard in the parts of a chunk between the other words.
fn put_together(emitted: Tokens, vocab: &[String], chunk: &SpeechChunk, mut parts: Vec<(Piece, Tokens)>) -> Tokens {
    parts.sort_by_key(|(part, _)| (part.before, part.sound.start_sample));
    // Each token with the number of the time it was heard.
    let mut all: Vec<(usize, (usize, i32))> = emitted.into_iter().map(|token| (0, token)).collect();
    for (n, (part, found)) in (1..).zip(parts) {
        let part = part.sound;
        let first = (part.start_sample - chunk.start_sample) / STEP;
        // The encoder can add a step at the end, which would be the first one of the next part and mix
        // up the words there.
        let last = ((part.end_sample - chunk.start_sample).div_ceil(STEP)).saturating_sub(1).max(first);
        let at = all.partition_point(|&(_, (step, _))| step < first);
        // The end of a word that began before the part does not belong to the last one.
        let words = found.iter().position(|&(_, token)| begins_word(vocab, token)).unwrap_or(found.len());
        all.splice(at..at, found.into_iter().skip(words).map(|(step, token)| (n, ((first + step).min(last), token))));
    }
    // The full stop of the sentence before a part now comes after the one of the part.
    let is_double = |i: usize| all.get(i + 1).is_some_and(|next| next.0 != all[i].0 && [all[i], *next].iter().all(|&(_, (_, token))| is_mark(vocab, token)));
    (0..all.len()).filter(|&i| !is_double(i)).map(|i| all[i].1).collect()
}

/// Listens to a chunk, and again to the parts in which nothing was heard.
fn listen_until_heard(search: &Search, chunk: &SpeechChunk, mut listen: impl FnMut(&SpeechChunk) -> Result<Tokens>) -> Result<Tokens> {
    let emitted = listen(chunk)?;
    let (mut allowance, mut parts) = (Allowance::default(), Vec::new());
    let mut again = std::collections::VecDeque::from(unheard(search, &Piece { chunk: 0, sound: *chunk, before: 0 }, &emitted));
    while let Some(part) = again.pop_front() {
        if allowance.allows(&part) {
            let found = listen(&part.sound)?;
            again.extend(unheard(search, &part, &found));
            parts.push((part, found));
        }
    }
    Ok(put_together(emitted, search.vocab, chunk, parts))
}
/// The words of one chunk, unless nothing was said.
fn to_segment(emitted: Tokens, vocab: &[String], chunk: &SpeechChunk) -> Option<AsrSegment> {
    const STEP_SECS: f64 = STEP as f64 / TARGET_SAMPLE_RATE as f64;
    let offset = chunk.start_secs();
    let mut words: Vec<WordTiming> = Vec::new();
    let mut full_text = String::new();
    for (step, tok_id) in emitted {
        let piece = vocab.get(tok_id as usize).map(String::as_str).unwrap_or("");
        // The encoder can add up to two steps at the end.
        let start = (offset + step as f64 * STEP_SECS).min(chunk.end_secs());
        let end = (start + 0.16).min(chunk.end_secs());
        let begins_word = piece.strip_prefix('\u{2581}');
        if begins_word.is_some() && !full_text.is_empty() {
            full_text.push(' ');
        }
        let text = begins_word.unwrap_or(piece);
        full_text.push_str(text);
        match words.last_mut() {
            Some(last) if begins_word.is_none() => {
                last.text.push_str(text);
                last.end = end;
            }
            _ => words.push(WordTiming { start, end, text: text.to_string(), probability: None }),
        }
    }
    let text = full_text.trim().to_string();
    (!text.is_empty()).then(|| AsrSegment { start: chunk.start_secs(), end: chunk.end_secs(), text, words })
}

/// How much speech an encoder on the processor hears in the time that opening it completely takes
/// longer. Measured with 10 threads: 1.25 s, and 7.4 ms for each second.
const SHORT_JOB: usize = 150 * TARGET_SAMPLE_RATE as usize;

/// An encoder on the processor for two threads. The first one that needs it opens it, or waits for it.
struct SharedEncoder {
    open: Option<Session>,
    opening: Option<std::thread::JoinHandle<Result<Session>>>,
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
    let started = std::time::Instant::now();
    on_progress(0.03, &format!("Detecting speech chunks for {model_name}..."));
    let (enc_path, use_fp16) = parakeet_encoder(model_dir, cfg.use_gpu);
    // The card can get ready while speech is looked for. In so long a recording there is nearly always
    // enough of it.
    let prepared = parakeet_on_card::get(&enc_path, cfg, false);
    let is_long = audio_16k.len() > 600 * TARGET_SAMPLE_RATE as usize;
    let ahead = if prepared.is_none() && is_long { parakeet_on_card::get(&enc_path, cfg, true) } else { None };
    let small = parakeet_on_card::small_models(&enc_path);
    // Cap FP16 CUDA sessions to 2 per track (~5.5 GB total across 2 tracks) so VRAM never spills.
    let max_w = (crate::compute::max_threads() / 4).clamp(1, if use_fp16 { 2 } else { 4 });
    // The processor can get ready meanwhile just as well.
    let alone = is_long && prepared.is_none() && ahead.is_none() && crate::compute::expected_backend(&enc_path, cfg.use_gpu) == "CPU";
    let mut opening: Vec<_> = (0..if alone { max_w } else { 0 })
        .map(|_| {
            let (path, threads) = (enc_path.clone(), (cfg.cpu_threads / max_w).max(1));
            std::thread::spawn(move || Session::without_zero_sizes(&path, threads, false))
        })
        .collect();
    let (chunks, probs) = find_speech(audio_16k, 30.0, 450, 250, &small.vad);
    if cancel.load(Ordering::Relaxed) {
        return Err(anyhow!("Transcription canceled"));
    }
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
    let vocab_size = vocab.len();
    // The live preview hears the same seconds again and again, so it has no time for the hard cases.
    let is_preview = !cfg.use_vad && !cfg.word_timestamps && audio_16k.len() <= 30 * TARGET_SAMPLE_RATE as usize;
    let search = Search { audio: audio_16k, probs: &probs, vocab: &vocab, rounds: if is_preview { 1 } else { ROUNDS } };

    let heard = started.elapsed();
    // With less than about 3 minutes of speech, the processor alone is done sooner than a card that
    // nobody got ready. The live preview comes here every few seconds.
    let long = chunks.len() > 6;
    let card = if long { prepared.or(ahead).or_else(|| parakeet_on_card::get(&enc_path, cfg, true)) } else { drop(ahead); prepared };
    let feats = card.as_ref().filter(|_| long).map(|card| card.meanwhile(audio_16k, &chunks)).unwrap_or_default();
    let patience = std::time::Duration::from_secs(if long { 15 } else { 5 });
    let (encoder, is_late) = match &card {
        Some(card) => card.wait(patience, &cancel)?,
        None => (None, false),
    };
    if let Some(encoder) = encoder {
        if std::env::var_os("SPEECH_TIMING").is_some() {
            eprintln!("[TIMING] parakeet: speech found after {:.2}s, encoder ready after {:.2}s", heard.as_secs_f64(), started.elapsed().as_secs_f64());
        }
        let segments = parakeet_on_card::transcribe(&search, &chunks, &encoder, &small.decoders, &feats, model_dir, &cancel, on_progress)?;
        on_progress(0.98, "Done");
        return Ok(TranscriptionOutput { segments, detected_language: Some("en".to_string()), model_label: model_name.to_string(), corrections: Vec::new() });
    }
    // Fan out independent VAD chunks across parallel workers (work-stealing).
    // A graphics card needs from a second up to a minute until it is ready, depending on what the
    // driver still has from last time. The processor begins right away and the card takes over.
    let late = card.as_ref().filter(|_| long && is_late);
    let on_card = long && late.is_none() && crate::compute::expected_backend(&enc_path, cfg.use_gpu) != "CPU";
    let n_workers = if on_card || late.is_some() {
        1
    } else if chunks.len() >= 2 {
        max_w.min(chunks.len())
    } else {
        1
    };
    let enc_threads = (cfg.cpu_threads / n_workers).max(1);
    // Also when a card takes over soon.
    let speech: usize = chunks.iter().map(|c| c.end_sample - c.start_sample).sum();
    let is_short = use_fp16 && (on_card || late.is_some() || speech / n_workers < SHORT_JOB);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    // Chunks the processor is done with, and how many the card is, as the bits of a fraction.
    let (done_count, done_on_card) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicU32::new(0));
    let total_chunks = chunks.len();
    on_progress(
        0.10,
        &format!("Parakeet · {} parallel workers · 0/{total_chunks}", n_workers + usize::from(on_card || late.is_some())),
    );

    let ready = on_card.then(|| {
        let longest = chunks.iter().max_by_key(|c| c.end_sample.saturating_sub(c.start_sample)).expect("there are some");
        ready_encoder(&enc_path, cfg.cpu_threads, audio_16k[longest.start_sample..longest.end_sample.min(audio_16k.len())].to_vec())
    });
    let card_works = AtomicBool::new(false);
    // Two threads for each encoder, so that it does not wait while one of them looks for words. With a
    // card on its way that would only be more to finish.
    let encoders: Vec<_> = (0..n_workers).map(|_| std::sync::Mutex::new(SharedEncoder { open: None, opening: opening.pop() })).collect();
    let n_threads = if on_card || late.is_some() { n_workers } else { (2 * n_workers).min(chunks.len()) };
    let work = |encoder: &std::sync::Mutex<SharedEncoder>| -> Result<Vec<(usize, AsrSegment)>> {
        let mut decoder_joint =
            create_ort_session(&model_dir.join("decoder_joint-model.int8.onnx"), 1, false)?;
        let mut local_segments = Vec::new();
        let mut listen = |chunk: &SpeechChunk| -> Result<Tokens> {
            let slice = &audio_16k[chunk.start_sample..chunk.end_sample.min(audio_16k.len())];
            if slice.len() < SHORTEST {
                return Ok(Vec::new());
            }
            let feats = compute_nemo_log_mel_128(slice);
            let enc_out = {
                let mut encoder = encoder.lock().unwrap_or_else(|e| e.into_inner());
                if encoder.open.is_none() {
                    encoder.open = Some(match encoder.opening.take() {
                        Some(opening) => opening.join().map_err(|_| anyhow!("Opening the encoder failed"))?,
                        None if is_short => Session::soon_open(&enc_path, enc_threads),
                        None => Session::without_zero_sizes(&enc_path, enc_threads, false),
                    }?);
                }
                encode(encoder.open.as_mut().expect("opened above"), feats)?
            };
            let (enc_shape, enc_data) = enc_out[0].try_extract_tensor::<f32>()?;
            let enc_dim = enc_shape[1] as usize;
            let enc_width = enc_shape[2] as usize;
            // Without what was heard in the padding.
            let enc_len = enc_out[1].try_extract_tensor::<i64>()?.1.first().map_or(enc_width, |&n| (n as usize).min(enc_width));

            let frame = |_, t: usize, out: &mut [f32]| out.iter_mut().enumerate().for_each(|(d, v)| *v = enc_data[d * enc_width + t]);
            Ok(decode_tdt(&mut decoder_joint, &[enc_len], enc_dim, frame, vocab_size, &cancel)?.remove(0))
        };

        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("Transcription canceled"));
            }
            if card_works.load(Ordering::Relaxed) {
                break;
            }
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= chunks.len() {
                break;
            }
            let chunk = &chunks[idx];
            let emitted = listen_until_heard(&search, chunk, &mut listen)?;
            if let Some(segment) = to_segment(emitted, &vocab, chunk) {
                local_segments.push((idx, segment));
            }

            done_count.fetch_add(1, Ordering::Relaxed);
        }
        Ok(local_segments)
    };
    let (working, all_ended) = std::sync::mpsc::channel::<()>();
    let worker_results: Vec<Result<Vec<(usize, AsrSegment)>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads + 1);
        for n in 0..n_threads {
            let (working, work, encoder) = (working.clone(), &work, &encoders[n % n_workers]);
            handles.push(s.spawn(move || {
                let _working = working;
                work(encoder)
            }));
        }
        // The card, and whether it may still come.
        let arrives = || -> Result<(Option<Arc<parakeet_on_card::Encoder>>, bool)> {
            use std::sync::mpsc::RecvTimeoutError::{Disconnected, Timeout};
            let soon = std::time::Duration::from_millis(20);
            match (&ready, late) {
                (Some(ready), _) => Ok(match ready.lock().unwrap().recv_timeout(soon) {
                    Ok(encoder) => (Some(Arc::new(encoder)), false),
                    Err(Timeout) => (None, true),
                    Err(Disconnected) => (None, false),
                }),
                (None, Some(late)) => {
                    let found = late.wait(std::time::Duration::ZERO, &cancel)?;
                    if found.0.is_none() {
                        std::thread::sleep(soon);
                    }
                    Ok(found)
                }
                (None, None) => Ok((None, false)),
            }
        };
        let (next_idx, card_works, done_on_card, chunks, search, small, cancel) = (&next_idx, &card_works, &done_on_card, &chunks, &search, &small, &cancel);
        handles.push(s.spawn(move || {
            let _working = working;
            // Not longer than the processor needs for everything.
            while next_idx.load(Ordering::Relaxed) < total_chunks && !cancel.load(Ordering::Relaxed) {
                match arrives()? {
                    (Some(encoder), _) => {
                        card_works.store(true, Ordering::Relaxed);
                        // The processor finishes what it has begun, and the card does the rest meanwhile.
                        let first = next_idx.swap(total_chunks, Ordering::Relaxed).min(total_chunks);
                        tracing::info!("The graphics card takes over at chunk {first} of {total_chunks}");
                        let rest = &chunks[first..];
                        let mut tell = |share: f32, _: &str| done_on_card.store(((share - 0.10) / 0.88 * rest.len() as f32).to_bits(), Ordering::Relaxed);
                        let rest = parakeet_on_card::transcribe(search, rest, &encoder, &small.decoders, &HashMap::new(), model_dir, cancel, &mut tell)?;
                        return Ok(rest.into_iter().enumerate().map(|(n, segment)| (first + n, segment)).collect());
                    }
                    (None, true) => {}
                    (None, false) => break,
                }
            }
            Ok(Vec::new())
        }));
        while all_ended.recv_timeout(std::time::Duration::from_millis(100)) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
            let done = done_count.load(Ordering::Relaxed) as f32 + f32::from_bits(done_on_card.load(Ordering::Relaxed));
            on_progress(0.10 + 0.88 * done / total_chunks as f32, &format!("Transcribing chunk {}/{total_chunks}", done as usize));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut indexed_segments: Vec<(usize, AsrSegment)> = Vec::new();
    for res in worker_results {
        indexed_segments.extend(res?);
    }
    indexed_segments.sort_by_key(|(idx, _)| *idx);
    let segments = indexed_segments.into_iter().map(|(_, s)| s).collect();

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

/// How many frames `compute_nemo_log_mel_128` makes of that many samples.
fn mel_frames(samples: usize) -> usize {
    (samples + 512 - 400) / 160 + 1
}

/// Computes NeMo-compatible 128-bin log-mel spectrogram with per-feature normalization, shape (128, T).
fn compute_nemo_log_mel_128(audio: &[f32]) -> Array2<f32> {
    log_mel_on_threads(audio, 1)
}

/// The same on several threads.
fn log_mel_on_threads(audio: &[f32], threads: usize) -> Array2<f32> {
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
    // Each filter only covers a few bins. Adding the zeros of the others changes nothing.
    let covered: Vec<_> = mel_fb.iter().map(|row| {
        let start = row.iter().position(|&v| v > 0.0).unwrap_or(0);
        start..row.iter().rposition(|&v| v > 0.0).map_or(start, |i| i + 1)
    }).collect();
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);

    let pad = n_fft / 2;
    let n_frames = mel_frames(pre.len());

    let mut out = Array2::<f32>::zeros((n_mels, n_frames));
    let n_bins = n_fft / 2 + 1;

    let some_frames = |first: usize, mut out: ndarray::ArrayViewMut2<f32>| {
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        for i in 0..out.ncols() {
            let start = (first + i) * hop_len;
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
                for k in covered[m].clone() {
                    sum += row[k] * power[k];
                }
                out[(m, i)] = (sum + 1e-5).ln();
            }
        }
    };
    if threads <= 1 {
        some_frames(0, out.view_mut());
    } else {
        let each = n_frames.div_ceil(threads);
        std::thread::scope(|s| {
            for (n, part) in out.axis_chunks_iter_mut(ndarray::Axis(1), each).enumerate() {
                let some_frames = &some_frames;
                s.spawn(move || some_frames(n * each, part));
            }
        });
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
fn features_are_the_same_on_any_number_of_threads() {
    let audio: Vec<f32> = (0..50_000).map(|i| (i as f32 * 0.03).sin() * (i as f32 * 0.0007).cos()).collect();
    for samples in [0, 100, 16_000, 50_000] {
        let one = compute_nemo_log_mel_128(&audio[..samples]);
        assert_eq!(one.ncols(), mel_frames(samples));
        assert!([2, 5, 500].iter().all(|&n| log_mel_on_threads(&audio[..samples], n) == one), "{samples}");
    }
}

#[cfg(test)]
fn vocab(pieces: &[&str]) -> Vec<String> {
    pieces.iter().map(|p| p.replace('_', "\u{2581}")).collect()
}

#[test]
fn only_unheard_speech_is_listened_to_again() {
    let sr = TARGET_SAMPLE_RATE as usize;
    let audio = vec![0.0; 60 * sr];
    let chunk = Piece { chunk: 3, sound: SpeechChunk { start_sample: 10 * sr, end_sample: 34 * sr }, before: 0 };
    let speech = vec![0.9; audio.len().div_ceil(WINDOW)];
    let vocab = vocab(&["_a", "_b"]);
    let tokens = |steps: &[usize]| steps.iter().map(|&s| (s, 1)).collect::<Vec<_>>();
    let search = Search { audio: &audio, probs: &speech, vocab: &vocab, rounds: ROUNDS };
    let parts = |steps: &[usize]| unheard(&search, &chunk, &tokens(steps));
    let every: Vec<usize> = (0..300).step_by(12).collect();
    assert!(parts(&every).is_empty(), "too short for a lost sentence");
    // Nothing at all, nothing at the start, in the middle, or until the end.
    for (heard, from, to) in [(0..0, 0, 300), (200..300, 0, 200), (0..100, 101, 300)] {
        let found: Vec<_> = parts(&heard.clone().collect::<Vec<_>>());
        assert!(found.iter().all(|p| p.chunk == 3 && p.before == 1), "{heard:?}");
        let found: Vec<_> = found.iter().map(|p| p.sound).collect();
        assert_eq!(found.first().unwrap().start_sample, chunk.sound.start_sample + from * STEP, "{heard:?}");
        assert_eq!(found.last().unwrap().end_sample, chunk.sound.start_sample + to * STEP, "{heard:?}");
        assert!(found.windows(2).all(|p| p[0].end_sample == p[1].start_sample), "{heard:?}");
        assert!(found.iter().all(|p| (SHORTEST..=LONGEST_PART + SHORTEST).contains(&(p.end_sample - p.start_sample))), "{heard:?}");
        assert!(found.iter().all(|p| (p.start_sample - chunk.sound.start_sample).is_multiple_of(STEP)), "{heard:?}");
    }
    let middle: Vec<usize> = (0..100).chain(150..300).collect();
    let found = parts(&middle);
    assert_eq!(found.iter().map(|p| (p.sound.start_sample, p.sound.end_sample)).collect::<Vec<_>>(), [(chunk.sound.start_sample + 101 * STEP, chunk.sound.start_sample + 150 * STEP)]);
    // A real pause, however long. Without speech detection nobody knows.
    let with = |probs: &[f32]| unheard(&Search { probs, ..search }, &chunk, &tokens(&middle)).len();
    assert_eq!([with(&vec![0.1; speech.len()]), with(&[])], [0, 1]);
    // Still nothing: cut in two, up to twice.
    let once_more = unheard(&search, &found[0], &[]);
    assert_eq!((once_more.len(), once_more[0].before), (2, 2));
    assert_eq!((once_more[0].sound.start_sample, once_more[1].sound.end_sample), (found[0].sound.start_sample, found[0].sound.end_sample));
    assert!(unheard(&search, &found[0], &tokens(&(0..49).collect::<Vec<_>>())).is_empty(), "understood");
    let last: Vec<_> = once_more.iter().flat_map(|p| unheard(&search, p, &[])).collect();
    assert!(!last.is_empty() && last.iter().all(|p| p.before == ROUNDS && unheard(&search, p, &[]).is_empty()));
    assert!(unheard(&Search { rounds: 1, ..search }, &found[0], &[]).is_empty(), "the preview has no time");
    // All of a short chunk again would bring nothing new.
    let short = Piece { sound: SpeechChunk { start_sample: 0, end_sample: 5 * sr }, ..chunk };
    assert_eq!(unheard(&search, &short, &[]).len(), 2);
    // Nor when its only word is in the step that the encoder adds. That word is not heard again.
    for (length, words, count) in [(64_000, vec![50], 2), (63_900, vec![18, 49], 2), (63_900, vec![18, 50], 2)] {
        let all = Piece { sound: SpeechChunk { start_sample: 0, end_sample: length }, ..chunk };
        let again = unheard(&search, &all, &tokens(&words));
        assert_eq!((again.len(), again.last().unwrap().sound.end_sample), (count, (length / STEP - 1) * STEP), "{again:?}");
    }
    // The recording ends before the chunk does.
    assert!(unheard(&Search { audio: &audio[..11 * sr - WINDOW], ..search }, &chunk, &[]).is_empty(), "less than a second is left");
    assert_eq!(unheard(&Search { audio: &audio[..13 * sr], ..search }, &chunk, &[]).last().unwrap().sound.end_sample, 13 * sr);
}

/// Every length of a part and every place of its last words, at the end of a recording.
#[test]
fn parts_stay_in_the_recording_and_hold_speech() {
    let vocab = vocab(&["_a"]);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as usize % n
    };
    // 401 frames, of which the encoder makes 51 steps, although the sound only has 49.
    let mut cases = vec![(63_900, 1, vec![18, 50], 300)];
    for _ in 0..20_000 {
        let length = 4_000 + next(476_000);
        let mut heard: Vec<usize> = (0..next(4)).map(|_| next(length / STEP + 2)).collect();
        heard.sort();
        cases.push((length, next(ROUNDS + 1), heard, next(1_000)));
    }
    for (length, before, heard, quiet) in cases {
        let audio: Vec<f32> = (0..length).map(|i| if i / 9_000 % 3 == 0 { 0.0 } else { 0.1 }).collect();
        // Someone speaks until there, or all the time.
        let probs: Vec<f32> = (0..length.div_ceil(WINDOW)).map(|i| if i < quiet { 0.9 } else { 0.1 }).collect();
        let piece = Piece { chunk: 0, sound: SpeechChunk { start_sample: 0, end_sample: length }, before };
        let emitted: Vec<_> = heard.iter().map(|&step| (step, 0)).collect();
        for part in unheard(&Search { audio: &audio, probs: &probs, vocab: &vocab, rounds: ROUNDS }, &piece, &emitted) {
            let SpeechChunk { start_sample, end_sample } = part.sound;
            let what = format!("{length} {before} {heard:?} {quiet}: {start_sample} to {end_sample}");
            assert!(end_sample <= length && end_sample - start_sample >= SHORTEST && end_sample - start_sample <= LONGEST_PART + SHORTEST, "{what}");
            assert!(probs[start_sample.div_ceil(WINDOW)..end_sample / WINDOW].iter().any(|&p| p >= SPEAKS), "nobody speaks: {what}");
        }
    }
}

#[test]
fn words_heard_later_come_in_their_place() {
    let vocab = vocab(&["_one", "_two", "_thr", "ee", "_four", ".", "_1", "9", "_nineteen"]);
    let at = |step: usize| step * STEP;
    let chunk = SpeechChunk { start_sample: at(1000), end_sample: at(1300) };
    let part = |start: usize, before: usize| Piece { chunk: 0, sound: SpeechChunk { start_sample: at(1000 + start), end_sample: at(1050 + start) }, before };
    let said = |emitted: Tokens| to_segment(emitted, &vocab, &chunk).unwrap();
    let heard = said(put_together(vec![(2, 0), (290, 4)], &vocab, &chunk, vec![(part(200, 1), vec![]), (part(150, 1), vec![(40, 2), (41, 3)]), (part(100, 1), vec![(5, 1)])]));
    assert_eq!(heard.text, "one two three four");
    let starts: Vec<f64> = heard.words.iter().map(|w| (w.start * 100.0).round() / 100.0).collect();
    assert_eq!(starts, [80.16, 88.4, 95.2, 103.2]);
    // A word that ends in the added step stays in front of the next part, whichever was heard first.
    for order in [[1, 1], [1, 2], [2, 1]] {
        let parts = vec![(part(100, order[0]), vec![(49, 2), (50, 3)]), (part(150, order[1]), vec![(0, 4)])];
        assert_eq!(said(put_together(Tokens::new(), &vocab, &chunk, parts)).text, "three four", "{order:?}");
        // One full stop, but none of a sentence between two parts is lost.
        let parts = vec![(part(100, order[0]), vec![(3, 5), (5, 8), (9, 5)]), (part(150, order[1]), vec![(3, 1)])];
        assert_eq!(said(put_together(vec![(10, 0), (250, 5), (260, 4)], &vocab, &chunk, parts)).text, "one nineteen. two. four", "{order:?}");
        let parts = vec![(part(100, order[0]), vec![(5, 8), (9, 5)]), (part(150, order[1]), vec![])];
        assert_eq!(said(put_together(vec![(10, 0), (250, 5), (260, 4)], &vocab, &chunk, parts)).text, "one nineteen. four", "{order:?}");
    }
    // Marks that were heard together stay together.
    let dots = put_together(vec![(2, 0), (3, 5), (3, 5), (3, 5), (150, 4)], &vocab, &chunk, vec![(part(5, 1), vec![(5, 1)])]);
    assert_eq!(said(dots).text, "one... two four");
    // What someone says twice stays, at both ends of a part.
    let twice = put_together(vec![(98, 0), (150, 4)], &vocab, &chunk, vec![(part(100, 1), vec![(1, 0), (9, 1), (47, 4)])]);
    assert_eq!(said(twice).text, "one one two four four");    let last = said(vec![(299, 0), (301, 1)]);
    assert!(last.words.iter().all(|w| w.start <= w.end && w.end <= chunk.end_secs()), "{:?}", last.words);    // A number said slowly stays in one piece.
    let audio = vec![0.0; at(1300)];
    let whole = Piece { chunk: 0, sound: chunk, before: 0 };
    let parts = |tokens: &[(usize, i32)]| unheard(&Search { audio: &audio, probs: &[], vocab: &vocab, rounds: ROUNDS }, &whole, tokens).len();
    let rest: Vec<_> = (60..300).step_by(10).map(|step| (step, 0)).collect();
    for (tokens, count) in [(vec![(10, 6), (50, 7)], 0), (vec![(10, 6), (50, 5), (52, 7)], 0), (vec![(10, 6), (50, 5)], 1), (vec![(10, 6), (50, 8)], 1)] {
        assert_eq!(parts(&[tokens.clone(), rest.clone()].concat()), count, "{tokens:?}");
    }
}

/// The model hears nothing after the first words of a chunk, and in parts of over three seconds.
#[test]
fn the_processor_listens_until_it_hears_something() {
    let vocab = vocab(&["_first", "_again"]);
    let audio = vec![0.0; 40 * TARGET_SAMPLE_RATE as usize];
    let chunk = SpeechChunk { start_sample: 0, end_sample: 20 * TARGET_SAMPLE_RATE as usize };
    let search = Search { audio: &audio, probs: &[], vocab: &vocab, rounds: ROUNDS };
    let mut calls = 0;
    let heard = listen_until_heard(&search, &chunk, |sound| {
        calls += 1;
        let is_short = sound.end_secs() - sound.start_secs() <= 3.0;
        Ok(if calls == 1 { vec![(0, 0)] } else if is_short { vec![(1, 1)] } else { Vec::new() })
    }).unwrap();
    let text = to_segment(heard, &vocab, &chunk).unwrap().text;
    assert!(text.starts_with("first again again again") && calls > 8, "{calls} times: {text}");
    // Someone sings.
    for rounds in [1, ROUNDS] {
        let (mut calls, mut seconds) = (0, 0.0);
        let heard = listen_until_heard(&Search { rounds, ..search }, &chunk, |sound| { calls += 1; seconds += sound.end_secs() - sound.start_secs(); Ok(Vec::new()) }).unwrap();
        assert!(heard.is_empty() && calls <= 1 + Allowance::MOST && seconds < if rounds == 1 { 40.1 } else { 66.0 }, "{calls} times, {seconds} s");
    }
    assert!(listen_until_heard(&search, &chunk, |_| Err(anyhow!("broken"))).is_err());
}
#[test]
fn the_processor_uses_the_encoder_that_is_there() {
    let dir = std::env::temp_dir().join(format!("speech-core-encoder-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let chosen = |gpu| parakeet_encoder(&dir, gpu).0.file_name().unwrap().to_string_lossy().into_owned();
    std::fs::write(dir.join("encoder-model.fp16.onnx"), "").unwrap();
    assert_eq!([true, false].map(chosen), ["encoder-model.fp16.onnx"; 2]);
    std::fs::write(dir.join("encoder-model.int8.onnx"), "").unwrap();
    assert_eq!([true, false].map(chosen), ["encoder-model.fp16.onnx", "encoder-model.int8.onnx"]);
    std::fs::remove_file(dir.join("encoder-model.fp16.onnx")).unwrap();
    assert_eq!([true, false].map(chosen), ["encoder-model.int8.onnx"; 2]);
    let _ = std::fs::remove_dir_all(&dir);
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
