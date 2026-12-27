//! NVIDIA Nemotron 3 Diarization (ONNX) — offline end-to-end diarization for up to
//! 8 simultaneous speakers at 10 ms frame resolution.
use crate::compute::Session;
use crate::diarize::{NoSpeech, SpeakerSpan};
use anyhow::{anyhow, ensure, Context, Result};
use ndarray::{Array1, Array2, Array3};
use ort::value::TensorRef;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;

const HOP_LENGTH: usize = 160;
const N_FFT: usize = 512;
const PREEMPHASIS: f32 = 0.97;
const FRAME_DURATION: f64 = HOP_LENGTH as f64 / 16000.0; // 0.01 s
const THRESHOLD: f32 = 0.5;
const LOG_MEL_WINDOW_FRAMES: usize = 6000; // ~60 s per preprocessor call

pub fn resolve_nemotron_dir() -> Option<PathBuf> {
    let dir = crate::models::models_dir().join("nemotron-3-diarization");
    if dir.join("model.onnx").is_file()
        && dir.join("preprocessor_core.onnx").is_file()
        && dir.join("constants.npz").is_file()
    {
        Some(dir)
    } else {
        None
    }
}

struct NemotronConstants {
    hidden_size: usize,
    subsampling_factor: usize,
    num_speakers: usize,
    chunk_length: usize,
    chunk_right_context: usize,
    fifo_length: usize,
    speaker_cache_update_period: usize,
    speaker_cache_length: usize,
    num_silence_frames: usize,
    prediction_score_threshold: f32,
    latest_frames_score_boost: f32,
    strong_boost_rate: f32,
    weak_boost_rate: f32,
    min_positive_scores_rate: f32,
    silence_embeds: Vec<f32>,
}

fn parse_npy_data(bytes: &[u8]) -> Result<(String, &[u8])> {
    ensure!(bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY", "Invalid NPY magic");
    let major = bytes[6];
    let (header_len, data_offset) = if major == 1 {
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (len, 10 + len)
    } else {
        ensure!(bytes.len() >= 12, "Truncated NPY v2 header");
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (len, 12 + len)
    };
    ensure!(bytes.len() >= data_offset, "Truncated NPY file");
    let header = std::str::from_utf8(&bytes[data_offset - header_len..data_offset])
        .context("Invalid NPY header")?;
    Ok((header.to_string(), &bytes[data_offset..]))
}

fn read_npy_i64(archive: &mut zip::ZipArchive<std::fs::File>, name: &str) -> Result<i64> {
    let mut f = archive.by_name(name).with_context(|| format!("Missing {name}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    let (hdr, data) = parse_npy_data(&buf)?;
    if hdr.contains("<i8") || hdr.contains("|i8") {
        let b: [u8; 8] = data.get(..8).context("Truncated i8 NPY")?.try_into()?;
        Ok(i64::from_le_bytes(b))
    } else if hdr.contains("<i4") {
        let b: [u8; 4] = data.get(..4).context("Truncated i4 NPY")?.try_into()?;
        Ok(i32::from_le_bytes(b) as i64)
    } else if hdr.contains("<f8") {
        let b: [u8; 8] = data.get(..8).context("Truncated f8 NPY")?.try_into()?;
        Ok(f64::from_le_bytes(b) as i64)
    } else if hdr.contains("<f4") {
        let b: [u8; 4] = data.get(..4).context("Truncated f4 NPY")?.try_into()?;
        Ok(f32::from_le_bytes(b) as i64)
    } else {
        Err(anyhow!("Unsupported NPY dtype in {name}: {hdr}"))
    }
}

fn read_npy_f32(archive: &mut zip::ZipArchive<std::fs::File>, name: &str) -> Result<f32> {
    let mut f = archive.by_name(name).with_context(|| format!("Missing {name}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    let (hdr, data) = parse_npy_data(&buf)?;
    if hdr.contains("<f8") {
        let b: [u8; 8] = data.get(..8).context("Truncated f8 NPY")?.try_into()?;
        Ok(f64::from_le_bytes(b) as f32)
    } else if hdr.contains("<f4") {
        let b: [u8; 4] = data.get(..4).context("Truncated f4 NPY")?.try_into()?;
        Ok(f32::from_le_bytes(b))
    } else if hdr.contains("<i8") {
        let b: [u8; 8] = data.get(..8).context("Truncated i8 NPY")?.try_into()?;
        Ok(i64::from_le_bytes(b) as f32)
    } else {
        Err(anyhow!("Unsupported NPY dtype in {name}: {hdr}"))
    }
}

fn read_npy_f32_vec(archive: &mut zip::ZipArchive<std::fs::File>, name: &str) -> Result<Vec<f32>> {
    let mut f = archive.by_name(name).with_context(|| format!("Missing {name}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    let (hdr, data) = parse_npy_data(&buf)?;
    if hdr.contains("<f4") {
        Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    } else if hdr.contains("<f8") {
        Ok(data
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect())
    } else {
        Err(anyhow!("Unsupported NPY dtype in {name}: {hdr}"))
    }
}

fn load_constants(path: &Path) -> Result<NemotronConstants> {
    let file = std::fs::File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)?;
    Ok(NemotronConstants {
        hidden_size: read_npy_i64(&mut archive, "hidden_size.npy")? as usize,
        subsampling_factor: read_npy_i64(&mut archive, "subsampling_factor.npy")? as usize,
        num_speakers: read_npy_i64(&mut archive, "num_speakers.npy")? as usize,
        chunk_length: read_npy_i64(&mut archive, "chunk_length.npy")? as usize,
        chunk_right_context: read_npy_i64(&mut archive, "chunk_right_context.npy")? as usize,
        fifo_length: read_npy_i64(&mut archive, "fifo_length.npy")? as usize,
        speaker_cache_update_period: read_npy_i64(&mut archive, "speaker_cache_update_period.npy")? as usize,
        speaker_cache_length: read_npy_i64(&mut archive, "speaker_cache_length.npy")? as usize,
        num_silence_frames: read_npy_i64(&mut archive, "speaker_cache_silence_frames_per_speaker.npy")? as usize,
        prediction_score_threshold: read_npy_f32(&mut archive, "prediction_score_threshold.npy")?,
        latest_frames_score_boost: read_npy_f32(&mut archive, "latest_frames_score_boost.npy")?,
        strong_boost_rate: read_npy_f32(&mut archive, "strong_boost_rate.npy")?,
        weak_boost_rate: read_npy_f32(&mut archive, "weak_boost_rate.npy")?,
        min_positive_scores_rate: read_npy_f32(&mut archive, "min_positive_scores_rate.npy")?,
        silence_embeds: read_npy_f32_vec(&mut archive, "silence_embeds.npy")?,
    })
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let z = (-x.abs()).exp();
    if x >= 0.0 {
        1.0 / (1.0 + z)
    } else {
        z / (1.0 + z)
    }
}

fn stable_topk_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        // Descending by score, ties broken by lower index (stable)
        let sa = scores[a];
        let sb = scores[b];
        if sa == sb {
            a.cmp(&b)
        } else {
            sb.total_cmp(&sa)
        }
    });
    order.truncate(k);
    order
}

struct SpeakerCache {
    hidden_size: usize,
    num_speakers: usize,
    subsampling_factor: usize,
    speaker_cache_length: usize,
    num_silence_frames: usize,
    prediction_score_threshold: f32,
    latest_frames_score_boost: f32,
    silence_embeds: Vec<f32>,
    fifo_length: usize,
    speaker_cache_update_period: usize,
    min_positive_scores: usize,
    num_strong_boosted_frames: usize,
    num_weak_boosted_frames: usize,

    embeds: Vec<f32>, // (speaker_cache_length, hidden_size)
    probs: Vec<f32>,  // (speaker_cache_length, num_speakers)
    fifo: Vec<f32>,   // (fifo_length, hidden_size)
    num_cache_frames: usize,
    num_fifo_frames: usize,
    is_compressed: bool,
}

impl SpeakerCache {
    fn new(c: &NemotronConstants) -> Self {
        let budget = c.speaker_cache_length / c.num_speakers - c.num_silence_frames;
        Self {
            hidden_size: c.hidden_size,
            num_speakers: c.num_speakers,
            subsampling_factor: c.subsampling_factor,
            speaker_cache_length: c.speaker_cache_length,
            num_silence_frames: c.num_silence_frames,
            prediction_score_threshold: c.prediction_score_threshold,
            latest_frames_score_boost: c.latest_frames_score_boost,
            silence_embeds: c.silence_embeds.clone(),
            fifo_length: c.fifo_length,
            speaker_cache_update_period: c.speaker_cache_update_period,
            min_positive_scores: (budget as f32 * c.min_positive_scores_rate).floor() as usize,
            num_strong_boosted_frames: (budget as f32 * c.strong_boost_rate).floor() as usize,
            num_weak_boosted_frames: (budget as f32 * c.weak_boost_rate).floor() as usize,
            embeds: vec![0.0; c.speaker_cache_length * c.hidden_size],
            probs: vec![0.0; c.speaker_cache_length * c.num_speakers],
            fifo: vec![0.0; c.fifo_length * c.hidden_size],
            num_cache_frames: 0,
            num_fifo_frames: 0,
            is_compressed: false,
        }
    }

    fn get_embeds(&self) -> Array3<f32> {
        let total = self.num_cache_frames + self.num_fifo_frames;
        let mut out = Vec::with_capacity(total * self.hidden_size);
        out.extend_from_slice(&self.embeds[..self.num_cache_frames * self.hidden_size]);
        out.extend_from_slice(&self.fifo[..self.num_fifo_frames * self.hidden_size]);
        Array3::from_shape_vec((1, total, self.hidden_size), out).unwrap()
    }

    fn pool_probs(&self, logits: &[f32], num_frames: usize) -> Vec<f32> {
        let f = self.subsampling_factor;
        let s = self.num_speakers;
        let pooled_frames = num_frames / f;
        let mut out = vec![0.0f32; pooled_frames * s];
        let inv_f = 1.0 / f as f32;
        for pf in 0..pooled_frames {
            for k in 0..f {
                let src = ((pf * f) + k) * s;
                for sp in 0..s {
                    out[pf * s + sp] += sigmoid(logits[src + sp]) * inv_f;
                }
            }
        }
        out
    }

    fn num_popped_frames(&self, num_fifo: usize) -> usize {
        if num_fifo <= self.fifo_length {
            return 0;
        }
        let n = self.speaker_cache_update_period.max(num_fifo - self.fifo_length);
        n.min(num_fifo)
    }

    fn update(&mut self, chunk_input_embeds: &[f32], chunk_logits: &[f32], logit_frames: usize, num_chunk_frames: usize) {
        let h = self.hidden_size;
        let s = self.num_speakers;
        let probs = self.pool_probs(chunk_logits, logit_frames);

        let chunk_start = self.num_cache_frames + self.num_fifo_frames;
        let mut fifo_embeds = Vec::with_capacity((self.num_fifo_frames + num_chunk_frames) * h);
        fifo_embeds.extend_from_slice(&self.fifo[..self.num_fifo_frames * h]);
        fifo_embeds.extend_from_slice(&chunk_input_embeds[chunk_start * h..(chunk_start + num_chunk_frames) * h]);
        let fifo_len_now = self.num_fifo_frames + num_chunk_frames;

        let num_popped = self.num_popped_frames(fifo_len_now);
        if num_popped > 0 {
            let mut cache_embeds = Vec::with_capacity((self.num_cache_frames + num_popped) * h);
            cache_embeds.extend_from_slice(&self.embeds[..self.num_cache_frames * h]);
            cache_embeds.extend_from_slice(&fifo_embeds[..num_popped * h]);

            let mut cache_probs = Vec::with_capacity((self.num_cache_frames + num_popped) * s);
            if self.is_compressed {
                cache_probs.extend_from_slice(&self.probs[..self.num_cache_frames * s]);
            } else {
                cache_probs.extend_from_slice(&probs[..self.num_cache_frames * s]);
            }
            cache_probs.extend_from_slice(
                &probs[self.num_cache_frames * s..(self.num_cache_frames + num_popped) * s],
            );

            fifo_embeds.drain(..num_popped * h);
            let mut n_cache = self.num_cache_frames + num_popped;

            if n_cache > self.speaker_cache_length {
                let (ce, cp) = self.compress(&cache_embeds, &cache_probs, n_cache);
                cache_embeds = ce;
                cache_probs = cp;
                n_cache = self.speaker_cache_length;
                self.is_compressed = true;
            }
            self.num_cache_frames = n_cache;
            self.embeds[..n_cache * h].copy_from_slice(&cache_embeds);
            self.probs[..n_cache * s].copy_from_slice(&cache_probs);
        }

        self.num_fifo_frames = fifo_embeds.len() / h;
        self.fifo[..self.num_fifo_frames * h].copy_from_slice(&fifo_embeds);
    }

    fn compress(&self, embeds: &[f32], probs: &[f32], num_frames: usize) -> (Vec<f32>, Vec<f32>) {
        let s = self.num_speakers;
        let h = self.hidden_size;
        let thr = self.prediction_score_threshold;
        let ln_half = 0.5f32.ln();

        // scores[f * s + sp]
        let mut scores = vec![f32::NEG_INFINITY; num_frames * s];
        for f in 0..num_frames {
            let mut sum_log_comp = 0.0f32;
            for sp in 0..s {
                let p = probs[f * s + sp];
                sum_log_comp += (1.0 - p).max(thr).ln();
            }
            for sp in 0..s {
                let p = probs[f * s + sp];
                if p > 0.5 {
                    let lp = p.max(thr).ln();
                    let lc = (1.0 - p).max(thr).ln();
                    scores[f * s + sp] = lp - lc + sum_log_comp - ln_half;
                }
            }
        }
        for sp in 0..s {
            let pos_cnt = (0..num_frames).filter(|&f| scores[f * s + sp] > 0.0).count();
            if pos_cnt >= self.min_positive_scores {
                for f in 0..num_frames {
                    if probs[f * s + sp] > 0.5 && scores[f * s + sp] <= 0.0 {
                        scores[f * s + sp] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        // Boost latest frames (popped from FIFO)
        for f in self.speaker_cache_length..num_frames {
            for sp in 0..s {
                scores[f * s + sp] += self.latest_frames_score_boost;
            }
        }
        // Strong & weak boosts per speaker
        for (num_boosted, boost) in [
            (self.num_strong_boosted_frames, -2.0 * ln_half),
            (self.num_weak_boosted_frames, -ln_half),
        ] {
            if num_boosted == 0 {
                continue;
            }
            for sp in 0..s {
                let col: Vec<f32> = (0..num_frames).map(|f| scores[f * s + sp]).collect();
                for f in stable_topk_indices(&col, num_boosted.min(num_frames)) {
                    scores[f * s + sp] += boost;
                }
            }
        }

        let num_scored_frames = num_frames + self.num_silence_frames;
        let sentinel = num_scored_frames * s;
        // flat_scores: transpose (num_scored_frames, s) -> (s, num_scored_frames)
        let mut flat_scores = Vec::with_capacity(sentinel);
        for sp in 0..s {
            for f in 0..num_frames {
                flat_scores.push(scores[f * s + sp]);
            }
            for _ in 0..self.num_silence_frames {
                flat_scores.push(f32::INFINITY);
            }
        }

        let mut topk_idx = stable_topk_indices(&flat_scores, self.speaker_cache_length);
        for idx in &mut topk_idx {
            if flat_scores[*idx] == f32::NEG_INFINITY {
                *idx = sentinel;
            }
        }
        topk_idx.sort_unstable();

        let mut out_embeds = Vec::with_capacity(self.speaker_cache_length * h);
        let mut out_probs = Vec::with_capacity(self.speaker_cache_length * s);
        for idx in topk_idx {
            let fi = if idx == sentinel {
                num_frames
            } else {
                (idx % num_scored_frames).min(num_frames)
            };
            if fi == num_frames {
                out_embeds.extend_from_slice(&self.silence_embeds[..h]);
                out_probs.extend(std::iter::repeat_n(0.0f32, s));
            } else {
                out_embeds.extend_from_slice(&embeds[fi * h..(fi + 1) * h]);
                out_probs.extend_from_slice(&probs[fi * s..(fi + 1) * s]);
            }
        }
        (out_embeds, out_probs)
    }
}

/// The samples behind the frames from `start_frame` to `end_frame`, with silence around the recording.
fn preemphasized(audio_16k: &[f32], start_frame: usize, end_frame: usize) -> Vec<f32> {
    let num_samples = audio_16k.len();
    let raw_start = (start_frame * HOP_LENGTH) as isize - (N_FFT / 2) as isize;
    let raw_end = ((end_frame - 1) * HOP_LENGTH) as isize - (N_FFT / 2) as isize + N_FFT as isize;
    let lookback = raw_start - 1;
    let real_start = lookback.max(0) as usize;
    let real_end = (raw_end.min(num_samples as isize)).max(real_start as isize) as usize;
    let real_seg = &audio_16k[real_start..real_end];
    
    let (preemph_real, content_start): (Vec<f32>, isize) = if lookback >= 0 {
        let mut v = Vec::with_capacity(real_seg.len().saturating_sub(1));
        for i in 1..real_seg.len() {
            v.push(real_seg[i] - PREEMPHASIS * real_seg[i - 1]);
        }
        (v, raw_start)
    } else {
        let mut v = real_seg.to_vec();
        for i in (1..v.len()).rev() {
            v[i] -= PREEMPHASIS * v[i - 1];
        }
        (v, real_start as isize)
    };
    
    let left_pad = (content_start - raw_start).max(0) as usize;
    let right_pad = (raw_end - real_end as isize).max(0) as usize;
    let total_len = left_pad + preemph_real.len() + right_pad;
    let mut preemphasized = vec![0.0f32; total_len];
    preemphasized[left_pad..left_pad + preemph_real.len()].copy_from_slice(&preemph_real);
    preemphasized
}

/// The features as they come, one window after another in any order.
struct Windows {
    from: Receiver<(usize, Vec<f32>)>,
    ready: std::collections::BTreeMap<usize, Vec<f32>>,
}

impl Windows {
    /// Frames `start` to `end`, as soon as they are there. What is before `start` is not needed again.
    fn take(&mut self, start: usize, end: usize) -> Result<Vec<f32>> {
        let first = start / LOG_MEL_WINDOW_FRAMES;
        self.ready = self.ready.split_off(&first);
        let mut out = Vec::with_capacity((end - start) * 128);
        for n in first..end.div_ceil(LOG_MEL_WINDOW_FRAMES) {
            while !self.ready.contains_key(&n) {
                let (n, mel) = self.from.recv().context("The features for the speaker model are incomplete")?;
                self.ready.insert(n, mel);
            }
            let at = |frame: usize| (frame.max(n * LOG_MEL_WINDOW_FRAMES) - n * LOG_MEL_WINDOW_FRAMES).min(LOG_MEL_WINDOW_FRAMES) * 128;
            out.extend_from_slice(&self.ready[&n][at(start)..at(end)]);
        }
        Ok(out)
    }
}

#[test]
fn windows_come_in_any_order() {
    let (to, from) = sync_channel(9);
    let frames = LOG_MEL_WINDOW_FRAMES * 3 + 50;
    let all: Vec<f32> = (0..frames * 128).map(|i| (i / 7) as f32).collect();
    for n in [2, 0, 3, 1] {
        to.send((n, all.chunks(LOG_MEL_WINDOW_FRAMES * 128).nth(n).unwrap().to_vec())).unwrap();
    }
    drop(to);
    let mut windows = Windows { from, ready: Default::default() };
    for start in (0..frames).step_by(2720) {
        let end = (start + 2720 + 320).min(frames);
        assert!(windows.take(start, end).unwrap() == all[start * 128..end * 128], "{start}");
    }
    assert!(windows.ready.keys().eq(&[2, 3]), "used ones are gone");
    assert!(windows.take(LOG_MEL_WINDOW_FRAMES * 4, LOG_MEL_WINDOW_FRAMES * 4 + 1).is_err(), "no more will come");
}

/// The model that a job opened before it had read the audio, until a track takes it.
static AHEAD: std::sync::Mutex<Option<Opening>> = std::sync::Mutex::new(None);

struct Opening {
    job: usize,
    path: PathBuf,
    session: std::thread::JoinHandle<Result<Session>>,
}

/// Closes the model that was opened ahead, if no track has taken it.
pub struct Ready(usize);

impl Drop for Ready {
    fn drop(&mut self) {
        let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
        // Opening can't be stopped, but then nobody keeps it.
        drop(ahead.take_if(|opening| opening.job == self.0));
    }
}

/// See [`crate::diarize::prepare`].
pub(super) fn prepare(threads: usize) -> Option<Ready> {
    let path = resolve_nemotron_dir()?.join("model.onnx");
    if crate::compute::expected_backend(&path, true) != "CUDA" {
        return None;
    }
    open_ahead(path, move |path| Session::on_nvidia(path, threads, true))
}

/// Not while another one waits for its track: that job has the card, and each takes a gigabyte.
fn open_ahead(path: PathBuf, open: impl FnOnce(&Path) -> Result<Session> + Send + 'static) -> Option<Ready> {
    static JOBS: AtomicUsize = AtomicUsize::new(0);
    let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    if ahead.is_some() {
        return None;
    }
    let (job, of) = (JOBS.fetch_add(1, Ordering::Relaxed), path.clone());
    *ahead = Some(Opening { job, path, session: std::thread::spawn(move || open(&of)) });
    Some(Ready(job))
}

/// The one that was opened ahead, if there is one and it worked.
fn opened_ahead(path: &Path) -> Option<Session> {
    let opening = AHEAD.lock().unwrap_or_else(|e| e.into_inner()).take_if(|opening| opening.path == path)?;
    opening.session.join().ok()?.inspect_err(|e| tracing::warn!("The voices' model did not open ahead: {e:#}")).ok()
}

#[test]
fn a_model_opened_ahead_is_taken_once_or_closed() {
    let path = |name: &str| PathBuf::from(name);
    let fails = |_: &Path| -> Result<Session> { Err(anyhow!("on purpose")) };
    let is_there = || AHEAD.lock().unwrap().is_some();
    let ready = open_ahead(path("a"), fails).unwrap();
    assert!(open_ahead(path("a"), fails).is_none(), "one at a time");
    assert!(opened_ahead(Path::new("b")).is_none() && is_there(), "another model");
    assert!(opened_ahead(Path::new("a")).is_none() && !is_there(), "the caller opens it itself");
    let next = open_ahead(path("a"), fails).unwrap();
    drop(ready);
    assert!(is_there(), "it belongs to the next job");
    drop(next);
    assert!(!is_there(), "nobody took it");
    let _panics = open_ahead(path("a"), |_| panic!("on purpose")).unwrap();
    assert!(opened_ahead(Path::new("a")).is_none());
}

/// Runs NVIDIA Nemotron 3 Diarization (fp32 ONNX) on 16 kHz mono audio.
pub fn diarize_nemotron<F>(
    audio_16k: &[f32],
    model_dir: &Path,
    threads: usize,
    gpu: bool,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<Vec<SpeakerSpan>>
where
    F: FnMut(f32, &str),
{
    if audio_16k.len() < HOP_LENGTH {
        return Err(NoSpeech.into());
    }
    let timing = std::env::var_os("SPEECH_TIMING").is_some();
    let t0 = std::time::Instant::now();
    on_progress(0.02, "Identifying speakers...");

    let constants = load_constants(&model_dir.join("constants.npz"))?;
    // DirectML can't run it: some of its inputs start out empty. The processor needs about a
    // second for a minute of audio, and CUDA 15 seconds to start, once in each run of the app.
    let gpu = gpu && (crate::compute::cuda_has_started() || audio_16k.len() > 20 * 60 * 16_000);
    let t_load = t0.elapsed();

    // 1. Bounded-memory log-mel spectrogram
    on_progress(0.08, "Extracting Nemotron audio features...");
    let num_frames_total = 1 + audio_16k.len() / HOP_LENGTH;
    // Every window stands on its own, so several are made at the same time, while the model opens
    // and works on the first ones.
    let total_windows = num_frames_total.div_ceil(LOG_MEL_WINDOW_FRAMES);
    let next = AtomicUsize::new(0);
    let make = |to: SyncSender<(usize, Vec<f32>)>| -> Result<()> {
        let mut preproc = Session::new(&model_dir.join("preprocessor_core.onnx"), 1, false)?;
        loop {
            let n = next.fetch_add(1, Ordering::Relaxed);
            if n >= total_windows {
                return Ok(());
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("Speaker Identification was canceled"));
            }
            let start_frame = n * LOG_MEL_WINDOW_FRAMES;
            let end_frame = (start_frame + LOG_MEL_WINDOW_FRAMES).min(num_frames_total);
            let preemphasized = preemphasized(audio_16k, start_frame, end_frame);
            let arr = Array2::from_shape_vec((1, preemphasized.len()), preemphasized)?;
            let out = preproc.run(ort::inputs!["preemphasized" => TensorRef::from_array_view(&arr)?])?;
            let (_, found) = out[0].try_extract_tensor::<f32>()?;
            let mut mel = found[..(end_frame - start_frame) * 128].to_vec();
            if end_frame == num_frames_total {
                let last = mel.len() - 128;
                mel[last..].fill(0.0);
            }
            // Nobody takes it when the rest failed or was canceled.
            if to.send((n, mel)).is_err() {
                return Ok(());
            }
        }
    };
    let (to, from) = sync_channel(32);
    let mut waited = std::time::Duration::ZERO;

    // 2. Offline chunked streaming loop with speaker cache
    let t_inf0 = std::time::Instant::now();
    let num_mel_frames = num_frames_total;
    let sf = constants.subsampling_factor;
    let num_embeds = num_mel_frames.div_ceil(sf);
    let valid_mel_frames = num_mel_frames.saturating_sub(1);
    let num_speakers = constants.num_speakers;

    let mut find = |mut mel: Windows| -> Result<Vec<f32>> {
        let path = model_dir.join("model.onnx");
        let mut model = match gpu.then(|| opened_ahead(&path)).flatten() {
            Some(model) => model,
            None => Session::on_nvidia(&path, threads, gpu)?,
        };
        let mut cache = SpeakerCache::new(&constants);
        let mut all_probs = Vec::with_capacity(num_mel_frames * num_speakers);
        let total_chunks = num_embeds.div_ceil(constants.chunk_length).max(1);

        for (ci, start_idx) in (0..num_embeds).step_by(constants.chunk_length).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("Speaker Identification was canceled"));
            }
            let pct = 0.15 + 0.80 * (ci as f32 / total_chunks as f32);
            let dev = model.backend();
            on_progress(
                pct,
                &format!("Identifying speakers · {dev} ({}/{})", ci + 1, total_chunks),
            );

            let end_idx = (start_idx + constants.chunk_length).min(num_embeds);
            let num_chunk_frames = end_idx - start_idx;

            let mel_start = start_idx * sf;
            let mel_end = ((end_idx + constants.chunk_right_context) * sf).min(num_mel_frames);
            let chunk_mel_frames = mel_end - mel_start;
            let began = std::time::Instant::now();
            let chunk_mel = Array3::from_shape_vec((1, chunk_mel_frames, 128), mel.take(mel_start, mel_end)?)?;
            waited += began.elapsed();
            let chunk_mel_length = (mel_end.min(valid_mel_frames)).saturating_sub(mel_start) as i64;

            let context_embeds = cache.get_embeds();
            let context_length = context_embeds.shape()[1];

            let mel_len_arr = Array1::from_vec(vec![chunk_mel_length]);
            let ctx_len_arr = Array1::from_vec(vec![context_length as i64]);
            // Scalar int64 inputs (shape [])
            let mel_len_scalar = mel_len_arr.into_shape_with_order(())?;
            let ctx_len_scalar = ctx_len_arr.into_shape_with_order(())?;

            let out = model.run(ort::inputs![
                "chunk_mel" => TensorRef::from_array_view(&chunk_mel)?,
                "chunk_mel_length" => TensorRef::from_array_view(&mel_len_scalar)?,
                "context_embeds" => TensorRef::from_array_view(&context_embeds)?,
                "context_length" => TensorRef::from_array_view(&ctx_len_scalar)?
            ])?;

            let (logit_shape, logits) = out[0].try_extract_tensor::<f32>()?;
            let (_, chunk_input_embeds) = out[1].try_extract_tensor::<f32>()?;
            let logit_frames = logit_shape[1] as usize;

            cache.update(chunk_input_embeds, logits, logit_frames, num_chunk_frames);

            let start_logit = context_length * sf;
            let end_logit = ((context_length + num_chunk_frames) * sf).min(logit_frames);
            for f in start_logit..end_logit {
                for sp in 0..num_speakers {
                    all_probs.push(sigmoid(logits[f * num_speakers + sp]));
                }
            }
        }
        Ok(all_probs)
    };
    let all_probs = std::thread::scope(|s| {
        let workers = threads.clamp(1, 8).min(total_windows);
        let makers: Vec<_> = (0..workers).map(|_| { let (make, to) = (&make, to.clone()); s.spawn(move || make(to)) }).collect();
        drop(to);
        // It takes no more windows when it ends, so no maker waits for that.
        let found = find(Windows { from, ready: Default::default() });
        makers.into_iter().try_for_each(|m| m.join().unwrap())?;
        found
    })?;

    let valid_frames = (all_probs.len() / num_speakers).min(num_mel_frames);

    // 3. Extract speaker spans at 10 ms resolution
    let mut spans = Vec::new();
    for sp in 0..num_speakers {
        let mut active_start: Option<usize> = None;
        for f in 0..valid_frames {
            let on = all_probs[f * num_speakers + sp] > THRESHOLD;
            if on && active_start.is_none() {
                active_start = Some(f);
            } else if !on {
                if let Some(st) = active_start.take() {
                    let s0 = st as f64 * FRAME_DURATION;
                    let s1 = f as f64 * FRAME_DURATION;
                    if s1 - s0 >= 0.05 {
                        spans.push(SpeakerSpan {
                            start: s0,
                            end: s1,
                            speaker: sp,
                        });
                    }
                }
            }
        }
        if let Some(st) = active_start {
            let s0 = st as f64 * FRAME_DURATION;
            let s1 = valid_frames as f64 * FRAME_DURATION;
            if s1 - s0 >= 0.05 {
                spans.push(SpeakerSpan {
                    start: s0,
                    end: s1,
                    speaker: sp,
                });
            }
        }
    }

    if spans.is_empty() {
        return Err(NoSpeech.into());
    }

    // Re-index active speakers densely (0..k) in order of first appearance
    spans.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.speaker.cmp(&b.speaker)));
    let mut remap = std::collections::HashMap::new();
    let mut next_id = 0usize;
    for sp in &mut spans {
        let id = *remap.entry(sp.speaker).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        sp.speaker = id;
    }

    if timing {
        eprintln!(
            "[TIMING] nemotron: load={:.3}s infer={:.3}s, of which waiting {:.3}s, speakers={} spans={}",
            t_load.as_secs_f64(),
            t_inf0.elapsed().as_secs_f64(),
            waited.as_secs_f64(),
            next_id,
            spans.len()
        );
    }

    on_progress(1.0, "Speakers identified");
    Ok(spans)
}
