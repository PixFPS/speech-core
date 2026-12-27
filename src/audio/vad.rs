use crate::audio::TARGET_SAMPLE_RATE;
use crate::compute::Session;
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
) -> Vec<SpeechChunk> {
    find_speech(audio, max_chunk_secs, min_silence_ms, speech_pad_ms, &Spare::default()).0
}

/// Models that are open and not in use. Opening one for each thread takes longer than it seems.
#[derive(Default)]
pub(crate) struct Spare(pub(crate) std::sync::Mutex<Vec<Session>>);

impl Spare {
    pub(crate) fn take(&self, open: impl FnOnce() -> anyhow::Result<Session>) -> anyhow::Result<Session> {
        let spare = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        spare.map_or_else(open, Ok)
    }

    pub(crate) fn put(&self, session: Session) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(session);
    }

    pub(crate) fn clear(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// How many threads listen for speech in a long recording.
fn threads() -> usize {
    crate::compute::max_threads().saturating_sub(2).max(1)
}

/// Opens the model for all of them ahead of time.
pub(crate) fn get_ready(spare: &Spare, wanted: impl Fn() -> bool) {
    let Some(model) = resolve_silero_vad() else { return };
    open_while(wanted, threads(), spare, || create_ort_session(&model, 1, false));
}

/// Opens up to `count` models, one after another, for as long as they are `wanted`.
pub(crate) fn open_while(wanted: impl Fn() -> bool, count: usize, spare: &Spare, open: impl Fn() -> anyhow::Result<Session>) {
    for _ in 0..count {
        if !wanted() {
            break;
        }
        match open() {
            Ok(session) => spare.put(session),
            Err(_) => break, // Whoever needs it says why.
        }
    }
    // The job can be over before the last one was put there.
    if !wanted() {
        spare.clear();
    }
}

/// The same, and how likely each window of `WINDOW` samples holds speech. Without Silero that is 0 or
/// 1, by the loudness.
pub(crate) fn find_speech(audio: &[f32], max_chunk_secs: f64, min_silence_ms: u64, speech_pad_ms: u64, spare: &Spare) -> (Vec<SpeechChunk>, Vec<f32>) {
    let mut heard = Vec::new();
    let chunks = find_chunks(audio, max_chunk_secs, min_silence_ms, speech_pad_ms, spare, &mut heard);
    (chunks, heard)
}

fn find_chunks(audio: &[f32], max_chunk_secs: f64, min_silence_ms: u64, speech_pad_ms: u64, spare: &Spare, heard: &mut Vec<f32>) -> Vec<SpeechChunk> {
    if audio.is_empty() {
        return Vec::new();
    }

    let silero = resolve_silero_vad().and_then(|model_path| speech_probabilities(audio, &model_path, LEAD_IN, spare).ok()).map(|probs| {
        *heard = probs;
        speech_spans(heard, audio.len(), min_silence_ms, speech_pad_ms)
    });
    // Nor is there any in digital silence.
    let trusted = silero.is_some() || audio.iter().all(|&s| s == 0.0);
    let mut raw_spans = silero.unwrap_or_else(|| {
        let spans = run_energy_vad(audio, min_silence_ms, speech_pad_ms);
        *heard = loudness(audio, &spans);
        spans
    });

    // When Silero hears no speech, there is none: decoding silence only makes the
    // recognizer invent text ("You know," on repeat). The rough energy fallback
    // can miss quiet speech, so without Silero the whole recording is still decoded.
    if raw_spans.is_empty() && trusted {
        return Vec::new();
    }
    if raw_spans.is_empty() {
        raw_spans.push(SpeechChunk { start_sample: 0, end_sample: audio.len() });
    }

    merge_into_asr_chunks(&raw_spans, audio, max_chunk_secs)
}

/// What Silero would say about each window if it heard speech only in the `spans`.
fn loudness(audio: &[f32], spans: &[SpeechChunk]) -> Vec<f32> {
    let mut probs = vec![0.0; audio.len().div_ceil(WINDOW)];
    for span in spans {
        probs[span.start_sample / WINDOW..span.end_sample.div_ceil(WINDOW)].fill(1.0);
    }
    probs
}

/// Samples Silero looks at in one step: 32 ms.
pub(crate) const WINDOW: usize = 512;
/// From this probability on, a window holds speech.
pub(crate) const SPEAKS: f32 = 0.45;
/// How many steps before its part a row starts to listen, about 2 s. The model remembers what it
/// heard, and after that its results are those of one long run.
const LEAD_IN: usize = 64;

/// How likely each window holds speech. Long recordings are cut into parts, and the model hears
/// several of them side by side in each run, on several threads: one step of a single part
/// takes nearly as long as one of sixteen.
fn speech_probabilities(audio: &[f32], model_path: &std::path::Path, lead_in: usize, spare: &Spare) -> anyhow::Result<Vec<f32>> {
    const ROWS: usize = 16;
    /// A minute. Shorter parts would mostly be lead-in.
    const SHORTEST: usize = 60 * TARGET_SAMPLE_RATE as usize / WINDOW;
    let windows = audio.len().div_ceil(WINDOW);
    let workers = threads();
    let parts = (windows / SHORTEST).clamp(1, workers * ROWS);
    let part = windows.div_ceil(parts).max(1);
    let starts: Vec<usize> = (0..windows).step_by(part).collect();
    let mut probs = vec![0.0f32; windows];
    let rows = starts.len().div_ceil(workers).max(1);
    std::thread::scope(|s| {
        let workers: Vec<_> = starts
            .chunks(rows)
            .zip(probs.chunks_mut(part * rows))
            .map(|(starts, probs)| s.spawn(move || -> anyhow::Result<()> {
                // A tiny recurrent model: on a graphics card, starting each step takes longer than the step.
                let mut session = spare.take(|| create_ort_session(model_path, 1, false))?;
                listen(audio, &mut session, starts, part, lead_in, probs)?;
                spare.put(session);
                Ok(())
            }))
            .collect();
        workers.into_iter().try_for_each(|w| w.join().unwrap())
    })?;
    Ok(probs)
}

/// Runs the model over the parts of `part` windows beginning at `starts`, side by side. `probs`
/// has room for all of them, one after another.
fn listen(audio: &[f32], session: &mut Session, starts: &[usize], part: usize, lead_in: usize, probs: &mut [f32]) -> anyhow::Result<()> {
    const CONTEXT: usize = 64;
    let rows = starts.len();
    let mut state = ndarray::Array3::<f32>::zeros((2, rows, 128));
    let mut input = Array2::<f32>::zeros((rows, CONTEXT + WINDOW));
    let sr = ndarray::arr1(&[TARGET_SAMPLE_RATE as i64]);
    // The first part has nothing before it, and hears silence instead of a lead-in.
    let lead_in = if starts == [0] { 0 } else { lead_in };
    for step in 0..lead_in + part {
        for (row, &start) in input.rows_mut().into_iter().zip(starts) {
            let row = row.into_slice().expect("rows are in one piece");
            let from = (start + step) as isize - lead_in as isize;
            let sample = |i: isize| usize::try_from(i).ok().and_then(|i| audio.get(i)).copied().unwrap_or(0.0);
            let first = from * WINDOW as isize - CONTEXT as isize;
            match usize::try_from(first).ok().and_then(|first| audio.get(first..first + CONTEXT + WINDOW)) {
                // The first window of a part has no context, as at the start of a recording.
                Some(all) if step > 0 => row.copy_from_slice(all),
                _ => row.iter_mut().enumerate().for_each(|(i, v)| *v = if step == 0 && i < CONTEXT { 0.0 } else { sample(first + i as isize) }),
            }
        }
        // Forget the silence before the recording.
        if step == lead_in && starts[0] == 0 {
            state.index_axis_mut(ndarray::Axis(1), 0).fill(0.0);
        }
        let out = session.run(ort::inputs![
            "input" => TensorRef::from_array_view(&input)?,
            "state" => TensorRef::from_array_view(&state)?,
            "sr" => TensorRef::from_array_view(&sr)?
        ])?;
        let (_, found) = out[0].try_extract_tensor::<f32>()?;
        let (_, new_state) = out[1].try_extract_tensor::<f32>()?;
        anyhow::ensure!(found.len() == rows && new_state.len() == state.len(), "Unexpected results of the speech model");
        state.as_slice_mut().unwrap().copy_from_slice(new_state);
        if let Some(at) = step.checked_sub(lead_in) {
            for (row, &p) in found.iter().enumerate() {
                if let Some(place) = probs.get_mut(row * part + at) {
                    *place = p;
                }
            }
        }
    }
    Ok(())
}

/// Where someone speaks, with some room on both sides.
fn speech_spans(probs: &[f32], samples: usize, min_silence_ms: u64, speech_pad_ms: u64) -> Vec<SpeechChunk> {
    let min_silence_windows = ((min_silence_ms as f64 / 32.0).round() as usize).max(1);
    let pad_samples = ((speech_pad_ms as f64 / 1000.0) * TARGET_SAMPLE_RATE as f64) as usize;

    let mut spans = Vec::new();
    let mut speech_start = None;
    let mut silence_count = 0usize;
    for (i, &prob) in probs.iter().enumerate() {
        let pos = i * WINDOW;
        if prob >= SPEAKS {
            speech_start.get_or_insert(pos.saturating_sub(pad_samples));
            silence_count = 0;
        } else if let Some(start_sample) = speech_start {
            silence_count += 1;
            if silence_count >= min_silence_windows {
                spans.push(SpeechChunk { start_sample, end_sample: (pos + pad_samples).min(samples) });
                speech_start = None;
                silence_count = 0;
            }
        }
    }
    spans.extend(speech_start.map(|start_sample| SpeechChunk { start_sample, end_sample: samples }));
    spans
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
pub(crate) fn quietest(audio: &[f32], from: usize, limit: usize) -> usize {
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
            // The short rest of a long region can lie wholly in the padding of the next one.
            while merged.last().is_some_and(|last| s <= last.start_sample) {
                merged.pop();
            }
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
    let spans = speech_spans(&vec![1.0; audio.len().div_ceil(WINDOW)], audio.len(), 450, 250);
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
fn speech_gets_room_and_short_pauses_stay_in_it() {
    let mut probs = vec![0.0f32; 200];
    probs[50..80].fill(0.9);
    probs[85..100].fill(0.9);
    probs[190..].fill(0.9);
    let samples = 200 * WINDOW - 100;
    let spans: Vec<_> = speech_spans(&probs, samples, 450, 250).iter().map(|s| (s.start_sample, s.end_sample)).collect();
    // 14 quiet windows end it.
    assert_eq!(spans, [(50 * WINDOW - 4000, 113 * WINDOW + 4000), (190 * WINDOW - 4000, samples)]);
    assert!(speech_spans(&[0.1; 50], 50 * WINDOW, 450, 250).is_empty());
}

/// A long recording is heard in parts. That must find what one run from start to end finds.
#[test]
#[ignore = "needs Silero VAD in SPEECH_MODELS_DIR and MEASURE_WAV"]
fn parts_hear_what_one_run_hears() {
    let audio = crate::audio::decode_wav_to_16k_mono(std::path::Path::new(&std::env::var("MEASURE_WAV").unwrap())).unwrap();
    let model = resolve_silero_vad().unwrap();
    let mut whole = vec![0.0; audio.len().div_ceil(WINDOW)];
    let started = std::time::Instant::now();
    let windows = whole.len();
    listen(&audio, &mut create_ort_session(&model, 1, false).unwrap(), &[0], windows, 0, &mut whole).unwrap();
    let one = started.elapsed().as_secs_f64();
    let parts = speech_probabilities(&audio, &model, LEAD_IN, &Spare::default()).unwrap();
    let off = whole.iter().zip(&parts).filter(|(a, b)| (*a - *b).abs() > 0.05).count();
    let most = whole.iter().zip(&parts).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let spans = |p: &[f32]| speech_spans(p, audio.len(), 450, 250).iter().map(|s| (s.start_sample, s.end_sample)).collect::<Vec<_>>();
    let (a, b) = (spans(&whole), spans(&parts));
    let same = a.iter().filter(|s| b.contains(s)).count();
    println!("one run {one:.2} s, parts {:.2} s, {off} of {windows} windows off by more than 0.05, at most {most:.3}, {same} of {} spans the same", started.elapsed().as_secs_f64() - one, a.len());
    assert!(same * 100 >= a.len() * 90 && off * 100 < windows);
}

#[test]
fn without_silero_the_loudness_says_where_speech_is() {
    let sr = TARGET_SAMPLE_RATE as usize;
    // Ten seconds of a tone after ten of nothing.
    let audio: Vec<f32> = (0..20 * sr + 100).map(|i| if i < 10 * sr { 0.0 } else { (i as f32 * 0.1).sin() * 0.2 }).collect();
    let probs = loudness(&audio, &run_energy_vad(&audio, 450, 250));
    assert_eq!(probs.len(), audio.len().div_ceil(WINDOW));
    assert!(probs[..9 * sr / WINDOW].iter().all(|&p| p < SPEAKS) && probs[10 * sr / WINDOW + 1..].iter().all(|&p| p >= SPEAKS));
    let silence = vec![0.0; 20 * sr];
    assert!(loudness(&silence, &run_energy_vad(&silence, 450, 250)).iter().all(|&p| p < SPEAKS));
}

/// Without Silero nothing is left out because it is quiet, but digital silence is nothing.
#[test]
fn what_nobody_is_sure_about_comes_in_chunks() {
    let minutes = 60 * TARGET_SAMPLE_RATE as usize;
    let find = |audio: &[f32]| find_speech(audio, 30.0, 450, 250, &Spare::default());
    assert!(find(&vec![0.0; 5 * minutes]).0.is_empty());
    let hum: Vec<f32> = (0..3 * minutes).map(|i| (i as f32 * 0.05).sin() * 5e-5).collect();
    let (chunks, probs) = find(&hum);
    assert_eq!(probs.len(), hum.len().div_ceil(WINDOW));
    assert!(chunks.iter().all(|c| c.end_sample - c.start_sample <= minutes / 2), "{chunks:?}");
    if resolve_silero_vad().is_none() {
        assert_eq!(chunks.iter().map(|c| c.end_sample - c.start_sample).sum::<usize>(), hum.len());
    }
}

#[test]
fn a_short_rest_within_the_next_region_is_no_chunk() {
    let audio = vec![0.0; 992_000];
    let spans = [(0, 483_200), (478_000, 992_000)].map(|(start_sample, end_sample)| SpeechChunk { start_sample, end_sample });
    let chunks = merge_into_asr_chunks(&spans, &audio, 30.0);
    assert!(chunks.iter().all(|c| c.start_sample < c.end_sample), "{chunks:?}");
    // Nothing is left out or heard twice.
    assert!(chunks.windows(2).all(|two| two[0].end_sample == two[1].start_sample), "{chunks:?}");
    assert_eq!((chunks[0].start_sample, chunks.last().unwrap().end_sample), (0, 992_000));
}
