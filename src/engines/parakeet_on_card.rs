//! Parakeet on an NVIDIA card. The card has to prepare for every new size of input, which
//! takes longer than the work itself. So chunks of about the same length go together, padded to one
//! of a few widths. The processor makes the features before that and
//! finds the words after it, on several threads, so that the card doesn't wait for either.
use super::*;
use std::sync::mpsc::{channel, sync_channel, RecvTimeoutError};
use std::sync::{Condvar, Mutex, Weak};
use std::time::Duration;

/// Frames of 10 ms. The last is a chunk of 30 seconds, the longest there is.
const WIDTHS: [usize; 4] = [752, 1504, 2256, 3008];
/// Fits the parts that are listened to again, when there is nothing longer.
const SHORT: usize = 512;

/// How many chunks one thread looks for words in at the same time. They share the range of the
/// 8-bit model's numbers, so a word that is a close call can come out differently than on its own.
const TOGETHER: usize = 8;

#[derive(Debug, PartialEq)]
struct Batch {
    width: usize,
    /// With empty ones, so that the card sees only one size for each width.
    rows: usize,
    /// Which chunks.
    chunks: Vec<usize>,
}

/// How many of the longest chunks to encode together, by the memory that is free before the model
/// is loaded. Four take 3.4 GB, two 2.5 GB and one 2 GB. Eight are 10 % faster and take 5.4 GB.
fn longest_at_once(free_mb: u64) -> usize {
    match free_mb {
        4_500.. => 4,
        3_300.. => 2,
        _ => 1,
    }
}

fn is_full(e: &anyhow::Error) -> bool {
    crate::compute::refusals::may_pass(&format!("{e:#}"))
}

/// Tries with half as many while the card has no room. A game may have taken the memory meanwhile.
fn with_room<T>(most: usize, mut attempt: impl FnMut(usize) -> Result<T>) -> Result<(T, usize)> {
    let mut n = most;
    loop {
        match attempt(n) {
            Ok(it) => return Ok((it, n)),
            Err(e) if n > 1 && is_full(&e) => {
                tracing::info!("No room on the graphics card for {n} chunks at once: {e:#}");
                n /= 2;
            }
            Err(e) => return Err(e),
        }
    }
}

/// The encoder that all tracks of a job share.
pub struct Encoder {
    session: Mutex<Session>,
    longest_at_once: usize,
    /// After a failure it goes on on the processor.
    works: AtomicBool,
}

impl Encoder {
    /// Opens it and does a first run, which takes as long as opening it.
    fn start(path: &Path, threads: usize) -> Result<Self> {
        let most = longest_at_once(crate::models::gpu_pack::free_memory_mb());
        let (session, longest_at_once) = with_room(most, |n| {
            let mut session = Session::on_cuda(path, threads)?;
            let (feats, frames) = (Array3::<f32>::zeros((n, 128, WIDTHS[3])), Array1::from_elem(n, WIDTHS[3] as i64));
            let tried = session.run_on_card(ort::inputs![
                "audio_signal" => TensorRef::from_array_view(&feats)?,
                "length" => TensorRef::from_array_view(&frames)?
            ]);
            // The input is fine, so it is the card.
            tried.inspect_err(|e| if n == 1 || !is_full(e) { crate::compute::refusals::refused(path, "CUDA", &format!("{e:#}")) })?;
            Ok(session)
        })?;
        Ok(Self { session: Mutex::new(session), longest_at_once, works: AtomicBool::new(true) })
    }

    fn run(&self, feats: &Array3<f32>, frames: Vec<i64>) -> Result<Vec<ort::value::DynValue>> {
        let frames = Array1::from_vec(frames);
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let found = session.run(ort::inputs![
            "audio_signal" => TensorRef::from_array_view(feats)?,
            "length" => TensorRef::from_array_view(&frames)?
        ]);
        self.works.store(session.uses_gpu(), Ordering::Relaxed);
        found
    }
}

enum State {
    Starting,
    Open(Arc<Encoder>),
    Failed,
    /// All tracks are recognized.
    Freed,
}

struct Card {
    path: std::path::PathBuf,
    began: std::time::Instant,
    /// How many tracks are still to be recognized.
    tracks: std::sync::atomic::AtomicIsize,
    state: Mutex<State>,
    changed: Condvar,
}

impl Card {
    /// Opens it on a thread of its own: that can't be stopped halfway, and nobody has to wait for it.
    fn start(path: &Path, tracks: isize, open: impl FnOnce() -> Option<Encoder> + Send + 'static) -> Arc<Self> {
        /// Says it even after a panic.
        struct Tell(Arc<Card>, State);
        impl Drop for Tell {
            fn drop(&mut self) {
                let mut state = self.0.state();
                if matches!(*state, State::Starting) {
                    *state = std::mem::replace(&mut self.1, State::Failed);
                }
                drop(state);
                self.0.changed.notify_all();
            }
        }
        let card = Arc::new(Self { path: path.to_path_buf(), began: std::time::Instant::now(), tracks: tracks.into(), state: Mutex::new(State::Starting), changed: Condvar::new() });
        let mut tell = Tell(card.clone(), State::Failed);
        std::thread::spawn(move || {
            let tell = &mut tell; // All of it moves here.
            if let Some(encoder) = open() {
                tell.1 = State::Open(Arc::new(encoder));
            }
        });
        card
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn track_is_recognized(&self) {
        if self.tracks.fetch_sub(1, Ordering::Relaxed) == 1 {
            *self.state() = State::Freed;
        }
    }

    fn has_failed(&self) -> bool {
        match &*self.state() {
            State::Starting => false,
            State::Open(encoder) => !encoder.works.load(Ordering::Relaxed),
            State::Failed | State::Freed => true,
        }
    }
}

/// Keeps the encoder open on the card until it is dropped, or until all tracks are recognized.
pub struct Ready(Arc<Card>);

/// Whatever comes next in a job, such as separating voices, gets the memory after the last track.
/// Only for tracks: the live preview and single voices may use the card too, and don't count.
pub fn track_is_recognized() {
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).upgrade();
    if let Some(card) = last {
        card.track_is_recognized();
    }
}

impl Ready {
    /// Nothing if the card can't do it, or not within `patience` since it was started. That is what
    /// the second value says.
    pub fn wait(&self, patience: Duration, cancel: &AtomicBool) -> Result<(Option<Arc<Encoder>>, bool)> {
        let mut state = self.0.state();
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("Transcription canceled"));
            }
            match &*state {
                State::Open(encoder) if encoder.works.load(Ordering::Relaxed) => return Ok((Some(encoder.clone()), false)),
                State::Starting if self.0.began.elapsed() < patience => {}
                State::Starting => return Ok((None, true)),
                _ => return Ok((None, false)),
            }
            state = self.0.changed.wait_timeout(state, Duration::from_millis(20)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// The one that is in use, if any.
static LAST: Mutex<Weak<Card>> = Mutex::new(Weak::new());

/// Gets the card ready for some tracks while something else, such as reading the audio, still goes on.
pub fn prepare(model_dir: &Path, cfg: &TranscriptionConfig, tracks: usize) -> Option<Ready> {
    let (path, _) = parakeet_encoder(model_dir, cfg.use_gpu);
    find_or_start(&path, cfg, true, Some(tracks))
}

/// The encoder this job got ready, whether that worked or not. Without one it starts one only if told to.
pub fn get(path: &Path, cfg: &TranscriptionConfig, may_start: bool) -> Option<Ready> {
    find_or_start(path, cfg, may_start, None)
}

fn find_or_start(path: &Path, cfg: &TranscriptionConfig, may_start: bool, tracks: Option<usize>) -> Option<Ready> {
    if crate::compute::expected_backend(path, cfg.use_gpu) != "CUDA" {
        return None;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let is_good = |card: &Arc<Card>| card.path == path && !matches!(*card.state(), State::Freed) && !(tracks.is_some() && card.has_failed());
    if let Some(card) = last.upgrade().filter(is_good) {
        // Another job has it, so it is freed when both are over.
        if tracks.is_some() {
            card.tracks.store(isize::MAX, Ordering::Relaxed);
        }
        return Some(Ready(card));
    }
    if !may_start {
        return None;
    }
    let (of, threads) = (path.to_path_buf(), cfg.cpu_threads);
    let card = Card::start(path, tracks.map_or(1, |n| n as isize), move || {
        Encoder::start(&of, threads).inspect_err(|e| tracing::warn!("The graphics card did not get ready: {e:#}")).ok()
    });
    *last = Arc::downgrade(&card);
    Some(Ready(card))
}

/// `frames` is the length of every chunk. The longest come first. `known` is a size (width, rows)
/// that the card has had before.
fn plan(frames: &[usize], longest_at_once: usize, mut known: (usize, usize)) -> Vec<Batch> {
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(frames[i]));
    let mut batches = Vec::new();
    let only_short = frames.iter().all(|&n| n <= SHORT);
    let mut rest = &order[..];
    while let Some(&longest) = rest.first() {
        let width = if only_short { SHORT } else { WIDTHS.into_iter().find(|w| *w >= frames[longest]).unwrap_or(frames[longest]) };
        // The first batch of a size takes about twice as long. So the last few use the size before.
        if rest.len() > known.1 || width > known.0 {
            known = (width, (longest_at_once * WIDTHS[3] / width).max(1));
        }
        let (width, rows) = known;
        let (batch, others) = rest.split_at(rows.min(rest.len()));
        batches.push(Batch { width, rows, chunks: batch.to_vec() });
        rest = others;
    }
    batches
}

/// What the encoder made of one batch.
struct Encoded {
    /// (chunks, dim, width)
    values: Vec<ort::value::DynValue>,
    dim: usize,
    width: usize,
    steps: Vec<usize>,
}

pub fn transcribe(
    audio: &[f32],
    chunks: &[SpeechChunk],
    encoder: &Encoder,
    model_dir: &Path,
    vocab: &[String],
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(f32, &str),
) -> Result<Vec<AsrSegment>> {
    let decoders = Mutex::new(Vec::new());
    let mut heard = listen(audio, chunks, encoder, &decoders, model_dir, vocab, cancel, on_progress)?;
    let (of, parts): (Vec<usize>, Vec<SpeechChunk>) = heard
        .iter()
        .enumerate()
        .flat_map(|(n, (i, emitted))| unheard(audio, &chunks[*i], emitted).into_iter().map(move |part| (n, part)))
        .unzip();
    if std::env::var_os("SPEECH_TIMING").is_some() {
        eprintln!("[TIMING] parakeet: {} parts with {:.0} s are listened to again", parts.len(), parts.iter().map(|p| p.end_secs() - p.start_secs()).sum::<f64>());
    }
    if !parts.is_empty() {
        for (part, found) in listen(audio, &parts, encoder, &decoders, model_dir, vocab, cancel, &mut |_, _| {})? {
            let (i, emitted) = &mut heard[of[part]];
            insert(emitted, &chunks[*i], &parts[part], found);
        }
    }
    Ok(heard.into_iter().filter_map(|(i, emitted)| to_segment(emitted, vocab, &chunks[i])).collect())
}

/// The tokens of each chunk that is long enough to hold a word, with the step they were heard at.
/// `spare` keeps the open decoders for the next time.
#[allow(clippy::too_many_arguments)]
fn listen(
    audio: &[f32],
    chunks: &[SpeechChunk],
    encoder: &Encoder,
    spare: &Mutex<Vec<Session>>,
    model_dir: &Path,
    vocab: &[String],
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(f32, &str),
) -> Result<Vec<(usize, Tokens)>> {
    let began = std::time::Instant::now();
    let samples = |i: usize| &audio[chunks[i].start_sample..chunks[i].end_sample.min(audio.len())];
    // Too short to hold a word.
    let used: Vec<usize> = (0..chunks.len()).filter(|&i| samples(i).len() >= TARGET_SAMPLE_RATE as usize / 8).collect();
    let frames: Vec<usize> = used.iter().map(|&i| mel_frames(samples(i).len())).collect();
    // The one it was started with.
    let batches = plan(&frames, encoder.longest_at_once, (WIDTHS[3], encoder.longest_at_once));
    let (total, threads) = (used.len(), crate::compute::max_threads());
    let (next, done) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    // Two tracks can be here at the same time.
    let (makers, decoders) = ((threads / 4).clamp(1, 5), (threads / 2).clamp(1, 10).min(total.max(1)));

    std::thread::scope(|s| {
        // Few wait for the card: the features of a batch are 6 MB.
        let (made, to_encode) = sync_channel::<(usize, Array3<f32>)>(3);
        let (encoded, to_decode) = channel::<(Arc<Encoded>, std::ops::Range<usize>, &[usize])>();
        let to_decode = Arc::new(Mutex::new(to_decode));
        let (batches, used, frames, next, done) = (&batches, &used, &frames, &next, &done);

        for _ in 0..makers {
            let made = made.clone();
            s.spawn(move || loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                let Some(batch) = batches.get(n) else { break };
                let mut feats = Array3::zeros((batch.rows, 128, batch.width));
                // The card has nothing to do before the first one, so all make that together.
                let each = if n == 0 { batch.chunks.len().div_ceil(makers) } else { batch.chunks.len() };
                std::thread::scope(|s| {
                    for (mut rows, chunks) in feats.axis_chunks_iter_mut(ndarray::Axis(0), each).zip(batch.chunks.chunks(each)) {
                        s.spawn(move || for (mut row, &i) in rows.outer_iter_mut().zip(chunks) {
                            row.slice_mut(ndarray::s![.., ..frames[i]]).assign(&compute_nemo_log_mel_128(samples(used[i])));
                        });
                    }
                });
                // Nobody takes it when the job was canceled or failed.
                if cancel.load(Ordering::Relaxed) || made.send((n, feats)).is_err() {
                    break;
                }
            });
        }
        drop(made);

        let card = s.spawn(move || -> Result<()> {
            let (started, mut busy) = (std::time::Instant::now(), Duration::ZERO);
            for (n, feats) in to_encode {
                if cancel.load(Ordering::Relaxed) {
                    return Err(anyhow!("Transcription canceled"));
                }
                let batch = &batches[n];
                let at = std::time::Instant::now();
                let mut lengths = vec![batch.width as i64; batch.rows];
                lengths.iter_mut().zip(&batch.chunks).for_each(|(length, &i)| *length = frames[i] as i64);
                let values = encoder.run(&feats, lengths)?;
                busy += at.elapsed();
                let shape = values[0].try_extract_tensor::<f32>()?.0;
                let (dim, width) = (shape[1] as usize, shape[2] as usize);
                // Without what was heard in the padding.
                let steps = values[1].try_extract_tensor::<i64>()?.1.iter().map(|&n| (n as usize).min(width)).collect();
                let all = Arc::new(Encoded { values, dim, width, steps });
                for (n, chunks) in batch.chunks.chunks(TOGETHER).enumerate() {
                    let first = n * TOGETHER;
                    if encoded.send((all.clone(), first..first + chunks.len(), chunks)).is_err() {
                        return Ok(()); // The decoders say why.
                    }
                }
            }
            if std::env::var_os("SPEECH_TIMING").is_some() {
                eprintln!("[TIMING] parakeet: {} batches, card busy {:.2}s of {:.2}s", batches.len(), busy.as_secs_f64(), started.elapsed().as_secs_f64());
            }
            Ok(())
        });

        let workers: Vec<_> = (0..decoders).map(|_| {
            let to_decode = to_decode.clone();
            s.spawn(move || -> Result<Vec<(usize, Tokens)>> {
                let open = spare.lock().unwrap_or_else(|e| e.into_inner()).pop();
                let mut decoder = match open {
                    Some(decoder) => decoder,
                    None => create_ort_session(&model_dir.join("decoder_joint-model.int8.onnx"), 1, false)?,
                };
                let mut found = Vec::new();
                loop {
                    let Ok((all, rows, which)) = to_decode.lock().unwrap_or_else(|e| e.into_inner()).recv() else { break };
                    let (_, values) = all.values[0].try_extract_tensor::<f32>()?;
                    let size = all.dim * all.width;
                    let values = &values[rows.start * size..rows.end * size];
                    let frame = |row: usize, t: usize, out: &mut [f32]| {
                        let own = &values[row * size..][..size];
                        out.iter_mut().enumerate().for_each(|(d, v)| *v = own[d * all.width + t]);
                    };
                    let emitted = decode_tdt(&mut decoder, &all.steps[rows], all.dim, frame, vocab.len(), cancel)?;
                    found.extend(which.iter().map(|&i| used[i]).zip(emitted));
                    done.fetch_add(which.len(), Ordering::Relaxed);
                }
                spare.lock().unwrap_or_else(|e| e.into_inner()).push(decoder);
                Ok(found)
            })
        }).collect();
        drop(to_decode);

        // Wakes up at once when the last one ends.
        let (ended, all_ended) = channel::<()>();
        let results = s.spawn(move || {
            let _ended = ended;
            let results: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
            (card.join().unwrap(), results)
        });
        while all_ended.recv_timeout(Duration::from_millis(100)) == Err(RecvTimeoutError::Timeout) {
            let done = done.load(Ordering::Relaxed);
            on_progress(0.10 + 0.88 * done as f32 / total.max(1) as f32, &format!("Transcribing chunk {done}/{total} · {}", if encoder.works.load(Ordering::Relaxed) { "NVIDIA GPU" } else { "CPU" }));
        }
        let (card, results) = results.join().unwrap();
        if std::env::var_os("SPEECH_TIMING").is_some() {
            eprintln!("[TIMING] parakeet: {total} chunks done after {:.2}s", began.elapsed().as_secs_f64());
        }
        card?;
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }
        let mut found: Vec<_> = results.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
        found.sort_by_key(|(i, _)| *i);
        Ok(found)
    })
}

#[test]
fn every_chunk_is_in_one_batch_it_fits_in() {
    let frames: Vec<usize> = (0..200).map(|i| (i * 7919) % 2990 + 12).collect();
    for at_once in [1, 2, 4] {
        let batches = plan(&frames, at_once, (WIDTHS[3], at_once));
        let mut seen: Vec<_> = batches.iter().flat_map(|b| b.chunks.clone()).collect();
        seen.sort();
        assert_eq!(seen, (0..200).collect::<Vec<_>>());
        for b in &batches {
            assert!(b.chunks.iter().all(|&i| frames[i] <= b.width), "{b:?}");
            assert!(b.chunks.len() <= b.rows && b.rows * b.width <= at_once * WIDTHS[3], "{b:?}");
            assert!(batches.iter().all(|other| other.width != b.width || other.rows == b.rows), "one size for each width");
        }
    }
    assert_eq!(plan(&[3500], 1, (3008, 1)), [Batch { width: 3500, rows: 1, chunks: vec![0] }], "longer than any chunk should be");
    let short_last = [vec![2900; 8], vec![700; 3]].concat();
    assert_eq!(plan(&short_last, 4, (3008, 4)).iter().map(|b| (b.width, b.rows, b.chunks.len())).collect::<Vec<_>>(), [(3008, 4, 4), (3008, 4, 4), (3008, 4, 3)]);
    assert_eq!(plan(&[700; 5], 4, (3008, 4)), [Batch { width: 752, rows: 16, chunks: (0..5).collect() }]);
    assert_eq!(plan(&[502; 30], 4, (3008, 4)).iter().map(|b| (b.width, b.rows, b.chunks.len())).collect::<Vec<_>>(), [(512, 23, 23), (512, 23, 7)]);
    assert_eq!(plan(&[502; 4], 4, (3008, 4)), [Batch { width: 3008, rows: 4, chunks: (0..4).collect() }]);
    assert!(plan(&[], 8, (3008, 8)).is_empty());
}

#[test]
fn waiting_for_the_card_always_ends() {
    let (go, wait) = channel::<()>();
    let (soon, long, never) = (Duration::from_millis(60), Duration::from_secs(60), AtomicBool::new(false));
    let slow = Ready(Card::start(Path::new("slow"), 1, move || { let _ = wait.recv(); None }));
    assert!(matches!(slow.wait(soon, &never), Ok((None, true))), "too slow");
    let began = std::time::Instant::now();
    assert!(slow.wait(long, &AtomicBool::new(true)).is_err(), "canceled");
    assert!(!slow.0.has_failed());
    drop(go);
    assert!(matches!(slow.wait(long, &never), Ok((None, false))), "it can't");
    assert!(slow.0.has_failed());
    let panics = Ready(Card::start(Path::new("panics"), 1, || panic!("on purpose")));
    assert!(matches!(panics.wait(long, &never), Ok((None, false))));
    assert!(began.elapsed() < Duration::from_secs(30));
}

#[test]
fn the_last_track_frees_the_card() {
    let (go, wait) = channel::<()>();
    let ready = Ready(Card::start(Path::new("two tracks"), 2, move || { let _ = wait.recv(); None }));
    let is_free = || matches!(*ready.0.state(), State::Freed);
    ready.0.track_is_recognized();
    assert!(!is_free());
    ready.0.track_is_recognized();
    assert!(is_free());
    // It was still starting, and doesn't come back.
    let card = Arc::downgrade(&ready.0);
    drop(go);
    while card.strong_count() > 1 {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(is_free());
    ready.0.track_is_recognized();
    assert!(is_free(), "more than it was told");
}

#[test]
fn a_full_card_gets_less_at_once() {
    let trial = |room: usize, reason: &'static str| {
        let mut tried = Vec::new();
        let found = with_room(4, |n| { tried.push(n); if n <= room { Ok(()) } else { Err(anyhow!(reason)) } });
        (found.ok().map(|(_, n)| n), tried)
    };
    let full = "Failed to allocate memory for requested buffer of size 1";
    assert_eq!(trial(4, full), (Some(4), vec![4]));
    assert_eq!(trial(1, full), (Some(1), vec![4, 2, 1]));
    assert_eq!(trial(0, full), (None, vec![4, 2, 1]));
    assert_eq!(trial(1, "Invalid argument"), (None, vec![4]));
}
