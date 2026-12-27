//! Parakeet on a graphics card. A small batch takes it nearly as long as a big one, and a size it did
//! not just have even longer. So chunks of about the same length go together, as many as there is room
//! for. The processor makes the features before that and finds the words after it, on several threads,
//! so that the card doesn't wait for either.
use super::*;
use std::sync::mpsc::{channel, sync_channel, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Condvar, Mutex, Weak};
use std::time::Duration;

/// Frames of 10 ms in a chunk of 30 seconds, the longest there is, and a few more.
const LONGEST: usize = 3008;

/// How many chunks one thread looks for words in at the same time. They share the range of the
/// 8-bit model's numbers, so a word that is a close call can come out differently than on its own.
const TOGETHER: usize = 8;

#[derive(Debug, PartialEq)]
struct Batch {
    width: usize,
    /// With empty ones, if that keeps the size of the batch before.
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
    /// DirectML prepares the whole model again for each new size, which takes seconds. So
    /// everything gets this many frames there, one after another.
    only_width: Option<usize>,
    /// After a failure it goes on on the processor.
    works: AtomicBool,
    first: Mutex<Option<FirstRun>>,
}

/// What the first run was made with, and what came out. That is the first batch, unless the sound
/// was not known yet.
struct FirstRun {
    feats: Array3<f32>,
    frames: Vec<i64>,
    found: Vec<ort::value::DynValue>,
}

impl Encoder {
    /// Opens it and does a first run, which takes as long as opening it. If the longest chunks are
    /// known by then, it is done with them.
    fn start(path: &Path, threads: usize, longest: &Mutex<Vec<Array2<f32>>>) -> Result<Self> {
        let most = longest_at_once(crate::models::gpu_pack::free_memory_mb());
        let ((session, first), longest_at_once) = with_room(most, |n| {
            let mut session = Session::on_cuda(path, threads)?;
            let (mut feats, mut lengths) = (Array3::<f32>::zeros((n, 128, LONGEST)), vec![LONGEST as i64; n]);
            let longest = longest.lock().unwrap_or_else(|e| e.into_inner());
            let is_real = longest.len() >= n && (LONGEST * 3 / 4..=LONGEST).contains(&longest[0].ncols());
            if is_real {
                for ((mut row, length), own) in feats.outer_iter_mut().zip(&mut lengths).zip(longest.iter()) {
                    row.slice_mut(ndarray::s![.., ..own.ncols()]).assign(own);
                    *length = own.ncols() as i64;
                }
            }
            drop(longest);
            let frames = Array1::from_vec(lengths.clone());
            let tried = session.run_on_card(ort::inputs![
                "audio_signal" => TensorRef::from_array_view(&feats)?,
                "length" => TensorRef::from_array_view(&frames)?
            ]);
            // The input is fine, so it is the card.
            let found = tried.inspect_err(|e| if n == 1 || !is_full(e) { crate::compute::refusals::refused(path, "CUDA", &format!("{e:#}")) })?;
            Ok((session, is_real.then_some(FirstRun { feats, frames: lengths, found })))
        })?;
        Ok(Self { session: Mutex::new(session), longest_at_once, only_width: None, works: AtomicBool::new(true), first: Mutex::new(first) })
    }

    /// One that is open already and has run with this many frames.
    pub(super) fn with_one_size(session: Session, width: usize) -> Self {
        Self { session: Mutex::new(session), longest_at_once: 1, only_width: Some(width), works: AtomicBool::new(true), first: Mutex::new(None) }
    }

    /// `used` is the length of each row that holds something.
    fn run(&self, feats: &Array3<f32>, used: &[usize]) -> Result<Vec<ort::value::DynValue>> {
        let (rows, _, width) = feats.dim();
        let frames: Vec<i64> = used.iter().copied().chain(std::iter::repeat(width)).take(rows).map(|n| n as i64).collect();
        let first = self.first.lock().unwrap_or_else(|e| e.into_inner()).take_if(|first| first.frames == frames && first.feats == feats);
        if let Some(first) = first {
            return Ok(first.found);
        }
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let mut why = None;
        if session.uses_gpu() {
            let all = Array1::from_vec(frames.clone());
            match session.run_on_card(ort::inputs!["audio_signal" => TensorRef::from_array_view(feats)?, "length" => TensorRef::from_array_view(&all)?]) {
                Ok(found) => {
                    self.works.store(session.uses_gpu(), Ordering::Relaxed);
                    return Ok(found);
                }
                Err(e) => why = Some(e),
            }
        }
        self.works.store(false, Ordering::Relaxed);
        // The processor needs no fixed size, and would work on what is empty for nothing.
        let (feats, frames) = (only_used(feats, used), Array1::from_vec(frames[..used.len()].to_vec()));
        let inputs = ort::inputs!["audio_signal" => TensorRef::from_array_view(&feats)?, "length" => TensorRef::from_array_view(&frames)?];
        match why {
            Some(why) => session.retry_on_processor(&why, inputs),
            None => session.run(inputs),
        }
    }
}

/// Without the empty rows, and as wide as the longest one.
fn only_used(feats: &Array3<f32>, used: &[usize]) -> Array3<f32> {
    let longest = used.iter().copied().max().unwrap_or(0);
    feats.slice(ndarray::s![..used.len(), .., ..longest]).to_owned()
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
    small: Arc<SmallModels>,
}

/// The small models that run on the processor.
#[derive(Default)]
pub struct SmallModels {
    pub(super) vad: Spare,
    pub(super) decoders: Spare,
    /// The features of the longest chunks, if they are known before the encoder is open.
    longest: Mutex<Vec<Array2<f32>>>,
}

/// Those that this job got ready, if it did.
pub(super) fn small_models(encoder: &Path) -> Arc<SmallModels> {
    let card = LAST.lock().unwrap_or_else(|e| e.into_inner()).upgrade();
    card.filter(|card| card.path == encoder).map(|card| card.small.clone()).unwrap_or_default()
}

impl Card {
    /// Opens it on a thread of its own: that can't be stopped halfway, and nobody has to wait for it.
    fn start(path: &Path, tracks: isize, open: impl FnOnce(&SmallModels) -> Option<Encoder> + Send + 'static) -> Arc<Self> {
        /// Says it even after a panic.
        struct Tell(Arc<Card>);
        impl Drop for Tell {
            fn drop(&mut self) {
                self.0.started(State::Failed);
            }
        }
        let card = Arc::new(Self {
            path: path.to_path_buf(),
            began: std::time::Instant::now(),
            tracks: tracks.into(),
            state: Mutex::new(State::Starting),
            changed: Condvar::new(),
            small: Default::default(),
        });
        let tell = Tell(card.clone());
        std::thread::spawn(move || {
            let tell = &tell; // All of it moves here.
            if let Some(encoder) = open(&tell.0.small) {
                tell.0.started(State::Open(Arc::new(encoder)));
            }
        });
        card
    }

    /// Nothing but the first word counts, and the last track may be over by now.
    fn started(&self, how: State) {
        let mut state = self.state();
        if matches!(*state, State::Starting) {
            *state = how;
        }
        drop(state);
        self.changed.notify_all();
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn track_is_recognized(&self) {
        if self.tracks.fetch_sub(1, Ordering::Relaxed) == 1 {
            *self.state() = State::Freed;
            self.small.vad.clear();
            self.small.decoders.clear();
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
    // Until it is freed, or a job that begins right now would take one that is not there any more.
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(card) = last.upgrade() {
        card.track_is_recognized();
    }
}

/// How many chunks get their features while the card is not ready yet: enough until the others follow.
const AHEAD: usize = 16;

impl Ready {
    /// The features of the longest chunks, if there is time for them because the card is not ready.
    pub(super) fn meanwhile(&self, audio: &[f32], chunks: &[SpeechChunk]) -> HashMap<usize, Array2<f32>> {
        if !matches!(*self.0.state(), State::Starting) {
            return HashMap::new();
        }
        let samples = |i: usize| &audio[chunks[i].start_sample..chunks[i].end_sample.min(audio.len())];
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(nemo_frames(samples(i).len())));
        order.truncate(AHEAD);
        let mut found = HashMap::new();
        for some in order.chunks(AHEAD / 2) {
            let made: Vec<_> = std::thread::scope(|s| {
                let threads: Vec<_> = some.iter().map(|&i| s.spawn(move || nemo_log_mel(samples(i), 1))).collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            if found.is_empty() {
                *self.0.small.longest.lock().unwrap_or_else(|e| e.into_inner()) = made.iter().take(4).cloned().collect();
            }
            found.extend(some.iter().copied().zip(made));
        }
        found
    }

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
    let card = Card::start(path, tracks.map_or(1, |n| n as isize), move |small| {
        Encoder::start(&of, threads, &small.longest).inspect_err(|e| tracing::warn!("The graphics card did not get ready: {e:#}")).ok()
    });
    *last = Arc::downgrade(&card);
    {
        let (is_early, of, small, dir) = (tracks.is_some(), Arc::downgrade(&card), card.small.clone(), path.parent().unwrap_or(Path::new("")).to_path_buf());
        std::thread::spawn(move || {
            // Otherwise somebody looks for speech already.
            if is_early {
                crate::audio::vad::get_ready(&small.vad, || needs_models(&of));
            }
            open_while(|| needs_models(&of), decoder_threads(), &small.decoders, || open_decoder(&dir));
        });
    }
    Some(Ready(card))
}

/// The card's time for a batch of this size, in milliseconds. One it did not just have takes longer,
/// and never less than about 50, whether it is 4 rows or 32. Measured on an RTX 5070 Ti.
fn cost((rows, width): (usize, usize), is_new: bool) -> f64 {
    let known = 7.0 + 0.00355 * (rows * width) as f64;
    if is_new { known.max(46.0) + 9.0 } else { known }
}

/// Which pieces go to the card together, by their lengths in frames: the way that takes it the least
/// time. The longest come first. `known` is a size (rows, width) that the card has just had.
fn plan(frames: &[usize], longest_at_once: usize, known: Option<(usize, usize)>) -> Vec<Batch> {
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(frames[i]));
    // From the end: the time for all from this one on, and the size and number of the next batches.
    let mut best = vec![(0.0, (0, 0), 0); order.len() + 1];
    for from in (0..order.len()).rev() {
        let width = frames[order[from]].next_multiple_of(32);
        let left = order.len() - from;
        let mut sizes = vec![(((longest_at_once * LONGEST / width).clamp(1, left), width), true)];
        sizes.extend(known.filter(|known| from == 0 && known.1 >= width).map(|known| (known, false)));
        best[from].0 = f64::INFINITY;
        for (size, is_new) in sizes {
            for count in 1..=left.div_ceil(size.0) {
                let time = cost(size, is_new) + (count - 1) as f64 * cost(size, false) + best[(from + count * size.0).min(order.len())].0;
                if time < best[from].0 {
                    best[from] = (time, size, count);
                }
            }
        }
    }
    let (mut batches, mut from) = (Vec::new(), 0);
    while from < order.len() {
        let (_, (rows, width), count) = best[from];
        let own = &order[from..(from + count * rows).min(order.len())];
        batches.extend(own.chunks(rows).map(|chunks| Batch { width, rows, chunks: chunks.to_vec() }));
        from += own.len();
    }
    batches
}

/// Not once its job is over. The program may even be about to end, and it can crash while a model is
/// being opened.
fn needs_models(card: &Weak<Card>) -> bool {
    card.upgrade().is_some_and(|card| !matches!(*card.state(), State::Freed))
}

fn open_decoder(model_dir: &Path) -> Result<Session> {
    create_ort_session(&model_dir.join("decoder_joint-model.int8.onnx"), 1, false)
}

fn decoder_threads() -> usize {
    (crate::compute::max_threads() / 2).clamp(1, 10)
}

/// What the encoder made of one batch.
struct Encoded {
    /// (chunks, dim, width)
    values: Vec<ort::value::DynValue>,
    dim: usize,
    width: usize,
    steps: Vec<usize>,
}

/// The two models that turn features into words.
trait Models: Sync {
    type Encoded: Send + Sync;
    type Decoder;
    /// `used` is the length of each row that holds something.
    fn encode(&self, feats: &Array3<f32>, used: &[usize]) -> Result<Self::Encoded>;
    fn open(&self) -> Result<Self::Decoder>;
    fn decode(&self, decoder: &mut Self::Decoder, all: &Self::Encoded, rows: std::ops::Range<usize>) -> Result<Vec<Tokens>>;
    fn close(&self, _: Self::Decoder) {}
    fn on_card(&self) -> bool {
        true
    }
}

struct Parakeet<'a> {
    encoder: &'a Encoder,
    /// Decoders that are open.
    spare: &'a Spare,
    model_dir: &'a Path,
    words: usize,
    cancel: &'a AtomicBool,
}

impl Models for Parakeet<'_> {
    type Encoded = Encoded;
    type Decoder = Session;

    fn encode(&self, feats: &Array3<f32>, used: &[usize]) -> Result<Encoded> {
        let values = self.encoder.run(feats, used)?;
        let shape = values[0].try_extract_tensor::<f32>()?.0;
        let (dim, width) = (shape[1] as usize, shape[2] as usize);
        // Without what was heard in the padding.
        let steps = values[1].try_extract_tensor::<i64>()?.1.iter().map(|&n| (n as usize).min(width)).collect();
        Ok(Encoded { values, dim, width, steps })
    }

    fn open(&self) -> Result<Session> {
        self.spare.take(|| open_decoder(self.model_dir))
    }

    fn decode(&self, decoder: &mut Session, all: &Encoded, rows: std::ops::Range<usize>) -> Result<Vec<Tokens>> {
        let (_, values) = all.values[0].try_extract_tensor::<f32>()?;
        let size = all.dim * all.width;
        let values = &values[rows.start * size..rows.end * size];
        let frame = |row: usize, t: usize, out: &mut [f32]| {
            let own = &values[row * size..][..size];
            out.iter_mut().enumerate().for_each(|(d, v)| *v = own[d * all.width + t]);
        };
        decode_tdt(decoder, &all.steps[rows], all.dim, frame, self.words, self.cancel)
    }

    fn close(&self, decoder: Session) {
        self.spare.put(decoder);
    }

    fn on_card(&self) -> bool {
        self.encoder.works.load(Ordering::Relaxed)
    }
}

/// Takes the parts to listen to again. It closes when all are decoded.
type Again = Sender<Vec<Piece>>;

/// What one thread looks for words in: some rows of a batch, and the pieces they hold.
struct ToDecode<E> {
    all: Arc<E>,
    rows: std::ops::Range<usize>,
    pieces: Vec<Piece>,
    again: Again,
}

/// Parts that are listened to again together.
struct Group {
    pieces: Vec<Piece>,
    used: Vec<usize>,
    feats: Array3<f32>,
    again: Again,
}

/// How far it is. What is listened to again is known only later, and gets a tenth.
#[derive(Default)]
struct Progress {
    chunks: std::sync::atomic::AtomicUsize,
    /// Those that are found, and those that are done.
    parts: [std::sync::atomic::AtomicUsize; 2],
}

impl Progress {
    fn share(&self, total: usize) -> f32 {
        let [found, done] = [0, 1].map(|i| self.parts[i].load(Ordering::Relaxed) as f32);
        let again = if found > 0.0 { 0.9 + 0.1 * done / found } else { 1.0 };
        self.chunks.load(Ordering::Relaxed) as f32 / total.max(1) as f32 * again
    }
}

/// Puts the parts that `found` brings into groups and makes their features, round after round. It
/// waits for all parts of a round: the card takes nearly as long for a few short ones as for many.
fn gather(audio: &[f32], (longest_at_once, only_width): (usize, Option<usize>), mut found: std::sync::mpsc::Receiver<Vec<Piece>>, groups: SyncSender<Group>, progress: &Progress) {
    let mut allowance = Allowance::default();
    let makers = (crate::compute::max_threads() / 2).max(1);
    loop {
        let (again, next) = channel();
        let mut parts: Vec<Piece> = found.iter().flatten().collect();
        // In the order the processor takes them, whoever is done first. So the same recording gives the
        // same words each time and everywhere.
        parts.sort_by_key(|part| (part.chunk, part.sound.start_sample));
        parts.retain(|part| allowance.allows(part));
        if parts.is_empty() {
            return;
        }
        progress.parts[0].fetch_add(parts.len(), Ordering::Relaxed);
        let frames: Vec<usize> = parts.iter().map(|part| nemo_frames(part.sound.end_sample - part.sound.start_sample)).collect();
        let batches = match only_width {
            Some(width) => (0..parts.len()).map(|i| Batch { width, rows: 1, chunks: vec![i] }).collect(),
            None => plan(&frames, longest_at_once, None),
        };
        if std::env::var_os("SPEECH_TIMING").is_some() {
            eprintln!("[TIMING] parakeet: {} batches with parts to listen to again", batches.len());
        }
        for batch in batches {
            let pieces: Vec<Piece> = batch.chunks.iter().map(|&i| parts[i]).collect();
            let mut feats = Array3::zeros((batch.rows, 128, batch.width));
            let each = pieces.len().div_ceil(makers);
            std::thread::scope(|s| {
                for (mut rows, pieces) in feats.axis_chunks_iter_mut(ndarray::Axis(0), each).zip(pieces.chunks(each)) {
                    s.spawn(move || for (mut row, piece) in rows.outer_iter_mut().zip(pieces) {
                        let own = nemo_log_mel(&audio[piece.sound.start_sample..piece.sound.end_sample], 1);
                        row.slice_mut(ndarray::s![.., ..own.ncols()]).assign(&own);
                    });
                }
            });
            let used = batch.chunks.iter().map(|&i| frames[i]).collect();
            // Nobody takes it when the job was canceled or failed.
            if groups.send(Group { pieces, used, feats, again: again.clone() }).is_err() {
                return;
            }
        }
        drop(again);
        found = next;
    }
}
/// The words of all chunks. `spare` holds open decoders, and
/// `ahead` the features of some chunks, if they were made before.
#[allow(clippy::too_many_arguments)]
pub(super) fn transcribe(
    search: &Search,
    chunks: &[SpeechChunk],
    encoder: &Encoder,
    spare: &Spare,
    ahead: &HashMap<usize, Array2<f32>>,
    model_dir: &Path,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(f32, &str),
) -> Result<Vec<AsrSegment>> {
    let models = Parakeet { encoder, spare, model_dir, words: search.vocab.len(), cancel };
    listen_together(search, chunks, &models, (encoder.longest_at_once, encoder.only_width), ahead, cancel, on_progress)
}

fn listen_together<M: Models>(
    search: &Search,
    chunks: &[SpeechChunk],
    models: &M,
    (longest_at_once, only_width): (usize, Option<usize>),
    ahead: &HashMap<usize, Array2<f32>>,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(f32, &str),
) -> Result<Vec<AsrSegment>> {
    let began = std::time::Instant::now();
    let audio = search.audio;
    let samples = |sound: &SpeechChunk| &audio[sound.start_sample..sound.end_sample.min(audio.len())];
    let used: Vec<usize> = (0..chunks.len()).filter(|&i| samples(&chunks[i]).len() >= SHORTEST).collect();
    let frames: Vec<usize> = used.iter().map(|&i| nemo_frames(samples(&chunks[i]).len())).collect();
    // The one it was started with.
    let batches = match only_width {
        Some(width) => (0..frames.len()).map(|i| Batch { width, rows: 1, chunks: vec![i] }).collect(),
        None => plan(&frames, longest_at_once, Some((longest_at_once, LONGEST))),
    };
    let (total, threads) = (used.len(), crate::compute::max_threads());
    let (next, progress) = (std::sync::atomic::AtomicUsize::new(0), Progress::default());
    // Two tracks can be here at the same time.
    let (makers, decoders) = ((threads / 4).clamp(1, 5), decoder_threads().min(total.max(1)));

    let mut heard = std::thread::scope(|s| {
        // Few wait for the card: the features of a batch are 6 MB.
        let (made, to_encode) = sync_channel::<(usize, Array3<f32>)>(3);
        let (grouped, to_hear_again) = sync_channel::<Group>(3);
        let (again, found) = channel();
        let (encoded, to_decode) = channel::<ToDecode<M::Encoded>>();
        let to_decode = Arc::new(Mutex::new(to_decode));
        let (batches, used, frames, next, progress) = (&batches, &used, &frames, &next, &progress);

        for _ in 0..makers {
            let made = made.clone();
            s.spawn(move || loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                let Some(batch) = batches.get(n) else { break };
                let mut feats = Array3::zeros((batch.rows, 128, batch.width));
                // The card has nothing to do before the first one, so all make that together.
                let each = if n == 0 { batch.chunks.len().div_ceil(makers) } else { batch.chunks.len() };
                let threads = if n == 0 { (threads / batch.chunks.len() / 2).clamp(1, 4) } else { 1 };
                std::thread::scope(|s| {
                    for (mut rows, own) in feats.axis_chunks_iter_mut(ndarray::Axis(0), each).zip(batch.chunks.chunks(each)) {
                        s.spawn(move || for (mut row, &i) in rows.outer_iter_mut().zip(own) {
                            let mut row = row.slice_mut(ndarray::s![.., ..frames[i]]);
                            match ahead.get(&used[i]) {
                                Some(feats) => row.assign(feats),
                                None => row.assign(&nemo_log_mel(samples(&chunks[used[i]]), threads)),
                            }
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
        s.spawn(move || gather(audio, (longest_at_once, only_width), found, grouped, progress));

        let card = s.spawn(move || -> Result<()> {
            let (started, mut busy) = (std::time::Instant::now(), Duration::ZERO);
            let mut run = |feats: Array3<f32>, used: Vec<usize>, pieces: Vec<Piece>, again: &Again| -> Result<bool> {
                if cancel.load(Ordering::Relaxed) {
                    return Err(anyhow!("Transcription canceled"));
                }
                let at = std::time::Instant::now();
                let all = Arc::new(models.encode(&feats, &used)?);
                busy += at.elapsed();
                // Nobody takes them after a failure. The decoders say why.
                Ok(pieces.chunks(TOGETHER).enumerate().all(|(n, pieces)| {
                    let first = n * TOGETHER;
                    encoded.send(ToDecode { all: all.clone(), rows: first..first + pieces.len(), pieces: pieces.to_vec(), again: again.clone() }).is_ok()
                }))
            };
            for (n, feats) in to_encode {
                let own = &batches[n].chunks;
                let pieces = own.iter().map(|&i| Piece { chunk: used[i], sound: chunks[used[i]], before: 0 }).collect();
                if !run(feats, own.iter().map(|&i| frames[i]).collect(), pieces, &again)? {
                    return Ok(());
                }
            }
            drop(again);
            for Group { pieces, used, feats, again } in to_hear_again {
                if !run(feats, used, pieces, &again)? {
                    return Ok(());
                }
            }
            if std::env::var_os("SPEECH_TIMING").is_some() {
                eprintln!("[TIMING] parakeet: {} batches, card busy {:.2}s of {:.2}s", batches.len(), busy.as_secs_f64(), started.elapsed().as_secs_f64());
            }
            Ok(())
        });

        let workers: Vec<_> = (0..decoders).map(|_| {
            let to_decode = to_decode.clone();
            s.spawn(move || -> Result<Vec<(Piece, Tokens)>> {
                let mut decoder = models.open()?;
                let mut found = Vec::new();
                loop {
                    let Ok(ToDecode { all, rows, pieces, again }) = to_decode.lock().unwrap_or_else(|e| e.into_inner()).recv() else { break };
                    let emitted = models.decode(&mut decoder, &all, rows)?;
                    let parts: Vec<Piece> = pieces.iter().zip(&emitted).flat_map(|(piece, tokens)| unheard(search, piece, tokens)).collect();
                    let is_part = pieces[0].before > 0;
                    if is_part { &progress.parts[1] } else { &progress.chunks }.fetch_add(pieces.len(), Ordering::Relaxed);
                    // Nobody takes them when the job was canceled or failed.
                    let _ = again.send(parts);
                    found.extend(pieces.into_iter().zip(emitted));
                }
                models.close(decoder);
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
        let mut share = 0.0_f32;
        while all_ended.recv_timeout(Duration::from_millis(100)) == Err(RecvTimeoutError::Timeout) {
            // More parts can turn up.
            share = share.max(progress.share(total));
            let done = progress.chunks.load(Ordering::Relaxed);
            on_progress(0.10 + 0.88 * share, &format!("Transcribing chunk {done}/{total} · {}", if models.on_card() { "NVIDIA GPU" } else { "CPU" }));
        }
        let (card, results) = results.join().unwrap();
        if std::env::var_os("SPEECH_TIMING").is_some() {
            eprintln!("[TIMING] parakeet: {total} chunks done after {:.2}s", began.elapsed().as_secs_f64());
        }
        card?;
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }
        Ok(results.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect::<Vec<_>>())
    })?;
    // First each chunk, then what was heard in its parts.
    heard.sort_by_key(|(piece, _)| (piece.chunk, piece.before));
    if std::env::var_os("SPEECH_TIMING").is_some() {
        for round in 0..=search.rounds {
            let own: Vec<_> = heard.iter().filter(|(piece, _)| piece.before == round).collect();
            let words = own.iter().map(|(_, found)| found.iter().filter(|&&(_, token)| begins_word(search.vocab, token)).count());
            let secs: f64 = own.iter().map(|(piece, _)| piece.sound.end_secs() - piece.sound.start_secs()).sum();
            eprintln!("[TIMING] parakeet: round {round}: {} pieces of {secs:.0}s, {} with words, {} words", own.len(), words.clone().filter(|&n| n > 0).count(), words.sum::<usize>());
        }
    }
    let mut heard = heard.into_iter().peekable();
    let mut segments = Vec::new();
    while let Some((whole, emitted)) = heard.next() {
        let parts = std::iter::from_fn(|| heard.next_if(|(part, _)| part.chunk == whole.chunk)).collect();
        segments.extend(to_segment(put_together(emitted, search.vocab, &whole.sound, parts), search.vocab, &whole.sound));
    }
    Ok(segments)
}
/// Hears a word every half second, but nothing in the second half of anything over ten seconds.
#[cfg(test)]
struct Fake {
    only_width: Option<usize>,
    /// How many batches work.
    works: std::sync::atomic::AtomicIsize,
    decodes: std::sync::atomic::AtomicIsize,
    frames: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl Models for Fake {
    type Encoded = Vec<usize>;
    type Decoder = ();

    fn encode(&self, feats: &Array3<f32>, used: &[usize]) -> Result<Vec<usize>> {
        let (rows, _, width) = feats.dim();
        assert!(used.len() <= rows && used.iter().all(|&n| n <= width) && self.only_width.is_none_or(|only| (rows, width) == (1, only)));
        assert!(feats.outer_iter().zip(used).all(|(row, &n)| row.slice(ndarray::s![.., n..]).iter().all(|&v| v == 0.0)), "padding");
        self.frames.fetch_add(used.iter().sum(), Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(1));
        if self.works.fetch_sub(1, Ordering::Relaxed) > 0 { Ok(used.to_vec()) } else { Err(anyhow!("the card is gone")) }
    }

    fn open(&self) -> Result<()> {
        Ok(())
    }

    fn decode(&self, _: &mut (), all: &Vec<usize>, rows: std::ops::Range<usize>) -> Result<Vec<Tokens>> {
        if self.decodes.fetch_sub(1, Ordering::Relaxed) <= 0 {
            return Err(anyhow!("no words"));
        }
        Ok(all[rows].iter().map(|&n| (0..if n > 1000 { n / 16 } else { n / 8 }).step_by(6).map(|step| (step, 0)).collect()).collect())
    }
}

#[test]
fn the_card_listens_again_and_always_ends() {
    let sr = TARGET_SAMPLE_RATE as usize;
    let audio = vec![0.0; 300 * sr];
    let chunks: Vec<_> = [(0, 29), (30, 41), (50, 53), (60, 88), (90, 119), (120, 149), (150, 179), (200, 225), (230, 259)]
        .map(|(from, to)| SpeechChunk { start_sample: from * sr, end_sample: to * sr }).to_vec();
    let vocab = ["\u{2581}word".to_string()];
    let search = Search { audio: &audio, probs: &[], vocab: &vocab, rounds: ROUNDS };
    let run = |only_width: Option<usize>, works: isize, decodes: isize, cancel: bool| {
        let fake = Fake { only_width, works: works.into(), decodes: decodes.into(), frames: 0.into() };
        let mut shares = Vec::new();
        let found = listen_together(&search, &chunks, &fake, (4, only_width), &HashMap::new(), &cancel.into(), &mut |share, _| shares.push(share));
        assert!(shares.windows(2).all(|two| two[0] <= two[1]) && shares.iter().all(|s| (0.0..=0.981).contains(s)), "{shares:?}");
        found.map(|segments| (segments, fake.frames.into_inner()))
    };
    let (found, frames) = run(None, isize::MAX, isize::MAX, false).unwrap();
    assert_eq!(found.len(), chunks.len());
    for (segment, chunk) in found.iter().zip(&chunks) {
        let times: Vec<f64> = [chunk.start_secs()].into_iter().chain(segment.words.iter().map(|w| w.start)).chain([chunk.end_secs()]).collect();
        assert!(times.windows(2).all(|two| two[0] <= two[1] && two[1] - two[0] < 1.0), "nothing is left out: {times:?}");
    }
    // Nothing is heard more than twice: 212 seconds and the second halves of the long ones.
    assert!((29_000..33_000).contains(&frames), "{frames}");
    let texts = |found: &[AsrSegment]| found.iter().map(|s| s.text.clone()).collect::<Vec<_>>();
    assert_eq!(texts(&run(Some(3001), isize::MAX, isize::MAX, false).unwrap().0), texts(&found), "one after another");
    // Whatever fails, and whenever, it says so.
    for n in 0..5 {
        assert!(run(None, n, isize::MAX, false).unwrap_err().to_string().contains("the card is gone"), "{n}");
        assert!(run(None, isize::MAX, n, false).unwrap_err().to_string().contains("no words"), "{n}");
    }
    assert!(run(None, isize::MAX, isize::MAX, true).is_err(), "canceled");
}

/// Even where a chunk has more parts than are allowed, and the card gets them in another order.
#[test]
fn the_card_hears_the_same_as_one_chunk_after_another() {
    /// Hears one word in anything up to 3 seconds, where depends on the length, and nothing in longer ones.
    struct Deaf;
    fn words(frames: usize) -> Tokens {
        if frames > 300 { Vec::new() } else { vec![(frames % 7, 0)] }
    }
    impl Models for Deaf {
        type Encoded = Vec<usize>;
        type Decoder = ();
        fn encode(&self, _: &Array3<f32>, used: &[usize]) -> Result<Vec<usize>> {
            Ok(used.to_vec())
        }
        fn open(&self) -> Result<()> {
            Ok(())
        }
        fn decode(&self, _: &mut (), all: &Vec<usize>, rows: std::ops::Range<usize>) -> Result<Vec<Tokens>> {
            Ok(all[rows].iter().map(|&n| words(n)).collect())
        }
    }
    let sr = TARGET_SAMPLE_RATE as usize;
    // Loud here and quiet there, so that the parts are not all of one length.
    let audio: Vec<f32> = (0..200 * sr).map(|i| ((i / 4_000 * 7919) % 101) as f32 / 101.0).collect();
    let chunks: Vec<_> = [(0, 30), (31, 60), (61, 83), (90, 120), (121, 149), (160, 190)]
        .map(|(from, to)| SpeechChunk { start_sample: from * sr, end_sample: to * sr }).to_vec();
    let vocab = ["\u{2581}word".to_string()];
    let search = Search { audio: &audio, probs: &[], vocab: &vocab, rounds: ROUNDS };
    let mut most = 0;
    let alone: Vec<_> = chunks.iter().filter_map(|chunk| {
        let mut count = 0;
        let heard = listen_until_heard(&search, chunk, |sound| { count += 1; Ok(words(nemo_frames(sound.end_sample - sound.start_sample))) }).unwrap();
        most = most.max(count);
        to_segment(heard, &vocab, chunk)
    }).collect();
    assert_eq!(most, 1 + Allowance::MOST, "the limit counts");
    for (at_once, only_width) in [(4, None), (1, None), (4, Some(3001))] {
        let together = listen_together(&search, &chunks, &Deaf, (at_once, only_width), &HashMap::new(), &false.into(), &mut |_, _| {}).unwrap();
        assert_eq!(format!("{together:?}"), format!("{alone:?}"), "{at_once} {only_width:?}");
    }
}

#[test]
fn progress_leaves_room_for_what_is_heard_again() {
    let progress = Progress::default();
    progress.chunks.store(5, Ordering::Relaxed);
    assert_eq!(progress.share(10), 0.5);
    progress.chunks.store(10, Ordering::Relaxed);
    assert_eq!(progress.share(10), 1.0, "nothing to listen to again");
    progress.parts[0].store(4, Ordering::Relaxed);
    assert_eq!(progress.share(10), 0.9);
    progress.parts[1].store(2, Ordering::Relaxed);
    assert!((progress.share(10) - 0.95).abs() < 1e-6);
}

#[test]
fn the_processor_gets_nothing_empty() {
    let feats = Array3::from_shape_fn((4, 128, 752), |(row, bin, t)| (row * 1000 + bin + t) as f32);
    let small = only_used(&feats, &[300, 512]);
    assert_eq!(small.dim(), (2, 128, 512));
    assert!(small.is_standard_layout() && small[[1, 5, 511]] == feats[[1, 5, 511]]);
}
#[test]
fn every_chunk_is_in_one_batch_it_fits_in() {
    let frames: Vec<usize> = (0..200).map(|i| (i * 7919) % 2990 + 12).collect();
    for at_once in [1, 2, 4] {
        for known in [None, Some((at_once, LONGEST))] {
            let batches = plan(&frames, at_once, known);
            let mut seen: Vec<_> = batches.iter().flat_map(|b| b.chunks.clone()).collect();
            seen.sort();
            assert_eq!(seen, (0..200).collect::<Vec<_>>());
            for b in &batches {
                assert!(b.chunks.iter().all(|&i| frames[i] <= b.width), "{b:?}");
                assert!(b.chunks.len() <= b.rows && b.rows * b.width <= at_once * LONGEST, "{b:?}");
            }
            let filled = frames.iter().sum::<usize>() as f64 / batches.iter().map(|b| b.rows * b.width).sum::<usize>() as f64;
            assert!(filled > 0.8, "{at_once}: {filled}");
        }
    }
    let sizes = |frames: &[usize], known| plan(frames, 4, known).iter().map(|b| (b.rows, b.width, b.chunks.len())).collect::<Vec<_>>();
    let known = Some((4, LONGEST));
    assert_eq!(sizes(&[3500], known), [(1, 3520, 1)], "longer than any chunk should be");
    assert_eq!(sizes(&[vec![2900; 8], vec![700; 3]].concat(), known), [(4, LONGEST, 4), (4, LONGEST, 4), (4, LONGEST, 3)], "a new size for so few would take longer");
    assert_eq!(sizes(&[700; 40], known), [(17, 704, 17), (17, 704, 17), (17, 704, 6)]);
    assert!(plan(&[], 4, known).is_empty());
}

#[test]
fn waiting_for_the_card_always_ends() {
    let (go, wait) = channel::<()>();
    let (soon, long, never) = (Duration::from_millis(60), Duration::from_secs(60), AtomicBool::new(false));
    let slow = Ready(Card::start(Path::new("slow"), 1, move |_| { let _ = wait.recv(); None }));
    assert!(matches!(slow.wait(soon, &never), Ok((None, true))), "too slow");
    let began = std::time::Instant::now();
    assert!(slow.wait(long, &AtomicBool::new(true)).is_err(), "canceled");
    assert!(!slow.0.has_failed());
    drop(go);
    assert!(matches!(slow.wait(long, &never), Ok((None, false))), "it can't");
    assert!(slow.0.has_failed());
    let panics = Ready(Card::start(Path::new("panics"), 1, |_| panic!("on purpose")));
    assert!(matches!(panics.wait(long, &never), Ok((None, false))));
    assert!(began.elapsed() < Duration::from_secs(30));
}

#[test]
fn the_last_track_frees_the_card() {
    let (go, wait) = channel::<()>();
    let ready = Ready(Card::start(Path::new("two tracks"), 2, move |_| { let _ = wait.recv(); None }));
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

#[cfg(windows)]
#[test]
fn no_more_small_models_are_opened_after_the_job() {
    let spare = Spare::default();
    let left = || spare.0.lock().unwrap().len();
    // The job is over while the third one is being opened.
    let start = || {
        let (go, wait) = channel::<()>();
        (Card::start(Path::new("small"), 1, move |_| { let _ = wait.recv(); None }), go)
    };
    let opens = |card: &Weak<Card>, over: &dyn Fn()| {
        let opened = std::cell::Cell::new(0);
        open_while(|| needs_models(card), 9, &spare, || {
            opened.set(opened.get() + 1);
            if opened.get() == 3 {
                over();
            }
            crate::compute::warm_up::tiny()
        });
        opened.get()
    };
    let (card, _go) = start();
    assert_eq!((opens(&Arc::downgrade(&card), &|| {}), left()), (9, 9));
    spare.clear();
    assert_eq!((opens(&Arc::downgrade(&card), &|| card.track_is_recognized()), left()), (3, 0), "the last track is done");
    let (card, go) = start();
    let weak = Arc::downgrade(&card);
    let held = std::cell::RefCell::new(Some((card, go)));
    let over = || {
        held.take();
        while weak.strong_count() > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    assert_eq!((opens(&weak, &over), left()), (3, 0), "canceled");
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
