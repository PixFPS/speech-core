//! Shared local inference policy. Each session can fall back independently.
use anyhow::{Context, Result};
use ort::{
    session::{Session as OrtSession, SessionInputs},
    value::DynValue,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[cfg(windows)]
mod allow_zero;
#[cfg(windows)]
pub(crate) mod warm_up;
pub(crate) mod refusals;
#[cfg(test)]
mod found3;
pub use refusals::is_refused;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Separation {
    #[default]
    Fast,
    Detailed,
}

pub fn max_threads() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(8)
}

pub fn default_threads() -> usize {
    (max_threads() / 2).clamp(2, 12).min(max_threads())
}

/// How many tracks of one recording to transcribe at the same time. Two on an NVIDIA GPU
/// with room left for what both need, otherwise one: a GPU that runs out of
/// memory, or a CPU that is already busy, would only get slower. Asks the driver what is
/// free right now, so call it as a job starts.
pub fn tracks_at_once(backend: crate::models::AsrBackend, use_gpu: bool) -> usize {
    use crate::models::{gpu_pack, AsrBackend::*};
    let needed_mb = match backend {
        // Both tracks share one copy of it.
        ParakeetOnnx if gpu_pack::is_active() => 7_000,
        WhisperCpp if cfg!(feature = "vulkan") => 10_000,
        _ => return 1,
    };
    if use_gpu { fit(gpu_pack::free_memory_mb(), needed_mb) } else { 1 }
}

fn fit(free_mb: u64, needed_mb: u64) -> usize {
    if free_mb >= needed_mb { 2 } else { 1 }
}


/// What a model needs to run on a graphics card.
#[derive(Clone, Copy, PartialEq)]
enum Needs {
    Any,
    /// See [`allow_zero`]. Only for a model in which no size is ever 0.
    NoZeroSizes,
    /// Fails on DirectML, or is slower there than on the processor.
    Nvidia,
    /// See [`Session::soon_open`].
    SoonOpen,
}

/// Where the next session for this model will run: "CUDA", "DirectML" or "CPU".
pub fn expected_backend(model: &Path, use_gpu: bool) -> &'static str {
    match use_gpu && cfg!(windows) {
        true if crate::models::gpu_pack::is_active() && !is_refused(model, "CUDA") => "CUDA",
        true if !is_refused(model, "DirectML") => "DirectML",
        _ => "CPU",
    }
}

pub struct Session {
    inner: OrtSession,
    path: PathBuf,
    threads: usize,
    needs: Needs,
    /// A first run on the graphics card worked.
    proved: bool,
    gpu: bool,
    /// A failure of the card is an error.
    only_card: bool,
    backend: &'static str,
}

static BACKENDS_USED: std::sync::Mutex<Vec<(String, &'static str)>> = std::sync::Mutex::new(Vec::new());

/// Which execution provider each model file opened with in this process, in order.
/// For diagnostics and smoke tests: the last entry for a file is the one in use.
pub fn backends_used() -> Vec<(String, &'static str)> {
    BACKENDS_USED.lock().map(|v| v.clone()).unwrap_or_default()
}

/// CUDA takes many seconds to load, but only once.
pub(crate) fn cuda_has_started() -> bool {
    BACKENDS_USED.lock().is_ok_and(|used| used.iter().any(|(_, backend)| *backend == "CUDA"))
}

fn record_backend(path: &Path, backend: &'static str) {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    tracing::info!("{name} runs on {backend}");
    if let Ok(mut used) = BACKENDS_USED.lock() {
        used.push((name, backend));
    }
}

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq)]
enum GpuBackend {
    Cuda,
    DirectMl,
    Cpu,
}

impl Session {
    #[cfg(windows)]
    fn builder(threads: usize, backend: GpuBackend, needs: Needs) -> Result<ort::session::builder::SessionBuilder> {
        #[cfg(test)]
        anyhow::ensure!(matches!(backend, GpuBackend::Cpu) || !NO_GPU.load(std::sync::atomic::Ordering::Relaxed), "No GPU");
        let builder = OrtSession::builder(environment()?)?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_op_spinning(false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(match backend {
            GpuBackend::Cuda => {
                use ort::ep::CUDA;
                // By default it tries every way to run a convolution, again for each new size of input.
                // That took longer than the transcription.
                let provider = CUDA::default()
                    // The other way to lay out sound is a little faster for Parakeet, above all with short
                    // pieces. It rounds differently, so the other models keep what they were tried with.
                    .with_conv1d_pad_to_nc1d(needs == Needs::NoZeroSizes)
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                    // Otherwise it takes twice as much memory each time it needs more.
                    .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                    .build()
                    .error_on_failure();
                builder
                    .with_execution_providers([provider])
                    .map_err(|e| anyhow::anyhow!("{e}"))?
            }
            GpuBackend::DirectMl => {
                use ort::ep::{directml::PerformancePreference, DirectML};
                let provider = DirectML::default()
                    .with_performance_preference(PerformancePreference::HighPerformance)
                    .build()
                    .error_on_failure();
                builder
                    .with_parallel_execution(false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .with_memory_pattern(false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .with_execution_providers([provider])
                    .map_err(|e| anyhow::anyhow!("{e}"))?
            }
            // All but the last step, which turns the weights of a 16-bit model into 32 bits.
            GpuBackend::Cpu if needs == Needs::SoonOpen => builder
                .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            GpuBackend::Cpu => builder,
        })
    }

    #[cfg(windows)]
    fn open_with(path: &Path, threads: usize, backend: GpuBackend, needs: Needs) -> Result<OrtSession> {
        let mut builder = Self::builder(threads, backend, needs)?;
        if backend == GpuBackend::DirectMl && needs == Needs::NoZeroSizes {
            return allow_zero::with_flag_off(path, |model| Ok(builder.commit_from_memory(model)?))
                .with_context(|| format!("Loading {}", path.display()));
        }
        builder
            .commit_from_file(path)
            .with_context(|| format!("Loading {}", path.display()))
    }

    fn open(path: &Path, threads: usize, gpu: bool, needs: Needs) -> Result<(OrtSession, &'static str)> {
        #[cfg(windows)]
        {
            if !gpu {
                return Ok((Self::open_with(path, threads, GpuBackend::Cpu, needs)?, "CPU"));
            }
            // CUDA needs the NVIDIA GPU pack. DirectML runs on any card, but not every model.
            if !is_refused(path, "CUDA") {
                match Self::open_with(path, threads, GpuBackend::Cuda, needs) {
                    Ok(sess) => return Ok((sess, "CUDA")),
                    Err(e) => tracing::debug!("CUDA unavailable for {}: {e:#}", path.display()),
                }
            }
            let mut failed = None;
            if needs != Needs::Nvidia && !is_refused(path, "DirectML") {
                match Self::open_with(path, threads, GpuBackend::DirectMl, needs) {
                    Ok(sess) => return Ok((sess, "DirectML")),
                    Err(e) => {
                        tracing::warn!("DirectML unavailable for {} ({e:#}). Using CPU.", path.display());
                        failed = Some(format!("{e:#}"));
                    }
                }
            }
            let session = Self::open_with(path, threads, GpuBackend::Cpu, needs)?;
            if let Some(reason) = failed {
                refusals::refused(path, "DirectML", &reason);
            }
            Ok((session, "CPU"))
        }
        #[cfg(not(windows))]
        {
            let _ = (gpu, needs);
            let mut builder = OrtSession::builder(environment()?)?
                .with_intra_threads(threads)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_intra_op_spinning(false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok((
                builder
                    .commit_from_file(path)
                    .with_context(|| format!("Loading {}", path.display()))?,
                "CPU",
            ))
        }
    }

    pub fn new(path: &Path, threads: usize, gpu: bool) -> Result<Self> {
        Self::make(path, threads, gpu, Needs::Any)
    }

    /// For a model in which no size is ever 0, so that it runs on DirectML too even if its
    /// export says that one could be.
    pub fn without_zero_sizes(path: &Path, threads: usize, gpu: bool) -> Result<Self> {
        Self::make(path, threads, gpu, Needs::NoZeroSizes)
    }

    /// On an NVIDIA card with the GPU pack, otherwise on the processor. For a model that
    /// DirectML can't run or runs slower than the processor does.
    pub fn on_nvidia(path: &Path, threads: usize, gpu: bool) -> Result<Self> {
        Self::make(path, threads, gpu, Needs::Nvidia)
    }

    /// A 16-bit model on the processor, for a short job: it is open in less than half the time, but
    /// then takes a third longer for each run.
    pub fn soon_open(path: &Path, threads: usize) -> Result<Self> {
        Self::make(path, threads, false, Needs::SoonOpen)
    }

    /// Only on CUDA. An error if it can't be opened there.
    #[cfg(windows)]
    pub fn on_cuda(path: &Path, threads: usize) -> Result<Self> {
        let threads = threads.clamp(1, max_threads());
        // On a thread of its own, and nobody waits for it.
        std::thread::spawn(warm_up::warm_up_cuda);
        let inner = Self::open_with(path, threads, GpuBackend::Cuda, Needs::NoZeroSizes)?;
        record_backend(path, "CUDA");
        Ok(Self { inner, path: path.into(), threads, needs: Needs::NoZeroSizes, proved: false, gpu: true, only_card: false, backend: "CUDA" })
    }

    #[cfg(not(windows))]
    pub fn on_cuda(path: &Path, _threads: usize) -> Result<Self> {
        anyhow::bail!("The model {} can't run on CUDA here", path.display())
    }

    /// Like `run`, but an error if the card fails. For a trial, which is not worth doing on the
    /// processor.
    pub fn run_on_card<'i, 'v: 'i, const N: usize>(&mut self, inputs: impl Into<SessionInputs<'i, 'v, N>>) -> Result<Vec<DynValue>> {
        self.only_card = true;
        let found = self.run(inputs);
        self.only_card = false;
        found
    }

    /// After `run_on_card` failed: the same on the processor, which stays with it. The input can be
    /// another one, because padding that helps a card only costs time here.
    pub fn retry_on_processor<'i, 'v: 'i, const N: usize>(&mut self, why: &anyhow::Error, inputs: impl Into<SessionInputs<'i, 'v, N>>) -> Result<Vec<DynValue>> {
        let card = self.leave_card(&why.to_string())?;
        let found = self.run(inputs)?;
        // Only now it is clear that the input was fine.
        refusals::refused(&self.path, card, &why.to_string());
        Ok(found)
    }

    /// Opens it on the processor instead, and returns where it was.
    fn leave_card(&mut self, why: &str) -> Result<&'static str> {
        tracing::warn!("{} inference failed for {} ({why}). Retrying on CPU.", self.backend, self.path.display());
        self.inner = Self::open(&self.path, self.threads, false, self.needs)?.0;
        self.gpu = false;
        record_backend(&self.path, "CPU");
        Ok(std::mem::replace(&mut self.backend, "CPU"))
    }

    fn make(path: &Path, threads: usize, gpu: bool, needs: Needs) -> Result<Self> {
        let threads = threads.clamp(1, max_threads());
        let (inner, backend) = Self::open(path, threads, gpu, needs)?;
        record_backend(path, backend);
        Ok(Self { inner, path: path.into(), threads, needs, proved: false, gpu: backend != "CPU", only_card: false, backend })
    }

    // Some dynamic graphs only fail when the first real input reaches the GPU.
    // Keep borrowed inputs alive for one retry, then stay on CPU for this model.
    pub fn run<'i, 'v: 'i, const N: usize>(
        &mut self,
        inputs: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> Result<Vec<DynValue>> {
        let inputs = inputs.into();
        let infer = |session: &mut OrtSession| -> ort::Result<Vec<DynValue>> {
            let outputs = match &inputs {
                SessionInputs::ValueArray(values) => session.run(values.as_slice())?,
                SessionInputs::ValueSlice(values) => session.run(*values)?,
                SessionInputs::ValueMap(values) => session.run(
                    values
                        .iter()
                        .map(|(name, value)| (name.as_ref(), value.view()))
                        .collect::<Vec<_>>(),
                )?,
            };
            Ok(outputs.into_iter().map(|(_, v)| v).collect())
        };
        match infer(&mut self.inner) {
            Err(e) if self.gpu && !self.only_card => {
                let card = self.leave_card(&e.to_string())?;
                let found = infer(&mut self.inner)?;
                // Only now it is clear that the input was fine.
                refusals::refused(&self.path, card, &e.to_string());
                Ok(found)
            }
            result => {
                let found = result?;
                if !self.gpu || std::mem::replace(&mut self.proved, true) {
                    return Ok(found);
                }
                refusals::worked(&self.path, self.backend);
                if self.needs == Needs::NoZeroSizes && self.backend == "DirectML" {
                    // Several workers start at the same time, and one check is enough.
                    static CHECK: std::sync::Mutex<()> = std::sync::Mutex::new(());
                    let _one = CHECK.lock().unwrap_or_else(|e| e.into_inner());
                    if !refusals::is_checked(&self.path, self.backend) {
                        let mut processor = Self::open(&self.path, self.threads, false, self.needs)?.0;
                        let right = infer(&mut processor)?;
                        let off = difference(&found, &right);
                        tracing::info!("{} differs by {off:.4} on {}", self.path.display(), self.backend);
                        #[cfg(test)]
                        println!("The card differs by {off:.4}");
                        if off > 0.1 {
                            refusals::refused(&self.path, self.backend, &format!("Its results differ by {off:.4}"));
                            self.inner = processor;
                            self.gpu = false;
                            self.backend = "CPU";
                            record_backend(&self.path, "CPU");
                            return Ok(right);
                        }
                        refusals::checked(&self.path, self.backend);
                    }
                }
                Ok(found)
            }
        }
    }

    pub fn metadata(&self) -> ort::Result<ort::session::ModelMetadata<'_>> {
        self.inner.metadata()
    }

    pub fn uses_gpu(&self) -> bool {
        self.gpu
    }

    /// "CUDA", "DirectML" or "CPU".
    pub fn backend(&self) -> &'static str {
        self.backend
    }

    /// An integer input in the element type the model declares for it: some
    /// exports of the same model take `int32` where others take `int64`.
    pub fn int_input(&self, index: usize, shape: &[usize], values: &[i64]) -> Result<DynValue> {
        use ort::value::{Tensor, TensorElementType};
        let int32 = self
            .inner
            .inputs()
            .get(index)
            .and_then(|input| input.dtype().tensor_type())
            == Some(TensorElementType::Int32);
        Ok(if int32 {
            let values: Vec<i32> = values.iter().map(|&v| v as i32).collect();
            Tensor::from_array((shape.to_vec(), values))?.into_dyn()
        } else {
            Tensor::from_array((shape.to_vec(), values.to_vec()))?.into_dyn()
        })
    }
}

/// How far the results of a graphics card are from the processor's, as a part of their size.
/// A driver can give wrong ones without any error.
fn difference(found: &[DynValue], right: &[DynValue]) -> f32 {
    let (mut off, mut size) = (0f64, 0f64);
    for (found, right) in found.iter().zip(right) {
        let (Ok((_, a)), Ok((_, b))) = (found.try_extract_tensor::<f32>(), right.try_extract_tensor::<f32>()) else { continue };
        if a.len() != b.len() {
            return f32::INFINITY;
        }
        off += a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
        size += b.iter().map(|b| f64::from(*b).powi(2)).sum::<f64>();
    }
    let part = (off / size.max(1e-12)).sqrt() as f32;
    if part.is_nan() { f32::INFINITY } else { part }
}

/// For tests: a PC without a GPU that either way of using one can work with.
#[cfg(test)]
pub(crate) static NO_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn environment() -> Result<&'static ort::environment::Environment> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    // Lets the CUDA provider find cuBLAS and cuDNN from the NVIDIA GPU pack.
    crate::models::gpu_pack::add_runtime_to_path();
    let env = ort::init()
        .with_name(env!("CARGO_PKG_NAME"))
        .with_telemetry(false)
        .build()?;
    Ok(ENV.get_or_init(|| env))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_tracks_need_room_on_the_gpu() {
        // A free 16 GB card, the same card with a language model loaded, and an unreadable one.
        assert_eq!([14_000, 2_900, 0].map(|free| fit(free, 7_000)), [2, 1, 1]);
        assert_eq!(tracks_at_once(crate::models::AsrBackend::OpenAiApi, true), 1);
        assert_eq!(tracks_at_once(crate::models::AsrBackend::ParakeetOnnx, false), 1);
    }
    /// Parakeet as it is exported fails on every card, at the first run.
    #[cfg(windows)]
    #[test]
    #[ignore = "needs Parakeet in SPEECH_MODELS_DIR and a graphics card"]
    fn a_model_that_fails_on_the_card_is_tried_once() {
        let model = crate::models::models_dir().join("parakeet-tdt-0.6b-v2/encoder-model.fp16.onnx");
        let audio = ort::value::Tensor::from_array(([1usize, 128, 200], vec![0.1f32; 128 * 200])).unwrap();
        let frames = ort::value::Tensor::from_array(([1usize], vec![200i64])).unwrap();
        for expected in ["DirectML", "CPU"] {
            assert_eq!(expected_backend(&model, true), expected);
            let mut session = Session::new(&model, 4, true).unwrap();
            assert_eq!(session.backend(), expected);
            session.run(ort::inputs![audio.view(), frames.view()]).unwrap();
            assert_eq!(session.backend(), "CPU");
        }
    }
    #[test]
    fn wrong_results_of_a_card_are_noticed() {
        let values = |v: &[f32]| vec![ort::value::Tensor::from_array(([v.len()], v.to_vec())).unwrap().into_dyn()];
        let right = values(&[1.0, -2.0, 3.0]);
        assert!(difference(&values(&[1.01, -2.0, 2.99]), &right) < 0.01);
        for wrong in [&[0.0, 0.0, 0.0][..], &[1.0, -2.0, f32::NAN], &[1.0, -2.0], &[3.0, 1.0, -2.0]] {
            assert!(difference(&values(wrong), &right) > 0.1, "{wrong:?}");
        }
    }
    #[test]
    fn sensible_defaults() {
        assert_eq!(Separation::default(), Separation::Fast);
        assert!((1..=max_threads()).contains(&default_threads()));
    }
}
