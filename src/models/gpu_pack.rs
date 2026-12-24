//! Optional NVIDIA GPU pack.
//!
//! Parakeet, Nemotron 3 and the voice separation run on CUDA
//! when ONNX Runtime's CUDA provider and NVIDIA's cuBLAS 13 and cuDNN 9 libraries
//! are present. Otherwise see `compute::Session`. Those files are about 1.2 GB, so they
//! are not part of the installer.
//!
//! The NVIDIA libraries come straight from NVIDIA's redistributable archives. Only
//! the DLLs are fetched, with HTTP range requests, which roughly halves the
//! download. The ONNX Runtime provider (MIT) comes from this project's GitHub
//! release. Every file is pinned by SHA-256 and written under a name of its own until
//! it has been checked.
//!
//! ONNX Runtime loads its providers from the folder of the executable that links
//! it, so the two provider DLLs are also copied next to the app. cuBLAS and cuDNN
//! stay in the model folder and are found through `PATH`.
use super::download::DownloadProgress;
use super::models_dir;
use super::part_file::PartFile;
use crate::http::{Kind, Problem};
use crate::safe_file;
use anyhow::{anyhow, bail, Context, Result};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const NVIDIA_PACK_ID: &str = "nvidia-gpu-pack";
/// Inside the model folder.
pub const PACK_DIR: &str = "gpu/nvidia";
/// Compressed bytes actually fetched, rounded up.
pub const DOWNLOAD_MB: u64 = 840;
pub const INSTALLED_MB: u64 = 1_180;

const PROVIDERS_URL: &str =
    "https://github.com/PixFPS/Verbatim/releases/download/nvidia-gpu-pack-ort-1.31.0/onnxruntime-cuda-providers-1.31.0.zip";
const CUBLAS_URL: &str =
    "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.1.1.3-archive.zip";
const CUDNN_URL: &str =
    "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.29.0.40_cuda13-archive.zip";

pub const NVIDIA_LICENSE_URL: &str = "https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html";

pub struct PackFile {
    pub url: &'static str,
    /// Path inside the archive.
    pub member: &'static str,
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

const fn file(url: &'static str, member: &'static str, name: &'static str, size: u64, sha256: &'static str) -> PackFile {
    PackFile { url, member, name, size, sha256 }
}

/// ONNX Runtime's provider bridge and CUDA provider. They must sit beside the executable.
pub const PROVIDER_DLLS: [&str; 2] = ["onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll"];

include!("gpu_pack_files.rs");

pub fn pack_dir() -> PathBuf {
    models_dir().join(PACK_DIR)
}

fn complete_in(dir: &Path) -> bool {
    !removal_marker(dir).is_file() && FILES.iter().all(|f| dir.join(f.name).metadata().is_ok_and(|m| m.is_file() && m.len() == f.size))
}

/// Every pack file is present at its pinned size. Sizes were checked against the
/// SHA-256 pins when each file was installed.
pub fn is_installed() -> bool {
    complete_in(&pack_dir())
}

// ---------------------------------------------------------------------------
// Activation

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

/// Lists the provider DLLs this pack copied beside the executable, one per line, so
/// removing the pack never deletes copies someone placed there by hand.
const PLACED_MARKER: &str = "onnxruntime_providers.nvidia-gpu-pack";

/// Where a different provider build waits while the pack's copy takes its place.
fn set_aside(exe_dir: &Path, name: &str) -> PathBuf {
    exe_dir.join(format!("{name}.before-gpu-pack"))
}

fn placed(exe_dir: &Path) -> Vec<&'static str> {
    let list = fs::read_to_string(exe_dir.join(PLACED_MARKER)).unwrap_or_default();
    PROVIDER_DLLS.into_iter().filter(|name| list.lines().any(|l| l == *name)).collect()
}

/// Same size and same first 4 KB. That covers the PE header, whose link stamp and
/// checksum differ between builds, without reading 90 MB at every start.
fn same_build(a: &Path, b: &Path) -> bool {
    let head = |p: &Path| -> io::Result<(u64, Vec<u8>)> {
        let file = File::open(p)?;
        let len = file.metadata()?.len();
        let mut bytes = Vec::new();
        file.take(4096).read_to_end(&mut bytes)?;
        Ok((len, bytes))
    };
    matches!((head(a), head(b)), (Ok(a), Ok(b)) if a == b)
}

fn place_providers(pack: &Path, exe_dir: &Path) -> Result<()> {
    let mut ours = placed(exe_dir);
    for name in PROVIDER_DLLS {
        let src = pack.join(name);
        let dst = exe_dir.join(name);
        if same_build(&src, &dst) {
            continue;
        }
        let tmp = dst.with_extension("part");
        (|| {
            fs::copy(&src, &tmp)?;
            if !ours.contains(&name) {
                let aside = set_aside(exe_dir, name);
                let replacing = dst.is_file();
                if replacing {
                    fs::rename(&dst, &aside)?;
                }
                // Listed before it exists, so a copy that stops halfway is still cleaned up.
                ours.push(name);
                if let Err(e) = safe_file::write(&exe_dir.join(PLACED_MARKER), ours.join("\n").as_bytes()) {
                    if replacing {
                        let _ = fs::rename(&aside, &dst);
                    }
                    return Err(e);
                }
            }
            fs::rename(&tmp, &dst)
        })()
        .map_err(|e| {
            let _ = fs::remove_file(&tmp);
            anyhow!("Could not copy {name} into {} ({e}). The app folder may be read-only.", exe_dir.display())
        })?;
    }
    Ok(())
}

/// Removes the provider DLLs the pack copied and puts back any it replaced.
fn remove_placed(exe_dir: &Path) {
    let mut left = placed(exe_dir);
    left.retain(|name| {
        let dst = exe_dir.join(name);
        match fs::remove_file(&dst) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return true,
            _ => {}
        }
        let aside = set_aside(exe_dir, name);
        aside.is_file() && fs::rename(aside, dst).is_err()
    });
    let marker = exe_dir.join(PLACED_MARKER);
    if left.is_empty() {
        let _ = fs::remove_file(marker);
    } else {
        let _ = safe_file::write(&marker, left.join("\n").as_bytes());
    }
}

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Cleared once detection finds no NVIDIA GPU, or one the pack doesn't support.
static GPU_FITS: AtomicBool = AtomicBool::new(true);

/// Memory in MB that nothing uses right now on the NVIDIA GPU, or on the fullest one of
/// several. 0 when it can't be read. A game or another AI app can hold most of it.
pub fn free_memory_mb() -> u64 {
    #[cfg(windows)]
    return unsafe { read_free_memory() }.unwrap_or(0);
    #[cfg(not(windows))]
    0
}

#[cfg(windows)]
unsafe fn read_free_memory() -> Option<u64> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32};
    #[repr(C)]
    #[derive(Default)]
    struct Memory { total: u64, free: u64, used: u64 }
    type Plain = unsafe extern "C" fn() -> i32;
    type GetCount = unsafe extern "C" fn(*mut u32) -> i32;
    type GetHandle = unsafe extern "C" fn(u32, *mut *mut std::ffi::c_void) -> i32;
    type GetMemory = unsafe extern "C" fn(*mut std::ffi::c_void, *mut Memory) -> i32;
    let name: Vec<u16> = "nvml.dll".encode_utf16().chain([0]).collect();
    let lib = LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
    if lib.is_null() {
        return None;
    }
    macro_rules! sym {
        ($n:literal, $t:ty) => {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, $t>(GetProcAddress(lib, concat!($n, "\0").as_ptr())?)
        };
    }
    let init = sym!("nvmlInit_v2", Plain);
    let shutdown = sym!("nvmlShutdown", Plain);
    let get_count = sym!("nvmlDeviceGetCount_v2", GetCount);
    let get_handle = sym!("nvmlDeviceGetHandleByIndex_v2", GetHandle);
    let get_memory = sym!("nvmlDeviceGetMemoryInfo", GetMemory);
    if init() != 0 {
        return None;
    }
    let mut count = 0;
    let known = get_count(&mut count) == 0;
    let free = (0..if known { count } else { 0 })
        .map(|index| {
            let (mut device, mut memory) = (std::ptr::null_mut(), Memory::default());
            let read = get_handle(index, &mut device) == 0 && get_memory(device, &mut memory) == 0;
            if read { memory.free >> 20 } else { 0 }
        })
        .min();
    shutdown();
    free
}

/// The pack was in place at the last [`activate`] and the GPU can use it, so ONNX
/// models run on CUDA.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed) && GPU_FITS.load(Ordering::Relaxed)
}

/// Puts the pack's libraries where ONNX Runtime finds them. Safe to call at every
/// start and after installing. Without the pack, it removes provider copies it
/// placed earlier, and only those.
pub fn activate() -> Result<()> {
    ACTIVE.store(false, Ordering::Relaxed);
    finish_removal(&pack_dir());
    let Some(exe) = exe_dir() else { return Ok(()) };
    if is_installed() {
        place_providers(&pack_dir(), &exe)?;
        add_runtime_to_path();
        ACTIVE.store(true, Ordering::Relaxed);
    } else {
        remove_placed(&exe);
    }
    Ok(())
}

/// Adds the pack folder to this process's `PATH` so the CUDA provider finds cuBLAS
/// and cuDNN. Without the pack, an app falls back to Ollama's CUDA 13 runtime if present.
pub fn add_runtime_to_path() {
    #[cfg(windows)]
    {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = if is_installed() {
            pack_dir()
        } else {
            match std::env::var_os("LOCALAPPDATA").filter(|_| crate::this_pc::is_the_app()) {
                Some(local) => PathBuf::from(local).join(r"Programs\Ollama\lib\ollama\cuda_v13"),
                None => return,
            }
        };
        if !dir.is_dir() {
            return;
        }
        let key = dir.to_string_lossy().to_ascii_lowercase();
        let cur = std::env::var_os("PATH").unwrap_or_default();
        let mut paths: Vec<_> = std::env::split_paths(&cur).collect();
        if paths.iter().any(|p| p.to_string_lossy().to_ascii_lowercase().trim_end_matches('\\') == key) {
            return;
        }
        paths.insert(0, dir);
        if let Ok(joined) = std::env::join_paths(paths) {
            // Safety: serialized by LOCK; called before ONNX Runtime loads the CUDA provider.
            unsafe { std::env::set_var("PATH", joined) };
        }
    }
}

// ---------------------------------------------------------------------------
// Removal

/// Sits beside the pack folder when it was deleted while in use.
fn removal_marker(dir: &Path) -> PathBuf {
    dir.with_extension("delete")
}

/// The pack was deleted while its libraries were loaded, so it goes at the next start.
pub fn is_removal_pending() -> bool {
    removal_marker(&pack_dir()).is_file()
}

/// Windows refuses to open a loaded DLL for writing.
fn in_use(dir: &Path) -> bool {
    fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|e| e.path().is_file() && fs::OpenOptions::new().write(true).open(e.path()).is_err())
    })
}

fn remove_files(dir: &Path) -> Result<()> {
    // CUDA libraries stay loaded once used. Deleting around them would leave half a
    // pack and pull files from a running transcription, so leave all of it for the next start.
    if !in_use(dir) {
        match fs::remove_dir_all(dir) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => {}
            _ => return Ok(()),
        }
    }
    safe_file::write(&removal_marker(dir), b"The app deletes this pack at its next start.\n")
        .context("Could not delete the NVIDIA GPU Pack")?;
    bail!("The NVIDIA GPU Pack is in use. It will be deleted the next time the app starts.")
}

/// Finishes a deletion that had to wait for the libraries to be unloaded.
fn finish_removal(dir: &Path) {
    let marker = removal_marker(dir);
    if !marker.is_file() {
        return;
    }
    match fs::remove_dir_all(dir) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {}
        _ => {
            let _ = fs::remove_file(marker);
        }
    }
}

pub fn remove() -> Result<()> {
    remove_files(&pack_dir())?;
    // Loaded provider DLLs stay locked until exit; the next start removes them.
    let _ = activate();
    Ok(())
}

// ---------------------------------------------------------------------------
// Download

/// Read + Seek over an HTTP resource, fetched in large range requests. Lets the zip
/// reader pull single members out of a multi-gigabyte archive.
struct RangeReader {
    client: reqwest::blocking::Client,
    url: &'static str,
    len: u64,
    pos: u64,
    buf: Vec<u8>,
    buf_start: u64,
    cancel: Arc<AtomicBool>,
    fetched: Arc<AtomicU64>,
}

const CHUNK: u64 = 8 << 20;

fn parse_total(content_range: &str) -> Option<u64> {
    // "bytes 0-0/1300282963"
    content_range.rsplit('/').next()?.trim().parse().ok()
}

#[test]
fn reads_total_from_content_range() {
    assert_eq!(parse_total("bytes 0-0/1300282963"), Some(1_300_282_963));
    assert_eq!(parse_total("bytes 0-0/*"), None);
}

/// Fetches one range and returns the whole file's size. A server that stops answering
/// can't hold up Cancel.
fn get_range(
    client: &reqwest::blocking::Client,
    url: &'static str,
    (from, to): (u64, u64),
    cancel: &AtomicBool,
    mut on_data: impl FnMut(&[u8]),
) -> io::Result<Option<u64>> {
    let request = client.get(url).header(reqwest::header::RANGE, format!("bytes={from}-{to}"));
    let mut reply = crate::http::send(request, cancel).map_err(io::Error::other)?; // Not `Interrupted`: `read_exact` retries that forever.
    if reply.status != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(io::Error::other(reply.refusal()));
    }
    // More than was asked for would only fill the memory.
    let mut left = to - from + 1;
    let too_much = || io::Error::other("The server sent more than was asked for");
    if reply.length.is_some_and(|length| length > left) {
        return Err(too_much());
    }
    while let Some(data) = reply.next(cancel).map_err(io::Error::other)? {
        left = left.checked_sub(data.len() as u64).ok_or_else(too_much)?;
        on_data(&data);
    }
    Ok(reply.headers.get(reqwest::header::CONTENT_RANGE).and_then(|v| v.to_str().ok()).and_then(parse_total))
}

/// Tries up to four times, waiting a little longer each time, while `again` says that it can help.
fn retry<T>(cancel: &AtomicBool, again: impl Fn(&io::Error) -> bool, mut what: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut attempt = 1;
    loop {
        match what() {
            Err(e) if attempt < 4 && !cancel.load(Ordering::Relaxed) && again(&e) => {
                crate::http::pause(std::time::Duration::from_secs(attempt), cancel);
                attempt += 1;
            }
            result => return result,
        }
    }
}

impl RangeReader {
    fn open(client: reqwest::blocking::Client, url: &'static str, cancel: Arc<AtomicBool>, fetched: Arc<AtomicU64>) -> Result<Self> {
        // No connection at all is said at once.
        let passing = |e: &io::Error| e.get_ref().and_then(|e| e.downcast_ref::<Problem>()).is_some_and(|p| p.kind == Kind::Passing);
        let len = retry(&cancel, passing, || get_range(&client, url, (0, 0), &cancel, |_| {}))?.ok_or_else(|| anyhow!("{url} did not report its size"))?;
        Ok(Self { client, url, len, pos: 0, buf: Vec::new(), buf_start: 0, cancel, fetched })
    }

    fn fill(&mut self, at: u64) -> io::Result<()> {
        let end = (at + CHUNK).min(self.len) - 1;
        let data = retry(&self.cancel, |_| true, || {
            let mut data = Vec::with_capacity((end - at + 1) as usize);
            get_range(&self.client, self.url, (at, end), &self.cancel, |part| {
                data.extend_from_slice(part);
                self.fetched.fetch_add(part.len() as u64, Ordering::Relaxed);
            })?;
            if data.len() as u64 != end - at + 1 {
                return Err(io::Error::other("The server sent a short range"));
            }
            Ok(data)
        })?;
        (self.buf, self.buf_start) = (data, at);
        Ok(())
    }
}

impl Read for RangeReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.len || out.is_empty() {
            return Ok(0);
        }
        let in_buf = self.pos >= self.buf_start && self.pos < self.buf_start + self.buf.len() as u64;
        if !in_buf {
            self.fill(self.pos)?;
        }
        let offset = (self.pos - self.buf_start) as usize;
        let n = out.len().min(self.buf.len() - offset);
        out[..n].copy_from_slice(&self.buf[offset..offset + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for RangeReader {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let next = match to {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(n) => self.len as i128 + n as i128,
            SeekFrom::Current(n) => self.pos as i128 + n as i128,
        };
        if next < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "seek before start"));
        }
        self.pos = next as u64;
        Ok(self.pos)
    }
}

/// Takes provider DLLs already beside the app instead of downloading them again,
/// but only byte-for-byte copies of the pinned files.
fn reuse_providers(exe_dir: &Path, pack: &Path) {
    for f in FILES.iter().filter(|f| PROVIDER_DLLS.contains(&f.name)) {
        let (src, dst) = (exe_dir.join(f.name), pack.join(f.name));
        let right_size = |p: &Path| p.metadata().is_ok_and(|m| m.len() == f.size);
        if right_size(&dst) || !right_size(&src) {
            continue;
        }
        let _ = (|| -> Result<()> {
            let mut part = PartFile::create(&dst)?;
            io::copy(&mut File::open(&src)?, &mut part)?;
            part.check(Some(f.sha256))?;
            part.install(&dst)
        })();
    }
}

/// Opening an archive member also reads from the server, so a dropped connection
/// must not be reported as a file that isn't there.
fn member_error(e: zip::result::ZipError, f: &PackFile) -> anyhow::Error {
    match e {
        zip::result::ZipError::FileNotFound => anyhow!("{} is missing from {}", f.member, f.url),
        e => anyhow!("Could not download {} ({e})", f.name),
    }
}

/// Downloads every missing pack file, checks it, then activates the pack.
/// A canceled or failed run keeps finished files, so the next run resumes.
pub fn install<F>(cancel: Arc<AtomicBool>, on_progress: F) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    // A cancel can surface as any read error, so name it once here.
    fetch(cancel.clone(), on_progress).map_err(|e| if cancel.load(Ordering::Relaxed) { anyhow!("Download canceled") } else { e })
}

fn fetch<F>(cancel: Arc<AtomicBool>, mut on_progress: F) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    let dir = pack_dir();
    fs::create_dir_all(&dir)?;
    // Installing again takes back a deletion that was waiting for a restart.
    match fs::remove_file(removal_marker(&dir)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e).context("Could not keep the NVIDIA GPU Pack"),
        _ => {}
    }
    let client = crate::http::client_builder()
        .user_agent(concat!("speech-core/", env!("CARGO_PKG_VERSION")))
        .https_only(true)
        .connect_timeout(std::time::Duration::from_secs(30))
        .timeout(std::time::Duration::from_secs(120))
        .build()?;

    if let Some(exe) = exe_dir() {
        reuse_providers(&exe, &dir);
    }
    let missing: Vec<&PackFile> = FILES
        .iter()
        .filter(|f| !dir.join(f.name).metadata().is_ok_and(|m| m.len() == f.size))
        .collect();
    let fetched = Arc::new(AtomicU64::new(0));
    let mut archives = Vec::new();
    let mut total: u64 = 0;
    for url in [PROVIDERS_URL, CUBLAS_URL, CUDNN_URL] {
        let wanted: Vec<&PackFile> = missing.iter().copied().filter(|f| f.url == url).collect();
        if wanted.is_empty() {
            continue;
        }
        let reader = RangeReader::open(client.clone(), url, cancel.clone(), fetched.clone())?;
        let mut zip = zip::ZipArchive::new(reader).with_context(|| format!("Could not read {url}"))?;
        for f in &wanted {
            let entry = zip.by_name(f.member).map_err(|e| member_error(e, f))?;
            if entry.size() != f.size {
                bail!("{} has an unexpected size in {url}", f.name);
            }
            total += entry.compressed_size();
        }
        archives.push((zip, wanted));
    }
    // Directory reads count toward progress only once the total is known.
    let base = fetched.load(Ordering::Relaxed);
    let started = Instant::now();
    let mut last_emit = Instant::now() - std::time::Duration::from_secs(1);
    let count = FILES.len();
    let mut index = count - missing.len();
    let mut emit = |index: usize, force: bool, on_progress: &mut F| {
        if !force && last_emit.elapsed().as_millis() < 120 {
            return;
        }
        last_emit = Instant::now();
        let done = fetched.load(Ordering::Relaxed).saturating_sub(base).min(total);
        on_progress(DownloadProgress {
            model_id: NVIDIA_PACK_ID.into(),
            file_index: index.clamp(1, count),
            file_count: count,
            bytes_done: done,
            bytes_total: Some(total),
            speed_mb_s: done as f64 / (1024.0 * 1024.0) / started.elapsed().as_secs_f64().max(0.001),
        });
    };

    for (zip, wanted) in &mut archives {
        for f in wanted.iter() {
            index += 1;
            emit(index, true, &mut on_progress);
            let target = dir.join(f.name);
            let mut entry = zip.by_name(f.member).map_err(|e| member_error(e, f))?;
            let mut part = PartFile::create(&target).context("Could not write the GPU pack")?;
            let mut buf = vec![0u8; 256 * 1024];
            loop {
                let n = entry.read(&mut buf).context("The download was interrupted")?;
                if n == 0 {
                    break;
                }
                part.write_all(&buf[..n]).context("Could not write the GPU pack")?;
                emit(index, false, &mut on_progress);
            }
            part.check(Some(f.sha256)).with_context(|| format!("Could not install {}", f.name))?;
            part.install(&target)?;
        }
    }
    emit(count, true, &mut on_progress);
    if !is_installed() {
        bail!("The NVIDIA GPU pack is incomplete");
    }
    activate()
}

// ---------------------------------------------------------------------------
// Hardware detection

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaGpu {
    pub name: String,
    /// CUDA version the driver supports, e.g. 13000 for 13.0.
    pub driver_cuda: i32,
    /// Compute capability, e.g. (12, 0).
    pub compute: (i32, i32),
}

impl NvidiaGpu {
    /// The pack is built for CUDA 13: a 580+ driver and a Turing (RTX 20 / GTX 16) or newer GPU.
    pub fn supported(&self) -> bool {
        self.driver_cuda >= 13000 && self.compute >= (7, 5)
    }

    pub fn unsupported_reason(&self) -> Option<String> {
        if self.compute < (7, 5) {
            Some(format!("{} is older than the NVIDIA GPU Pack supports (RTX 20 / GTX 16 or newer).", self.name))
        } else if self.driver_cuda < 13000 {
            Some("Update the NVIDIA driver to version 580 or newer to use the NVIDIA GPU Pack.".into())
        } else {
            None
        }
    }
}

/// Finds the first NVIDIA GPU through the driver's own CUDA library. Takes up to a
/// few hundred milliseconds, so call it off the UI thread. `None` without an
/// NVIDIA driver.
pub fn detect_nvidia_gpu() -> Option<NvidiaGpu> {
    let gpu = find_nvidia_gpu();
    note_gpu(gpu.as_ref());
    gpu
}

fn note_gpu(gpu: Option<&NvidiaGpu>) {
    GPU_FITS.store(gpu.is_some_and(NvidiaGpu::supported), Ordering::Relaxed);
}

#[test]
fn an_installed_pack_is_not_active_on_a_gpu_that_cannot_use_it() {
    let gpu = |compute| NvidiaGpu { name: "GPU".into(), driver_cuda: 13000, compute };
    ACTIVE.store(true, Ordering::Relaxed);
    let active = [None, Some(gpu((6, 1))), Some(gpu((12, 0)))].map(|g| {
        note_gpu(g.as_ref());
        is_active()
    });
    ACTIVE.store(false, Ordering::Relaxed);
    assert_eq!(active, [false, false, true]);
}

/// Loads a library that belongs to Windows or a driver. A bare name would also be searched in
/// the current folder, which is wherever the opened file lies.
#[cfg(windows)]
fn load_system_library(name: &str) -> windows_sys::Win32::Foundation::HMODULE {
    use windows_sys::Win32::System::LibraryLoader::{LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32};
    let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // Safety: `name` ends with a zero and outlives the call.
    unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) }
}

fn find_nvidia_gpu() -> Option<NvidiaGpu> {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        type GetVersion = unsafe extern "system" fn(*mut i32) -> i32;
        type Init = unsafe extern "system" fn(u32) -> i32;
        type DeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
        type GetCount = unsafe extern "system" fn(*mut i32) -> i32;
        type GetName = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
        type GetAttr = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
        let lib = load_system_library("nvcuda.dll");
        if lib.is_null() {
            return None;
        }
        macro_rules! sym {
            ($n:literal, $t:ty) => {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, $t>(GetProcAddress(lib, concat!($n, "\0").as_ptr())?)
            };
        }
        let get_version = sym!("cuDriverGetVersion", GetVersion);
        let init = sym!("cuInit", Init);
        let get_count = sym!("cuDeviceGetCount", GetCount);
        let device_get = sym!("cuDeviceGet", DeviceGet);
        let get_name = sym!("cuDeviceGetName", GetName);
        let get_attr = sym!("cuDeviceGetAttribute", GetAttr);
        let mut version = 0;
        if get_version(&mut version) != 0 || init(0) != 0 {
            return None;
        }
        let mut count = 0;
        if get_count(&mut count) != 0 || count < 1 {
            return None;
        }
        // Prefer the newest GPU when there are several.
        let mut best: Option<NvidiaGpu> = None;
        for ordinal in 0..count {
            let mut dev = 0;
            if device_get(&mut dev, ordinal) != 0 {
                continue;
            }
            let mut raw = [0u8; 256];
            get_name(raw.as_mut_ptr(), raw.len() as i32, dev);
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let (mut major, mut minor) = (0, 0);
            // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / _MINOR
            get_attr(&mut major, 75, dev);
            get_attr(&mut minor, 76, dev);
            let gpu = NvidiaGpu {
                name: String::from_utf8_lossy(&raw[..end]).trim().to_string(),
                driver_cuda: version,
                compute: (major, minor),
            };
            if best.as_ref().is_none_or(|b| gpu.compute > b.compute) {
                best = Some(gpu);
            }
        }
        best
    }
    #[cfg(not(windows))]
    None
}

#[test]
fn support_needs_cuda_13_and_turing() {
    let gpu = |driver_cuda, compute| NvidiaGpu { name: "GPU".into(), driver_cuda, compute };
    assert!(gpu(13000, (12, 0)).supported());
    assert!(gpu(13020, (7, 5)).supported());
    assert!(!gpu(12090, (8, 9)).supported());
    assert!(!gpu(13000, (6, 1)).supported());
    assert!(gpu(13000, (6, 1)).unsupported_reason().unwrap().contains("older"));
    assert!(gpu(12080, (8, 6)).unsupported_reason().unwrap().contains("driver"));
}

#[test]
fn pack_files_are_unique_pinned_and_sum_to_the_advertised_size() {
    let mut names: Vec<_> = FILES.iter().map(|f| f.name.to_ascii_lowercase()).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), FILES.len());
    for f in &FILES {
        assert_eq!(f.sha256.len(), 64, "{}", f.name);
        assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
        assert!(f.member.ends_with(f.name), "{}", f.member);
        assert!(f.url.starts_with("https://"));
    }
    for name in PROVIDER_DLLS {
        assert!(FILES.iter().any(|f| f.name == name && f.url == PROVIDERS_URL));
    }
    let installed: u64 = FILES.iter().map(|f| f.size).sum();
    assert_eq!(installed.div_ceil(1 << 20).div_ceil(10) * 10, INSTALLED_MB);
}

#[test]
fn providers_are_copied_beside_the_app_with_a_marker() -> Result<()> {
    let root = std::env::temp_dir().join(format!("gpu-pack-place-{}", std::process::id()));
    let (pack, exe) = (root.join("pack"), root.join("exe"));
    fs::create_dir_all(&pack)?;
    fs::create_dir_all(&exe)?;
    for name in PROVIDER_DLLS {
        fs::write(pack.join(name), name)?;
    }
    place_providers(&pack, &exe)?;
    for name in PROVIDER_DLLS {
        assert_eq!(fs::read_to_string(exe.join(name))?, name);
    }
    assert!(exe.join(PLACED_MARKER).is_file());
    // Copies that were already there belong to someone else: no marker, so never removed.
    fs::remove_file(exe.join(PLACED_MARKER))?;
    place_providers(&pack, &exe)?;
    assert!(!exe.join(PLACED_MARKER).exists());
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

/// Fetches the real archives' directories (a few KB each) and checks that every
/// pinned member exists with the pinned size. Run on request:
/// `cargo test -p speech-core gpu_pack_archives_match_pins -- --ignored`
#[test]
#[ignore]
fn gpu_pack_archives_match_pins() -> Result<()> {
    let client = crate::http::client_builder().https_only(true).build()?;
    for url in [PROVIDERS_URL, CUBLAS_URL, CUDNN_URL] {
        let reader = RangeReader::open(client.clone(), url, Arc::default(), Arc::default())?;
        let mut zip = zip::ZipArchive::new(reader)?;
        for f in FILES.iter().filter(|f| f.url == url) {
            assert_eq!(zip.by_name(f.member)?.size(), f.size, "{}", f.name);
        }
    }
    Ok(())
}

#[test]
fn only_exact_provider_copies_are_reused() -> Result<()> {
    let root = std::env::temp_dir().join(format!("gpu-pack-reuse-{}", std::process::id()));
    let (exe, pack) = (root.join("exe"), root.join("pack"));
    fs::create_dir_all(&exe)?;
    fs::create_dir_all(&pack)?;
    // Right name and size, wrong bytes.
    let f = FILES.iter().find(|f| f.name == PROVIDER_DLLS[0]).unwrap();
    fs::write(exe.join(f.name), vec![0u8; f.size as usize])?;
    reuse_providers(&exe, &pack);
    assert_eq!(fs::read_dir(&pack)?.count(), 0);
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

/// `read_exact` retries `Interrupted` errors forever, so a canceled read must not
/// use that kind: the zip reader would spin and the download would never end.
#[test]
fn canceling_while_the_archive_opens_ends_the_download() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let reader = RangeReader {
            client: crate::http::client_builder().build().unwrap(),
            url: CUBLAS_URL,
            len: 1000,
            pos: 0,
            buf: Vec::new(),
            buf_start: 0,
            cancel: Arc::new(AtomicBool::new(true)),
            fetched: Arc::default(),
        };
        let _ = tx.send(zip::ZipArchive::new(reader).is_err());
    });
    assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(true));
}

/// Once CUDA has run, its DLLs stay loaded until the app exits.
#[cfg(windows)]
#[test]
fn a_pack_in_use_stays_whole_and_is_deleted_at_the_next_start() -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let root = std::env::temp_dir().join(format!("gpu-pack-in-use-{}", std::process::id()));
    let dir = root.join("nvidia");
    fs::create_dir_all(&dir)?;
    let source = PathBuf::from(std::env::var("SystemRoot")?).join(r"System32\version.dll");
    for name in ["a.dll", "m.dll", "z.dll"] {
        fs::copy(&source, dir.join(name))?;
    }
    let path: Vec<u16> = dir.join("m.dll").as_os_str().encode_wide().chain([0]).collect();
    let lib = unsafe { LoadLibraryW(path.as_ptr()) };
    assert!(!lib.is_null());
    assert!(remove_files(&dir).is_err());
    let left = fs::read_dir(&dir)?.count();
    unsafe { FreeLibrary(lib) };
    assert_eq!(left, 3, "a running transcription still needs every file");
    finish_removal(&dir);
    assert_eq!(fs::read_dir(&root)?.count(), 0, "nothing is left after the next start");
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

/// An empty pack and app folder for one provider test.
#[cfg(test)]
fn provider_folders(test: &str) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let root = std::env::temp_dir().join(format!("gpu-pack-{test}-{}", std::process::id()));
    let (pack, exe) = (root.join("pack"), root.join("exe"));
    fs::create_dir_all(&pack)?;
    fs::create_dir_all(&exe)?;
    for name in PROVIDER_DLLS {
        fs::write(pack.join(name), name)?;
    }
    Ok((root, pack, exe))
}

#[test]
fn removing_the_pack_gives_back_providers_it_did_not_place() -> Result<()> {
    let (root, pack, exe) = provider_folders("foreign")?;
    let [shared, cuda] = PROVIDER_DLLS;
    // One is the pack's exact file, put there by hand. The other is a different build.
    fs::write(exe.join(shared), shared)?;
    place_providers(&pack, &exe)?;
    remove_placed(&exe);
    assert!(exe.join(shared).is_file(), "placed by hand");
    assert!(!exe.join(cuda).exists(), "placed by the pack");

    fs::write(exe.join(cuda), "another build")?;
    place_providers(&pack, &exe)?;
    assert_eq!(fs::read_to_string(exe.join(cuda))?, cuda);
    place_providers(&pack, &exe)?;
    remove_placed(&exe);
    assert_eq!(fs::read_to_string(exe.join(cuda))?, "another build");
    assert_eq!(fs::read_dir(&exe)?.count(), 2, "no marker or spare copy is left");
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn a_half_finished_provider_copy_is_still_removed() -> Result<()> {
    let (root, pack, exe) = provider_folders("half")?;
    let [shared, cuda] = PROVIDER_DLLS;
    // A folder in the way of the temporary file makes the second copy fail.
    let block = exe.join(cuda).with_extension("part");
    fs::create_dir(&block)?;
    assert!(place_providers(&pack, &exe).is_err());
    assert!(exe.join(shared).is_file());
    fs::remove_dir(&block)?;
    remove_placed(&exe);
    assert_eq!(fs::read_dir(&exe)?.count(), 0);
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

/// A server that stops answering before its headers or partway through a body.
#[test]
fn cancel_does_not_wait_for_a_stalled_server() -> Result<()> {
    for stall_in_body in [false, true] {
        let server = std::net::TcpListener::bind("127.0.0.1:0")?;
        let url: &'static str = Box::leak(format!("http://{}/pack.zip", server.local_addr()?).into_boxed_str());
        std::thread::spawn(move || {
            let mut open = Vec::new();
            for (i, stream) in server.incoming().flatten().enumerate() {
                let mut stream = stream;
                let _ = stream.read(&mut [0u8; 2048]);
                if stall_in_body {
                    let head = |n: usize| format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {n}\r\nContent-Range: bytes 0-0/1000\r\nConnection: close\r\n\r\n");
                    let _ = stream.write_all(head(if i == 0 { 1 } else { 1000 }).as_bytes());
                    let _ = stream.write_all(b"x");
                    if i == 0 {
                        continue;
                    }
                }
                open.push(stream);
            }
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let flag = cancel.clone();
        std::thread::spawn(move || {
            let client = crate::http::client_builder().build().unwrap();
            let result = RangeReader::open(client, url, flag, Arc::default()).and_then(|mut r| Ok(r.read(&mut [0u8; 10])?));
            let _ = tx.send(result.is_err());
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(700)).is_err(), "still waiting for the server");
        cancel.store(true, Ordering::Relaxed);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(3)), Ok(true), "body: {stall_in_body}");
    }
    Ok(())
}

#[test]
fn a_same_sized_provider_from_another_build_is_set_aside() -> Result<()> {
    let (root, pack, exe) = provider_folders("same-size")?;
    let shared = PROVIDER_DLLS[0];
    let other = "x".repeat(shared.len());
    fs::write(exe.join(shared), &other)?;
    place_providers(&pack, &exe)?;
    assert_eq!(fs::read_to_string(exe.join(shared))?, shared);
    remove_placed(&exe);
    assert_eq!(fs::read_to_string(exe.join(shared))?, other);
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn a_provider_is_put_back_when_the_marker_cannot_be_written() -> Result<()> {
    let (root, pack, exe) = provider_folders("no-marker")?;
    let shared = PROVIDER_DLLS[0];
    fs::write(exe.join(shared), "another build")?;
    fs::create_dir(exe.join(PLACED_MARKER))?;
    assert!(place_providers(&pack, &exe).is_err());
    assert_eq!(fs::read_to_string(exe.join(shared))?, "another build");
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn a_dropped_connection_is_not_reported_as_a_missing_file() -> Result<()> {
    struct Server(io::Cursor<Vec<u8>>, std::rc::Rc<std::cell::Cell<bool>>);
    impl Read for Server {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.1.get() { Err(io::Error::other("The server answered \"503\"")) } else { self.0.read(buf) }
        }
    }
    impl Seek for Server {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut zip = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
    zip.start_file("bin/a.dll", zip::write::SimpleFileOptions::default())?;
    zip.write_all(b"a")?;
    let down = std::rc::Rc::new(std::cell::Cell::new(false));
    let mut zip = zip::ZipArchive::new(Server(zip.finish()?, down.clone()))?;
    let message = |zip: &mut zip::ZipArchive<Server>, member, name| {
        let f = file(CUBLAS_URL, member, name, 1, "");
        zip.by_name(member).map(|_| ()).map_err(|e| member_error(e, &f).to_string())
    };
    assert!(message(&mut zip, "bin/b.dll", "b.dll").unwrap_err().contains("missing"));
    down.set(true);
    let dropped = message(&mut zip, "bin/a.dll", "a.dll").unwrap_err();
    assert!(dropped.contains("503") && !dropped.contains("missing"), "{dropped}");
    Ok(())
}

/// `find_nvidia_gpu` runs at every start. Without an NVIDIA driver its library isn't in System32.
/// This looks for one System32 doesn't hold on any PC.
#[cfg(windows)]
#[test]
#[ignore = "changes the current folder: run alone"]
fn a_dll_beside_a_double_clicked_file_is_not_loaded() {
    let folder = crate::test_server::tempdir("dll");
    std::fs::copy(std::env::var("SystemRoot").unwrap() + r"\System32\version.dll", folder.join("nvcuda_absent.dll")).unwrap();
    let before = std::env::current_dir().unwrap();
    std::env::set_current_dir(&folder).unwrap();
    let lib = load_system_library("nvcuda_absent.dll");
    std::env::set_current_dir(before).unwrap();
    assert!(lib.is_null(), "loaded nvcuda_absent.dll from the current folder");
    assert!(!load_system_library("version.dll").is_null(), "System32 is still searched");
}

/// A server that answers a range with more than was asked for.
#[test]
fn a_range_that_never_ends_is_cut_off() {
    use std::io::{Read as _, Write as _};
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url: &'static str = Box::leak(format!("http://{}/pack.whl", server.local_addr().unwrap()).into_boxed_str());
    std::thread::spawn(move || {
        let (mut c, _) = server.accept().unwrap();
        let _ = c.read(&mut [0; 4096]);
        // No length: the answer lasts as long as the connection.
        let _ = write!(c, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-1023/2000000\r\nConnection: close\r\n\r\n");
        let block = vec![7u8; 1 << 20];
        for _ in 0..300 { if c.write_all(&block).is_err() { return; } }
    });
    let mut got = 0u64;
    let client = crate::http::client_builder().build().unwrap();
    let _ = get_range(&client, url, (0, 1023), &AtomicBool::new(false), |d| got += d.len() as u64);
    assert!(got <= CHUNK, "1 KB was asked for, {} MB were kept in memory", got >> 20);
}

/// Every later part of the pack is tried four times. The very first request, for the size, only once,
/// so one busy answer ends the whole install.
#[test]
fn one_busy_answer_at_the_start_does_not_end_the_install() {
    use std::io::Write;
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url: &'static str = Box::leak(format!("http://{}/pack.zip", server.local_addr().unwrap()).into_boxed_str());
    std::thread::spawn(move || for (n, mut stream) in server.incoming().flatten().enumerate() {
        crate::test_server::read_head(&mut stream);
        let _ = if n == 0 { write!(stream, "HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") }
            else { write!(stream, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-0/1000\r\nContent-Length: 1\r\nConnection: close\r\n\r\nx") };
    });
    let opened = RangeReader::open(crate::http::client_builder().build().unwrap(), url, Arc::default(), Arc::default());
    assert!(opened.is_ok(), "{:#}", opened.err().unwrap());
}
