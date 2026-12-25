//! Remembers which models a graphics card can't run, so that a job doesn't try again each
//! time and load the model twice. Kept until the driver, the app or the model file changes.
use crate::safe_file;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::UNIX_EPOCH;

/// A card whose memory a game holds, or that hung, may do better next time. Not for ever.
const ENOUGH: u32 = 3;

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Refusal {
    /// CUDA or DirectML.
    backend: String,
    model: String,
    /// Length and time of the model file.
    file: (u64, u64),
    /// Every graphics card with the version of its driver.
    drivers: String,
    /// Name, length and time of the app. Several apps can share the model folder.
    app: (String, u64, u64),
    /// How often it failed. 0 is for a card that was checked and gives the right results.
    times: u32,
    reason: String,
}

impl Refusal {
    fn same_try(&self, other: &Self) -> bool {
        (&self.backend, &self.model, self.file, &self.drivers, &self.app) == (&other.backend, &other.model, other.file, &other.drivers, &other.app)
    }

    /// About the same model in the same app, maybe before an update.
    fn same_place(&self, other: &Self) -> bool {
        (&self.backend, &self.model, &self.app.0) == (&other.backend, &other.model, &other.app.0)
    }
}

struct Known {
    list: Vec<Refusal>,
    /// Two workers of one job fail together. That is one time. A failure that won't pass counts
    /// also after one that may.
    counted: Vec<(String, String, bool)>,
}

fn known() -> MutexGuard<'static, Known> {
    static KNOWN: OnceLock<Mutex<Known>> = OnceLock::new();
    KNOWN.get_or_init(|| Mutex::new(Known { list: read(), counted: Vec::new() })).lock().unwrap_or_else(|e| e.into_inner())
}

fn stored_at() -> PathBuf {
    #[cfg(test)]
    return std::env::temp_dir().join(format!("graphics-card-{}.json", std::process::id()));
    #[cfg(not(test))]
    crate::models::models_dir().join("graphics-card.json")
}

fn read() -> Vec<Refusal> {
    safe_file::insist(|| std::fs::read(stored_at())).ok().and_then(|text| serde_json::from_slice(&text).ok()).unwrap_or_default()
}

/// Losing this only costs another try.
fn write(list: &[Refusal]) {
    let path = stored_at();
    if let Some(folder) = path.parent() {
        safe_file::clean(folder, safe_file::ABANDONED, safe_file::is_name);
    }
    let done = serde_json::to_vec_pretty(list).map_err(std::io::Error::from).and_then(|text| safe_file::write(&path, &text));
    if let Err(e) = done {
        tracing::warn!("Could not save what the graphics card can't run: {e}");
    }
}

fn stamp(path: &Path) -> (u64, u64) {
    let Ok(m) = std::fs::metadata(path) else { return (0, 0) };
    let time = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    (m.len(), time.map_or(0, |t| t.as_secs()))
}

fn app() -> &'static (String, u64, u64) {
    static APP: OnceLock<(String, u64, u64)> = OnceLock::new();
    APP.get_or_init(|| {
        let exe = std::env::current_exe().unwrap_or_default();
        let (len, time) = stamp(&exe);
        (exe.file_name().unwrap_or_default().to_string_lossy().into_owned(), len, time)
    })
}

fn this_try(model: &Path, backend: &str) -> Refusal {
    static DRIVERS: OnceLock<String> = OnceLock::new();
    // The folder tells the models of different sizes apart.
    let name: PathBuf = model.iter().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
    Refusal {
        backend: backend.into(),
        model: name.to_string_lossy().into_owned(),
        file: stamp(model),
        drivers: DRIVERS.get_or_init(drivers).clone(),
        app: app().clone(),
        times: 0,
        reason: String::new(),
    }
}

/// Whether trying again is a waste of time.
pub fn is_refused(model: &Path, backend: &str) -> bool {
    let known = known();
    if known.list.is_empty() {
        return false;
    }
    let this = this_try(model, backend);
    known.list.iter().any(|r| r.times >= ENOUGH && r.same_try(&this))
}

/// Call it when the card failed at something the processor could do.
pub(crate) fn refused(model: &Path, backend: &str, reason: &str) {
    let mut known = known();
    let mut this = this_try(model, backend);
    let passing = may_pass(reason);
    let run = (this.backend.clone(), this.model.clone(), passing);
    let lasting = known.list.iter().any(|r| r.times >= ENOUGH && r.same_try(&this));
    if known.counted.contains(&run) || passing && lasting {
        return;
    }
    known.counted.push(run);
    // Another app may have written since.
    let mut list = read();
    let before = list.iter().find(|r| r.same_try(&this)).map_or(0, |r| r.times);
    this.times = if passing { (before + 1).min(ENOUGH) } else { ENOUGH };
    this.reason = reason.chars().take(500).collect();
    list.retain(|r| !r.same_place(&this));
    list.push(this);
    write(&list);
    known.list = list;
}

/// Whether the card's results were compared with the processor's.
pub(super) fn is_checked(model: &Path, backend: &str) -> bool {
    let known = known();
    !known.list.is_empty() && {
        let this = this_try(model, backend);
        known.list.iter().any(|r| r.times == 0 && r.same_try(&this))
    }
}

/// Call it when they were the same.
pub(super) fn checked(model: &Path, backend: &str) {
    let mut known = known();
    let this = this_try(model, backend);
    let mut list = read();
    list.retain(|r| !r.same_place(&this));
    list.push(this);
    write(&list);
    known.list = list;
}

/// Call it when the card could run the model.
pub(super) fn worked(model: &Path, backend: &str) {
    let mut known = known();
    if known.list.is_empty() {
        return;
    }
    let this = this_try(model, backend);
    if known.list.iter().any(|r| r.same_place(&this) && !(r.times == 0 && r.same_try(&this))) {
        let mut list = read();
        list.retain(|r| !r.same_place(&this));
        write(&list);
        known.list = list;
    }
}

/// Out of memory, or the card was reset or taken away.
pub(crate) fn may_pass(reason: &str) -> bool {
    let reason = reason.to_ascii_lowercase();
    ["887a", "8007000e", "allocate memory", "out of memory", "not enough memory"].iter().any(|r| reason.contains(r))
}

#[cfg(not(windows))]
fn drivers() -> String {
    String::new()
}

/// Name and driver version of each display adapter, as the Device Manager lists them.
#[cfg(windows)]
fn drivers() -> String {
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ};
    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }
    let read = |index: u32, name: &str| {
        let key = wide(&format!(r"SYSTEM\CurrentControlSet\Control\Class\{{4d36e968-e325-11ce-bfc1-08002be10318}}\{index:04}"));
        let (name, mut text, mut bytes) = (wide(name), [0u16; 256], 512u32);
        // SAFETY: the names end in zero and `bytes` is the size of `text`.
        let error = unsafe {
            RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), name.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), text.as_mut_ptr().cast(), &mut bytes)
        };
        (error == 0).then(|| String::from_utf16_lossy(&text[..(bytes as usize / 2).saturating_sub(1)]))
    };
    let all = (0..32).filter_map(|i| Some(format!("{} {}", read(i, "DriverDesc")?, read(i, "DriverVersion")?)));
    all.collect::<Vec<_>>().join("; ")
}

/// Tests that change what is known take turns: they share one file.
#[cfg(test)]
pub(super) static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_is_remembered_until_something_changes() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("some-model").join("encoder.onnx");
        std::fs::create_dir_all(model.parent().unwrap()).unwrap();
        std::fs::write(&model, "one").unwrap();
        // What the next start of the app sees.
        let restart = || { let mut k = known(); k.list = read(); k.counted.clear(); };
        let change = |f: &dyn Fn(&mut Refusal)| {
            let mut list = read();
            list.iter_mut().for_each(f);
            write(&list);
            restart();
        };

        assert!(!is_refused(&model, "DirectML"));
        refused(&model, "DirectML", "Reshape node: 80070057 The parameter is incorrect.");
        restart();
        assert!(is_refused(&model, "DirectML"));
        assert!(!is_refused(&model, "CUDA"));
        assert!(!is_refused(&dir.path().join("other-model").join("encoder.onnx"), "DirectML"));

        std::fs::write(&model, "another").unwrap();
        assert!(!is_refused(&model, "DirectML"), "another model file");
        refused(&model, "DirectML", "80070057");
        restart();
        assert!(is_refused(&model, "DirectML"));
        change(&|r| r.drivers.push_str(" older"));
        assert!(!is_refused(&model, "DirectML"), "another driver");
        refused(&model, "DirectML", "80070057");
        change(&|r| r.app.1 += 1);
        assert!(!is_refused(&model, "DirectML"), "another app version");
        refused(&model, "DirectML", "80070057");
        assert_eq!(read().iter().filter(|r| r.model.contains("some-model")).count(), 1, "old ones go");

        // A full or hung card gets three jobs, and a job that works starts the count again.
        worked(&model, "DirectML");
        for round in 0..2 {
            for job in 1..=3 {
                restart();
                assert!(!is_refused(&model, "DirectML"), "{round} {job}");
                refused(&model, "DirectML", "887A0005 The GPU device instance has been suspended.");
                refused(&model, "DirectML", "887A0005, the second worker");
                if round == 0 && job == 2 {
                    worked(&model, "DirectML");
                    break;
                }
            }
        }
        assert!(is_refused(&model, "DirectML"));
        worked(&model, "DirectML");

        assert!(!is_checked(&model, "DirectML"));
        checked(&model, "DirectML");
        restart();
        worked(&model, "DirectML");
        assert!(is_checked(&model, "DirectML") && !is_refused(&model, "DirectML"));
        change(&|r| r.drivers.push_str(" older"));
        assert!(!is_checked(&model, "DirectML"), "another driver");

        // A damaged file is as good as none.
        std::fs::write(stored_at(), "{").unwrap();
        restart();
        assert!(!is_refused(&model, "DirectML"));
        let _ = std::fs::remove_file(stored_at());
    }

    #[cfg(windows)]
    #[test]
    fn a_driver_is_named_with_its_version() {
        let found = drivers();
        assert!(found.is_empty() || found.contains('.'), "{found}");
    }
}
