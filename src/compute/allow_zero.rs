//! DirectML refuses every Reshape with `allowzero=1`, which newer exports of a model write even
//! where no size is ever 0, and only then the flag means anything. This opens such a model
//! with the flag off. The file stays as it is.
use anyhow::{ensure, Result};
use std::fs::File;
use std::path::Path;

/// The attribute's name (field 1) and value (field 3), as protobuf stores them.
const FLAG: &[u8] = b"\x0a\x09allowzero\x18\x01";

/// Turns the flag off everywhere and says how often it was on.
fn turn_off(model: &mut [u8]) -> usize {
    let at: Vec<usize> = memchr::memmem::find_iter(model, FLAG).map(|i| i + FLAG.len() - 1).collect();
    for &i in &at {
        model[i] = 0;
    }
    at.len()
}

/// Calls `load` with the model's bytes, the flag turned off in them.
pub(super) fn with_flag_off<T>(path: &Path, load: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
    let mut copy = PrivateCopy::of(&File::open(path)?)?;
    let count = turn_off(copy.bytes());
    tracing::debug!("Turned allowzero off {count} times in {}", path.display());
    load(copy.bytes())
}

/// A file in memory. Only the pages that are written to take memory of their own, and the
/// file never changes.
struct PrivateCopy {
    start: *mut u8,
    len: usize,
}

impl PrivateCopy {
    fn of(file: &File) -> Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile, FILE_MAP_COPY, PAGE_WRITECOPY};
        let len = usize::try_from(file.metadata()?.len())?;
        ensure!(len > 0, "The model file is empty");
        // SAFETY: the file is open, and the view keeps what it needs after the handle is closed.
        unsafe {
            let mapping = CreateFileMappingW(file.as_raw_handle() as _, std::ptr::null(), PAGE_WRITECOPY, 0, 0, std::ptr::null());
            ensure!(!mapping.is_null(), std::io::Error::last_os_error());
            let view = MapViewOfFile(mapping, FILE_MAP_COPY, 0, 0, len);
            let error = std::io::Error::last_os_error();
            CloseHandle(mapping);
            ensure!(!view.Value.is_null(), error);
            Ok(Self { start: view.Value.cast(), len })
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view is this long and nothing else has it. Windows keeps others from
        // making a mapped file shorter.
        unsafe { std::slice::from_raw_parts_mut(self.start, self.len) }
    }
}

impl Drop for PrivateCopy {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
        // SAFETY: made by MapViewOfFile, and nothing borrows it any more.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.start.cast() }) };
    }
}

#[test]
fn the_flag_is_off_in_memory_and_the_file_stays() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.onnx");
    let on = [b"abc", FLAG, b"\xa0\x01\x02 allowzero \x0a\x09allowzero\x18\x00", FLAG].concat();
    std::fs::write(&path, &on).unwrap();
    let off = with_flag_off(&path, |bytes| Ok(bytes.to_vec())).unwrap();
    assert_eq!(off.iter().zip(&on).filter(|(a, b)| a != b).map(|(a, b)| (*a, *b)).collect::<Vec<_>>(), [(0, 1), (0, 1)]);
    assert_eq!((off.len(), std::fs::read(&path).unwrap()), (on.len(), on));
    std::fs::write(&path, "").unwrap();
    assert!(with_flag_off(&path, |_| Ok(())).is_err());
}
