//! Writes a file whole or not at all: first under a name of its own beside it, which then takes
//! the file's place in one step.
//!
//! Everything the engine and the apps save goes through here, so there is one name for
//! what a crash or a power cut in between leaves: `save-<random id>.tmp`. It may hold a whole
//! transcript. So it goes with the project it lies beside, with the next save of the same kind,
//! and at the next start.
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Before that, a version that closes the file first may still be about to rename it.
pub const ABANDONED: Duration = Duration::from_secs(60);

/// The new contents of a file, until they take its place. Gone if they don't.
pub struct NewFile {
    // Open until the end. So everyone can tell a save under way from one that was cut off.
    file: Option<File>,
    path: PathBuf,
}

impl NewFile {
    pub fn beside(target: &Path) -> io::Result<Self> {
        let folder = target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let path = folder.join(format!("save-{}.tmp", uuid::Uuid::new_v4().simple()));
        Ok(Self { file: Some(OpenOptions::new().read(true).write(true).create_new(true).open(&path)?), path })
    }

    pub fn as_file_mut(&mut self) -> &mut File {
        self.file.as_mut().expect("open until it is dropped")
    }

    /// Replaces the file.
    pub fn put(mut self, target: &Path) -> io::Result<()> {
        self.as_file_mut().sync_all()?;
        insist(|| fs::rename(&self.path, target))
    }

    /// Only if there is no such file yet. Else an error of the kind `AlreadyExists`.
    pub fn put_new(&mut self, target: &Path) -> io::Result<()> {
        self.as_file_mut().sync_all()?;
        // Both names are the same file for a moment. Not every drive can do that.
        match fs::hard_link(&self.path, target) {
            Err(e) if e.kind() != io::ErrorKind::AlreadyExists => {
                if target.symlink_metadata().is_ok() {
                    return Err(io::ErrorKind::AlreadyExists.into());
                }
                insist(|| fs::rename(&self.path, target))
            }
            done => done,
        }
    }
}

impl Write for NewFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.as_file_mut().write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.as_file_mut().flush()
    }
}

impl Drop for NewFile {
    fn drop(&mut self) {
        self.file = None;
        // Not there any more if it took the file's place.
        let _ = fs::remove_file(&self.path);
    }
}

/// Virus scanners and other copies hold a file for a moment, on a busy PC for more than one. The
/// window doesn't stand still for as long as a save in the background can wait. Being denied
/// passes sooner or not at all.
pub fn insist<T>(act: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    insist_for(Duration::from_secs(if std::thread::current().name() == Some("main") { 2 } else { 10 }), act)
}

/// The same for less than a second, for whoever looks again later by itself.
pub fn insist_shortly<T>(act: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    insist_for(Duration::from_millis(800), act)
}

fn insist_for<T>(held: Duration, mut act: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let start = Instant::now();
    let denied = Duration::from_millis(800);
    loop {
        match act() {
            Err(e) if start.elapsed() < if in_use(&e) { held } else if e.kind() == io::ErrorKind::PermissionDenied { denied } else { Duration::ZERO } => {
                std::thread::sleep(Duration::from_millis(20));
            }
            done => return done,
        }
    }
}

/// Another program has it open and lets nobody in.
pub fn in_use(e: &io::Error) -> bool {
    cfg!(windows) && matches!(e.raw_os_error(), Some(32 | 33))
}

pub fn write(target: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut new = NewFile::beside(target)?;
    new.write_all(bytes)?;
    new.put(target)
}

/// What removing a file came to. Not being there is what was asked for.
pub fn gone(removed: io::Result<()>) -> io::Result<()> {
    removed.or_else(|e| if e.kind() == io::ErrorKind::NotFound { Ok(()) } else { Err(e) })
}

/// The name of a save under way, or of one that was cut off.
pub fn is_name(name: &str) -> bool {
    id(name).is_some_and(|id| id.get_version_num() == 4)
}

/// The same or the lock of a project, which is always in use or gone.
pub fn is_name_or_lock(name: &str) -> bool {
    id(name).is_some()
}

fn id(name: &str) -> Option<uuid::Uuid> {
    let id = name.strip_prefix("save-")?.strip_suffix(".tmp")?;
    uuid::Uuid::try_parse(id).ok().filter(|_| id.len() == 32)
}

/// The same, or as apps built on this one named them before. Others use such names too, so
/// this is only for folders with something of the app's in them.
pub fn is_name_beside_ours(name: &str) -> bool {
    is_name(name) || name.strip_prefix(".tmp").is_some_and(|id| id.len() == 6 && id.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// Whether nobody is writing it any more.
pub fn is_cut_off(path: &Path) -> bool {
    let mut options = OpenOptions::new();
    options.write(true);
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 0);
    let free = options.open(path).is_ok();
    free && (cfg!(windows) || is_older(path, ABANDONED))
}

fn is_older(path: &Path, age: Duration) -> bool {
    age.is_zero() || fs::metadata(path).and_then(|m| m.modified()).is_ok_and(|at| at.elapsed().is_ok_and(|since| since >= age))
}

/// Removes what saves left in this folder that were cut off at least `age` ago.
pub fn clean(folder: &Path, age: Duration, named: fn(&str) -> bool) {
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let ours = entry.file_name().to_str().is_some_and(named) && entry.file_type().is_ok_and(|t| t.is_file());
        if ours && is_older(&entry.path(), age) && is_cut_off(&entry.path()) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// For tests: the lines outside of tests in the source files of a folder that write a file in
/// place, where a crash or a full drive leaves half of it.
#[doc(hidden)]
pub fn other_writers(folder: &Path) -> Vec<String> {
    let mut lines = crate::program::lines_with(folder, "safe_file.rs", &["File::create(", "fs::write("]);
    lines.retain(|line| !line.contains("PartFile::create("));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(dir: &Path) -> Vec<String> {
        let mut all: Vec<_> = fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        all.sort();
        all
    }

    #[test]
    fn a_file_is_replaced_in_one_step_and_nothing_stays() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("notes.json");
        write(&file, b"one").unwrap();
        write(&file, b"two").unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"two");
        let mut new = NewFile::beside(&file).unwrap();
        new.write_all(b"three").unwrap();
        assert_eq!(new.put_new(&file).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        new.put_new(&dir.path().join("other.json")).unwrap();
        drop(new);
        assert_eq!(fs::read(dir.path().join("other.json")).unwrap(), b"three");
        drop(NewFile::beside(&file).unwrap());
        assert!(write(&dir.path().join("gone/notes.json"), b"x").is_err());
        assert_eq!(names(dir.path()), ["notes.json", "other.json"]);
    }

    #[test]
    fn no_file_is_written_in_place() {
        assert_eq!(other_writers(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")), [""; 0], "use safe_file::write");
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "fn a() {\n    std::fs::write(1, 2);\n    PartFile::create(3);\n}\n#[test]\nfn b() {\n    File::create(4);\n}\n").unwrap();
        assert_eq!(other_writers(dir.path()), ["a.rs: std::fs::write(1, 2);"]);
    }

    #[test]
    fn only_what_nobody_writes_any_more_is_cleaned() {
        let dir = tempfile::tempdir().unwrap();
        let mut under_way = NewFile::beside(&dir.path().join("a.json")).unwrap();
        under_way.write_all(b"new").unwrap();
        let id = uuid::Uuid::new_v4().simple();
        for name in [format!("save-{id}.tmp"), ".tmpAb12Cd".into(), "save-game.tmp".into(), ".tmpfile".into()] {
            fs::write(dir.path().join(name), "x").unwrap();
        }
        clean(dir.path(), ABANDONED, is_name_beside_ours);
        assert_eq!(names(dir.path()).len(), 5, "too young");
        clean(dir.path(), Duration::ZERO, is_name);
        assert_eq!(names(dir.path()).len(), 4);
        clean(dir.path(), Duration::ZERO, is_name_beside_ours);
        assert_eq!(names(dir.path()).len(), 3, "{:?}", names(dir.path()));
        under_way.put(&dir.path().join("a.json")).unwrap();
        assert_eq!(names(dir.path()), [".tmpfile", "a.json", "save-game.tmp"]);
    }
}
