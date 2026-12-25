//! A download on its way into the models folder.
//!
//! Several apps can share that folder and fetch the same file at once, so every download writes
//! under a name of its own. The file gets its real name only after it was read back and checked.
//!
//! An interrupted download stays, with a record beside it of where it came from, how much of it is
//! there and the hash of that much. The next download of the same file goes on with it.
use crate::safe_file;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// How often the record is renewed. A crash or a power cut costs no more than this.
const SAVE_EVERY: Duration = if cfg!(test) { Duration::from_millis(20) } else { Duration::from_secs(5) };

/// An interrupted download nobody goes on with is deleted after this long.
const GIVEN_UP: Duration = Duration::from_secs(30 * 24 * 3600);

/// Which file a download is, so that another one can go on with it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Origin {
    pub url: String,
    /// What the server calls this version of the file.
    pub mark: String,
    pub total: u64,
}

#[derive(Serialize, Deserialize)]
struct Record {
    origin: Origin,
    size: u64,
    /// Of the first `size` bytes.
    sha256: String,
}

pub struct PartFile {
    path: PathBuf,
    /// `None` once closed.
    file: Option<File>,
    written: ring::digest::Context,
    size: u64,
    /// The part stays for another try if this is known.
    origin: Option<Origin>,
    /// How much of it the record covers, and since when.
    saved: (u64, Instant),
}

impl PartFile {
    pub fn create(target: &Path) -> io::Result<Self> {
        remove_abandoned(target);
        let name = target.file_name().unwrap_or_default().to_string_lossy();
        let path = target.with_file_name(format!("{name}.{}.part", uuid::Uuid::new_v4().simple()));
        let file = options().create_new(true).open(&path)?;
        Ok(Self::new(path, file))
    }

    /// Goes on with what an interrupted download of `url` left, or else starts a new one.
    pub fn open(target: &Path, url: &str, cancel: &AtomicBool) -> io::Result<Self> {
        let mut found: Vec<PathBuf> = fs::read_dir(target.parent().unwrap_or(Path::new("."))).into_iter().flatten().flatten().map(|e| e.path())
            .filter(|path| part_of(path).is_some_and(|name| Some(OsStr::new(name)) == target.file_name()) && record_of(path).is_file())
            .collect();
        found.sort_by_key(|path| std::cmp::Reverse(path.metadata().map_or(0, |m| m.len())));
        let mut mine = None;
        for path in found {
            // Windows refuses if another app is still writing it.
            let Ok(file) = options().open(&path) else { continue };
            let mut part = Self::new(path, file);
            // One that is of no use is deleted here.
            if mine.is_none() && part.take_up(url, cancel) {
                mine = Some(part);
            }
        }
        mine.map_or_else(|| Self::create(target), Ok)
    }

    fn new(path: PathBuf, file: File) -> Self {
        Self { path, file: Some(file), written: ring::digest::Context::new(&ring::digest::SHA256), size: 0, origin: None, saved: (0, Instant::now()) }
    }

    /// Whether the part belongs to `url` and still holds what its record says.
    fn take_up(&mut self, url: &str, cancel: &AtomicBool) -> bool {
        let record = fs::read(record_of(&self.path)).ok().and_then(|text| serde_json::from_slice::<Record>(&text).ok());
        let Some(Record { origin, size, sha256 }) = record.filter(|r| r.origin.url == url && r.size <= r.origin.total) else { return false };
        let Some(file) = &mut self.file else { return false };
        let read = digest(&mut file.take(size), &mut self.written, cancel);
        // What came after the last record is not covered by its hash.
        let usable = read.is_ok_and(|n| n == size) && hex(self.written.clone().finish().as_ref()) == sha256
            && file.set_len(size).is_ok() && file.seek(SeekFrom::Start(size)).is_ok();
        if usable {
            (self.size, self.saved, self.origin) = (size, (size, Instant::now()), Some(origin));
        }
        usable
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn origin(&self) -> Option<&Origin> {
        self.origin.as_ref()
    }

    /// Empties it, to start again with this file.
    pub fn restart(&mut self, origin: Option<Origin>) -> io::Result<()> {
        self.discard();
        let file = self.file()?;
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        self.written = ring::digest::Context::new(&ring::digest::SHA256);
        self.size = 0;
        self.origin = origin;
        Ok(())
    }

    /// Nobody will go on with it, so it is deleted at the end.
    pub fn discard(&mut self) {
        self.origin = None;
        self.saved.0 = 0;
        let _ = fs::remove_file(record_of(&self.path));
    }

    /// Notes from time to time how far it got.
    pub fn save_now_and_then(&mut self) {
        if self.origin.is_some() && self.saved.1.elapsed() >= SAVE_EVERY {
            if let Err(e) = self.save() {
                tracing::warn!("Could not note how far a download got: {e}");
                self.saved.1 = Instant::now();
            }
        }
    }

    fn save(&mut self) -> io::Result<()> {
        let Some(origin) = self.origin.clone() else { return Ok(()) };
        // On the disk before the record says so.
        self.file()?.sync_data()?;
        let record = Record { origin, size: self.size, sha256: hex(self.written.clone().finish().as_ref()) };
        safe_file::write(&record_of(&self.path), &serde_json::to_vec(&record)?)?;
        self.saved = (self.size, Instant::now());
        Ok(())
    }

    fn file(&mut self) -> io::Result<&mut File> {
        self.file.as_mut().ok_or_else(|| io::Error::other("The file is closed"))
    }

    /// Reads the finished file back. It must hold exactly what was written, and match `sha256`
    /// where one is known. If not, nobody goes on with it.
    pub fn check(&mut self, sha256: Option<&str>) -> Result<()> {
        let checked = self.read_back(sha256);
        if checked.is_err() {
            self.discard();
        }
        checked
    }

    fn read_back(&mut self, sha256: Option<&str>) -> Result<()> {
        let written = hex(self.written.clone().finish().as_ref());
        let size = self.size;
        let file = self.file()?;
        file.sync_all().context("Could not write the downloaded file")?;
        file.seek(SeekFrom::Start(0))?;
        let (found, length) = hash(file).context("Could not read the downloaded file back")?;
        if found != written || length != size {
            bail!("The downloaded file was damaged on disk and was deleted");
        }
        if sha256.is_some_and(|expected| !found.eq_ignore_ascii_case(expected)) {
            bail!("The downloaded file failed its SHA-256 check and was deleted");
        }
        Ok(())
    }

    /// Gives the checked file its real name.
    pub fn install(mut self, target: &Path) -> Result<()> {
        // If this fails, the next try finds a whole file.
        if self.size > self.saved.0 {
            let _ = self.save();
        }
        self.file = None;
        // A virus scanner may still be reading it.
        safe_file::insist(|| match fs::rename(&self.path, target) {
            // Another app got there first and is already using the file.
            Err(_) if target.metadata().is_ok_and(|m| m.is_file() && m.len() == self.size) => Ok(()),
            done => done,
        })
        .with_context(|| format!("Could not save {}", target.file_name().unwrap_or_default().to_string_lossy()))?;
        self.discard();
        Ok(())
    }
}

/// Others may read the file, but not change or delete it.
fn options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ);
    options
}

/// The record beside a part.
fn record_of(part: &Path) -> PathBuf {
    let mut name = part.as_os_str().to_owned();
    name.push(".json");
    name.into()
}

/// The name of the file that a part is a download of.
fn part_of(path: &Path) -> Option<&str> {
    let (name, id) = path.file_name()?.to_str()?.strip_suffix(".part")?.rsplit_once('.')?;
    uuid::Uuid::try_parse(id).is_ok().then_some(name)
}

impl Write for PartFile {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = self.file()?.write(data)?;
        self.written.update(&data[..n]);
        self.size += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file()?.flush()
    }
}

/// Removes the part, unless another try can go on with it.
impl Drop for PartFile {
    fn drop(&mut self) {
        if self.origin.is_some() && self.size > self.saved.0 {
            let _ = self.save();
        }
        self.file = None;
        if self.saved.0 == 0 {
            let _ = fs::remove_file(record_of(&self.path));
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Deletes what a crash left of earlier downloads of `target` that nobody can go on with, and
/// what nobody went on with for long, whatever file it was. Windows refuses to delete one that
/// is still being written. A minute's rest covers the moment between closing and renaming.
fn remove_abandoned(target: &Path) {
    let Some(folder) = target.parent() else { return };
    let old_name = target.with_extension("part");
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let path = entry.path();
        let is_record = path.extension().is_some_and(|e| e == "json");
        let part = if is_record { path.with_extension("") } else { path.clone() };
        let rest = match part_of(&part) {
            Some(name) if !is_record && Some(OsStr::new(name)) == target.file_name() && !record_of(&part).is_file() => Duration::from_secs(60),
            Some(_) => GIVEN_UP,
            None if path == old_name => Duration::from_secs(60),
            None => continue,
        };
        if entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|age| age > rest)) {
            let _ = fs::remove_file(path);
        }
    }
}

/// The SHA-256 and size of everything left to read.
pub fn hash(source: &mut impl Read) -> io::Result<(String, u64)> {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let size = digest(source, &mut ctx, &AtomicBool::new(false))?;
    Ok((hex(ctx.finish().as_ref()), size))
}

/// Adds everything left to read, or what was read until canceled. Returns how much that was.
fn digest(source: &mut impl Read, ctx: &mut ring::digest::Context, cancel: &AtomicBool) -> io::Result<u64> {
    let mut buf = vec![0u8; 256 * 1024];
    let mut size = 0;
    while !cancel.load(Ordering::Relaxed) {
        match source.read(&mut buf)? {
            0 => break,
            n => {
                ctx.update(&buf[..n]);
                size += n as u64;
            }
        }
    }
    Ok(size)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_checked_files_get_their_real_name() {
        let dir = crate::test_server::tempdir("part");
        let target = dir.join("model.bin");
        let names = || {
            let mut names: Vec<_> = fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
            names.sort();
            names
        };
        let mut part = PartFile::create(&target).unwrap();
        part.write_all(b"abc").unwrap();
        // Nobody else can change or delete it, and a second download gets a file of its own.
        assert!(fs::write(part.path(), "x").is_err() && fs::remove_file(part.path()).is_err());
        let other = PartFile::create(&target).unwrap();
        assert_ne!(part.path(), other.path());
        drop(other);
        assert!(part.check(Some(&"0".repeat(64))).unwrap_err().to_string().contains("SHA-256"));
        part.check(Some("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD")).unwrap();
        part.install(&target).unwrap();
        assert_eq!((fs::read(&target).unwrap(), names()), (b"abc".to_vec(), vec!["model.bin".to_string()]));

        // Damage on disk is noticed even without a known hash.
        let mut part = PartFile::create(&target).unwrap();
        part.write_all(b"abc").unwrap();
        part.file().unwrap().seek(SeekFrom::Start(0)).unwrap();
        part.file().unwrap().write_all(b"x").unwrap();
        assert!(part.check(None).is_err());
        drop(part);
        assert_eq!(names(), ["model.bin"]);
        fs::remove_dir_all(dir).unwrap();
    }

    const URL: &str = "https://example.com/model.bin";

    /// What a download of `abcdef` leaves that is interrupted after `abc`.
    fn interrupted(target: &Path) -> PathBuf {
        let mut part = PartFile::create(target).unwrap();
        part.restart(Some(Origin { url: URL.into(), mark: "a".into(), total: 6 })).unwrap();
        part.write_all(b"abc").unwrap();
        part.path().to_path_buf()
    }

    fn open(target: &Path, url: &str) -> PartFile {
        PartFile::open(target, url, &AtomicBool::new(false)).unwrap()
    }

    #[test]
    fn an_interrupted_part_is_gone_on_with() {
        let dir = crate::test_server::tempdir("resume");
        let target = dir.join("model.bin");
        let path = interrupted(&target);
        // After a crash it can hold more than the record says.
        File::options().append(true).open(&path).unwrap().write_all(b"??").unwrap();
        let mut part = open(&target, URL);
        assert_eq!((part.path(), part.size(), part.origin().unwrap().mark.as_str()), (path.as_path(), 3, "a"));
        // Another app doesn't touch it meanwhile.
        let other = open(&target, URL);
        assert!(other.path() != path && other.size() == 0);
        drop(other);
        part.write_all(b"def").unwrap();
        part.check(Some("bef57ec7f53a6d40beb640a780a639c83bc29ac8a9816f1fc6c5c6dcd93c4721")).unwrap();
        // Something is in the way of the real name: the finished part stays too.
        fs::create_dir(&target).unwrap();
        assert!(part.install(&target).is_err());
        fs::remove_dir(&target).unwrap();
        let mut part = open(&target, URL);
        assert_eq!(part.size(), 6);
        part.check(None).unwrap();
        part.install(&target).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"abcdef");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_part_that_is_damaged_or_of_another_file_is_deleted() {
        let dir = crate::test_server::tempdir("unusable");
        let target = dir.join("model.bin");
        let canceled = AtomicBool::new(true);
        type Harm = fn(&Path);
        let cases: [(&str, Harm, &str, &AtomicBool); 5] = [
            ("changed", |p| fs::write(p, "abX").unwrap(), URL, &AtomicBool::new(false)),
            ("cut off", |p| fs::write(p, "ab").unwrap(), URL, &AtomicBool::new(false)),
            ("no readable record", |p| fs::write(record_of(p), "{").unwrap(), URL, &AtomicBool::new(false)),
            ("another file", |_| {}, "https://example.com/new.bin", &AtomicBool::new(false)),
            ("canceled", |_| {}, URL, &canceled),
        ];
        for (what, harm, url, cancel) in cases {
            harm(&interrupted(&target));
            let part = PartFile::open(&target, url, cancel).unwrap();
            assert!(part.size() == 0 && part.origin().is_none(), "{what}");
            drop(part);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "{what}");
        }
        // The same if the finished file fails its check.
        interrupted(&target);
        let mut part = open(&target, URL);
        part.write_all(b"def").unwrap();
        assert!(part.check(Some(&"0".repeat(64))).is_err());
        drop(part);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_part_nobody_goes_on_with_is_deleted_after_a_month() {
        let dir = crate::test_server::tempdir("given-up");
        let [old, recent] = [31, 1].map(|days| {
            let part = interrupted(&dir.join(format!("{days}.bin")));
            for path in [record_of(&part), part.clone()] {
                File::options().write(true).open(path).unwrap().set_modified(std::time::SystemTime::now() - Duration::from_secs(days * 24 * 3600)).unwrap();
            }
            part
        });
        drop(PartFile::create(&dir.join("other.bin")).unwrap());
        assert!(!old.exists() && !record_of(&old).exists());
        assert!(recent.exists() && record_of(&recent).exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parts_left_by_a_crash_are_removed() {
        let dir = crate::test_server::tempdir("abandoned");
        let target = dir.join("model.bin");
        let id = "0123456789abcdef0123456789abcdef";
        let old = std::time::SystemTime::now() - Duration::from_secs(3600);
        for (name, rested) in [(format!("model.bin.{id}.part"), true), ("model.part".into(), true), ("other.part".into(), true), (format!("model.bin.f{}.part", &id[1..]), false)] {
            fs::write(dir.join(&name), "x").unwrap();
            if rested {
                File::options().write(true).open(dir.join(&name)).unwrap().set_modified(old).unwrap();
            }
        }
        drop(PartFile::create(&target).unwrap());
        let mut left: Vec<_> = fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, [format!("model.bin.f{}.part", &id[1..]), "other.part".into()]);
        fs::remove_dir_all(dir).unwrap();
    }
}
