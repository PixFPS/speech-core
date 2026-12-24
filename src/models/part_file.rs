//! A download on its way into the models folder.
//!
//! Several apps can share that folder and fetch the same file at once, so every download writes
//! under a name of its own. The file gets its real name only after it was read back and checked.
use anyhow::{bail, Context, Result};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct PartFile {
    path: PathBuf,
    /// `None` once closed.
    file: Option<File>,
    written: ring::digest::Context,
    size: u64,
}

impl PartFile {
    pub fn create(target: &Path) -> io::Result<Self> {
        remove_abandoned(target);
        let name = target.file_name().unwrap_or_default().to_string_lossy();
        let path = target.with_file_name(format!("{name}.{}.part", uuid::Uuid::new_v4().simple()));
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            // Others may read the file, but not change or delete it.
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ);
        }
        let file = Some(options.open(&path)?);
        Ok(Self { path, file, written: ring::digest::Context::new(&ring::digest::SHA256), size: 0 })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Empties it, to start again.
    pub fn restart(&mut self) -> io::Result<()> {
        let file = self.file()?;
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        self.written = ring::digest::Context::new(&ring::digest::SHA256);
        self.size = 0;
        Ok(())
    }

    fn file(&mut self) -> io::Result<&mut File> {
        self.file.as_mut().ok_or_else(|| io::Error::other("The file is closed"))
    }

    /// Reads the finished file back. It must hold exactly what was written, and match `sha256`
    /// where one is known.
    pub fn check(&mut self, sha256: Option<&str>) -> Result<()> {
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
        self.file = None;
        match fs::rename(&self.path, target) {
            // Another app got there first and is already using the file.
            Err(_) if target.metadata().is_ok_and(|m| m.is_file() && m.len() == self.size) => Ok(()),
            done => done.with_context(|| format!("Could not save {}", target.file_name().unwrap_or_default().to_string_lossy())),
        }
    }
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

/// Any failure (cancel, dropped connection, full disk, bad hash) removes the partial file.
impl Drop for PartFile {
    fn drop(&mut self) {
        self.file = None;
        let _ = fs::remove_file(&self.path);
    }
}

/// Deletes what a crash left of earlier downloads of `target`. Windows refuses to delete one that
/// is still being written. A minute's rest covers the moment between closing and renaming.
fn remove_abandoned(target: &Path) {
    let (Some(folder), Some(name)) = (target.parent(), target.file_name()) else { return };
    let prefix = format!("{}.", name.to_string_lossy());
    let old_name = target.with_extension("part");
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let found = entry.file_name().to_string_lossy().into_owned();
        let ours = found.strip_prefix(&prefix).and_then(|rest| rest.strip_suffix(".part")).is_some_and(|id| uuid::Uuid::try_parse(id).is_ok());
        let rested = entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|age| age > Duration::from_secs(60)));
        if (ours || entry.path() == old_name) && rested {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The SHA-256 and size of everything left to read.
pub fn hash(source: &mut impl Read) -> io::Result<(String, u64)> {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0u8; 256 * 1024];
    let mut size = 0;
    loop {
        match source.read(&mut buf)? {
            0 => return Ok((hex(ctx.finish().as_ref()), size)),
            n => {
                ctx.update(&buf[..n]);
                size += n as u64;
            }
        }
    }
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
