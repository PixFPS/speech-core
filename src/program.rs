//! Starts other programs: FFmpeg, FFprobe, yt-dlp and installers.
//!
//! Windows shows a window of its own for a file it can't run, such as a cut-off download or a
//! web page saved as `ffmpeg.exe`, which it takes for a program from before 1995. So the file is
//! looked at first, and the app says itself what is wrong with it.
//!
//! A program can also hang, for example on a network drive that is gone. [`command`] gives a
//! [`Program`], which can't be started without a limit. One that reaches it is stopped together
//! with everything it started, and the error says so.
use anyhow::{bail, Context, Result};
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, ExitStatus, Output, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// What to do about an FFmpeg that is damaged.
pub const FFMPEG_ADVICE: &str = "Install FFmpeg again in Models, or choose another one in Settings.";

/// For a short question, such as which tracks a file has. The first start after installing can
/// take some seconds while a virus scanner looks at the program.
pub const QUICK: Duration = Duration::from_secs(8);
/// How long a program may neither read, write nor calculate, unless it gets another limit. A
/// drive that has to wake up takes up to half a minute.
const RESTING: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug)]
enum Limit {
    Total(Duration),
    Resting(Duration),
}

/// Another program with what it is told. Starts without a console window.
#[derive(Debug)]
pub struct Program {
    cmd: Command,
    limit: Limit,
}

/// For starting this program. `advice` says what to do if it is damaged. It is stopped once it
/// does nothing for a minute, however long it may work.
pub fn command(program: &Path, advice: &str) -> Result<Program> {
    check(program, advice)?;
    let mut cmd = Command::new(program);
    no_window(&mut cmd);
    cmd.stdin(Stdio::null());
    Ok(Program { cmd, limit: Limit::Resting(RESTING) })
}

impl Program {
    pub fn arg(&mut self, arg: impl AsRef<OsStr>) -> &mut Self {
        self.cmd.arg(arg);
        self
    }

    pub fn args(&mut self, args: impl IntoIterator<Item = impl AsRef<OsStr>>) -> &mut Self {
        self.cmd.args(args);
        self
    }

    pub fn env(&mut self, name: impl AsRef<OsStr>, value: impl AsRef<OsStr>) -> &mut Self {
        self.cmd.env(name, value);
        self
    }

    pub fn current_dir(&mut self, folder: &Path) -> &mut Self {
        self.cmd.current_dir(folder);
        self
    }

    pub fn stdin(&mut self, file: File) -> &mut Self {
        self.cmd.stdin(file);
        self
    }

    /// Stops it after this time, whatever it does.
    pub fn answers_within(&mut self, time: Duration) -> &mut Self {
        self.limit = Limit::Total(time);
        self
    }

    /// Stops it once it does nothing for this long.
    pub fn may_rest(&mut self, time: Duration) -> &mut Self {
        self.limit = Limit::Resting(time);
        self
    }

    pub fn path(&self) -> &Path {
        Path::new(self.cmd.get_program())
    }

    /// Starts it to go on by itself, also after the app has ended: a folder window or an installer.
    pub fn let_go(&mut self) -> io::Result<()> {
        spawn(&mut self.cmd).map(|_| ())
    }

    /// Starts it for reading what it writes while it runs.
    pub fn start(&mut self) -> Result<Running> {
        let name = self.path().file_name().unwrap_or_default().to_string_lossy().into_owned();
        let group = Arc::new(Group::new()?);
        let mut child = spawn(self.cmd.stdout(Stdio::piped()).stderr(Stdio::piped())).with_context(|| format!("{name} could not start"))?;
        let output = child.stdout.take();
        let errors = child.stderr.take();
        let mut running = Running { child, group, output, errors: None };
        running.group.add(&running.child);
        running.watch(name, self.limit)?;
        let group = running.group.clone();
        running.errors = Some(std::thread::Builder::new().name("program-errors".into()).spawn(move || errors.map(|e| keep(e, &group)).unwrap_or_default())?);
        Ok(running)
    }
}

/// A program at work. Dropping it stops it.
pub struct Running {
    child: Child,
    group: Arc<Group>,
    output: Option<ChildStdout>,
    errors: Option<std::thread::JoinHandle<Vec<u8>>>,
}

impl Running {
    /// What it writes. Read it to the end, or drop it, before [`Self::finish`].
    pub fn output(&mut self) -> Result<ChildStdout> {
        self.output.take().context("The program's output is already being read")
    }

    /// Waits for its end and returns its error messages.
    pub fn finish(mut self) -> Result<(ExitStatus, Vec<u8>)> {
        self.output = None;
        let status = self.child.wait()?;
        let errors = self.errors.take().and_then(|e| e.join().ok()).unwrap_or_default();
        match self.group.why.get() {
            Some(why) => bail!("{why}"),
            None => Ok((status, errors)),
        }
    }

    fn stop(&mut self) {
        self.group.stop();
        let _ = self.child.kill();
    }

    /// Holds the program to its limit, and ends what it started once it is done itself.
    fn watch(&self, name: String, limit: Limit) -> Result<()> {
        #[cfg(windows)]
        {
            use std::os::windows::io::{AsHandle, AsRawHandle};
            use windows_sys::Win32::Foundation::WAIT_TIMEOUT;
            use windows_sys::Win32::System::Threading::{TerminateProcess, WaitForSingleObject};
            let process = self.child.as_handle().try_clone_to_owned()?;
            let group = self.group.clone();
            std::thread::Builder::new().name("program-limit".into()).spawn(move || {
                let (mut spent, mut done) = (Duration::ZERO, group.work());
                loop {
                    let from = std::time::Instant::now();
                    // SAFETY: the handle is this thread's own.
                    if unsafe { WaitForSingleObject(process.as_raw_handle(), 100) } != WAIT_TIMEOUT {
                        break;
                    }
                    // Not the time in which the PC slept.
                    spent += from.elapsed().min(Duration::from_millis(500));
                    let why = match limit {
                        Limit::Total(most) => (spent >= most).then(|| format!("{name} did not answer within {} seconds, so it was stopped", most.as_secs())),
                        Limit::Resting(most) => {
                            let now = group.work();
                            if now.is_none_or(|now| done.is_none_or(|done| now.moved_on(done))) {
                                (done, spent) = (now, Duration::ZERO);
                            }
                            (spent >= most).then(|| format!("{name} did nothing for {} seconds, so it was stopped. The drive or server it reads from may not answer", most.as_secs()))
                        }
                    };
                    if let Some(why) = why {
                        let _ = group.why.set(why);
                        // SAFETY: as above. The group doesn't have it if Windows refused that.
                        unsafe { TerminateProcess(process.as_raw_handle(), 1) };
                        break;
                    }
                }
                group.stop();
            })?;
        }
        #[cfg(not(windows))]
        let _ = (name, limit);
        Ok(())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Runs it to its end and returns what it wrote.
pub fn output(program: &mut Program) -> Result<Output> {
    let mut running = program.start()?;
    let stdout = keep(running.output()?, &running.group);
    let (status, stderr) = running.finish()?;
    Ok(Output { status, stdout, stderr })
}

/// Like [`output`], and stops it once `go_on` returns an error.
pub fn output_while(program: &mut Program, go_on: impl Fn() -> Result<()>) -> Result<Output> {
    let mut running = program.start()?;
    let (out, group) = (running.output()?, running.group.clone());
    let reader = std::thread::Builder::new().name("program-output".into()).spawn(move || keep(out, &group))?;
    while running.child.try_wait()?.is_none() {
        if let Err(e) = go_on() {
            running.stop();
            let _ = running.finish();
            return Err(e);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let (status, stderr) = running.finish()?;
    Ok(Output { status, stdout: reader.join().unwrap_or_default(), stderr })
}

/// Reads it to the end. Of a very long text only the start and the last lines stay, and a program
/// that never stops talking is stopped.
fn keep(mut source: impl Read, group: &Group) -> Vec<u8> {
    const START: usize = 8 << 20;
    const END: usize = 64 << 10;
    const MOST: u64 = 1 << 30;
    let (mut start, mut end, mut seen) = (Vec::new(), Vec::new(), 0);
    let mut buf = vec![0; 64 << 10];
    while let Ok(n @ 1..) = source.read(&mut buf) {
        seen += n as u64;
        let (first, rest) = buf[..n].split_at(n.min(START - start.len()));
        start.extend_from_slice(first);
        end.extend_from_slice(rest);
        end.drain(..end.len().saturating_sub(END));
        if seen > MOST {
            let _ = group.why.set("The program did not stop writing messages, so it was stopped".into());
            group.stop();
            break;
        }
    }
    start.extend(end);
    start
}

/// A program and everything it starts, such as yt-dlp and its FFmpeg. They end together.
#[cfg(windows)]
struct Group {
    job: std::os::windows::io::OwnedHandle,
    has_it: std::sync::atomic::AtomicBool,
    /// Why it was stopped.
    why: OnceLock<String>,
}

/// What a group has done so far.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Work {
    transfers: u64,
    /// In units of 100 ns.
    calculated: u64,
}

#[cfg(windows)]
impl Work {
    /// A program that waits still calculates a little.
    fn moved_on(self, before: Self) -> bool {
        self.transfers != before.transfers || self.calculated > before.calculated + 1_000_000
    }
}

#[cfg(windows)]
impl Group {
    fn new() -> io::Result<Self> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows_sys::Win32::System::JobObjects::*;
        // SAFETY: the handle is checked and owned here, and the struct is plain data.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return Err(io::Error::last_os_error());
            }
            let group = Self { job: OwnedHandle::from_raw_handle(job), has_it: Default::default(), why: OnceLock::new() };
            // Also when the app itself crashes.
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = std::mem::size_of_val(&limits) as u32;
            SetInformationJobObject(group.job.as_raw_handle(), JobObjectExtendedLimitInformation, (&raw const limits).cast(), size);
            Ok(group)
        }
    }

    fn add(&self, child: &Child) {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: both handles are open.
        let added = unsafe { windows_sys::Win32::System::JobObjects::AssignProcessToJobObject(self.job.as_raw_handle(), child.as_raw_handle()) };
        self.has_it.store(added != 0, std::sync::atomic::Ordering::Relaxed);
    }

    /// `None` if Windows doesn't say.
    fn work(&self) -> Option<Work> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::*;
        if !self.has_it.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // SAFETY: the struct is plain data that Windows fills in.
        unsafe {
            let mut info: JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION = std::mem::zeroed();
            let size = std::mem::size_of_val(&info) as u32;
            let known = QueryInformationJobObject(self.job.as_raw_handle(), JobObjectBasicAndIoAccountingInformation, (&raw mut info).cast(), size, std::ptr::null_mut());
            let (time, io) = (info.BasicInfo, info.IoInfo);
            (known != 0).then(|| Work {
                transfers: io.ReadOperationCount + io.WriteOperationCount + io.OtherOperationCount,
                calculated: (time.TotalUserTime + time.TotalKernelTime) as u64,
            })
        }
    }

    fn stop(&self) {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: the handle is open.
        unsafe { windows_sys::Win32::System::JobObjects::TerminateJobObject(self.job.as_raw_handle(), 1) };
    }
}

#[cfg(not(windows))]
#[derive(Default)]
struct Group {
    why: OnceLock<String>,
}

#[cfg(not(windows))]
impl Group {
    fn new() -> io::Result<Self> {
        Ok(Self::default())
    }

    fn add(&self, _: &Child) {}

    fn stop(&self) {}
}

/// An error if Windows couldn't start this file.
pub fn check(program: &Path, advice: &str) -> Result<()> {
    let fits = match File::open(program) {
        Ok(mut file) => fits_this_pc(&mut file).with_context(|| format!("{} can't be read", program.display()))?,
        // Apps from the Store are started through a file that can't be opened.
        Err(e) if e.raw_os_error() == Some(1920) => true,
        Err(e) => return Err(e).with_context(|| format!("{} can't be opened", program.display())),
    };
    if !fits {
        bail!("{} is damaged or not a program for this PC, so it was not started. {advice}", program.display());
    }
    Ok(())
}

/// Keeps a console from flashing up over the app.
fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(cmd, windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    #[cfg(not(windows))]
    let _ = cmd;
}

/// Starts it, and Windows shows no window if it is missing a library or crashes.
fn spawn(cmd: &mut Command) -> io::Result<Child> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::{GetErrorMode, SetErrorMode, SEM_NOGPFAULTERRORBOX};
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        no_error_windows();
        // A program takes this over from the one that starts it. Here it would also keep Windows
        // from noting a crash of the app itself, so it is only set for this moment.
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: these only set a number.
        let before = unsafe { GetErrorMode() };
        unsafe { SetErrorMode(before | SEM_NOGPFAULTERRORBOX) };
        let child = cmd.spawn();
        unsafe { SetErrorMode(before) };
        child
    }
    #[cfg(not(windows))]
    cmd.spawn()
}

/// Windows shows no windows of its own for damaged libraries and missing disks. The app gets the
/// error instead, and says it. Crashes of the app are noted as before, also when the program that
/// started it had turned that off.
pub fn no_error_windows() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::{GetErrorMode, SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX};
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: only sets a number.
        ONCE.call_once(|| unsafe { _ = SetErrorMode((GetErrorMode() | SEM_FAILCRITICALERRORS) & !SEM_NOGPFAULTERRORBOX) });
    }
}

/// Ends this program at once. For the very end, when everything is saved: the usual end cleans up the
/// libraries while other threads may still open a model in one of them, and that can crash.
pub fn leave(code: i32) -> ! {
    // Not for long: another thread may be stuck writing to a program that doesn't read any more.
    let (done, wait) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = done.send(io::Write::flush(&mut io::stdout()));
    });
    let _ = wait.recv_timeout(Duration::from_secs(1));
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: only this program ends.
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
    }
    std::process::exit(code)
}

const X86: u16 = 0x14c;
const X64: u16 = 0x8664;
const ARM64: u16 = 0xaa64;

/// Whether this is a whole program that this kind of PC can run. Goes by the headers that
/// Windows reads.
fn fits_this_pc(file: &mut File) -> io::Result<bool> {
    let len = file.metadata()?.len();
    let number = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let short = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let Some(dos) = read(file, 0, 64)?.filter(|b| b.starts_with(b"MZ")) else { return Ok(false) };
    let start = u64::from(number(&dos, 60));
    let Some(pe) = read(file, start, 24)?.filter(|b| b.starts_with(b"PE\0\0")) else { return Ok(false) };
    let (machine, sections, optional, kind) = (short(&pe, 4), short(&pe, 6), short(&pe, 20), short(&pe, 22));
    let runs = machine == X64 || machine == X86 || machine == ARM64 && this_pc() == ARM64;
    // Marked as a program, and not as a library.
    if !runs || kind & 0x2 == 0 || kind & 0x2000 != 0 || sections == 0 {
        return Ok(false);
    }
    let Some(table) = read(file, start + 24 + u64::from(optional), usize::from(sections) * 40)? else { return Ok(false) };
    // All of its parts are in the file. The last one may lack what only fills it up.
    Ok(table.chunks(40).all(|s| {
        let (used, stored, at) = (number(s, 8), number(s, 16), number(s, 20));
        let needed = if used == 0 { stored } else { stored.min(used) };
        stored == 0 || u64::from(at) + u64::from(needed) <= len
    }))
}

/// `None` if the file ends before that.
fn read(file: &mut File, at: u64, len: usize) -> io::Result<Option<Vec<u8>>> {
    file.seek(SeekFrom::Start(at))?;
    let mut bytes = Vec::with_capacity(len);
    file.take(len as u64).read_to_end(&mut bytes)?;
    Ok((bytes.len() == len).then_some(bytes))
}

/// The processor's kind, also when the app itself was made for another one.
fn this_pc() -> u16 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, IsWow64Process2};
        let (mut process, mut pc) = (0, 0);
        // SAFETY: both numbers outlive the call.
        if unsafe { IsWow64Process2(GetCurrentProcess(), &mut process, &mut pc) } != 0 {
            return pc;
        }
    }
    X64
}

/// For tests: the lines of the source files in a folder that start a program in another way than
/// [`command`], which could show a window of Windows or hang for good. Tests themselves may.
#[doc(hidden)]
pub fn other_ways(folder: &Path) -> Vec<String> {
    lines_with(folder, "program.rs", &["Command::new(", "creation_flags("])
}

/// For tests: the lines outside of tests in the source files of a folder that have one of these
/// in them, but for the file that may.
#[doc(hidden)]
pub fn lines_with(folder: &Path, may: &str, what: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let (path, name) = (entry.path(), entry.file_name().to_string_lossy().into_owned());
        if path.is_dir() {
            found.extend(lines_with(&path, may, what).into_iter().filter(|_| name != "tests"));
            continue;
        }
        if !name.ends_with(".rs") || name.contains("test") || name.contains("found") || name == may {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut lines = text.lines().peekable();
        while let Some(line) = lines.next() {
            let depth = &line[..line.len() - line.trim_start().len()];
            if line.trim() == "#[test]" || (line.trim() == "#[cfg(test)]" || line.trim().starts_with("#[cfg(all(test,")) && lines.peek().is_some_and(|next| next.ends_with('{')) {
                let end = format!("{depth}}}");
                lines.by_ref().find(|line| *line == end);
            } else if what.iter().any(|what| line.contains(what)) {
                found.push(format!("{name}: {}", line.trim()));
            }
        }
    }
    found
}

/// Files that are called a program and can't be started, by what is wrong with them.
#[cfg(all(windows, test))]
pub fn damaged_programs() -> Vec<(&'static str, Vec<u8>)> {
    let system = std::path::PathBuf::from(std::env::var("SystemRoot").unwrap()).join("System32");
    let real = std::fs::read(system.join("whoami.exe")).unwrap();
    let mut other_processor = real.clone();
    let at = u32::from_le_bytes(real[60..64].try_into().unwrap()) as usize + 4;
    other_processor[at..at + 2].copy_from_slice(&0x1c4_u16.to_le_bytes());
    let mut from_1990 = vec![0; 4096];
    from_1990[..2].copy_from_slice(b"MZ");
    vec![
        ("text", b"not a program".to_vec()),
        ("a web page", b"<!DOCTYPE html><html><body>404 Not Found</body></html>".repeat(100)),
        ("empty", vec![]),
        ("cut off in the header", real[..100].to_vec()),
        ("cut off", real[..real.len() / 2].to_vec()),
        ("for another processor", other_processor),
        ("a library", std::fs::read(system.join("version.dll")).unwrap()),
        ("from before Windows", from_1990),
    ]
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::test_server::tempdir;
    use std::path::PathBuf;

    #[test]
    fn a_damaged_program_is_named_and_not_started() {
        let dir = tempdir("programs");
        let file = dir.join("ffmpeg.exe");
        for (what, bytes) in damaged_programs() {
            std::fs::write(&file, bytes).unwrap();
            let error = command(&file, "Get another.").unwrap_err().to_string();
            assert_eq!(error, format!("{} is damaged or not a program for this PC, so it was not started. Get another.", file.display()), "{what}");
        }
        std::fs::remove_file(&file).unwrap();
        assert!(command(&file, "").unwrap_err().to_string().ends_with("ffmpeg.exe can't be opened"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn whole_programs_are_started() {
        let windows = PathBuf::from(std::env::var("SystemRoot").unwrap());
        for file in [std::env::current_exe().unwrap(), windows.join(r"System32\cmd.exe"), windows.join(r"SysWOW64\cmd.exe"), windows.join("explorer.exe")] {
            if file.exists() {
                check(&file, "").unwrap();
            }
        }
        let out = output(command(&windows.join(r"System32\cmd.exe"), "").unwrap().args(["/c", "echo hello"])).unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hello");
        for tool in [crate::audio::find_ffmpeg(""), crate::audio::find_ffprobe(""), crate::audio::find_on_path("yt-dlp.exe")].into_iter().flatten() {
            check(&tool, "").unwrap();
        }
    }

    /// What a started program takes over, and what the app keeps for itself.
    #[test]
    fn only_started_programs_crash_without_a_window() {
        use windows_sys::Win32::System::Diagnostics::Debug::{GetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX};
        if std::env::var_os("PROGRAM_CHILD").is_some() {
            println!("mode {}", unsafe { GetErrorMode() });
            return;
        }
        let mut cmd = command(&std::env::current_exe().unwrap(), "").unwrap();
        cmd.args(["--exact", "program::tests::only_started_programs_crash_without_a_window", "--nocapture"]).env("PROGRAM_CHILD", "1");
        let said = String::from_utf8(output(&mut cmd).unwrap().stdout).unwrap();
        let mode: u32 = said.split("mode ").nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap();
        assert_eq!(mode & (SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX), SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        assert_ne!(unsafe { GetErrorMode() } & SEM_FAILCRITICALERRORS, 0);
    }

    /// Shown with random jobs in 8 threads: after the usual end, about every second program crashed.
    #[test]
    fn leaving_skips_the_clean_up_of_libraries() {
        extern "C" fn cleaned_up() {
            leave(9)
        }
        unsafe extern "C" {
            fn atexit(then: extern "C" fn()) -> i32;
        }
        if let Some(how) = std::env::var_os("PROGRAM_CHILD") {
            // SAFETY: the function fits, and nothing is unloaded before it runs.
            assert_eq!(unsafe { atexit(cleaned_up) }, 0);
            print!("the last word");
            if how == "end as usual" {
                return;
            }
            if how == "leave while a thread writes" {
                std::thread::spawn(|| {
                    let _out = std::io::stdout().lock();
                    println!();
                    std::thread::sleep(Duration::from_secs(60));
                });
                std::thread::sleep(Duration::from_millis(100));
            }
            leave(7)
        }
        for (how, code) in [("end as usual", 9), ("leave", 7), ("leave while a thread writes", 7)] {
            let mut cmd = command(&std::env::current_exe().unwrap(), "").unwrap();
            cmd.args(["--exact", "program::tests::leaving_skips_the_clean_up_of_libraries", "--nocapture"]).env("PROGRAM_CHILD", how);
            let ended = output(&mut cmd).unwrap();
            assert_eq!(ended.status.code(), Some(code), "{how}");
            assert!(String::from_utf8_lossy(&ended.stdout).contains("the last word"), "{how}");
        }
    }

    /// This program again, doing what [`acts_as_a_helper`] is told.
    fn helper(act: &str) -> Program {
        let mut cmd = command(&std::env::current_exe().unwrap(), "").unwrap();
        cmd.args(["--exact", "program::tests::acts_as_a_helper", "--nocapture"]).env("HELPER_ACT", act);
        cmd
    }

    #[test]
    fn acts_as_a_helper() {
        use std::io::Write;
        let rest = |secs| std::thread::sleep(Duration::from_secs(secs));
        let mut out = std::io::stdout();
        match std::env::var("HELPER_ACT").as_deref() {
            Ok("hang") => rest(60),
            Ok("hang in a second program") => _ = helper("hang").cmd.stdout(Stdio::inherit()).spawn().unwrap().wait(),
            Ok("leave a second program") => {
                helper("hang").cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit()).spawn().unwrap();
                println!("done");
            }
            Ok("work slowly") => for _ in 0..30 {
                println!("on it");
                std::thread::sleep(Duration::from_millis(100));
            },
            Ok("talk") => for _ in 0..100 {
                out.write_all(&[b' '; 1 << 20]).unwrap();
                std::io::stderr().write_all(&[b' '; 1 << 20]).unwrap();
            },
            Ok("talk on") => while out.write_all(&[b' '; 1 << 20]).is_ok() {},
            _ => return,
        }
        println!("the last words");
        std::io::stderr().write_all(b"the last error").unwrap();
    }

    #[test]
    fn a_program_that_hangs_is_stopped_with_all_it_started() {
        let name = std::env::current_exe().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        for act in ["hang", "hang in a second program"] {
            let from = std::time::Instant::now();
            let error = output(helper(act).answers_within(Duration::from_secs(2))).unwrap_err().to_string();
            assert_eq!(error, format!("{name} did not answer within 2 seconds, so it was stopped"));
            // The pipe only ends once everyone who writes to it is gone.
            let error = output(helper(act).may_rest(Duration::from_secs(2))).unwrap_err().to_string();
            assert!(error.starts_with(&format!("{name} did nothing for 2 seconds, so it was stopped")), "{error}");
            assert!(from.elapsed() < Duration::from_secs(30), "{act}: {:?}", from.elapsed());
        }
        let from = std::time::Instant::now();
        let said = output(&mut helper("leave a second program")).unwrap();
        assert!(String::from_utf8_lossy(&said.stdout).contains("done") && from.elapsed() < Duration::from_secs(20));
    }

    /// Only standing still counts, not how long the work takes.
    #[test]
    fn a_program_that_works_slowly_is_not_stopped() {
        let from = std::time::Instant::now();
        let out = output(helper("work slowly").may_rest(Duration::from_secs(2))).unwrap();
        assert!(String::from_utf8_lossy(&out.stdout).contains("the last words") && from.elapsed() > Duration::from_secs(2));
    }

    #[test]
    fn a_long_answer_keeps_its_start_and_its_end() {
        let out = output(&mut helper("talk")).unwrap();
        for (kept, last) in [(out.stdout, "the last words"), (out.stderr, "the last error")] {
            assert!(kept.len() < 9 << 20, "{} MB are kept", kept.len() >> 20);
            assert!(String::from_utf8_lossy(&kept[kept.len() - 1000..]).contains(last));
        }
        let error = output(&mut helper("talk on")).unwrap_err().to_string();
        assert!(error.contains("did not stop writing"), "{error}");
    }

    #[test]
    fn a_program_can_be_stopped_from_outside() {
        let from = std::time::Instant::now();
        let error = output_while(&mut helper("hang in a second program"), || if from.elapsed() > Duration::from_secs(1) { bail!("Canceled") } else { Ok(()) });
        assert_eq!(error.unwrap_err().to_string(), "Canceled");
        assert!(from.elapsed() < Duration::from_secs(20));
    }

    #[test]
    fn programs_are_only_started_from_here() {
        assert_eq!(other_ways(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")), [""; 0], "use program::command");
        let dir = tempdir("other_ways");
        std::fs::write(dir.join("a.rs"), "#[test]\nfn a() {\n    Command::new(1);\n}\nfn b() {\n    Command::new(2);\n}\n#[cfg(test)]\nuse x;\nfn c() { Command::new(3) }\n").unwrap();
        assert_eq!(other_ways(&dir), ["a.rs: Command::new(2);", "a.rs: fn c() { Command::new(3) }"]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
