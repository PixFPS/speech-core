use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use symphonia::core::io::MediaSource;

/// Part of a file, with some bytes read differently than they are stored.
pub struct View {
    file: File,
    range: Range<u64>,
    /// Position within the range.
    pos: u64,
    /// Position in the file and the bytes to read there, in file order.
    patches: Vec<(u64, Vec<u8>)>,
}

impl View {
    pub fn new(path: &Path, range: Range<u64>, patches: Vec<(u64, Vec<u8>)>) -> io::Result<Self> {
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(range.start))?;
        Ok(Self { file, range, pos: 0, patches })
    }

    fn len(&self) -> u64 {
        self.range.end - self.range.start
    }
}

impl Read for View {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let room = (buf.len() as u64).min(self.len().saturating_sub(self.pos)) as usize;
        let n = self.file.read(&mut buf[..room])?;
        let start = self.range.start + self.pos;
        let read = start..start + n as u64;
        let first = self.patches.partition_point(|(at, bytes)| at + bytes.len() as u64 <= read.start);
        for (at, bytes) in self.patches[first..].iter().take_while(|(at, _)| *at < read.end) {
            for (at, byte) in (*at..).zip(bytes).filter(|(at, _)| read.contains(at)) {
                buf[(at - read.start) as usize] = *byte;
            }
        }
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for View {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let pos = match to {
            SeekFrom::Start(at) => Some(at),
            SeekFrom::End(by) => self.len().checked_add_signed(by),
            SeekFrom::Current(by) => self.pos.checked_add_signed(by),
        };
        self.pos = pos.ok_or(io::ErrorKind::InvalidInput)?;
        self.file.seek(SeekFrom::Start(self.range.start + self.pos))?;
        Ok(self.pos)
    }
}

impl MediaSource for View {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.len())
    }
}
