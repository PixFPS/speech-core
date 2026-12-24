//! Keeps playlists and scripts away from FFmpeg. Such a file can name any other file, network
//! share or web address, and FFmpeg would open it.
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Goes before every `-i`. FFmpeg then opens only the file it is given, and only as a recording.
pub const FFMPEG_INPUT_LIMITS: [&str; 4] = ["-protocol_whitelist", "file", "-format_whitelist", FORMATS];

/// FFmpeg's names for the containers and raw streams that hold audio or video themselves.
const FORMATS: &str = "aa,aac,aax,ac3,act,adx,aiff,amr,amrnb,amrwb,ape,asf,asf_o,ast,au,av1,avi,avs2,avs3,caf,dsf,dts,dtshd,dv,\
eac3,flac,flv,g722,gsm,h263,h264,hca,hevc,iamf,iff,ircam,ivf,kux,lc3,live_flv,loas,m4v,matroska,webm,mjpeg,mlp,mmf,\
mov,mp4,m4a,3gp,3g2,mj2,mp3,mpc,mpc8,mpeg,mpegts,mpegvideo,mxf,nut,nuv,obu,ogg,oma,qcp,qoa,rm,sox,spdif,tak,truehd,tta,\
vc1,vivo,voc,vqf,vvc,w64,wav,wsd,wtv,wv,xa,xwma";

const EXTENSIONS: &[&str] = &[
    "m3u", "m3u8", "pls", "xspf", "asx", "wax", "wvx", "wmx", "wpl", "zpl", "mpd", "ism", "sdp", "ffconcat", "concat", "cue",
    "smi", "smil", "ram", "rpm", "qtl", "strm", "url", "lnk", "avs", "avsi", "vpy", "txt", "json", "xml", "htm", "html", "bat", "cmd",
];

const STARTS: &[&str] = &[
    "#ext", "#!", "<", "[playlist]", "[reference]", "[internetshortcut]", "ffconcat", "file ", "v=0", "http:", "https:", "rtsp:", "mms:", "{",
];

/// Fails for a file that only points to others, whatever it is called.
pub fn refuse_playlist(path: &Path) -> Result<()> {
    let ext = path.extension().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    let mut start = Vec::new();
    File::open(path).and_then(|f| f.take(4096).read_to_end(&mut start)).context("The file could not be opened")?;
    if EXTENSIONS.contains(&ext.as_str()) || reads_like_a_playlist(&start) {
        bail!("This is a playlist or a text file, not a recording. Open the audio or video file itself.");
    }
    Ok(())
}

fn reads_like_a_playlist(start: &[u8]) -> bool {
    // A phone's voice recording begins like a script.
    if start.starts_with(b"#!AMR") {
        return false;
    }
    let text = match start {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => String::from_utf8_lossy(start.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(start)).into_owned(),
    };
    let text = text.trim_start().to_lowercase();
    STARTS.iter().any(|s| text.starts_with(s))
}

fn utf16(bytes: &[u8], unit: fn([u8; 2]) -> u16) -> String {
    let units: Vec<u16> = bytes.chunks_exact(2).map(|b| unit([b[0], b[1]])).collect();
    String::from_utf16_lossy(&units)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playlists_are_refused_by_name_and_by_content() {
        let dir = crate::test_server::tempdir("playlists");
        let refused = |name: &str, content: &[u8]| {
            std::fs::write(dir.join(name), content).unwrap();
            refuse_playlist(&dir.join(name)).is_err()
        };
        let wide: Vec<u8> = "\u{FEFF}#EXTM3U".encode_utf16().flat_map(u16::to_le_bytes).collect();
        for content in [&b"#EXTM3U\n\\\\server\\x"[..], b"\xEF\xBB\xBF\r\n #extm3u", b"[playlist]\nFile1=x", b"ffconcat version 1.0", b"<?xml version", b"<ASX>", b"v=0\r\n", b"#!/bin/sh", &wide] {
            assert!(refused("talk.mp4", content), "{}", String::from_utf8_lossy(content));
        }
        for name in ["a.m3u8", "a.M3U", "a.pls", "a.lnk"] {
            assert!(refused(name, b"ID3\x04"), "{name}");
        }
        for content in [&b"ID3\x04"[..], b"RIFF\x24\0\0\0WAVE", b"\0\0\0\x20ftypisom", b"\x1A\x45\xDF\xA3", b"OggS", b"fLaC", b"\xFF\xFB\x90\x64", b"\xFF\xF1\x50\x80", b"", b"\x47\x40\0\x10", b"#!AMR\n\x3C", b"#!AMR-WB\n", b"MAC \x96\x0F"] {
            assert!(!refused("talk.mp4", content), "{content:?}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Set TN_FFMPEG to an ffmpeg.exe with ffprobe.exe beside it.
    #[test]
    #[ignore = "needs TN_FFMPEG"]
    fn ffmpeg_still_opens_every_common_format() {
        let ffmpeg = std::env::var("TN_FFMPEG").unwrap();
        let dir = crate::test_server::tempdir("formats");
        for name in ["a.wav", "a.mp3", "a.m4a", "a.mp4", "a.mkv", "a.webm", "a.mov", "a.avi", "a.wmv", "a.wma", "a.flv", "a.ts", "a.mpg", "a.ogg", "a.opus", "a.flac",
            "a.aac", "a.ac3", "a.eac3", "a.aiff", "a.au", "a.caf", "a.mka", "a.3gp", "a.w64", "a.wv", "a.tta", "a.mxf", "a.voc", "a.nut"] {
            let path = dir.join(name);
            let rate = if name == "a.3gp" { "8000" } else { "48000" };
            let codec: &[&str] = if name == "a.3gp" { &["-c:a", "aac"] } else { &[] };
            let made = std::process::Command::new(&ffmpeg).args(["-v", "error", "-f", "lavfi", "-i", "sine=d=1", "-ar", rate]).args(codec).arg(&path).status().unwrap();
            // MXF needs a picture, so this build may refuse to write it.
            if !made.success() {
                eprintln!("could not make {name}");
                continue;
            }
            assert_eq!(super::super::probe_audio_tracks(&path, &ffmpeg).len(), 1, "{name}");
            let samples = super::super::decode_via_ffmpeg(Path::new(&ffmpeg), &path, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(samples.samples.len() > 15_000, "{name}: {}", samples.samples.len());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The limits alone must stop FFmpeg too, in case a playlist isn't recognized.
    #[test]
    #[ignore = "needs TN_FFMPEG"]
    fn ffmpeg_itself_refuses_playlists() {
        let ffmpeg = std::env::var("TN_FFMPEG").unwrap();
        let dir = crate::test_server::tempdir("limits");
        super::super::write_wav_16k(&dir.join("private.wav"), &[0.1; 16_000]).unwrap();
        let list = dir.join("list.mp4");
        std::fs::write(&list, "ffconcat version 1.0\nfile private.wav\n").unwrap();
        let run = |limits: &[&str]| {
            std::process::Command::new(&ffmpeg).args(["-v", "error", "-nostdin"]).args(limits).arg("-i").arg(&list).args(["-f", "null", "-"]).status().unwrap().success()
        };
        assert!(run(&[]), "FFmpeg follows the list on its own");
        assert!(!run(&FFMPEG_INPUT_LIMITS));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
