//! Turns an error into the short, plain reason people see.
use std::error::Error;

/// Longer than this, a reason stops being readable in a job row.
const MAX_CHARS: usize = 300;

/// What failed and why, in one line: the outermost message, then the cause at the bottom.
/// Web addresses are cut to their host, since they can hold passwords or keys.
pub fn explain(error: &anyhow::Error) -> String {
    let mut chain = Vec::new();
    let mut next: Option<&(dyn Error + 'static)> = Some(error.as_ref());
    while let Some(cause) = next {
        chain.push(cause);
        next = inner(cause);
    }
    let what = plain(chain[0]);
    // The first cause with a plain name says more than the technical one below it.
    let why = chain[1..].iter().find_map(|c| known(*c)).unwrap_or_else(|| plain(chain[chain.len() - 1]));
    let what = what.trim_end_matches(['.', ':']);
    if why.is_empty() || what.to_lowercase().contains(why.trim_end_matches('.').to_lowercase().as_str()) {
        return fit(with_period(what), MAX_CHARS);
    }
    fit(with_period(&format!("{what}: {why}")), MAX_CHARS)
}

/// Shortens a message whose end matters, as that says what to do. Folders in the middle of a
/// long path go first, and then what is in the middle of the text.
fn fit(mut text: String, max: usize) -> String {
    let mut from = 0;
    loop {
        let len = text.chars().count();
        if len <= max {
            return text;
        }
        let Some((start, end)) = folders(&text, from) else { break };
        // No more than needed, and only whole folders.
        let (inside, too_long) = (&text[start..end], len - max + 2);
        let cut = inside.char_indices().filter(|(_, c)| is_slash(*c)).map(|(i, _)| i)
            .find(|i| inside[..*i].chars().count() >= too_long).unwrap_or(inside.len());
        // One short folder is as short as what would stand for it.
        if inside[..cut].chars().count() > 1 {
            text.replace_range(start..start + cut, "…");
            from = start + "…".len();
        } else {
            from = end;
        }
    }
    let chars: Vec<char> = text.chars().collect();
    let head = max / 3;
    let (first, last): (String, String) = (chars[..head].iter().collect(), chars[chars.len() - (max - head - 1)..].iter().collect());
    format!("{first}…{last}")
}

fn is_slash(c: char) -> bool {
    matches!(c, '\\' | '/')
}

/// The first path from `from` on, without its drive and first folder and without the name at
/// its end. Paths can hold spaces, so it goes on until the last slash before what can't be in one.
fn folders(text: &str, from: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let starts_at = |i: usize| {
        let word = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let drive = bytes[i].is_ascii_alphabetic() && bytes.get(i + 1) == Some(&b':') && bytes.get(i + 2).is_some_and(|b| is_slash(*b as char));
        word && drive || text[i..].starts_with(r"\\")
    };
    let start = (from..text.len()).filter(|i| text.is_char_boundary(*i)).find(|i| starts_at(*i))?;
    // Behind the drive, or the name of the PC in a network path.
    let body = if bytes[start] == b'\\' {
        let name = start + 2;
        text[name..].find(is_slash).map_or(text.len(), |i| name + i + 1)
    } else {
        start + 3
    };
    let next = (body..text.len()).filter(|i| text.is_char_boundary(*i)).find(|i| starts_at(*i)).unwrap_or(text.len());
    let end = text[body..next].find(['"', '<', '>', '|', '?', '*', ':', '“', '”']).map_or(next, |i| body + i);
    let slashes: Vec<usize> = text[body..end].char_indices().filter(|(_, c)| is_slash(*c)).map(|(i, _)| body + i).collect();
    match slashes[..] {
        [first, .., last] => Some((first + 1, last)),
        // Nothing to leave out, so look for the next one.
        _ => folders(text, body),
    }
}

/// The error an error wraps. `source()` skips the one inside an `io::Error`.
pub(crate) fn inner<'a>(error: &'a (dyn Error + 'static)) -> Option<&'a (dyn Error + 'static)> {
    match error.downcast_ref::<std::io::Error>().and_then(|e| e.get_ref()) {
        Some(wrapped) => Some(wrapped),
        None => error.source(),
    }
}

fn known(error: &(dyn Error + 'static)) -> Option<String> {
    if let Some(e) = error.downcast_ref::<reqwest::Error>() {
        return Some(crate::http::Problem::from(e).to_string());
    }
    use std::io::ErrorKind::*;
    let text = match error.downcast_ref::<std::io::Error>()?.kind() {
        StorageFull | QuotaExceeded => "the disk is full",
        PermissionDenied => "access is denied",
        ReadOnlyFilesystem => "the disk is read-only",
        NotFound => "the file or folder is missing",
        _ => return None,
    };
    Some(text.into())
}

fn plain(error: &(dyn Error + 'static)) -> String {
    if let Some(text) = known(error) {
        return text;
    }
    let text = error.to_string();
    // "Access is denied. (os error 5)"
    let text = text.split(" (os error").next().unwrap_or("");
    hosts_only(&one_line(text))
}

fn with_period(text: &str) -> String {
    let mut text = text.trim().to_string();
    if let Some(first) = text.chars().next() {
        text.replace_range(..first.len_utf8(), &first.to_uppercase().to_string());
    }
    if !text.ends_with(['.', '!', '?', '…']) {
        text.push('.');
    }
    text
}

/// Line breaks, tabs and control characters become single spaces.
pub fn one_line(text: &str) -> String {
    text.split(|c: char| c.is_whitespace() || c.is_control()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// "1 second", "2 seconds".
pub fn count(n: u64, thing: &str) -> String {
    format!("{n} {thing}{}", if n == 1 { "" } else { "s" })
}

/// For what others wrote, such as a server. An own message goes through [`explain`].
pub fn shorten(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max - 1).collect();
    format!("{}…", cut.trim_end())
}

/// Cuts every web address in `text` to its host.
pub fn hosts_only(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("://") {
        let start = rest[..at].rfind(|c: char| !c.is_ascii_alphanumeric()).map_or(0, |i| i + rest[i..].chars().next().map_or(1, char::len_utf8));
        let tail = &rest[at + 3..];
        let end = tail.find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '>' | '<')).unwrap_or(tail.len());
        out.push_str(&rest[..start]);
        match reqwest::Url::parse(&rest[start..at + 3 + end]).ok().and_then(|u| u.host_str().map(str::to_string)) {
            Some(host) => out.push_str(&host),
            None => out.push_str("the address"),
        }
        rest = &tail[end..];
    }
    out + rest
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    #[test]
    fn the_cause_is_named_in_plain_words() {
        let io = |code| std::io::Error::from_raw_os_error(code);
        let failed = |e: std::io::Error| Err::<(), _>(e).context("Could not write the model file").unwrap_err();
        // ERROR_DISK_FULL and ERROR_HANDLE_DISK_FULL
        for code in [112, 39] {
            assert_eq!(explain(&failed(io(code))), "Could not write the model file: the disk is full.");
        }
        assert_eq!(explain(&failed(io(5))), "Could not write the model file: access is denied.");
        assert_eq!(explain(&io(112).into()), "The disk is full.");
        assert_eq!(explain(&anyhow::anyhow!("Download canceled")), "Download canceled.");
        // Said once, not twice.
        let twice = anyhow::anyhow!("The disk is full").context("Saving failed: the disk is full");
        assert_eq!(explain(&twice), "Saving failed: the disk is full.");
        // An unknown code keeps the system's words without the number.
        assert!(!explain(&failed(io(32))).contains("os error"));
    }

    #[test]
    fn addresses_and_long_texts_are_cut() {
        let e = anyhow::anyhow!("a\r\n b").context("Failed for \"https://user:secret@example.com/x?key=secret\" (http://é.example/a?b)");
        assert_eq!(explain(&e), "Failed for \"example.com\" (xn--9ca.example): a b.");
        assert_eq!(hosts_only("éhttps://a.example/?k=1 ://x"), "éa.example the address");
        assert_eq!(explain(&anyhow::anyhow!("é".repeat(500))).chars().count(), MAX_CHARS);
    }

    #[test]
    fn a_long_path_never_takes_the_advice_away() {
        let advice = "is damaged or not a program for this PC, so it was not started. Install FFmpeg again in Models, or choose another one in Settings.";
        let deep = |n: usize| (0..n).map(|i| format!("My folder {i:03}")).collect::<Vec<_>>().join(r"\");
        for start in [r"C:\Users", r"\\nas\share", "D:/Media"] {
            for n in [1, 12, 20, 60, 300] {
                let said = explain(&anyhow::anyhow!("{start}\\{}\\ffmpeg.exe {advice}", deep(n)));
                assert!(said.ends_with(&format!("\\ffmpeg.exe {advice}")) && said.starts_with(start), "{said}");
                assert!(said.chars().count() <= MAX_CHARS && (n == 1) != said.contains(r"\…\"), "{said}");
            }
        }
        // Two paths, and a cause at the end.
        let two = anyhow::anyhow!("access is denied").context(format!(r"Could not copy C:\Users\{}\a.wav to D:\Media\{}\b.wav", deep(20), deep(20)));
        let said = explain(&two);
        assert!(said.chars().count() <= MAX_CHARS && said.ends_with(r"\b.wav: access is denied.") && said.contains(r"\a.wav to D:\Media\"), "{said}");
        // A name can be long too, and other words. What to do is at the end.
        let name = anyhow::anyhow!(r"C:\Users\name\{}.exe {advice}", "ü".repeat(230));
        assert!(explain(&name).ends_with(advice) && explain(&name).chars().count() == MAX_CHARS);
        for odd in [r"\\", r"C:\", r"a\\b", "C:", r"é C:\ü\ü\"] {
            let said = explain(&anyhow::anyhow!("{}{}", odd.repeat(3), "é".repeat(400)));
            assert_eq!(said.chars().count(), MAX_CHARS, "{odd}");
            assert!(explain(&anyhow::anyhow!("{}", odd.repeat(200))).chars().count() <= MAX_CHARS, "{odd}");
        }
    }
}
