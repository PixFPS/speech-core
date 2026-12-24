//! One HTTP client setup for every download and API call.

use crate::errors::{inner, one_line};
use reqwest::blocking::{Client, ClientBuilder, RequestBuilder};
use reqwest::header::HeaderMap;
use reqwest::StatusCode;
use rustls::pki_types::CertificateDer;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Use this instead of `reqwest::blocking::Client::builder()`, which panics here: reqwest is built
/// without a default TLS provider. This one uses `ring` and trusts Mozilla's root certificates,
/// compiled in, plus those in the Windows certificate store, where companies and antivirus
/// software put their own. It follows the Windows proxy settings.
pub fn client_builder() -> ClientBuilder {
    static WINDOWS_ROOTS: OnceLock<Vec<CertificateDer<'static>>> = OnceLock::new();
    let extra = WINDOWS_ROOTS.get_or_init(|| {
        // The store is only an addition: whatever is wrong with it, the built-in roots still work.
        std::panic::catch_unwind(|| rustls_native_certs::load_native_certs().certs).unwrap_or_default()
    });
    crate::proxy::apply(Client::builder().tls_backend_preconfigured(tls_config(extra)))
}

/// For a server on this PC that may think for minutes, such as Ollama. It isn't blocking, so
/// letting go of a request closes its connection at once and the server stops working on it.
/// No proxy and no redirect, since either could lead off this PC.
pub fn local_client_builder() -> reqwest::ClientBuilder {
    reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).tls_backend_preconfigured(tls_config(&[]))
}

// rustls marks ring as deprecated because it lacks post-quantum key exchange. The alternative,
// aws-lc, adds a second C crypto library to the build.
#[allow(deprecated)]
fn tls_config(extra: &[CertificateDer<'static>]) -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
    // Skips certificates rustls can't read.
    roots.add_parsable_certificates(extra.iter().cloned());
    let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()
        .expect("ring supports TLS 1.2 and 1.3")
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"http/1.1".to_vec()];
    tls
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Canceled,
    /// The connection was lost, or the server is busy: the same request may work next time.
    Passing,
    /// No connection at all, such as a wrong address or no internet.
    Unreachable,
    Lasting,
}

/// Why a request failed, in plain words. Never holds the address beyond its host.
#[derive(Debug, Clone)]
pub struct Problem {
    pub kind: Kind,
    pub text: String,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for Problem {}

impl From<&reqwest::Error> for Problem {
    fn from(error: &reqwest::Error) -> Self {
        Self::describe(error, error.url().and_then(|u| u.host_str()).unwrap_or("the server"))
    }
}

impl Problem {
    fn new(kind: Kind, text: impl Into<String>) -> Self {
        Self { kind, text: text.into() }
    }

    fn interrupted(host: &str) -> Self {
        Self::new(Kind::Passing, format!("The connection to {host} was interrupted"))
    }

    fn describe(error: &(dyn std::error::Error + 'static), host: &str) -> Self {
        let mut next = Some(error);
        let (mut timed_out, mut connecting, mut closed) = (false, false, false);
        while let Some(e) = next {
            if let Some(e) = e.downcast_ref::<rustls::Error>() {
                let text = match e {
                    rustls::Error::InvalidCertificate(why) => certificate_problem(why, host),
                    _ => format!("Could not make a secure connection to {host}"),
                };
                return Self::new(Kind::Lasting, text);
            }
            if let Some(e) = e.downcast_ref::<reqwest::Error>() {
                timed_out |= e.is_timeout();
                connecting |= e.is_connect();
            }
            if let Some(e) = e.downcast_ref::<std::io::Error>() {
                use std::io::ErrorKind::*;
                timed_out |= e.kind() == TimedOut;
                closed |= matches!(e.kind(), ConnectionReset | ConnectionAborted | BrokenPipe | UnexpectedEof);
            }
            // These errors are private types, so only their text tells them apart.
            let text = e.to_string();
            if text.contains("proxy authorization") {
                return Self::new(Kind::Lasting, "The network's proxy asks for a sign-in, which is not supported");
            }
            if text.contains("dns error") {
                return Self::new(Kind::Unreachable, format!("Could not find {host}. Check the internet connection"));
            }
            closed |= ["connection closed", "error reading a body", "end of file"].iter().any(|t| text.contains(t));
            next = inner(e);
        }
        if timed_out {
            // A server that stays silent this long would do so again.
            Self::new(if connecting { Kind::Unreachable } else { Kind::Lasting }, format!("{host} did not answer in time"))
        } else if closed {
            Self::interrupted(host)
        } else if connecting {
            Self::new(Kind::Unreachable, format!("Could not connect to {host}. Check the internet connection"))
        } else {
            Self::new(Kind::Lasting, format!("The request to {host} failed"))
        }
    }
}

fn certificate_problem(why: &rustls::CertificateError, host: &str) -> String {
    use rustls::CertificateError::*;
    match why {
        Expired | ExpiredContext { .. } | NotValidYet | NotValidYetContext { .. } => {
            format!("The certificate of {host} is out of date. Check this PC's date and time")
        }
        NotValidForName | NotValidForNameContext { .. } => format!("The certificate of {host} belongs to another server"),
        _ => format!("Windows does not trust the certificate of {host}"),
    }
}

enum Part {
    Head(StatusCode, HeaderMap, Option<u64>),
    Data(Vec<u8>),
    End,
}

/// A server's answer, read piece by piece.
pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    /// The size of the body, when the server says.
    pub length: Option<u64>,
    host: String,
    parts: Receiver<Result<Part, Problem>>,
}

/// Sends a request on its own thread, so a server that stops answering can't hold up Cancel.
/// An abandoned request ends at the client's timeout.
pub fn send(request: RequestBuilder, cancel: &AtomicBool) -> Result<Reply, Problem> {
    let (client, request) = request.build_split();
    let request = request.map_err(|e| Problem::from(&e))?;
    let host = request.url().host_str().unwrap_or("the server").to_string();
    let (tx, parts) = sync_channel(16);
    let name = host.clone();
    let fetch = move |tx: &std::sync::mpsc::SyncSender<_>| -> Result<(), Problem> {
        let mut response = client.execute(request).map_err(|e| Problem::describe(&e, &name))?;
        let mut part = Part::Head(response.status(), response.headers().clone(), response.content_length());
        let mut buf = vec![0u8; 64 * 1024];
        // Sending fails once nobody waits for the answer anymore.
        while tx.send(Ok(part)).is_ok() {
            part = match response.read(&mut buf) {
                Ok(0) => {
                    let _ = tx.send(Ok(Part::End));
                    break;
                }
                Ok(n) => Part::Data(buf[..n].to_vec()),
                Err(e) => return Err(Problem::describe(&e, &name)),
            };
        }
        Ok(())
    };
    std::thread::Builder::new()
        .name("http".into())
        .spawn(move || {
            if let Err(e) = fetch(&tx) {
                let _ = tx.send(Err(e));
            }
        })
        .map_err(|_| Problem::new(Kind::Lasting, "Windows could not start another thread"))?;
    match wait(&parts, cancel, &host)? {
        Part::Head(status, headers, length) => Ok(Reply { status, headers, length, host, parts }),
        _ => Err(Problem::interrupted(&host)),
    }
}

fn wait(parts: &Receiver<Result<Part, Problem>>, cancel: &AtomicBool, host: &str) -> Result<Part, Problem> {
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Problem::new(Kind::Canceled, "Canceled"));
        }
        match parts.recv_timeout(Duration::from_millis(100)) {
            Ok(part) => return part,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(Problem::interrupted(host)),
        }
    }
}

impl Reply {
    /// The next piece of the body, or `None` after the last one.
    pub fn next(&mut self, cancel: &AtomicBool) -> Result<Option<Vec<u8>>, Problem> {
        match wait(&self.parts, cancel, &self.host)? {
            Part::Data(data) => Ok(Some(data)),
            _ => Ok(None),
        }
    }

    /// The body as text, up to `limit` bytes.
    pub fn text(&mut self, cancel: &AtomicBool, limit: usize) -> Result<String, Problem> {
        let mut body = Vec::new();
        while let Some(data) = self.next(cancel)? {
            body.extend_from_slice(&data);
            if body.len() >= limit {
                body.truncate(limit);
                break;
            }
        }
        Ok(String::from_utf8_lossy(&body).into_owned())
    }

    /// Fails unless the server answered with success.
    pub fn ok(self) -> Result<Self, Problem> {
        if self.status.is_success() { Ok(self) } else { Err(self.refusal()) }
    }

    /// The problem behind an answer other than success.
    pub fn refusal(&self) -> Problem {
        let busy = self.status.is_server_error() || matches!(self.status.as_u16(), 408 | 429);
        let kind = if busy { Kind::Passing } else { Kind::Lasting };
        Problem::new(kind, format!("{} answered \"{}\"", self.host, one_line(&self.status.to_string())))
    }
}

/// Waits before another attempt, or until canceled.
pub fn pause(time: Duration, cancel: &AtomicBool) {
    let until = Instant::now() + time;
    while !cancel.load(Ordering::Relaxed) && Instant::now() < until {
        std::thread::sleep(until.saturating_duration_since(Instant::now()).min(Duration::from_millis(100)));
    }
}

/// For tests: fails if Rust code in this package folder builds its own client. Such code
/// compiles, then panics when it is used. Every app on this engine runs it on its own source.
#[doc(hidden)]
pub fn assert_one_client_setup(package: &std::path::Path) {
    fn check(folder: &std::path::Path, seen: &mut usize, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                check(&path, seen, found);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                if text.contains("pub fn client_builder() -> ClientBuilder") {
                    continue; // This file.
                }
                *seen += 1;
                let lines = text.lines().enumerate().filter(|(_, line)| builds_a_client(line));
                found.extend(lines.map(|(n, line)| format!("{}:{}: {}", path.display(), n + 1, line.trim())));
            }
        }
    }
    let (mut seen, mut found) = (0, Vec::new());
    for folder in ["src", "tests"] {
        check(&package.join(folder), &mut seen, &mut found);
    }
    assert!(seen > 5, "only {seen} source files found in {}", package.display());
    assert!(found.is_empty(), "Use speech_core::http::client_builder() instead:\n{}", found.join("\n"));
}

fn builds_a_client(line: &str) -> bool {
    let line = line.trim_start();
    let direct = ["Client::new(", "Client::builder(", "Client::default(", "ClientBuilder::new(", "ClientBuilder::default("];
    !line.starts_with("//")
        && (["reqwest::get(", "blocking::get("].iter().any(|call| line.contains(call))
            || direct.iter().any(|call| {
                // `OtherClient::new(` is some other type.
                line.match_indices(call).any(|(at, _)| !line[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_'))
            }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::time::Duration;

    /// Answers each request on localhost by its path, one connection at a time.
    fn serve(requests: usize) -> String {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", server.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut stream in server.incoming().take(requests).flatten() {
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]).to_lowercase();
                let path = request.split(' ').nth(1).unwrap_or("").to_string();
                let mut send = |s: &str| {
                    let _ = stream.write_all(s.as_bytes());
                };
                match path.as_str() {
                    "/range" => {
                        assert!(request.contains("range: bytes=2-4"), "{request}");
                        send("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 2-4/10\r\nContent-Length: 3\r\nConnection: close\r\n\r\n234");
                    }
                    "/moved" => send("HTTP/1.1 302 Found\r\nLocation: /range\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
                    "/short" => send("HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nabc"),
                    "/slow" => {
                        send("HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\n");
                        for part in ["ab", "cd", "ef"] {
                            std::thread::sleep(Duration::from_millis(400));
                            send(part);
                        }
                    }
                    _ => {
                        send("HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nab");
                        std::thread::sleep(Duration::from_secs(3));
                    }
                }
            }
        });
        base
    }

    /// What model downloads, the updater and URL imports rely on.
    #[test]
    fn downloads_keep_their_ranges_redirects_lengths_and_timeouts() {
        let base = serve(6);
        // Longer than the pause between parts of /slow, shorter than the whole download.
        let client = client_builder().timeout(Duration::from_millis(900)).build().unwrap();
        let get = |path: &str| client.get(format!("{base}{path}")).header("Range", "bytes=2-4").send().unwrap();
        for path in ["/range", "/moved"] {
            let response = get(path);
            assert_eq!(response.status(), 206);
            assert_eq!(response.headers()["content-range"], "bytes 2-4/10");
            assert_eq!(response.content_length(), Some(3));
            assert_eq!(response.text().unwrap(), "234");
        }
        let read = |path: &str| {
            let mut response = get(path);
            let mut body = Vec::new();
            (response.content_length(), response.read_to_end(&mut body).map(|_| body))
        };
        let (len, body) = read("/short");
        assert_eq!(len, Some(10));
        assert!(body.is_err(), "a cut-off download must not look complete");
        let (_, body) = read("/slow");
        assert_eq!(body.unwrap(), b"abcdef", "the timeout limits each read, not the download");
        let started = std::time::Instant::now();
        assert!(read("/stall").1.is_err());
        assert!(started.elapsed() < Duration::from_millis(2500));
        // HTTPS-only clients refuse plain addresses.
        assert!(client_builder().https_only(true).build().unwrap().get(&base).send().is_err());
    }

    /// Behind a company proxy or antivirus software, servers are signed with a certificate that
    /// only the Windows certificate store knows.
    #[test]
    fn certificates_from_the_windows_store_are_trusted() {
        let base = crate::test_server::tls_server();
        let get = |tls| {
            let client = Client::builder().no_proxy().tls_backend_preconfigured(tls).build().unwrap();
            send(client.get(&base), &AtomicBool::new(false))
        };
        assert_eq!(get(tls_config(&[crate::test_server::company_root()])).unwrap().text(&AtomicBool::new(false), 100).unwrap(), "ok");
        let problem = get(tls_config(&[])).err().unwrap();
        assert_eq!((problem.kind, problem.text.as_str()), (Kind::Lasting, "Windows does not trust the certificate of 127.0.0.1"));
    }

    #[test]
    fn problems_are_told_apart() {
        let base = serve(3);
        let client = client_builder().no_proxy().timeout(Duration::from_millis(900)).build().unwrap();
        let go = AtomicBool::new(false);
        let read = |path: &str| send(client.get(format!("{base}{path}")), &go).and_then(|mut r| r.text(&go, 100)).unwrap_err();
        assert_eq!(read("/short").kind, Kind::Passing);
        let silent = read("/stall");
        assert_eq!((silent.kind, silent.text.as_str()), (Kind::Lasting, "127.0.0.1 did not answer in time"));
        // Windows takes two seconds to give up on a closed port.
        let client = client_builder().no_proxy().build().unwrap();
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        for (url, words) in [(format!("http://{closed}/"), "Could not connect"), ("http://nowhere.invalid/?key=secret".into(), "Could not find nowhere.invalid")] {
            let problem = send(client.get(url), &go).err().unwrap();
            assert_eq!(problem.kind, Kind::Unreachable, "{problem}");
            assert!(problem.text.starts_with(words) && !problem.text.contains("secret"), "{problem}");
        }
        // Cancel ends the wait at once.
        go.store(true, Ordering::Relaxed);
        assert_eq!(read("/stall").kind, Kind::Canceled);
    }

    #[test]
    #[ignore = "sets HTTPS_PROXY: run alone"]
    fn environment_proxies_are_used() {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        std::env::set_var("HTTPS_PROXY", format!("http://{}", server.local_addr().unwrap()));
        std::env::set_var("HTTP_PROXY", format!("http://{}", server.local_addr().unwrap()));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (mut s, _) = server.accept().unwrap();
            let _ = tx.send(crate::test_server::read_head(&mut s));
            let _ = s.write_all(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n");
        });
        let problem = send(client_builder().build().unwrap().get("https://models.invalid/x"), &AtomicBool::new(false)).err().unwrap();
        assert!(rx.recv_timeout(Duration::from_secs(3)).unwrap().starts_with("CONNECT models.invalid:443"));
        assert!(problem.text.contains("proxy asks for a sign-in"), "{problem}");
    }

    #[test]
    fn the_engine_uses_one_client_setup() {
        assert!(builds_a_client("let c = reqwest::blocking::Client::new();"));
        assert!(builds_a_client("Client::builder()"));
        assert!(!builds_a_client("OllamaClient::new()"));
        assert_one_client_setup(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
    }

    /// Needs the internet: `cargo test -p speech-core real_https -- --ignored`
    #[test]
    #[ignore = "connects to github.com"]
    fn real_https_works_with_ring_and_built_in_roots() {
        let client = client_builder().user_agent("http-client").https_only(true).build().unwrap();
        let response = client.head("https://github.com/").send().unwrap();
        assert!(response.status().is_success(), "{}", response.status());
    }
}
