//! Model downloads from stand-in servers on 127.0.0.1.
use crate::models::ModelSpec;
use crate::test_server::{model, models_folder, read_head, tls_server};
use std::io::Write;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// The stand-in servers have no HTTPS, so the tests bring a client that accepts plain addresses.
fn download_model(spec: &ModelSpec, cancel: Arc<AtomicBool>, on_progress: impl FnMut(super::DownloadProgress)) -> anyhow::Result<()> {
    let client = crate::http::client_builder().no_proxy().timeout(Duration::from_secs(60)).build()?;
    super::download_with(&client, spec, &cancel, on_progress)
}

/// Two apps share the models folder. The second one starts the same model
/// while the first is halfway, and is then canceled.
#[test]
fn two_downloads_of_one_model_never_install_a_damaged_file() {
    let dir = models_folder();
    const HALF: usize = 1 << 20;
    let body: Vec<u8> = (0..2 * HALF).map(|i| (i % 251) as u8 + 1).collect();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let spec = model("whisper/two.bin", format!("http://{}/two.bin", server.local_addr().unwrap()));
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let (first_half_tx, first_half_rx) = mpsc::channel();
    let sent = body.clone();
    std::thread::spawn(move || {
        let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", sent.len());
        let (mut first, _) = server.accept().unwrap();
        read_head(&mut first);
        first.write_all(head.as_bytes()).unwrap();
        first.write_all(&sent[..HALF]).unwrap();
        first_half_tx.send(()).unwrap();
        let (mut second, _) = server.accept().unwrap();
        read_head(&mut second);
        second.write_all(head.as_bytes()).unwrap();
        second.write_all(&sent[..64 * 1024]).unwrap();
        std::thread::sleep(Duration::from_millis(500));
        first.write_all(&sent[HALF..]).unwrap();
        drop(first);
        let _ = go_rx.recv();
        let _ = second.write_all(&sent[64 * 1024..128 * 1024]);
        std::thread::sleep(Duration::from_millis(300));
    });
    let a = { let spec = spec.clone(); std::thread::spawn(move || download_model(&spec, Arc::default(), |_| {})) };
    first_half_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(300)); // the first app writes its half
    let cancel = Arc::new(AtomicBool::new(false));
    let b = { let (spec, cancel) = (spec.clone(), cancel.clone()); std::thread::spawn(move || download_model(&spec, cancel, |_| {})) };
    let first = a.join().unwrap();
    cancel.store(true, Ordering::Relaxed);
    go_tx.send(()).unwrap();
    let second = b.join().unwrap();
    eprintln!("first: {first:?}, second: {second:?}");
    let installed = std::fs::read(dir.join("whisper/two.bin")).unwrap_or_default();
    let wrong = installed.iter().zip(&body).filter(|(a, b)| a != b).count();
    if crate::models::is_model_installed(&spec) {
        assert_eq!(wrong, 0, "the model counts as installed, but {wrong} of {} bytes are wrong", body.len());
    }
}

/// A company proxy or an own server signs with a certificate this app doesn't know.
#[test]
fn an_untrusted_certificate_is_named_in_the_download_error() {
    models_folder();
    let base = tls_server();
    let err = download_model(&model("whisper/tls.bin", format!("{base}/m.bin")), Arc::default(), |_| {}).unwrap_err();
    // The worker shows `e.to_string()` (apps/verbatim/src/worker/mod.rs:257).
    eprintln!("shown: {err}\nfull:  {err:#}");
    assert!(err.to_string().to_lowercase().contains("certificate"), "shown to the user: {err}");
}

/// A server that stops sending must not hold up Cancel until the read timeout.
#[test]
fn cancel_does_not_wait_for_a_stalled_model_server() {
    models_folder();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let spec = model("whisper/stall.bin", format!("http://{}/stall.bin", server.local_addr().unwrap()));
    std::thread::spawn(move || {
        let (mut stream, _) = server.accept().unwrap();
        read_head(&mut stream);
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\nabc");
        std::thread::sleep(Duration::from_secs(8));
    });
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = cancel.clone();
    std::thread::spawn(move || { let _ = tx.send(download_model(&spec, flag, |_| {}).is_err()); });
    std::thread::sleep(Duration::from_millis(500));
    cancel.store(true, Ordering::Relaxed);
    assert!(rx.recv_timeout(Duration::from_secs(5)).is_ok(), "still downloading 5 seconds after Cancel");
}

/// Answers request number n with `reply(n, head)`: what to send, after which the connection closes.
fn server(reply: impl Fn(usize, &str) -> Vec<u8> + Send + 'static) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", server.local_addr().unwrap());
    let heads: Arc<std::sync::Mutex<Vec<String>>> = Arc::default();
    let seen = heads.clone();
    std::thread::spawn(move || for (n, mut stream) in server.incoming().flatten().enumerate() {
        let head = read_head(&mut stream).to_lowercase();
        let answer = reply(n, &head);
        seen.lock().unwrap().push(head);
        let _ = stream.write_all(&answer);
    });
    (base, heads)
}

fn answer(head: &str, body: &[u8]) -> Vec<u8> {
    [format!("HTTP/1.1 {head}\r\nConnection: close\r\n\r\n").as_bytes(), body].concat()
}

const FULL: usize = 3 << 20;

fn file(seed: u8) -> Vec<u8> {
    (0..FULL).map(|i| (i % 251) as u8 ^ seed).collect()
}

/// A model has up to 3 GB. One dropped connection must not cost what is already here.
#[test]
fn a_dropped_download_goes_on_where_it_stopped() {
    let dir = models_folder();
    let (base, heads) = server(|n, head| {
        let from = head.split("range: bytes=").nth(1).and_then(|r| r.split('-').next()?.parse::<usize>().ok()).unwrap_or(0);
        let part = format!("206 Partial Content\r\nETag: \"a\"\r\nContent-Range: bytes {from}-{}/{FULL}\r\nContent-Length: {}", FULL - 1, FULL - from);
        match n {
            0 => answer("503 Busy\r\nContent-Length: 0", b""),
            1 => answer(&format!("200 OK\r\nETag: \"a\"\r\nContent-Length: {FULL}"), &file(0)[..FULL / 3]),
            2 => answer(&part, &file(0)[from..from + 5000]),
            3 => answer("503 Busy\r\nContent-Length: 0", b""),
            _ => answer(&part, &file(0)[from..]),
        }
    });
    let mut last = 0;
    download_model(&model("whisper/resumed.bin", format!("{base}/m.bin")), Arc::default(), |p| {
        assert!(p.bytes_done >= last && p.bytes_total == Some(FULL as u64), "{p:?}");
        last = p.bytes_done;
    }).unwrap();
    assert!(std::fs::read(dir.join("whisper/resumed.bin")).unwrap() == file(0), "the parts don't fit together");
    let heads = heads.lock().unwrap();
    assert_eq!(heads.len(), 5);
    assert!(!heads[1].contains("range:") && heads[2].contains("if-range: \"a\"") && heads[4].contains(&format!("range: bytes={}-", FULL / 3 + 5000)), "{heads:#?}");
}

/// Half of the old file and half of the new one make neither.
#[test]
fn a_file_that_changed_on_the_server_is_fetched_from_the_start() {
    let dir = models_folder();
    let part = |etag: &str, total: usize| format!("206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes {}-{}/{total}\r\nContent-Length: {}", FULL / 3, total - 1, total - FULL / 3);
    let answers = [
        // The server notices itself, ignores that part of the question, or has another size now.
        ("whisper/new1.bin", "\"a\"", answer(&format!("200 OK\r\nETag: \"b\"\r\nContent-Length: {FULL}"), &file(9))),
        ("whisper/new2.bin", "\"a\"", answer(&part("\"b\"", FULL), &file(9)[FULL / 3..])),
        ("whisper/new3.bin", "\"a\"", answer(&part("\"a\"", FULL + 1), &file(9)[FULL / 3..])),
        ("whisper/new4.bin", "\"a\"", answer("416 Range Not Satisfiable\r\nContent-Length: 0", b"")),
        // Nothing says which file it is.
        ("whisper/new5.bin", "W/\"a\"", answer(&format!("200 OK\r\nETag: \"b\"\r\nContent-Length: {FULL}"), &file(9))),
    ];
    for (name, etag, second) in answers {
        let (base, heads) = server(move |n, _| match n {
            0 => answer(&format!("200 OK\r\nETag: {etag}\r\nContent-Length: {FULL}"), &file(0)[..FULL / 3]),
            1 => second.clone(),
            _ => answer(&format!("200 OK\r\nETag: \"b\"\r\nContent-Length: {FULL}"), &file(9)),
        });
        download_model(&model(name, format!("{base}/m.bin")), Arc::default(), |_| {}).unwrap();
        assert!(std::fs::read(dir.join(name)).unwrap() == file(9), "{name} is mixed");
        assert_eq!(heads.lock().unwrap()[1].contains("range:"), etag == "\"a\"", "{name}");
    }
}

#[test]
fn a_download_that_keeps_failing_ends() {
    let dir = models_folder();
    // Never gets further than the time before.
    let (base, heads) = server(|_, _| answer(&format!("200 OK\r\nContent-Length: {FULL}"), &file(0)[..70_000]));
    let error = download_model(&model("whisper/never.bin", format!("{base}/m.bin")), Arc::default(), |_| {}).unwrap_err().to_string();
    assert!(error.contains("interrupted"), "{error}");
    assert!((3..10).contains(&heads.lock().unwrap().len()));
    // An answer that waiting can't change ends it at once.
    let (base, heads) = server(|_, _| answer("404 Not Found\r\nContent-Length: 0", b""));
    assert!(download_model(&model("whisper/gone.bin", format!("{base}/m.bin")), Arc::default(), |_| {}).unwrap_err().to_string().contains("404"));
    assert_eq!(heads.lock().unwrap().len(), 1);
    assert!(!dir.join("whisper/never.bin").exists() && !std::fs::read_dir(dir.join("whisper")).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("never")));
}
