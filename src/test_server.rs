//! Stand-in servers on 127.0.0.1 and an empty models folder, shared by the tests.
use crate::models::{find_spec, ModelFileSpec, ModelSpec};
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub fn models_folder() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("speech-core-tests-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("SPEECH_MODELS_DIR", &dir);
        dir
    }).clone()
}

pub fn model(relative_path: &'static str, url: String) -> ModelSpec {
    let mut spec = find_spec("whisper-base").unwrap();
    spec.files = Box::leak(Box::new([ModelFileSpec { relative_path, url: Box::leak(url.into_boxed_str()), sha256: None }]));
    spec
}

pub fn tempdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("speech-core-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Reads a request up to the end of its headers.
pub fn read_head(stream: &mut TcpStream) -> String {
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") && stream.read(&mut b).unwrap_or(0) == 1 {
        head.push(b[0]);
    }
    String::from_utf8_lossy(&head).into_owned()
}

/// Answers upload number n (from 0) with `reply(n)`.
pub fn api(reply: impl Fn(usize) -> (u16, &'static str) + Send + 'static) -> (String, Arc<AtomicUsize>) {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", server.local_addr().unwrap());
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    std::thread::spawn(move || for mut stream in server.incoming().flatten() {
        let head = read_head(&mut stream).to_lowercase();
        let len: usize = head.split("content-length: ").nth(1).and_then(|s| s.lines().next()?.parse().ok()).unwrap_or(0);
        let mut body = vec![0; len];
        let _ = stream.read_exact(&mut body);
        let (status, text) = reply(seen.fetch_add(1, Ordering::SeqCst));
        // Status 0 drops the connection.
        if status > 0 {
            let _ = write!(stream, "HTTP/1.1 {status} X\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len());
        }
    });
    (base, count)
}

/// An HTTPS server whose certificate comes from [`company_root`], as behind a company proxy.
pub fn tls_server() -> String {
    let cert = CertificateDer::from(bytes(SERVER_CERT));
    let key = PrivatePkcs8KeyDer::from(bytes(SERVER_KEY));
    #[allow(deprecated)]
    let config = Arc::new(rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions().unwrap()
        .with_no_client_auth().with_single_cert(vec![cert], key.into()).unwrap());
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("https://{}", server.local_addr().unwrap());
    std::thread::spawn(move || for mut stream in server.incoming().flatten() {
        let mut connection = rustls::ServerConnection::new(config.clone()).unwrap();
        let mut tls = rustls::Stream::new(&mut connection, &mut stream);
        if tls.read(&mut [0; 4096]).is_ok() {
            let _ = tls.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
        }
        tls.conn.send_close_notify();
        let _ = tls.flush();
    });
    base
}

pub fn company_root() -> CertificateDer<'static> {
    CertificateDer::from(bytes(COMPANY_ROOT))
}

fn bytes(hex: &str) -> Vec<u8> {
    let digits: String = hex.split_whitespace().collect();
    (0..digits.len()).step_by(2).map(|i| u8::from_str_radix(&digits[i..i + 2], 16).unwrap()).collect()
}

// Made for these tests only, and valid for 127.0.0.1 until 2126.
const COMPANY_ROOT: &str = "\
    3082018030820126a003020102021450d12beb9d4a0dc24beec1c43a0822646b628251300a06082a8648ce3d040302301d311b301906035504030c12\
    5465737420436f6d70616e792050726f78793020170d3236313232333031323532345a180f32313236313132393031323532345a301d311b30190603\
    5504030c125465737420436f6d70616e792050726f78793059301306072a8648ce3d020106082a8648ce3d03010703420004c09b5c199695422342f4\
    351cd85455576905d0b5cfd52c917d774fb9c0d06b77befb163268116e054789c1de8935c8551ab705a05158be600a8c500a63563ea9a3423040301d\
    0603551d0e04160414b5a747d84b3d11788b514a7d1cd508f9d34319d3300f0603551d130101ff040530030101ff300e0603551d0f0101ff04040302\
    0204300a06082a8648ce3d0403020348003045022100e3303f49ac461e95537894e8ed00f8c8d4f7b1f150922b43e01cec0ec6ab2b2602204fe1307b\
    f17cfd1cb60e95ea72025909ded19d817c2c6aec1ecc85aa6ebc120f\
    ";
const SERVER_CERT: &str = "\
    3082016b30820111a003020102021458dd6f9fd1d714ff11ecb2b734debb947ef538cb300a06082a8648ce3d040302301d311b301906035504030c12\
    5465737420436f6d70616e792050726f78793020170d3236313232333031323532345a180f32313236313132393031323532345a3014311230100603\
    5504030c093132372e302e302e313059301306072a8648ce3d020106082a8648ce3d030107034200046d46b67353979e607c4b3103eefc7bf4bb1468\
    c6cd53b8365080092fef0d04cde36d61ab12cb6f66e671430aa4689ae5a4d6c1fb6a277c007346e1be9442d982a3363034300f0603551d1104083006\
    87047f00000130130603551d25040c300a06082b06010505070301300c0603551d130101ff04023000300a06082a8648ce3d04030203480030450220\
    7307f8785290fc9850db27e4101e9267a5ec045c452eee9874a60425ee7cdbc1022100b5424e06fc5db1e772ae5e4cbe2876c48d1ca79000b5387a74\
    c18a0cd409210c\
    ";
const SERVER_KEY: &str = "\
    308187020100301306072a8648ce3d020106082a8648ce3d030107046d306b020101042060d59183c295caf8d0dd3727865b625dcd8af4d18c444722\
    6830c183b4fa998fa144034200046d46b67353979e607c4b3103eefc7bf4bb1468c6cd53b8365080092fef0d04cde36d61ab12cb6f66e671430aa468\
    9ae5a4d6c1fb6a277c007346e1be9442d982\
    ";
