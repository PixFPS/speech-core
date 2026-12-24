//! The proxy Windows is set to use (Settings › Network & internet › Proxy).
//!
//! `HTTPS_PROXY` and the like still come first, and reqwest reads those itself. "Automatically
//! detect settings" is not followed: Windows turns it on for everyone, and looking for a proxy
//! that way takes seconds on networks without one.
use reqwest::blocking::ClientBuilder;
use reqwest::{Proxy, Url};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Default, PartialEq)]
struct Settings {
    /// `host:port`, or `http=host:port;https=host:port;socks=host:port`.
    proxy: String,
    /// Hosts to reach directly, such as `*.example.com;10.*;<local>`.
    bypass: String,
    /// The address of a setup script.
    script: String,
}

pub(crate) fn apply(client: ClientBuilder) -> ClientBuilder {
    let from_env = ["ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|v| !v.is_empty()));
    let settings = if from_env { Settings::default() } else { windows::settings() };
    if settings == Settings::default() { client } else { follow(client, settings) }
}

fn follow(client: ClientBuilder, settings: Settings) -> ClientBuilder {
    // A setup script is asked once per server.
    let known: Arc<Mutex<HashMap<String, Option<Url>>>> = Arc::default();
    client.proxy(Proxy::custom(move |url| {
        if is_loopback(url) {
            return None;
        }
        if settings.script.is_empty() {
            return settings.proxy_for(url);
        }
        let origin = url.origin().ascii_serialization();
        let mut known = known.lock().unwrap_or_else(|e| e.into_inner());
        known.entry(origin).or_insert_with(|| match windows::ask_script(&settings.script, url) {
            Some(answer) => answer.proxy_for(url),
            // Windows uses the fixed proxy, if any, when the script can't be read.
            None => settings.proxy_for(url),
        }).clone()
    }))
}

fn is_loopback(url: &Url) -> bool {
    let host = url.host_str().unwrap_or("").trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

impl Settings {
    fn proxy_for(&self, url: &Url) -> Option<Url> {
        if self.bypasses(url) {
            return None;
        }
        let entries = || self.proxy.split([';', ' ']).map(str::trim).filter(|e| !e.is_empty());
        let named = |kind: &str| entries().filter_map(|e| e.split_once('=')).find(|(name, _)| name.eq_ignore_ascii_case(kind)).map(|(_, address)| address);
        // Windows uses the SOCKS proxy for what has no proxy of its own, and speaks version 4 with it.
        let (address, usual) = match named(url.scheme()).or_else(|| entries().find(|e| !e.contains('='))) {
            Some(address) => (address, "http"),
            None => (named("socks")?, "socks"),
        };
        let (scheme, address) = address.split_once("://").unwrap_or((usual, address));
        // The variants where the proxy looks up the names: this PC may not be able to.
        // reqwest would pass by a proxy whose scheme it doesn't know.
        let scheme = match scheme.to_ascii_lowercase().as_str() {
            "socks" | "socks4" | "socks4a" => "socks4a",
            "socks5" | "socks5h" => "socks5h",
            "https" => "https",
            _ => "http",
        };
        Url::parse(&format!("{scheme}://{address}")).ok()
    }

    fn bypasses(&self, url: &Url) -> bool {
        let host = url.host_str().unwrap_or("").to_ascii_lowercase();
        self.bypass.split([';', ' ']).map(|e| e.trim().to_ascii_lowercase()).filter(|e| !e.is_empty()).any(|entry| {
            if entry == "<local>" {
                return !host.contains(['.', ':']);
            }
            let entry = match entry.split_once("://") {
                Some((scheme, _)) if scheme != url.scheme() => return false,
                Some((_, rest)) => rest,
                None => &entry,
            };
            // "host:port", but not an IPv6 address.
            let entry = match entry.rsplit_once(':') {
                Some((name, port)) if port.parse::<u16>().is_ok() && (!name.contains(':') || name.ends_with(']')) => {
                    if port.parse() != Ok(url.port_or_known_default().unwrap_or(0)) {
                        return false;
                    }
                    name
                }
                _ => entry,
            };
            matches(entry, &host)
        })
    }
}

/// `*` stands for any number of characters.
fn matches(pattern: &str, text: &str) -> bool {
    let Some((start, rest)) = pattern.split_once('*') else { return pattern == text };
    let Some(text) = text.strip_prefix(start) else { return false };
    text.char_indices().map(|(i, _)| i).chain([text.len()]).any(|i| matches(rest, &text[i..]))
}

#[cfg(not(windows))]
mod windows {
    use super::{Settings, Url};

    pub fn settings() -> Settings {
        Settings::default()
    }

    pub fn ask_script(_: &str, _: &Url) -> Option<Settings> {
        None
    }
}

#[cfg(windows)]
mod windows {
    use super::{Settings, Url};
    use windows_sys::Win32::Foundation::GlobalFree;
    use windows_sys::Win32::Networking::WinHttp::*;

    /// Takes over a string Windows allocated.
    unsafe fn take(text: *mut u16) -> String {
        if text.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        let copy = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
        GlobalFree(text.cast());
        copy.trim().to_string()
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    pub fn settings() -> Settings {
        // Safety: the struct is plain data that Windows fills in; its strings are freed by `take`.
        unsafe {
            let mut config: WINHTTP_CURRENT_USER_IE_PROXY_CONFIG = std::mem::zeroed();
            if WinHttpGetIEProxyConfigForCurrentUser(&mut config) == 0 {
                return Settings::default();
            }
            let (proxy, bypass, script) = (take(config.lpszProxy), take(config.lpszProxyBypass), take(config.lpszAutoConfigUrl));
            if proxy.is_empty() && script.is_empty() {
                return Settings::default();
            }
            Settings { proxy, bypass, script }
        }
    }

    /// What the setup script answers for `url`. `None` when it can't be read.
    pub fn ask_script(script: &str, url: &Url) -> Option<Settings> {
        // Scripts get the server only, as in browsers: the rest of an address can hold a key.
        let (script, url) = (wide(script), wide(&format!("{}/", url.origin().ascii_serialization())));
        // Safety: every pointer outlives the calls, and the session is closed again.
        unsafe {
            let session = WinHttpOpen(std::ptr::null(), WINHTTP_ACCESS_TYPE_NO_PROXY, std::ptr::null(), std::ptr::null(), 0);
            if session.is_null() {
                return None;
            }
            WinHttpSetTimeouts(session, 5_000, 5_000, 5_000, 5_000);
            let mut options: WINHTTP_AUTOPROXY_OPTIONS = std::mem::zeroed();
            options.dwFlags = WINHTTP_AUTOPROXY_CONFIG_URL;
            options.lpszAutoConfigUrl = script.as_ptr();
            options.fAutoLogonIfChallenged = 1;
            let mut info: WINHTTP_PROXY_INFO = std::mem::zeroed();
            let answered = WinHttpGetProxyForUrl(session, url.as_ptr(), &mut options, &mut info) != 0;
            WinHttpCloseHandle(session);
            answered.then(|| Settings { proxy: take(info.lpszProxy), bypass: take(info.lpszProxyBypass), script: String::new() })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn used(proxy: &str, bypass: &str, url: &str) -> Option<String> {
        let settings = Settings { proxy: proxy.into(), bypass: bypass.into(), script: String::new() };
        settings.proxy_for(&Url::parse(url).unwrap()).map(|u| u.to_string())
    }

    #[test]
    fn windows_proxy_settings_are_read_like_windows_reads_them() {
        let https = "https://models.example.com/x";
        assert_eq!(used("proxy.corp:8080", "", https).unwrap(), "http://proxy.corp:8080/");
        assert_eq!(used("http=a:1;https=b:2", "", https).unwrap(), "http://b:2/");
        assert_eq!(used("http=a:1;https=b:2", "", "http://example.com/").unwrap(), "http://a:1/");
        assert_eq!(used("http=a:1", "", https), None, "no proxy is set for this kind of address");
        assert_eq!(used("socks=a:1", "", https).unwrap(), "socks4a://a:1", "a SOCKS proxy must not be passed by");
        assert_eq!(used("http=b:2;socks=a:1", "", https).unwrap(), "socks4a://a:1");
        assert_eq!(used("http=b:2;socks=a:1", "", "http://example.com/").unwrap(), "http://b:2/");
        assert_eq!(used("socks=socks5://a:1", "", https).unwrap(), "socks5h://a:1");
        assert_eq!(used("socks://a:1", "", https).unwrap(), "socks4a://a:1");
        for bypass in ["*.example.com", "10.*;*.example.com", "models.example.com:443", "https://*.example.com", "MODELS.*", "*"] {
            assert_eq!(used("p:1", bypass, https), None, "{bypass}");
        }
        for bypass in ["example.com", "models.example.com:80", "http://*.example.com", "<local>", ""] {
            assert!(used("p:1", bypass, https).is_some(), "{bypass}");
        }
        assert_eq!(used("p:1", "<local>", "http://intranet/"), None);
    }

    /// Windows can be set to a SOCKS proxy only. The stand-in one answers as the web server too.
    #[test]
    fn a_socks_proxy_gets_the_request_and_looks_up_the_name() {
        use std::io::{Read, Write};
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let settings = Settings { proxy: format!("socks={}", server.local_addr().unwrap()), ..Default::default() };
        let asked = std::thread::spawn(move || {
            let (mut c, _) = server.accept().unwrap();
            let mut buf = [0; 4096];
            let n = c.read(&mut buf).unwrap();
            let asked = buf[..n].to_vec();
            c.write_all(&[0, 0x5A, 0, 0, 0, 0, 0, 0]).unwrap();
            let _ = c.read(&mut buf).unwrap();
            c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi").unwrap();
            asked
        });
        let client = follow(crate::http::client_builder().no_proxy(), settings).build().unwrap();
        assert_eq!(client.get("http://files.invalid/a").send().unwrap().text().unwrap(), "hi");
        let asked = asked.join().unwrap();
        assert!(asked.starts_with(b"\x04\x01\x00\x50\x00\x00\x00") && asked.ends_with(b"\x00files.invalid\x00"), "{asked:?}");
    }

    #[test]
    fn this_pc_is_never_reached_through_a_proxy() {
        for url in ["http://localhost:8000/v1", "http://127.0.0.1/", "http://127.9.9.9/", "http://[::1]:1/"] {
            assert!(is_loopback(&Url::parse(url).unwrap()), "{url}");
        }
        assert!(!is_loopback(&Url::parse("https://localhost.example.org/").unwrap()));
    }

    /// Reads this PC's settings, whatever they are.
    #[test]
    fn a_client_can_be_built_with_the_settings_of_this_pc() {
        apply(crate::http::client_builder()).build().unwrap();
        let _ = windows::settings();
    }
}
