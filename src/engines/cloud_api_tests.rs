//! API transcription against stand-in servers on 127.0.0.1.
use super::*;
use crate::test_server::{api, tls_server};
use std::net::TcpListener;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

fn settings() -> TranscriptionConfig {
    TranscriptionConfig {
        backend: crate::models::AsrBackend::OpenAiApi, model_id: String::new(), language: "en".into(),
        translate: false, initial_prompt: String::new(), use_vad: false, use_gpu: false, cpu_threads: 1,
        word_timestamps: true, api_profile: None, vocabulary: Default::default(),
    }
}

fn transcribe(base_url: String, key: &str, model: &str, seconds: usize, cancel: Arc<AtomicBool>) -> anyhow::Result<crate::engines::TranscriptionOutput> {
    let profile = crate::types::ApiProfile { name: "Mock".into(), base_url, api_key: key.into(), model: model.into() };
    crate::engines::cloud_api::transcribe_openai_compatible(&vec![0.0; seconds * 16_000], &profile, &settings(), cancel, &mut |_: f32, _: &str| {})
}

#[test]
fn an_untrusted_certificate_is_named_in_the_api_error() {
    let err = transcribe(tls_server(), "", "gpt-transcribe", 1, Arc::default()).unwrap_err();
    assert!(format!("{err:#}").to_lowercase().contains("certificate"), "shown to the user: {err:#}");
}

/// One busy answer in the middle of a long recording throws away every finished part.
#[test]
fn one_busy_answer_does_not_lose_a_long_api_transcription() {
    let (base, count) = api(|n| if n == 2 { (503, "{}") } else { (200, r#"{"text":"hello there"}"#) });
    let out = transcribe(base, "", "gpt-transcribe", 90, Arc::default());
    assert!(out.is_ok(), "after {} uploads: {:#}", count.load(Ordering::SeqCst), out.unwrap_err());
}

#[test]
fn the_api_s_own_reason_is_shown() {
    let (base, _) = api(|_| (400, r#"{"error":{"message":"The model `gpt-transcribee` does not exist"}}"#));
    let err = transcribe(base, "", "gpt-transcribee", 1, Arc::default()).unwrap_err();
    assert!(format!("{err:#}").contains("does not exist"), "shown to the user: {err:#}");
}

#[test]
fn a_key_with_a_pasted_line_break_is_explained() {
    let (base, count) = api(|_| (200, r#"{"text":"hello"}"#));
    let err = transcribe(base, "test-key\nsecond-line", "gpt-transcribe", 1, Arc::default()).unwrap_err();
    assert_eq!(count.load(Ordering::SeqCst), 0);
    assert!(format!("{err:#}").to_lowercase().contains("key"), "shown to the user: {err:#}");
}

/// The request itself may take 300 seconds. Cancel must not wait for it.
#[test]
fn cancel_does_not_wait_for_a_silent_api_server() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", server.local_addr().unwrap());
    let (reached_tx, reached) = mpsc::channel();
    let hold = std::thread::spawn(move || {
        let (mut stream, _) = server.accept().unwrap();
        reached_tx.send(()).unwrap();
        let mut buf = vec![0; 1 << 16];
        stream.set_read_timeout(Some(Duration::from_secs(8))).unwrap();
        while stream.read(&mut buf).is_ok_and(|n| n > 0) {}
    });
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = cancel.clone();
    std::thread::spawn(move || { let _ = tx.send(transcribe(base, "", "gpt-transcribe", 1, flag).is_err()); });
    // A busy PC can need a while to get this far.
    reached.recv().unwrap();
    std::thread::sleep(Duration::from_millis(500));
    cancel.store(true, Ordering::Relaxed);
    let started = Instant::now();
    let answer = rx.recv_timeout(Duration::from_secs(5));
    assert!(answer.is_ok(), "still waiting {:?} after Cancel", started.elapsed());
    hold.join().unwrap();
}

/// A dropped connection in the middle is tried again. One before anything worked is not worth
/// more than the usual attempts, and neither is a refusal.
#[test]
fn only_passing_problems_are_tried_again() {
    let (base, count) = api(|n| if n == 1 { (0, "") } else { (200, r#"{"text":"hello there"}"#) });
    transcribe(base, "", "gpt-transcribe", 60, Arc::default()).unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 3);
    for (status, body, uploads) in [(400, "{}", 1), (401, "{}", 1), (429, r#"{"error":{"message":"No credit left","code":"insufficient_quota"}}"#, 1), (429, "{}", 4), (500, "{}", 4)] {
        let (base, count) = api(move |_| (status, body));
        let err = transcribe(base, "", "gpt-transcribe", 1, Arc::default()).unwrap_err();
        assert_eq!(count.load(Ordering::SeqCst), uploads, "{status}: {err}");
    }
}

/// Trying a failed job again must not pay for the finished parts a second time.
#[test]
fn a_second_try_only_sends_what_is_missing() {
    let broken = Arc::new(AtomicBool::new(true));
    let flag = broken.clone();
    let (base, count) = api(move |n| if n >= 2 && flag.load(Ordering::SeqCst) { (400, "{}") } else { (200, r#"{"text":"hello there"}"#) });
    let run = |model: &str| transcribe(base.clone(), "", model, 90, Arc::default());
    assert!(run("gpt-transcribe").is_err());
    assert_eq!(count.swap(0, Ordering::SeqCst), 3);
    broken.store(false, Ordering::SeqCst);
    assert_eq!(run("gpt-transcribe").unwrap().segments.len(), 3);
    assert_eq!(count.swap(0, Ordering::SeqCst), 1);
    // Until every track of the job is done, this one is not paid for again.
    run("gpt-transcribe").unwrap();
    assert_eq!(count.swap(0, Ordering::SeqCst), 0);
    crate::engines::cloud_api::forget_finished_parts();
    run("gpt-transcribe").unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 3);
}

#[test]
fn the_reason_is_short_plain_and_without_the_key() {
    let reason = |body: &str| api_reason(body, "sk-secret").text;
    assert_eq!(reason(r#"{"error":{"message":"Wrong key:\n sk-secret.  See https://a.example/x?y=1"}}"#), "Wrong key: [key]. See a.example");
    assert_eq!(reason(r#"{"error":"busy"}"#), "busy");
    assert_eq!(reason(r#"{"detail":[{"msg":"no file"}]}"#), "no file");
    assert_eq!(reason("model not loaded\n"), "model not loaded");
    assert_eq!(reason("<html><body>502</body></html>"), "");
    assert_eq!(reason(r#"{"other":1}"#), "");
    assert_eq!(reason(&"é".repeat(1000)).chars().count(), 200);
}

#[test]
fn a_server_can_say_how_long_to_wait() {
    let wait = |value: &str| {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, value.parse().unwrap());
        retry_after(&headers)
    };
    assert_eq!(wait("20"), Some(Duration::from_secs(20)));
    assert_eq!(wait("Wed, 21 Oct 2015 07:28:00 GMT"), Some(Duration::ZERO));
    let soon = (chrono::Utc::now() + chrono::TimeDelta::seconds(100)).format("%a, %d %b %Y %H:%M:%S GMT").to_string();
    assert!((97..=100).contains(&wait(&soon).unwrap().as_secs()));
    for value in ["-1", "soon", "1e99"] {
        assert_eq!(wait(value), None);
    }
}

#[test]
fn a_copied_key_is_trimmed() {
    assert_eq!(valid_key("  sk-abc_1\r\n").unwrap(), "sk-abc_1");
    assert_eq!(valid_key("").unwrap(), "");
    for key in ["sk-a b", "sk-a\nb", "sk-é"] {
        let err = valid_key(key).unwrap_err().to_string();
        assert!(!err.contains(key) && !err.contains("sk-"), "{err}");
    }
}

fn run(reply: &'static str, model: &str) -> crate::engines::TranscriptionOutput {
    let (base, _) = api(move |_| (200, reply));
    transcribe(base, "", model, 6, Arc::default()).unwrap()
}

fn said(out: &crate::engines::TranscriptionOutput) -> String {
    out.segments.iter().map(|s| join_words(&s.words)).collect::<Vec<_>>().join(" ")
}

/// OpenAI lists "twenty-five" as two words, without any punctuation.
#[test]
fn one_split_word_does_not_drop_the_punctuation_of_the_line() {
    let out = run(r#"{"text":"Hello, Anna. We need twenty-five chairs, right?","segments":[{"start":0,"end":4,"text":" Hello, Anna. We need twenty-five chairs, right?"}],
        "words":[{"word":"Hello","start":0.0,"end":0.4},{"word":"Anna","start":0.5,"end":0.9},{"word":"We","start":1.2,"end":1.3},{"word":"need","start":1.3,"end":1.6},
        {"word":"twenty","start":1.6,"end":2.0},{"word":"five","start":2.0,"end":2.3},{"word":"chairs","start":2.3,"end":2.8},{"word":"right","start":3.0,"end":3.4}]}"#, "whisper-1");
    let got = said(&out);
    assert!(got.starts_with("Hello, Anna. We need") && got.ends_with("chairs, right?"), "the transcript line reads: {got}");
}

/// A server's times are not to be trusted.
#[test]
fn times_outside_the_recording_are_brought_back() {
    let out = run(r#"{"text":"hello there","segments":[{"start":-5,"end":1e308,"text":"hello there"}],
        "words":[{"word":"hello","start":-5,"end":-4},{"word":"there","start":1e300,"end":1e308}]}"#, "whisper-1");
    for s in &out.segments {
        for (a, b) in std::iter::once((s.start, s.end)).chain(s.words.iter().map(|w| (w.start, w.end))) {
            assert!(a >= 0.0 && b <= 7.0, "6 s of audio, but a time from {a:e} to {b:e}");
        }
    }
}

#[test]
fn a_pasted_space_after_the_model_name_is_not_sent() {
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", server.local_addr().unwrap());
    let sent = std::thread::spawn(move || {
        use std::io::{Read, Write};
        let (mut c, _) = server.accept().unwrap();
        let (mut all, mut buf) = (Vec::new(), [0; 65536]);
        loop {
            let n = c.read(&mut buf).unwrap();
            all.extend_from_slice(&buf[..n]);
            let head = all.windows(4).position(|w| w == b"\r\n\r\n");
            let text = String::from_utf8_lossy(&all[..all.len().min(2048)]).to_lowercase();
            let len = text.split("content-length: ").nth(1).and_then(|t| t.split("\r\n").next()?.parse::<usize>().ok());
            if n == 0 || matches!((head, len), (Some(h), Some(l)) if all.len() >= h + 4 + l) { break; }
        }
        let body = r#"{"text":"hi"}"#;
        write!(c, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        String::from_utf8_lossy(&all).into_owned()
    });
    let cfg = TranscriptionConfig {
        backend: crate::models::AsrBackend::OpenAiApi, model_id: String::new(), language: "en".into(),
        translate: false, initial_prompt: String::new(), use_vad: false, use_gpu: false, cpu_threads: 1,
        word_timestamps: false, api_profile: None, vocabulary: Default::default(),
    };
    let profile = ApiProfile { name: "Mock".into(), base_url: base, api_key: String::new(), model: "whisper-1 ".into() };
    transcribe_openai_compatible(&vec![0.0; 16_000], &profile, &cfg, Arc::default(), &mut |_: f32, _: &str| {}).unwrap();
    let sent = sent.join().unwrap();
    let model = sent.split("name=\"model\"").nth(1).unwrap().split("\r\n\r\n").nth(1).unwrap().split("\r\n").next().unwrap();
    assert_eq!(model, "whisper-1");
}

/// Every word keeps the time the server gave it, however the two spell or split it.
#[test]
fn words_and_text_are_matched_one_by_one() {
    let word = |(text, start, end): &(&str, f64, f64)| WordTiming { start: *start, end: *end, text: text.to_string(), probability: None };
    let written = |words: &[(&str, f64, f64)], end: f64, text: &str| {
        let words = words_per_segment(words.iter().map(word).collect(), &[(0.0, end, text.into())]).remove(0);
        assert_eq!(join_words(&words), text);
        assert!(words.iter().all(|w| w.end > w.start) && words.windows(2).all(|w| w[0].start <= w[1].start), "{words:?}");
        words.into_iter().map(|w| (w.text, w.start, w.end)).collect::<Vec<_>>()
    };
    let is = |got: &(String, f64, f64), text: &str, start: f64, end: f64| {
        assert!(got.0 == text && (got.1 - start).abs() < 1e-9 && (got.2 - end).abs() < 1e-9, "{got:?} is not {text} {start} {end}");
    };
    // Two words for one, and one word for two.
    let w = written(&[("so", 0.0, 0.2), ("twenty", 1.0, 1.4), ("five", 1.4, 1.8), ("chairs", 3.0, 3.5)], 4.0, "So, twenty-five chairs!");
    is(&w[1], "twenty-five", 1.0, 1.8);
    is(&w[2], "chairs!", 3.0, 3.5);
    let w = written(&[("ice-cream", 1.0, 1.8), ("now", 3.0, 3.2)], 4.0, "Ice cream, now.");
    is(&w[0], "Ice", 1.0, 1.3);
    is(&w[1], "cream,", 1.3, 1.8);
    // Numbers, a word the server left out, and one only it heard.
    let w = written(&[("in", 0.0, 0.2), ("nineteen", 0.5, 0.9), ("eighty", 0.9, 1.3), ("well", 2.0, 2.2), ("uh", 2.3, 2.5), ("yes", 5.0, 5.4)], 6.0, "In 1980? Well, I think: yes.");
    is(&w[1], "1980?", 0.5, 1.3);
    is(&w[2], "Well,", 2.0, 2.2);
    assert!(w[3].1 >= 2.2 && w[4].2 <= 5.0, "{w:?}");
    is(&w[5], "yes.", 5.0, 5.4);
    // Repeated words, a dash on its own, and an ending without times.
    let w = written(&[("no", 0.0, 0.2), ("no", 1.0, 1.2), ("no", 2.0, 2.2)], 4.0, "No, no — no. Never");
    is(&w[1], "no", 1.0, 1.2);
    is(&w[3], "no.", 2.0, 2.2);
    assert!(w[4].1 >= 2.2 && w[4].2 <= 4.0, "{w:?}");
    // Words that are nothing alike still cover the text.
    written(&[("abc", 1.0, 2.0)], 4.0, "Something else entirely.");
    written(&[("...", 1.0, 2.0)], 4.0, "Hello there.");
    written(&[("東京タワー", 1.0, 2.0), ("です", 2.0, 3.0)], 4.0, "東京ですね。 OK");
}

/// Whisper often puts the end of a short clip at its very end or later. All lengths up to 2 s.
#[test]
fn a_time_at_the_end_of_a_very_short_clip_does_not_crash() {
    let mut crashed = Vec::new();
    let (base, _) = api(|_| (200, r#"{"text":"yes","segments":[{"start":9,"end":9,"text":"yes"}],"words":[{"word":"yes","start":9,"end":9}]}"#));
    let profile = crate::types::ApiProfile { name: "Mock".into(), base_url: base, api_key: String::new(), model: "whisper-1".into() };
    for samples in (1_600..32_000).step_by(160) {
        let audio = vec![0.0; samples];
        let run = std::panic::AssertUnwindSafe(|| crate::engines::cloud_api::transcribe_openai_compatible(&audio, &profile, &settings(), Arc::default(), &mut |_: f32, _: &str| {}));
        if std::panic::catch_unwind(run).is_err() {
            crashed.push(samples as f64 / 16_000.0);
        }
    }
    assert!(crashed.is_empty(), "crashes for clips of {crashed:?} seconds");
}

/// Some servers, and gateways in front of them, answer 200 and put the problem into the body.
#[test]
fn an_error_inside_a_200_answer_is_not_an_empty_transcript() {
    for body in [r#"{"error":{"message":"The model is overloaded"}}"#, r#"{"error":"out of memory"}"#, "[]", "null", r#"{"status":"queued"}"#] {
        let (base, _) = api(move |_| (200, body));
        let out = transcribe(base, "", "whisper-1", 6, Arc::default());
        assert!(out.is_err(), "{body} counts as a finished transcript with {} lines", out.unwrap().segments.len());
    }
}

/// Everything a hostile or broken server can put into the known fields.
#[test]
fn odd_answers_never_crash() {
    for body in [
        r#"{"text":5,"segments":{},"words":"x","language":[]}"#, r#"{"text":"a","segments":[{"start":null,"end":"x","text":"a"}]}"#,
        r#"{"text":"a b","segments":[{"start":3,"end":1,"text":"a b"}],"words":[{"word":"b","start":5,"end":1},{"word":"a","start":4,"end":0}]}"#,
        r#"{"text":"\u0000\ud83d\ude00 \u202e","words":[{"word":"","start":0,"end":0},{"word":"\ud83d\ude00","start":1,"end":1}]}"#,
        r#"{"text":"東京 abc です","segments":[{"start":0,"end":1,"text":"東京 abc です"}],"words":[{"word":"東京abc","start":0,"end":1},{"word":"です","start":1,"end":2}]}"#,
        r#"{"text":"東京。","segments":[{"start":0,"end":1,"text":"東京。"}],"words":[{"word":"東","start":0,"end":1},{"word":"","start":1,"end":1},{"word":"京","start":1,"end":2}]}"#,
    ] {
        let (base, _) = api(move |_| (200, body));
        if let Ok(out) = transcribe(base, "", "whisper-1", 6, Arc::default()) {
            for s in &out.segments {
                assert!(s.start <= s.end && s.words.iter().all(|w| w.start <= w.end), "{body}: {s:?}");
            }
        }
    }
}

/// Trying again must ask the server again, and the first try says what the server said.
#[test]
fn an_answer_that_is_no_transcript_is_never_kept() {
    for (bad, said) in [
        (r#"{"error":{"message":"The model is overloaded"}}"#, "The model is overloaded"), (r#"{"error":"out of memory","text":""}"#, "out of memory"),
        (r#"{"detail":"No such model"}"#, "No such model"), (r#"{"error":{"code":7}}"#, "problem"), (r#"{"status":"queued"}"#, "without a transcript"), (r#"{"text":null}"#, "without a transcript"),
        ("<html><body>Sign in</body></html>", "could not be read"), ("", "empty answer"),
    ] {
        let (base, asked) = api(move |n| (200, if n == 0 { bad } else { r#"{"text":"hello"}"# }));
        let error = transcribe(base.clone(), "", "whisper-1", 6, Arc::default()).map(|o| o.segments.len()).unwrap_err().to_string();
        assert!(error.contains(said), "{bad}: {error}");
        assert_eq!(said_by(&transcribe(base, "", "whisper-1", 6, Arc::default()).unwrap()), "hello");
        assert_eq!(asked.load(Ordering::SeqCst), 2);
    }
}

fn said_by(out: &crate::engines::TranscriptionOutput) -> String {
    out.segments.iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn silence_is_an_empty_part_and_no_error() {
    for body in [r#"{"text":""}"#, r#"{"text":" ","segments":[],"words":[],"error":null}"#, r#"{"text":"","segments":[{"start":0,"end":6,"text":""}]}"#] {
        let (base, _) = api(move |_| (200, body));
        assert_eq!(transcribe(base, "", "whisper-1", 6, Arc::default()).unwrap().segments.len(), 0, "{body}");
    }
}
