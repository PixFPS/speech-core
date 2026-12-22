use crate::audio::{vad::{detect_speech_chunks, SpeechChunk}, TARGET_SAMPLE_RATE};
use crate::engines::whisper::estimate_word_timings;
use crate::engines::{AsrSegment, TranscriptionConfig, TranscriptionOutput};
use crate::types::WordTiming;
use crate::types::ApiProfile;
use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::blocking::multipart::{Form, Part};
use serde_json::Value;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn validate_api_url(base: &str, has_key: bool) -> Result<bool> {
    let url = reqwest::Url::parse(base).map_err(|_| anyhow!("Invalid API base URL"))?;
    if !url.username().is_empty() || url.password().is_some()
        || url.query().is_some() || url.fragment().is_some()
    {
        return Err(anyhow!("Use the API Key field. Base URLs cannot include credentials, a query or a fragment."));
    }
    let local = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if !(url.scheme() == "https" || (local && url.scheme() == "http")) {
        return Err(anyhow!("Remote APIs require HTTPS."));
    }
    if !local && !has_key {
        return Err(anyhow!("Enter an API key in Settings for this session."));
    }
    Ok(local)
}

/// Transcribes via any OpenAI-compatible Audio API (OpenAI, Groq, local whisper/speaches server).
/// Splits audio into 10-minute chunks (< 20 MB WAV each) to stay under the 25 MB limit.
pub fn transcribe_openai_compatible<F>(
    audio_16k: &[f32],
    profile: &ApiProfile,
    cfg: &TranscriptionConfig,
    cancel: Arc<AtomicBool>,
    on_progress: &mut F,
) -> Result<TranscriptionOutput>
where
    F: FnMut(f32, &str),
{
    let base = profile.base_url.trim().trim_end_matches('/');
    let local = validate_api_url(base, !profile.api_key.trim().is_empty())?;
    let route = if cfg.translate { "translations" } else { "transcriptions" };
    let endpoint = format!("{base}/audio/{route}");
    let mut client = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(300));
    if local {
        client = client.no_proxy();
    }
    let client = client.build()?;

    // OpenAI's gpt-*-transcribe models return plain text without times. Short uploads keep
    // that text close to when it was said.
    let model_name = profile.model.rsplit('/').next().unwrap_or("").trim();
    let text_only = model_name.starts_with("gpt-");
    // gpt-transcribe replaced `language` with a list, and refuses requests that send both.
    let language_field = if model_name.starts_with("gpt-transcribe") { "languages[]" } else { "language" };
    let speech = if text_only && cfg.use_vad {
        detect_speech_chunks(audio_16k, 28.0, 450, 250, cfg)
    } else {
        vec![SpeechChunk { start_sample: 0, end_sample: audio_16k.len() }]
    };
    let max_samples = TARGET_SAMPLE_RATE as usize * if text_only { 30 } else { 600 }; // 10 minutes ~ 19.2 MB
    let chunks: Vec<(usize, &[f32])> = speech
        .iter()
        .flat_map(|c| {
            let slices = audio_16k[c.start_sample..c.end_sample].chunks(max_samples).enumerate();
            slices.map(move |(i, slice)| (c.start_sample + i * max_samples, slice))
        })
        // The API rejects clips under 0.1 seconds.
        .filter(|(_, slice)| slice.len() >= TARGET_SAMPLE_RATE as usize / 10)
        .collect();
    let mut all_segments = Vec::new();
    let mut detected_lang = None;

    for (idx, &(start_sample, slice)) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Transcription canceled"));
        }
        let offset_secs = start_sample as f64 / TARGET_SAMPLE_RATE as f64;
        let pct = 0.05 + 0.9 * (idx as f32 / chunks.len() as f32);
        on_progress(
            pct,
            &format!("Uploading chunk {}/{} to {}...", idx + 1, chunks.len(), profile.name),
        );

        let wav_bytes = encode_wav_bytes(slice)?;
        let file_part = Part::bytes(wav_bytes)
            .file_name(format!("chunk_{idx}.wav"))
            .mime_str("audio/wav")?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", profile.model.clone())
            .text("response_format", if text_only { "json" } else { "verbose_json" });

        if !cfg.translate && cfg.language != "auto" && !cfg.language.is_empty() {
            form = form.text(language_field, cfg.language.clone());
        }
        if !cfg.initial_prompt.trim().is_empty() {
            form = form.text("prompt", cfg.initial_prompt.trim().to_string());
        }
        if cfg.word_timestamps && !text_only {
            form = form
                .text("timestamp_granularities[]", "word")
                .text("timestamp_granularities[]", "segment");
        }

        let mut req = client.post(&endpoint).multipart(form);
        if !profile.api_key.trim().is_empty() {
            req = req.bearer_auth(profile.api_key.trim());
        }

        let resp = req
            .send()
            .map_err(|_| anyhow!("API request failed"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(anyhow!("API error ({status})"));
        }

        let body = resp.text().map_err(|_| anyhow!("Failed to read API response"))?;
        let json: Value = serde_json::from_str(&body).context("Invalid JSON response from API")?;

        if detected_lang.is_none() {
            detected_lang = json
                .get("language")
                .or_else(|| json.pointer("/languages/0/code"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
        }

        let chunk_words: Vec<WordTiming> = json
            .get("words")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|w| {
                        let text = w.get("word")?.as_str()?.trim().to_string();
                        let s = offset_secs + w.get("start")?.as_f64()?;
                        let e = offset_secs + w.get("end")?.as_f64()?;
                        Some(WordTiming {
                            start: s,
                            end: e.max(s + 0.03),
                            text,
                            probability: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut whole = json.get("text").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if whole.is_empty() {
            whole = chunk_words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        }
        let listed = json.get("segments").and_then(|v| v.as_array()).map_or(&[][..], |s| s);
        let mut segments: Vec<(f64, f64, String)> = listed
            .iter()
            .filter_map(|seg| {
                let text = seg.get("text")?.as_str()?.trim();
                let start = offset_secs + seg.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let end = offset_secs + seg.get("end").and_then(|v| v.as_f64()).unwrap_or(start + 1.0);
                Some((start, end.max(start + 0.05), text.to_string()))
            })
            .collect();
        segments.retain(|(_, _, text)| !text.is_empty());
        // When a segment without text leaves something out, use the text of the whole upload.
        if segments.len() < listed.len() && letters(&whole) != letters(&segments.iter().map(|s| s.2.as_str()).collect::<String>()) {
            segments.clear();
        }
        if segments.is_empty() && !whole.is_empty() {
            segments.push((offset_secs, offset_secs + slice.len() as f64 / TARGET_SAMPLE_RATE as f64, whole));
        }
        let words = words_per_segment(chunk_words, &segments);
        all_segments.extend(segments.into_iter().zip(words).map(|((start, end, text), words)| AsrSegment {
            start,
            end,
            text,
            words,
        }));
    }

    on_progress(0.98, "Done");
    Ok(TranscriptionOutput {
        segments: all_segments,
        detected_language: detected_lang,
        model_label: format!("{} ({})", profile.name, profile.model),
        corrections: Vec::new(),
    })
}

fn letters(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Gives every word to the one segment closest to its middle. Transcript lines are built from
/// the words, so each segment's words always cover its whole text.
fn words_per_segment(words: Vec<WordTiming>, segments: &[(f64, f64, String)]) -> Vec<Vec<WordTiming>> {
    let mut grouped = vec![Vec::new(); segments.len()];
    for word in words {
        let middle = (word.start + word.end) / 2.0;
        let distance = |&(start, end, _): &(f64, f64, String)| (start - middle).max(middle - end).max(0.0);
        let nearest = (0..segments.len()).min_by(|&a, &b| distance(&segments[a]).total_cmp(&distance(&segments[b])));
        if let Some(i) = nearest {
            grouped[i].push(word);
        }
    }
    for (words, (start, end, text)) in grouped.iter_mut().zip(segments) {
        if text.split_whitespace().count() == words.len() {
            // OpenAI lists words without punctuation. Take the written form.
            for (word, written) in words.iter_mut().zip(text.split_whitespace()) {
                word.text = written.to_string();
            }
        } else if letters(text) != letters(&words.iter().map(|w| w.text.as_str()).collect::<String>()) {
            // Some servers leave out words they cannot time.
            *words = estimate_word_timings(text, *start, *end);
        }
    }
    grouped
}

fn encode_wav_bytes(samples: &[f32]) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 64));
    let spec = WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    {
        let mut writer = WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

#[test]
fn api_transport_policy() {
    assert!(validate_api_url("http://127.0.0.1:8000/v1", false).unwrap());
    assert!(validate_api_url("http://[::1]:8000/v1", false).unwrap());
    assert!(!validate_api_url("https://example.org/v1", true).unwrap());
    assert!(validate_api_url("http://localhost.example.org", true).is_err());
    assert!(validate_api_url("https://example.org/localhost", false).is_err());
    assert!(validate_api_url("https://example.org/?key=test", true).is_err());
    assert!(validate_api_url("https://user@example.org", true).is_err());
}

/// A local stand-in for the API: answers each upload with `reply(request body)` and
/// returns the transcript with the number of uploads.
#[cfg(test)]
fn transcribe_with_mock(
    model: &str,
    seconds: usize,
    reply: impl Fn(&str) -> (u16, String) + Send + 'static,
) -> (Result<TranscriptionOutput>, usize) {
    use std::io::{Read, Write};
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}/v1", server.local_addr().unwrap());
    let uploads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = uploads.clone();
    std::thread::spawn(move || {
        for stream in server.incoming() {
            let (mut stream, mut request, mut buf) = (stream.unwrap(), Vec::new(), vec![0; 1 << 16]);
            loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                request.extend_from_slice(&buf[..n]);
                let Some(head) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
                    if n == 0 { break; }
                    continue;
                };
                let headers = String::from_utf8_lossy(&request[..head]).to_ascii_lowercase();
                let length: usize = headers.split("content-length: ").nth(1).unwrap().lines().next().unwrap().parse().unwrap();
                if n == 0 || request.len() >= head + 4 + length { break; }
            }
            count.fetch_add(1, Ordering::SeqCst);
            let (status, body) = reply(&String::from_utf8_lossy(&request));
            let _ = write!(stream, "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    let profile = ApiProfile { name: "Mock".into(), base_url, api_key: String::new(), model: model.into() };
    let cfg = TranscriptionConfig {
        backend: crate::models::AsrBackend::OpenAiApi, model_id: String::new(), language: "en".into(),
        translate: false, initial_prompt: String::new(), use_vad: false, use_gpu: false, cpu_threads: 1,
        word_timestamps: true, api_profile: None, vocabulary: Default::default(),
    };
    let audio = vec![0.0; seconds * TARGET_SAMPLE_RATE as usize];
    let out = transcribe_openai_compatible(&audio, &profile, &cfg, Arc::default(), &mut |_: f32, _: &str| {});
    (out, uploads.load(Ordering::SeqCst))
}

/// Words near a segment boundary were repeated in both segments, and long ones across it
/// were dropped. OpenAI also returns the words without their punctuation.
#[test]
fn every_api_word_lands_in_one_segment() {
    let (out, _) = transcribe_with_mock("whisper-1", 4, |_| (200, serde_json::json!({
        "text": "One two. Three four.",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": " One two."},
            {"start": 1.0, "end": 3.0, "text": " Three four."},
        ],
        "words": [
            {"word": "One", "start": 0.0, "end": 0.4}, {"word": "two", "start": 0.9, "end": 1.05},
            {"word": "Three", "start": 0.8, "end": 1.6}, {"word": "four", "start": 2.0, "end": 2.5},
        ],
    }).to_string()));
    let words: Vec<Vec<String>> = out.unwrap().segments.into_iter()
        .map(|s| s.words.into_iter().map(|w| w.text).collect()).collect();
    assert_eq!(words, [["One", "two."], ["Three", "four."]]);
}

#[test]
fn api_text_without_segments_is_kept() {
    let (out, _) = transcribe_with_mock("whisper-1", 4, |_| (200, r#"{"text":"Hello there.","segments":[]}"#.into()));
    assert_eq!(out.unwrap().segments[0].text, "Hello there.");
}

/// OpenAI's gpt-*-transcribe models only return plain text and reject requests for
/// timestamps. Short uploads keep that text close to when it was said.
#[test]
fn text_only_api_models_get_a_request_they_accept() {
    let (out, uploads) = transcribe_with_mock("gpt-4o-transcribe", 61, |request| {
        if request.contains("verbose_json") || request.contains("timestamp_granularities") {
            return (400, r#"{"error":{"message":"response_format 'verbose_json' is not compatible"}}"#.into());
        }
        (200, r#"{"text":"hello there"}"#.into())
    });
    let segments = out.unwrap().segments;
    assert_eq!((segments.len(), uploads), (3, 3));
    assert!(segments.iter().all(|s| s.end - s.start <= 30.0 && s.words.len() == 2));
    assert_eq!((segments[2].start, segments[2].end), (60.0, 61.0));
}

/// `gpt-transcribe` takes a list of expected languages instead of the one `language` that
/// other models use, and reports what it heard the same way.
#[test]
fn gpt_transcribe_uses_the_languages_list() {
    let (out, _) = transcribe_with_mock("gpt-transcribe", 4, |request| {
        if request.contains("name=\"language\"") || !request.contains("name=\"languages[]\"\r\n\r\nen\r\n") {
            return (400, "{}".into());
        }
        (200, r#"{"text":"hello there","languages":[{"code":"en"}]}"#.into())
    });
    assert_eq!(out.unwrap().detected_language.as_deref(), Some("en"));
    let (out, _) = transcribe_with_mock("gpt-4o-transcribe", 4, |request| {
        let ok = request.contains("name=\"language\"\r\n\r\nen\r\n") && !request.contains("languages[]");
        (if ok { 200 } else { 400 }, r#"{"text":"hello there"}"#.into())
    });
    out.unwrap();
}

/// Transcript lines are built from the words, so words must always cover the whole text.
/// Some servers leave out times they are unsure of, segment texts, or everything but words.
#[test]
fn incomplete_api_replies_never_lose_text() {
    let word = |w: &str, start: f64| serde_json::json!({"word": w, "start": start, "end": start + 0.3});
    let untimed = serde_json::json!({"word": "b", "start": null, "end": null});
    for (reply, expected) in [
        (serde_json::json!({"text": "a b, c", "segments": [{"start": 0, "end": 3, "text": "a b, c"}],
            "words": [word("a", 0.0), untimed, word("c", 2.0)]}), "a b, c"),
        (serde_json::json!({"text": "a b", "words": [word("a", 0.0), untimed]}), "a b"),
        (serde_json::json!({"text": "alpha beta", "segments": [{"start": 0, "end": 1}, {"start": 1, "end": 2, "text": "beta"}]}), "alpha beta"),
        (serde_json::json!({"words": [word("alpha", 0.0), word("beta", 1.0)]}), "alpha beta"),
        (serde_json::json!({"text": "", "segments": [], "words": [word("alpha", 0.0)]}), "alpha"),
        (serde_json::json!({"segments": [{"start": 0, "end": 1, "text": "alpha"}, {"start": 1, "end": 2}],
            "words": [word("alpha", 0.0), word("beta", 1.2)]}), "alpha beta"),
        (serde_json::json!({"text": "alpha beta", "segments": [{"start": 0, "end": 1, "text": "alpha"}, {"start": 1, "end": 2, "text": ""}]}), "alpha beta"),
        // Same letters split differently: the real timings stay.
        (serde_json::json!({"text": "Twenty-five.", "words": [word("Twenty", 0.0), word("five", 1.0)]}), "Twenty five"),
    ] {
        let sent = reply.to_string();
        let (out, _) = transcribe_with_mock("whisper-1", 4, move |_| (200, sent.clone()));
        let words: Vec<String> = out.unwrap().segments.into_iter().flat_map(|s| s.words).map(|w| w.text).collect();
        assert_eq!(words.join(" "), expected, "{reply}");
    }
}
