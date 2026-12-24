use crate::audio::{vad::{detect_speech_chunks, SpeechChunk}, TARGET_SAMPLE_RATE};
use crate::engines::whisper::estimate_word_timings;
use crate::engines::{AsrSegment, TranscriptionConfig, TranscriptionOutput};
use crate::types::{after_space, is_spaceless, join_words, split_words, WordTiming};
use crate::types::ApiProfile;
use crate::errors::{count, hosts_only, one_line, shorten};
use crate::http::{self, Kind};
use anyhow::{anyhow, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::blocking::multipart::{Form, Part};
use reqwest::blocking::RequestBuilder;
use reqwest::header::{HeaderMap, CONTENT_TYPE, RETRY_AFTER};
use serde_json::Value;
use std::io::{Cursor, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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

/// The key without the spaces and line breaks that copying adds at its ends.
fn valid_key(key: &str) -> Result<&str> {
    let key = key.trim();
    if !key.chars().all(|c| c.is_ascii_graphic()) {
        return Err(anyhow!("The API key has a space, a line break or another character that keys can't have. Copy it again."));
    }
    Ok(key)
}

fn canceled() -> anyhow::Error {
    anyhow!("Transcription canceled")
}

/// How often one part is sent before giving up on a busy server or a bad connection.
const ATTEMPTS: u32 = 4;
/// A server that wants a longer break than this ends the job. The finished parts are kept.
const LONGEST_WAIT: Duration = Duration::from_secs(60);

/// Uploads one part and returns the server's answer. `connected` says that an earlier part got through,
/// so a lost connection is worth waiting for.
fn ask(request: impl Fn() -> Result<RequestBuilder>, key: &str, connected: bool, cancel: &AtomicBool) -> Result<Value> {
    let mut attempt = 1;
    loop {
        let backoff = Duration::from_secs(1 << attempt); // 2, 4, 8 seconds
        let (problem, wait) = match http::send(request()?, cancel) {
            Ok(mut reply) if reply.status.is_success() => match reply.text(cancel, 64 << 20) {
                Ok(body) => return transcript(&body, key),
                Err(problem) => (problem, backoff),
            },
            Ok(mut reply) => {
                let mut problem = reply.refusal();
                let wait = retry_after(&reply.headers).unwrap_or(backoff);
                let reason = reply.text(cancel, 64 << 10).map(|body| api_reason(&body, key)).unwrap_or_default();
                // Used up credit answers 429 too, but waiting doesn't help.
                if reason.code == "insufficient_quota" {
                    problem.kind = Kind::Lasting;
                }
                if !reason.text.is_empty() {
                    problem.text = format!("The API answered: {}", reason.text);
                }
                (problem, wait)
            }
            Err(problem) => (problem, backoff),
        };
        let passing = problem.kind == Kind::Passing || (problem.kind == Kind::Unreachable && connected);
        if !passing || attempt == ATTEMPTS {
            return Err(problem.into());
        }
        if wait > LONGEST_WAIT {
            return Err(anyhow!("{}. Try again in {}", problem.text.trim_end_matches('.'), count(wait.as_secs().div_ceil(60), "minute")));
        }
        http::pause(wait, cancel);
        attempt += 1;
    }
}

/// The answer, if it is a transcript. Some servers, and gateways in front of them, answer 200 and
/// put the problem into the body.
fn transcript(body: &str, key: &str) -> Result<Value> {
    if body.trim().is_empty() {
        return Err(anyhow!("The API sent an empty answer. Check the base URL and the model"));
    }
    let json: Value = serde_json::from_str(body).map_err(|_| anyhow!("The API's answer could not be read. Check the base URL"))?;
    let failed = json.get("error").is_some_and(|e| !e.is_null() && *e != Value::Bool(false) && e.as_str() != Some(""));
    // Some servers only send the text in pieces.
    let pieces = |list, text| json.get(list).and_then(Value::as_array).is_some_and(|l| l.iter().any(|piece| piece.get(text).is_some_and(Value::is_string)));
    if !failed && (json.get("text").is_some_and(Value::is_string) || pieces("segments", "text") || pieces("words", "word")) {
        return Ok(json);
    }
    let reason = api_reason(body, key).text;
    Err(if !reason.is_empty() {
        anyhow!("The API answered: {reason}")
    } else if failed {
        anyhow!("The API reported a problem without saying which. Try again later")
    } else {
        anyhow!("The API answered without a transcript. Check the base URL and the model")
    })
}

/// `Retry-After` in seconds or as a date.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let value = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(seconds) = value.parse::<f64>() {
        return Duration::try_from_secs_f64(seconds).ok();
    }
    let at = chrono::DateTime::parse_from_rfc2822(value).ok()?;
    Some((at.to_utc() - chrono::Utc::now()).to_std().unwrap_or_default())
}

#[derive(Default)]
struct Reason {
    text: String,
    code: String,
}

/// The server's own explanation as short plain text. Servers put it in different places. Pages in
/// HTML, as proxies send, say nothing useful.
fn api_reason(body: &str, key: &str) -> Reason {
    let json = serde_json::from_str::<Value>(body).ok();
    let find = |path: &str| json.as_ref()?.pointer(path)?.as_str().map(str::to_string);
    let text = ["/error/message", "/error", "/message", "/detail", "/detail/0/msg"].into_iter().find_map(find);
    let text = text.or_else(|| (json.is_none() && !body.trim_start().starts_with('<')).then(|| body.to_string()));
    let mut text = one_line(&text.unwrap_or_default());
    // Some servers repeat the key they refuse.
    if !key.is_empty() {
        text = text.replace(key, "[key]");
    }
    Reason { text: shorten(&hosts_only(&text), 200), code: find("/error/code").unwrap_or_default() }
}

/// Answers that were paid for, so trying a failed job again only sends the parts that are missing.
/// They live in memory until the job is complete or the app ends.
struct FinishedParts;

type PartId = [u8; 32];

static FINISHED: Mutex<Vec<(PartId, Value)>> = Mutex::new(Vec::new());

/// Call when a job is complete, with all its tracks. Transcribing the same audio again then asks the
/// server again.
pub fn forget_finished_parts() {
    finished().clear();
}

fn finished() -> std::sync::MutexGuard<'static, Vec<(PartId, Value)>> {
    FINISHED.lock().unwrap_or_else(|e| e.into_inner())
}

impl FinishedParts {
    /// The same audio at the same place, sent with the same settings to the same address.
    fn id(place: usize, endpoint: &str, fields: &[(&str, String)], wav: &[u8]) -> PartId {
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
        for text in [endpoint].into_iter().chain(fields.iter().flat_map(|(name, value)| [*name, value.as_str()])) {
            hash.update(&(text.len() as u64).to_le_bytes());
            hash.update(text.as_bytes());
        }
        hash.update(&(place as u64).to_le_bytes());
        hash.update(wav);
        hash.finish().as_ref().try_into().expect("SHA-256 has 32 bytes")
    }

    fn find(id: &PartId) -> Option<Value> {
        finished().iter().find(|(known, _)| known == id).map(|(_, json)| json.clone())
    }

    fn keep(id: PartId, json: &Value) {
        let mut finished = finished();
        if !finished.iter().any(|(known, _)| *known == id) {
            // Jobs that are never tried again must not pile up.
            if finished.len() >= 500 {
                finished.remove(0);
            }
            finished.push((id, json.clone()));
        }
    }
}

/// Splits audio into parts of at most `max` samples. Each cut is at the quietest moment of
/// the last seconds of a part, so it doesn't go through a word.
fn quiet_parts(audio: &[f32], max: usize) -> Vec<std::ops::Range<usize>> {
    let half = TARGET_SAMPLE_RATE as usize / 10;
    let search = (TARGET_SAMPLE_RATE as usize * 10).min(max / 3);
    let (mut parts, mut from) = (Vec::new(), 0);
    while audio.len() - from > max {
        let last = from + max;
        let loudness = |at: usize| audio[at - half..(at + half).min(audio.len())].iter().map(|s| s * s).sum::<f32>();
        // Of equally quiet moments the latest is used.
        let cut = (last - search..=last).rev().step_by(half / 2).min_by(|&a, &b| loudness(a).total_cmp(&loudness(b))).unwrap_or(last);
        parts.push(from..cut);
        from = cut;
    }
    parts.push(from..audio.len());
    parts
}

#[test]
fn long_uploads_are_not_cut_inside_a_word() {
    let rate = TARGET_SAMPLE_RATE as usize;
    let mut audio: Vec<f32> = (0..95 * rate).map(|i| (i as f32 * 0.2).sin() * 0.3).collect();
    // Short pauses at 26.0 s and 52.5 s, near the end of each part.
    for at in [26.0, 52.5] {
        let at = (at * rate as f64) as usize;
        audio[at - rate / 5..at + rate / 5].fill(0.001);
    }
    let parts = quiet_parts(&audio, 30 * rate);
    assert!((parts[0].end as f64 / rate as f64 - 26.0).abs() < 0.15, "{parts:?}");
    assert!((parts[1].end as f64 / rate as f64 - 52.5).abs() < 0.15, "{parts:?}");
    assert!(parts.iter().all(|p| p.len() <= 30 * rate));
    assert!(parts.windows(2).all(|p| p[0].end == p[1].start) && parts.last().unwrap().end == audio.len());
}

/// Transcribes via any OpenAI-compatible Audio API (OpenAI, Groq, local whisper/speaches server).
/// Splits audio into chunks of up to 10 minutes (< 20 MB WAV each) to stay under the 25 MB limit.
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
    let key = valid_key(&profile.api_key)?;
    let mut client = crate::http::client_builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(300));
    if local {
        client = client.no_proxy();
    }
    let client = client.build()?;

    // OpenAI's gpt-*-transcribe models return plain text without times. Short uploads keep
    // that text close to when it was said.
    let model = profile.model.trim();
    let model_name = model.rsplit('/').next().unwrap_or("");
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
            let audio = &audio_16k[c.start_sample..c.end_sample];
            quiet_parts(audio, max_samples).into_iter().map(move |part| (c.start_sample + part.start, &audio[part]))
        })
        // The API rejects clips under 0.1 seconds.
        .filter(|(_, slice)| slice.len() >= TARGET_SAMPLE_RATE as usize / 10)
        .collect();
    let mut all_segments = Vec::new();
    let mut detected_lang = None;

    for (idx, &(start_sample, slice)) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(canceled());
        }
        let offset_secs = start_sample as f64 / TARGET_SAMPLE_RATE as f64;
        let pct = 0.05 + 0.9 * (idx as f32 / chunks.len() as f32);
        on_progress(
            pct,
            &format!("Uploading chunk {}/{} to {}...", idx + 1, chunks.len(), profile.name),
        );

        let wav_bytes = encode_wav_bytes(slice)?;
        let mut fields = vec![
            ("model", model.to_string()),
            ("response_format", if text_only { "json" } else { "verbose_json" }.to_string()),
        ];
        if !cfg.translate && cfg.language != "auto" && !cfg.language.is_empty() {
            fields.push((language_field, cfg.language.clone()));
        }
        if !cfg.initial_prompt.trim().is_empty() {
            fields.push(("prompt", cfg.initial_prompt.trim().to_string()));
        }
        if cfg.word_timestamps && !text_only {
            fields.push(("timestamp_granularities[]", "word".into()));
            fields.push(("timestamp_granularities[]", "segment".into()));
        }

        let id = FinishedParts::id(start_sample, &endpoint, &fields, &wav_bytes);
        let json = match FinishedParts::find(&id) {
            Some(json) => json,
            None => {
                let request = || -> Result<RequestBuilder> {
                    let file = Part::bytes(wav_bytes.clone()).file_name(format!("chunk_{idx}.wav")).mime_str("audio/wav")?;
                    let form = fields.iter().fold(Form::new().part("file", file), |form, (name, value)| form.text(*name, value.clone()));
                    // In one piece: reqwest reports a failed streamed body without the cause.
                    let kind = format!("multipart/form-data; boundary={}", form.boundary());
                    let mut body = Vec::with_capacity(wav_bytes.len() + 4096);
                    form.into_reader().read_to_end(&mut body)?;
                    let request = client.post(&endpoint).header(CONTENT_TYPE, kind).body(body);
                    Ok(if key.is_empty() { request } else { request.bearer_auth(key) })
                };
                ask(request, key, idx > 0, &cancel).map_err(|e| if cancel.load(Ordering::Relaxed) { canceled() } else { e })?
            }
        };
        FinishedParts::keep(id, &json);

        if detected_lang.is_none() {
            detected_lang = json
                .get("language")
                .or_else(|| json.pointer("/languages/0/code"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
        }

        // Some servers send times outside the audio they got. A clip can be so short that rounding
        // puts the shortest length past its end.
        let offset_end = offset_secs + slice.len() as f64 / TARGET_SAMPLE_RATE as f64;
        let inside = |start: f64, end: f64, shortest: f64| {
            let start = (offset_secs + start).clamp(offset_secs, (offset_end - shortest).max(offset_secs));
            (start, (offset_secs + end).clamp((start + shortest).min(offset_end), offset_end))
        };
        let chunk_words: Vec<WordTiming> = json
            .get("words")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|w| {
                        let text = w.get("word")?.as_str()?.trim().to_string();
                        let (start, end) = inside(w.get("start")?.as_f64()?, w.get("end")?.as_f64()?, 0.03);
                        Some(WordTiming { start, end, text, probability: None })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut whole = json.get("text").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if whole.is_empty() {
            whole = join_words(&chunk_words);
        }
        let listed = json.get("segments").and_then(|v| v.as_array()).map_or(&[][..], |s| s);
        let mut segments: Vec<(f64, f64, String)> = listed
            .iter()
            .filter_map(|seg| {
                let text = seg.get("text")?.as_str()?.trim();
                let start = seg.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let end = seg.get("end").and_then(|v| v.as_f64()).unwrap_or(start + 1.0);
                let (start, end) = inside(start, end, 0.05);
                Some((start, end, text.to_string()))
            })
            .collect();
        segments.retain(|(_, _, text)| !text.is_empty());
        // When a segment without text leaves something out, use the text of the whole upload.
        if segments.len() < listed.len() && letters(&whole) != letters(&segments.iter().map(|s| s.2.as_str()).collect::<String>()) {
            segments.clear();
        }
        if segments.is_empty() && !whole.is_empty() {
            segments.push((offset_secs, offset_end, whole));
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
        model_label: format!("{} ({model})", profile.name),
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
        if text.contains(is_spaceless) && letters(text) == letters(&words.iter().map(|w| w.text.as_str()).collect::<String>()) {
            take_written_form(words, text);
        } else {
            *words = time_written_words(words, text, *start, *end);
        }
    }
    grouped
}

/// The words of the text with the times of the words the server heard. Servers list words
/// without punctuation, split some in two or join them, and leave out words they cannot time.
fn time_written_words(heard: &[WordTiming], text: &str, start: f64, end: f64) -> Vec<WordTiming> {
    let heard: Vec<(String, &WordTiming)> = heard.iter().map(|w| (letters(&w.text), w)).filter(|(l, _)| !l.is_empty()).collect();
    let written = split_words(text);
    // A dash or a note on its own has no letters to find it by.
    let spelled: Vec<(usize, String)> = written.iter().map(|w| letters(w)).enumerate().filter(|(_, l)| !l.is_empty()).collect();
    if heard.is_empty() || spelled.is_empty() {
        return estimate_word_timings(text, start, end);
    }
    let names = |list: &[(usize, String)]| list.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>();
    let pairs = same_words(&names(&spelled), &heard.iter().map(|(l, _)| l.clone()).collect::<Vec<_>>());

    // Between two words found in both, the rest is matched by its letters.
    let mut spots: Vec<Option<(f64, f64)>> = vec![None; written.len()];
    let (mut w, mut h) = (0usize, 0usize);
    for (next_w, next_h) in pairs.into_iter().chain([(spelled.len(), heard.len())]) {
        let sizes: Vec<usize> = spelled[w..next_w].iter().map(|(_, l)| l.chars().count()).collect();
        let before = h.checked_sub(1).map(|h| heard[h].1.end);
        let after = heard.get(next_h).map(|(_, word)| word.start);
        let times = if h < next_h { share_times(&sizes, &heard[h..next_h]) } else { fill_gap(&sizes, before, after, (start, end)) };
        for ((at, _), time) in spelled[w..next_w].iter().zip(times) {
            spots[*at] = Some(time);
        }
        if let (Some((at, _)), Some((_, word))) = (spelled.get(next_w), heard.get(next_h)) {
            spots[*at] = Some((word.start, word.end));
        }
        (w, h) = (next_w + 1, next_h + 1);
    }

    let mut last = spots.iter().flatten().next().map_or(start, |spot| spot.0);
    (0..written.len()).zip(&written).map(|(i, text)| {
        let (from, to) = spots[i].unwrap_or_else(|| {
            let next = spots[i..].iter().flatten().next().map_or(last, |spot| spot.0);
            (last.min(next), last.min(next))
        });
        last = to;
        WordTiming { start: from, end: to.max(from + 0.03), text: text.clone(), probability: None }
    }).collect()
}

/// The longest list of words that both have in the same order, as pairs of positions.
fn same_words(a: &[String], b: &[String]) -> Vec<(usize, usize)> {
    let front = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    let (a_rest, b_rest) = (&a[front..], &b[front..]);
    let back = a_rest.iter().rev().zip(b_rest.iter().rev()).take_while(|(a, b)| a == b).count();
    let (a_mid, b_mid) = (&a_rest[..a_rest.len() - back], &b_rest[..b_rest.len() - back]);
    let mut pairs: Vec<_> = (0..front).map(|i| (i, i)).collect();
    // The table would get too big for texts that long with nothing in common.
    let width = b_mid.len() + 1;
    if (a_mid.len() + 1).saturating_mul(width) <= 4 << 20 {
        let mut longest = vec![0u32; (a_mid.len() + 1) * width];
        for i in (0..a_mid.len()).rev() {
            for j in (0..b_mid.len()).rev() {
                longest[i * width + j] = if a_mid[i] == b_mid[j] {
                    longest[(i + 1) * width + j + 1] + 1
                } else {
                    longest[(i + 1) * width + j].max(longest[i * width + j + 1])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < a_mid.len() && j < b_mid.len() {
            if a_mid[i] == b_mid[j] {
                pairs.push((front + i, front + j));
                (i, j) = (i + 1, j + 1);
            } else if longest[(i + 1) * width + j] >= longest[i * width + j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    pairs.extend((0..back).rev().map(|i| (a.len() - 1 - i, b.len() - 1 - i)));
    pairs
}

/// Spreads words of so many letters over the heard words, by their letters: "twenty-five" gets
/// the time of "twenty" and "five".
fn share_times(sizes: &[usize], heard: &[(String, &WordTiming)]) -> Vec<(f64, f64)> {
    if sizes.len() == heard.len() {
        return heard.iter().map(|(_, word)| (word.start, word.end)).collect();
    }
    let total: usize = sizes.iter().sum();
    let heard_sizes: Vec<usize> = heard.iter().map(|(l, _)| l.chars().count()).collect();
    let heard_total: usize = heard_sizes.iter().sum();
    // Both counted in units that fit into the other without a rest.
    let time_at = |letter: usize, starts: bool| {
        let (mut at, mut i) = (letter * heard_total, 0);
        while i + 1 < heard.len() && (at > heard_sizes[i] * total || (starts && at == heard_sizes[i] * total)) {
            at -= heard_sizes[i] * total;
            i += 1;
        }
        let (word, size) = (heard[i].1, heard_sizes[i] * total);
        if at == size { word.end } else { word.start + (word.end - word.start) * at as f64 / size as f64 }
    };
    let mut done = 0;
    sizes.iter().map(|size| {
        let from = done;
        done += size;
        (time_at(from, true), time_at(done, false))
    }).collect()
}

/// Puts words that nobody timed between their neighbors, at the pace of quick speech.
fn fill_gap(sizes: &[usize], before: Option<f64>, after: Option<f64>, (start, end): (f64, f64)) -> Vec<(f64, f64)> {
    let total: usize = sizes.iter().sum();
    let to = after.unwrap_or(end.max(before.unwrap_or(start)));
    let from = before.unwrap_or(start).min(to);
    let length = (to - from).min(total as f64 * 0.1);
    let from = if before.is_none() { to - length } else { from };
    let mut done = 0;
    sizes.iter().map(|size| {
        let at = |letters: usize| from + length * letters as f64 / total as f64;
        let first = at(done);
        done += size;
        (first, at(done))
    }).collect()
}

/// Gives each word its part of the text, with the punctuation after it. For scripts without
/// spaces, where the words can't be told apart in the text itself.
fn take_written_form(words: &mut [WordTiming], text: &str) {
    let mut rest = text;
    let mut before = String::new();
    let last = words.len().saturating_sub(1);
    for (i, word) in words.iter_mut().enumerate() {
        let mut letters = word.text.chars().filter(|c| c.is_alphanumeric()).count();
        let end = rest.char_indices().find(|(_, c)| {
            let done = letters == 0 && (c.is_alphanumeric() || c.is_whitespace());
            letters -= usize::from(!done && c.is_alphanumeric());
            done
        });
        let (part, after) = rest.split_at(if i == last { rest.len() } else { end.map_or(rest.len(), |(at, _)| at) });
        word.text = if part.starts_with(char::is_whitespace) { after_space(&before, part.trim()) } else { part.trim().into() };
        if !part.trim().is_empty() {
            before = part.trim().into();
        }
        rest = after;
    }
    // Same letters written another way can leave the last words without any.
    debug_assert!(rest.is_empty());
}

#[test]
fn japanese_api_words_keep_their_times_and_punctuation() {
    let at = |t: f64, s: &str| WordTiming { start: t, end: t + 1.0, text: s.into(), probability: None };
    let words = vec![at(0.0, "こんにちは"), at(1.0, "元気"), at(2.0, "です"), at(3.0, "か")];
    let text = "こんにちは。 「元気」ですか？";
    let words = words_per_segment(words, &[(0.0, 4.0, text.into())]).remove(0);
    assert_eq!(join_words(&words), text);
    assert_eq!(words.iter().map(|w| w.start).collect::<Vec<_>>(), [0.0, 1.0, 2.0, 3.0]);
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
    use std::io::Write;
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
        // Same letters split differently: the written form stays.
        (serde_json::json!({"text": "Twenty-five.", "words": [word("Twenty", 0.0), word("five", 1.0)]}), "Twenty-five."),
    ] {
        let sent = reply.to_string();
        let (out, _) = transcribe_with_mock("whisper-1", 4, move |_| (200, sent.clone()));
        let words: Vec<String> = out.unwrap().segments.into_iter().flat_map(|s| s.words).map(|w| w.text).collect();
        assert_eq!(words.join(" "), expected, "{reply}");
    }
}

#[cfg(test)]
#[path = "cloud_api_tests.rs"]
mod cloud_api_tests;
