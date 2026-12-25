//! Third test round.
use super::refusals::{is_refused, refused, ONE_AT_A_TIME};

/// The card ran out of memory in the first job, and in the next, without a restart, it gives
/// wrong results. That one never passes, so it has to be remembered.
#[test]
fn a_lasting_failure_after_a_passing_one_is_remembered() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("found3-model").join("encoder.onnx");
    std::fs::create_dir_all(model.parent().unwrap()).unwrap();
    std::fs::write(&model, "one").unwrap();
    refused(&model, "DirectML", "887A0005 The GPU device instance has been suspended.");
    assert!(!is_refused(&model, "DirectML"));
    refused(&model, "DirectML", "80070057 The parameter is incorrect.");
    assert!(is_refused(&model, "DirectML"), "every further job loads the model on the card again");
}

/// Seven minutes with six known sentences again and again at known times, once with the card
/// taking over from the processor and once on the processor alone.
#[test]
#[ignore = "needs Parakeet and VAD in SPEECH_MODELS_DIR, a graphics card and FOUND_TTS"]
fn the_card_hears_what_the_processor_hears_at_the_same_time() {
    use crate::engines::{transcribe_audio, TranscriptionConfig};
    let dir = std::path::PathBuf::from(std::env::var_os("FOUND_TTS").unwrap());
    let said: Vec<Vec<f32>> = (0..6).map(|k| crate::audio::decode_wav_to_16k_mono(&dir.join(format!("say{k}.wav"))).unwrap()).collect();
    let words = ["fox", "purple", "wednesday", "library", "garden", "elephants"];
    let mut audio = vec![0.0f32; 420 * 16_000];
    let times: Vec<(usize, f64)> = (0..60).map(|i| (i * 5 % 6, 1.0 + i as f64 * 6.9)).collect();
    for &(k, at) in &times {
        for (i, v) in said[k].iter().enumerate() { audio[(at * 16e3) as usize + i] += v; }
    }
    let run = |use_gpu| {
        let cfg = TranscriptionConfig {
            backend: crate::models::AsrBackend::ParakeetOnnx, model_id: "parakeet-tdt-0.6b-v2".into(), language: "en".into(), translate: false,
            initial_prompt: String::new(), use_vad: true, use_gpu, cpu_threads: 6, word_timestamps: true, api_profile: None, vocabulary: Default::default(),
        };
        let start = std::time::Instant::now();
        let stages = std::sync::Mutex::new(Vec::new());
        let out = transcribe_audio(&audio, &cfg, Default::default(), |_, s| stages.lock().unwrap().push(s.to_string())).unwrap();
        println!("gpu {use_gpu}: {:.1} s, {} segments, {}, checked {}", start.elapsed().as_secs_f64(), out.segments.len(), out.model_label,
            ["fp16", "int8"].iter().any(|k| super::refusals::is_checked(&crate::models::models_dir().join(format!("parakeet-tdt-0.6b-v2/encoder-model.{k}.onnx")), "DirectML")));
        println!("  {:?}", stages.lock().unwrap().iter().take(4).collect::<Vec<_>>());
        out.segments.into_iter().flat_map(|s| s.words).map(|w| (w.text.to_lowercase(), w.start)).collect::<Vec<_>>()
    };
    let (card, processor) = (run(true), run(false));
    for (what, heard) in [("card", &card), ("processor", &processor)] {
        let missing: Vec<_> = times.iter().filter(|(k, at)| {
            let end = at + said[*k].len() as f64 / 16e3;
            !heard.iter().any(|(w, t)| w.contains(words[*k]) && *t > at - 0.3 && *t < end + 0.3)
        }).collect();
        println!("{what}: {} words, missing {missing:?}", heard.len());
        assert!(missing.is_empty(), "{what}: {missing:?}");
    }
    let text = |h: &[(String, f64)]| h.iter().map(|w| w.0.clone()).collect::<Vec<_>>();
    let differ = text(&card).iter().zip(text(&processor)).filter(|(a, b)| *a != b).count();
    println!("{differ} words differ");
    assert!(differ * 50 < card.len().max(1), "{differ} of {}", card.len());
}

static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

struct Listener;

impl tracing::Subscriber for Listener {
    fn enabled(&self, m: &tracing::Metadata<'_>) -> bool { m.target().starts_with("speech_core") }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id { tracing::span::Id::from_u64(1) }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Text(String);
        impl tracing::field::Visit for Text {
            fn record_debug(&mut self, _: &tracing::field::Field, value: &dyn std::fmt::Debug) { self.0 += &format!("{value:?} "); }
        }
        let mut text = Text(String::new());
        event.record(&mut text);
        SAID.lock().unwrap().push(text.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Fifteen minutes, so that the card is ready in time and does most of it. Every sentence is
/// there once, at its time, whoever recognized it.
#[test]
#[ignore = "needs Parakeet and VAD in SPEECH_MODELS_DIR, a graphics card and FOUND_TTS"]
fn nothing_is_lost_or_doubled_when_the_card_takes_over() {
    use crate::engines::{transcribe_audio, TranscriptionConfig};
    tracing::subscriber::set_global_default(Listener).unwrap();
    let dir = std::path::PathBuf::from(std::env::var_os("FOUND_TTS").unwrap());
    let said: Vec<Vec<f32>> = (0..6).map(|k| crate::audio::decode_wav_to_16k_mono(&dir.join(format!("say{k}.wav"))).unwrap()).collect();
    let words = ["fox", "purple", "wednesday", "library", "garden", "elephants"];
    let mut audio = vec![0.0f32; 900 * 16_000];
    let times: Vec<(usize, f64)> = (0..129).map(|i| (i * 5 % 6, 1.0 + i as f64 * 6.9)).collect();
    for &(k, at) in &times {
        for (i, v) in said[k].iter().enumerate() { audio[(at * 16e3) as usize + i] += v; }
    }
    let mut wrong = Vec::new();
    for round in 0..2 {
        let cfg = TranscriptionConfig {
            backend: crate::models::AsrBackend::ParakeetOnnx, model_id: "parakeet-tdt-0.6b-v2".into(), language: "en".into(), translate: false,
            initial_prompt: String::new(), use_vad: true, use_gpu: true, cpu_threads: 6, word_timestamps: true, api_profile: None, vocabulary: Default::default(),
        };
        let start = std::time::Instant::now();
        let out = transcribe_audio(&audio, &cfg, Default::default(), |_, _| {}).unwrap();
        println!("round {round}: {:.1} s, {:?}", start.elapsed().as_secs_f64(), std::mem::take(&mut *SAID.lock().unwrap()));
        let heard: Vec<_> = out.segments.into_iter().flat_map(|s| s.words).map(|w| (w.text.to_lowercase(), w.start)).collect();
        for (k, at) in &times {
            let end = at + said[*k].len() as f64 / 16e3;
            let n = heard.iter().filter(|(w, t)| w.contains(words[*k]) && *t > at - 0.3 && *t < end + 0.3).count();
            if n != 1 { wrong.push(format!("round {round}: {} at {at:.1} heard {n} times", words[*k])); }
        }
        if heard.windows(2).any(|w| w[0].1 > w[1].1) { wrong.push(format!("round {round}: words are not in order")); }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
