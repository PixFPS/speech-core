//! What each model needs and finds with GPU Acceleration on, off, and on a PC without a GPU.
use super::*;
use crate::diarize::diarize_audio;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// MEASURE_MODEL is the folder of a Parakeet or Moonshine model, the file of a Whisper model
/// or `voices`. MEASURE_WAV is what to listen to. MEASURE_GPU is `on`, `off` or `none`.
/// MEASURE_ROUNDS does it again in the same process, as the next job of a running app.
/// MEASURE_READY gets the card ready first: with `job` that time counts, otherwise it does not.
#[test]
#[ignore = "measures: MEASURE_MODEL, MEASURE_WAV, MEASURE_GPU and SPEECH_MODELS_DIR"]
fn time_and_findings_of_a_model() {
    let path = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
    let (model, gpu) = (path("MEASURE_MODEL"), path("MEASURE_GPU"));
    // With MEASURE_PACK, on CUDA with the NVIDIA pack in the model folder.
    if std::env::var_os("MEASURE_PACK").is_some() {
        assert!(crate::models::gpu_pack::detect_nvidia_gpu().is_some_and(|g| g.supported()));
        crate::models::gpu_pack::activate().unwrap();
        assert!(crate::models::gpu_pack::is_active());
    }
    crate::compute::NO_GPU.store(gpu == Path::new("none"), Ordering::Relaxed);
    let audio = crate::audio::decode_wav_to_16k_mono(&path("MEASURE_WAV")).unwrap();
    let cfg = TranscriptionConfig {
        backend: AsrBackend::ParakeetOnnx, model_id: "parakeet-tdt-0.6b-v2".into(), language: "auto".into(), translate: false, initial_prompt: String::new(),
        use_vad: true, use_gpu: gpu != Path::new("off"), cpu_threads: crate::compute::default_threads(), word_timestamps: true, api_profile: None,
        vocabulary: Default::default(),
    };
    let rounds: usize = std::env::var("MEASURE_ROUNDS").map_or(1, |n| n.parse().unwrap());
    for round in 1..=rounds {
        // As the app does it, except that no audio has to be read meanwhile.
        let (began, ahead) = (Instant::now(), std::env::var_os("MEASURE_READY"));
        let _ready = ahead.as_ref().and_then(|_| prepare(&cfg, 1));
        let whole_job = ahead.is_some_and(|how| how == "job");
        if _ready.is_some() && !whole_job {
            std::thread::sleep(std::time::Duration::from_secs(4));
        }
        let (started, stop) = (if whole_job { began } else { Instant::now() }, Arc::new(AtomicBool::new(false)));
        let said = |out: TranscriptionOutput| {
            // With MEASURE_TIMES, when each word was heard.
            if std::env::var_os("MEASURE_TIMES").is_some() {
                println!("TIMES {}", out.segments.iter().flat_map(|s| &s.words).map(|w| format!("{:.2} {}", w.start, w.text)).collect::<Vec<_>>().join("|"));
            }
            out.segments.iter().map(|s| s.text.trim()).collect::<Vec<_>>().join(" ")
        };
        let found = if model == Path::new("voices") {
            let mut found = Vec::new();
            for count in [0, 2] {
                let at = Instant::now();
                let (spans, _) = diarize_audio(&audio, count, cfg.cpu_threads, cfg.use_gpu, stop.clone(), |_, _| {}).unwrap();
                found.push(format!("{count}: {:?}", spans.iter().map(|s| (s.speaker, (s.start * 10.0).round() / 10.0, (s.end * 10.0).round() / 10.0)).collect::<Vec<_>>()));
                let voices = at.elapsed().as_secs_f64();
                let repairs = crate::separation::refine(&audio, &spans, &cfg, stop.clone(), |_, _| {}).unwrap();
                println!("{count}: voices {voices:.1} s, {} overlaps {:.1} s", repairs.len(), at.elapsed().as_secs_f64() - voices);
                found.push(serde_json::to_string(&repairs).unwrap());
            }
            found.join("\n")
        } else if model.is_file() {
            said(whisper::transcribe_whisper(&audio, &model, &cfg, stop, &mut |_, _| {}).unwrap())
        } else if model.join("vocab.txt").is_file() {
            said(onnx_asr::transcribe_parakeet(&audio, &model, "model", &cfg, stop, &mut |_, _| {}).unwrap())
        } else {
            said(onnx_asr::transcribe_moonshine(&audio, &model, "model", &cfg, stop, &mut |_, _| {}).unwrap())
        };
        let mut used = crate::compute::backends_used();
        used.sort();
        used.dedup();
        println!("round {round}: {:.3} s for {:.1} s of audio, gpu {gpu:?}, {used:?}", started.elapsed().as_secs_f64(), audio.len() as f64 / 16e3);
        println!("FOUND {found}");
    }
}
