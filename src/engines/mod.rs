pub mod cloud_api;
pub mod onnx_asr;
pub mod whisper;

use crate::models::{find_spec, is_model_installed, list_custom_ggml_models, model_dir_for, model_primary_path, AsrBackend};
use crate::types::WordTiming;
use crate::types::ApiProfile;
use crate::wordpacks::{Correction, Vocabulary};
use anyhow::{anyhow, Result};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct AsrSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<WordTiming>,
}

#[derive(Debug, Clone)]
pub struct TranscriptionOutput {
    pub segments: Vec<AsrSegment>,
    pub detected_language: Option<String>,
    pub model_label: String,
    /// What the word packs replaced. Filled in by `transcribe_audio`.
    pub corrections: Vec<Correction>,
}

#[derive(Debug, Clone)]
pub struct TranscriptionConfig {
    pub backend: AsrBackend,
    pub model_id: String,
    pub language: String,
    pub translate: bool,
    pub initial_prompt: String,
    pub use_vad: bool,
    pub use_gpu: bool,
    pub cpu_threads: usize,
    pub word_timestamps: bool,
    pub api_profile: Option<ApiProfile>,
    /// Names and terms to fix in the recognized text.
    pub vocabulary: Arc<Vocabulary>,
}

pub const LANGUAGES: &[(&str, &str)] = &[
    ("auto", "Auto-Detect"),
    ("en", "English"),
    ("de", "German"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("ru", "Russian"),
    ("uk", "Ukrainian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("tr", "Turkish"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("no", "Norwegian"),
    ("fi", "Finnish"),
    ("cs", "Czech"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("el", "Greek"),
    ("he", "Hebrew"),
    ("vi", "Vietnamese"),
    ("th", "Thai"),
    ("id", "Indonesian"),
];

pub fn language_label(code: &str) -> &'static str {
    LANGUAGES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, l)| *l)
        .unwrap_or("Auto-Detect")
}

pub use onnx_asr::parakeet_on_card::{track_is_recognized, Ready};

/// Starts to get the model ready on the graphics card, where that takes a while. Call it before
/// reading the audio of that many tracks, and keep what it returns until they are done: they
/// share the model. [`crate::pipeline::process_track`] says when it is done with one. Call
/// [`track_is_recognized`] for a track that turns out to be empty.
/// Whatever goes wrong here shows, or gets around, in [`transcribe_audio`].
pub fn prepare(cfg: &TranscriptionConfig, tracks: usize) -> Option<Ready> {
    if cfg.backend != AsrBackend::ParakeetOnnx {
        return None;
    }
    let spec = find_spec(&cfg.model_id).filter(is_model_installed)?;
    onnx_asr::parakeet_on_card::prepare(&model_dir_for(&spec), cfg, tracks)
}

pub fn transcribe_audio<F>(
    audio_16k: &[f32],
    cfg: &TranscriptionConfig,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<TranscriptionOutput>
where
    F: FnMut(f32, &str) + Send,
{
    let mut out = recognize(audio_16k, cfg, cancel, on_progress)?;
    out.corrections = cfg.vocabulary.correct(&mut out.segments);
    Ok(out)
}

fn recognize<F>(
    audio_16k: &[f32],
    cfg: &TranscriptionConfig,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<TranscriptionOutput>
where
    F: FnMut(f32, &str) + Send,
{
    match cfg.backend {
        AsrBackend::WhisperCpp => {
            let model_path = resolve_whisper_model_path(&cfg.model_id)?;
            whisper::transcribe_whisper(audio_16k, &model_path, cfg, cancel, &mut on_progress)
        }
        AsrBackend::MoonshineOnnx => {
            let spec = find_spec(&cfg.model_id)
                .ok_or_else(|| anyhow!("Unknown Moonshine model '{}'", cfg.model_id))?;
            if !is_model_installed(&spec) {
                return Err(anyhow!(
                    "Model '{}' is not downloaded yet. {}.",
                    spec.name,
                    crate::models::install_hint(spec.name)
                ));
            }
            let dir = model_dir_for(&spec);
            onnx_asr::transcribe_moonshine(audio_16k, &dir, spec.name, cfg, cancel, &mut on_progress)
        }
        AsrBackend::ParakeetOnnx => {
            let spec = find_spec(&cfg.model_id)
                .ok_or_else(|| anyhow!("Unknown Parakeet model '{}'", cfg.model_id))?;
            if !is_model_installed(&spec) {
                return Err(anyhow!(
                    "Model '{}' is not downloaded yet. {}.",
                    spec.name,
                    crate::models::install_hint(spec.name)
                ));
            }
            let dir = model_dir_for(&spec);
            onnx_asr::transcribe_parakeet(audio_16k, &dir, spec.name, cfg, cancel, &mut on_progress)
        }
        AsrBackend::OpenAiApi => {
            let profile = cfg
                .api_profile
                .as_ref()
                .ok_or_else(|| anyhow!("No API profile is chosen. Choose one in Settings"))?;
            cloud_api::transcribe_openai_compatible(audio_16k, profile, cfg, cancel, &mut on_progress)
        }
    }
}

fn resolve_whisper_model_path(model_id: &str) -> Result<PathBuf> {
    if let Some(spec) = find_spec(model_id) {
        if is_model_installed(&spec) {
            return Ok(model_primary_path(&spec));
        }
        return Err(anyhow!(
            "Model '{}' is not downloaded yet. {}.",
            spec.name,
            crate::models::install_hint(spec.name)
        ));
    }
    if let Some(custom_name) = model_id.strip_prefix("custom:") {
        for (name, path) in list_custom_ggml_models() {
            if name == custom_name {
                return Ok(path);
            }
        }
    }
    let direct = PathBuf::from(model_id);
    if direct.exists() {
        return Ok(direct);
    }
    Err(anyhow!("Whisper model '{}' not found", model_id))
}

#[cfg(test)]
mod measure_tests;
