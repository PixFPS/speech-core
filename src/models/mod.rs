pub mod download;
pub mod gpu_pack;
pub(crate) mod part_file;
pub use gpu_pack::NVIDIA_PACK_ID;

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub fn create_ort_session(path: &Path, threads: usize, gpu: bool) -> anyhow::Result<crate::compute::Session> {
    crate::compute::Session::new(path, threads, gpu)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelCategory {
    WhisperGgml,
    OnnxAsr,
    Diarization,
    Vad,
    MediaTools,
    GpuAcceleration,
}

impl ModelCategory {
    pub fn label(&self) -> &'static str {
        match self {
            ModelCategory::GpuAcceleration => "GPU Acceleration",
            ModelCategory::WhisperGgml => "Whisper (GGML · GPU/CPU)",
            ModelCategory::OnnxAsr => "Moonshine and Parakeet",
            ModelCategory::Diarization => "Speaker Identification",
            ModelCategory::Vad => "Voice Activity Detection",
            ModelCategory::MediaTools => "Video Support",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsrBackend {
    WhisperCpp,
    MoonshineOnnx,
    ParakeetOnnx,
    OpenAiApi,
}

impl AsrBackend {
    pub fn label(&self) -> &'static str {
        match self {
            AsrBackend::WhisperCpp => "Whisper.cpp (Local GPU/CPU)",
            AsrBackend::MoonshineOnnx => "Moonshine (Local)",
            AsrBackend::ParakeetOnnx => "NVIDIA Parakeet TDT (Local)",
            AsrBackend::OpenAiApi => "OpenAI / Groq / Custom API",
        }
    }

    pub const ALL: &'static [AsrBackend] = &[
        AsrBackend::WhisperCpp,
        AsrBackend::MoonshineOnnx,
        AsrBackend::ParakeetOnnx,
        AsrBackend::OpenAiApi,
    ];
}

#[derive(Debug, Clone)]
pub struct ModelFileSpec {
    pub relative_path: &'static str,
    pub url: &'static str,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub category: ModelCategory,
    pub backend: Option<AsrBackend>,
    pub size_mb: u64,
    pub description: &'static str,
    pub languages: &'static str,
    pub speed_hint: &'static str,
    pub files: &'static [ModelFileSpec],
    /// For archive downloads: the folder to unpack into, the archive's SHA-256,
    /// and the only file names to keep from it.
    pub archive_extract_dir: Option<&'static str>,
    pub archive_sha256: Option<&'static str>,
    pub archive_files: &'static [&'static str],
}

pub const FFMPEG_ID: &str = "ffmpeg";
pub const RECOMMENDED_ASR_ID: &str = "parakeet-tdt-0.6b-v2";
pub const DIARIZATION_ID: &str = "diarize-pyannote-wespeaker";
pub const SEPARATION_ID: &str = "sepformer-whamr";
pub const SILERO_ID: &str = "silero-vad-v5";
pub const REQUIRED_MODEL_IDS: [&str; 2] = [DIARIZATION_ID, SILERO_ID];

/// What the apps offer to download, best first. Older catalog entries stay usable
/// (and deletable) where already installed, but are no longer offered: small
/// Whisper and Moonshine models fall apart on long multi-speaker recordings.
pub const OFFERED_MODEL_IDS: [&str; 9] = [
    RECOMMENDED_ASR_ID,
    "whisper-large-v3-turbo",
    "whisper-large-v3-turbo-q5",
    "whisper-large-v3",
    DIARIZATION_ID,
    SILERO_ID,
    SEPARATION_ID,
    FFMPEG_ID,
    NVIDIA_PACK_ID,
];

impl ModelSpec {
    pub fn is_required(&self) -> bool {
        REQUIRED_MODEL_IDS.contains(&self.id)
    }

    /// Offered for download, as opposed to kept only for existing installs.
    pub fn is_offered(&self) -> bool {
        OFFERED_MODEL_IDS.contains(&self.id)
    }
}

#[test]
fn every_offered_model_is_in_the_catalog() {
    for id in OFFERED_MODEL_IDS {
        assert!(find_spec(id).is_some(), "{id}");
    }
    for id in REQUIRED_MODEL_IDS {
        assert!(OFFERED_MODEL_IDS.contains(&id), "{id}");
    }
}

/// The FFmpeg copy installed in the model folder, if both tools are present.
pub fn managed_ffmpeg() -> Option<PathBuf> {
    ffmpeg_in(&models_dir().join("tools").join("ffmpeg"))
}

fn ffmpeg_in(dir: &Path) -> Option<PathBuf> {
    let ffmpeg = dir.join("ffmpeg.exe");
    // Same completeness check as models: an empty or cut-off exe is not installed.
    (model_file_present(&ffmpeg) && model_file_present(&dir.join("ffprobe.exe"))).then_some(ffmpeg)
}

static MODELS_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Sets where models are installed and looked up. Each app calls this once at
/// startup, before loading any model. Several apps may point at the same folder.
pub fn set_models_dir(dir: PathBuf) {
    let _ = MODELS_DIR.set(dir);
}

static INSTALL_HINT: std::sync::OnceLock<fn(&str) -> String> = std::sync::OnceLock::new();

/// Sets how error messages tell people to install a missing model, given the
/// model's display name. Without one, they point to a Models tab.
pub fn set_install_hint(hint: fn(&str) -> String) {
    let _ = INSTALL_HINT.set(hint);
}

/// The app's instruction for installing the named model, without a final period.
pub fn install_hint(name: &str) -> String {
    match INSTALL_HINT.get() {
        Some(hint) => hint(name),
        None => format!("Open the Models tab and download '{name}'"),
    }
}

/// The model folder set by the app. Without one (tests, tools), the
/// `SPEECH_MODELS_DIR` environment variable, then `./models`.
pub fn models_dir() -> PathBuf {
    let dir = MODELS_DIR.get().cloned().unwrap_or_else(|| {
        std::env::var_os("SPEECH_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("models"))
    });
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub fn catalog() -> Vec<ModelSpec> {
    vec![
        // --- Whisper GGML Models (HuggingFace ggerganov/whisper.cpp) ---
        ModelSpec {
            id: "whisper-tiny",
            name: "Whisper Tiny",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 75,
            description: "Fastest multilingual Whisper model. Ideal for instant live dictation and quick drafts.",
            languages: "99 Languages",
            speed_hint: "Ultra Fast",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-tiny.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-base",
            name: "Whisper Base",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 142,
            description: "Lightweight multilingual model with solid accuracy for live recording and short clips.",
            languages: "99 Languages",
            speed_hint: "Very Fast",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-base.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-small",
            name: "Whisper Small",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 466,
            description: "Balanced accuracy and speed for everyday calls, lectures, and podcasts.",
            languages: "99 Languages",
            speed_hint: "Fast",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-small.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-medium",
            name: "Whisper Medium",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 1530,
            description: "High accuracy multilingual transcription and English translation.",
            languages: "99 Languages",
            speed_hint: "Balanced",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-medium.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-large-v3-turbo",
            name: "Whisper Large v3 Turbo",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 1620,
            description: "Recommended default. Near Large-v3 accuracy at up to 6x the speed on Vulkan GPU.",
            languages: "99 Languages",
            speed_hint: "Fast · Best Overall",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-large-v3-turbo.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-large-v3-turbo-q5",
            name: "Whisper Large v3 Turbo (Q5_0)",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 574,
            description: "Quantized Large-v3 Turbo with minimal quality loss and low VRAM footprint.",
            languages: "99 Languages",
            speed_hint: "Very Fast · Compact",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-large-v3-turbo-q5_0.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-large-v3",
            name: "Whisper Large v3",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 3095,
            description: "Maximum-accuracy full Whisper v3 model for noisy VODs, accents, and translations.",
            languages: "99 Languages",
            speed_hint: "Maximum Accuracy",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-large-v3.bin",
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "whisper-distil-large-v3",
            name: "Distil-Whisper Large v3",
            category: ModelCategory::WhisperGgml,
            backend: Some(AsrBackend::WhisperCpp),
            size_mb: 1520,
            description: "English-distilled Whisper Large v3 with reduced hallucinations on long recordings.",
            languages: "English",
            speed_hint: "Fast · English",
            files: &[ModelFileSpec {
                relative_path: "whisper/ggml-distil-large-v3.bin",
                url: "https://huggingface.co/distil-whisper/distil-large-v3-ggml/resolve/main/ggml-distil-large-v3.bin",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },

        // --- Multi-Model ONNX ASR: Moonshine & NVIDIA Parakeet ---
        ModelSpec {
            id: "moonshine-tiny",
            name: "Moonshine Tiny",
            category: ModelCategory::OnnxAsr,
            backend: Some(AsrBackend::MoonshineOnnx),
            size_mb: 55,
            description: "Very quick English speech recognition, made for live speech.",
            languages: "English",
            speed_hint: "5x Faster Than Whisper",
            files: &[
                ModelFileSpec {
                    relative_path: "moonshine-tiny/preprocess.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main/preprocess.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/encode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main/encode.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/uncached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main/uncached_decode.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/cached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main/cached_decode.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/tokens.txt",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main/tokens.txt",
                },
            ],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "moonshine-base",
            name: "Moonshine Base",
            category: ModelCategory::OnnxAsr,
            backend: Some(AsrBackend::MoonshineOnnx),
            size_mb: 112,
            description: "The larger Moonshine model. More accurate than Tiny.",
            languages: "English",
            speed_hint: "Very Fast",
            files: &[
                ModelFileSpec {
                    relative_path: "moonshine-base/preprocess.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/preprocess.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/encode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/encode.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/uncached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/uncached_decode.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/cached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/cached_decode.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/tokens.txt",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/main/tokens.txt",
                },
            ],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
        ModelSpec {
            id: "parakeet-tdt-0.6b-v2",
            name: "NVIDIA Parakeet TDT 0.6B v2",
            category: ModelCategory::OnnxAsr,
            backend: Some(AsrBackend::ParakeetOnnx),
            size_mb: 1410,
            description: "State-of-the-art English speech recognition with punctuation and word timestamps. Fast on NVIDIA graphics cards.",
            languages: "English",
            speed_hint: "Blazing Fast · SOTA English",
            files: &[
                ModelFileSpec {
                    relative_path: "parakeet-tdt-0.6b-v2/encoder-model.fp16.onnx",
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/encoder-model.fp16.onnx",
                },
                ModelFileSpec {
                    relative_path: "parakeet-tdt-0.6b-v2/decoder_joint-model.int8.onnx",
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/decoder_joint-model.int8.onnx",
                },
                ModelFileSpec {
                    relative_path: "parakeet-tdt-0.6b-v2/vocab.txt",
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/vocab.txt",
                },
            ],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },

        // --- Speaker Diarization (Nemotron 3 + Pyannote 3.0 + WeSpeaker ResNet34-LM) ---
        ModelSpec {
            id: DIARIZATION_ID,
            name: "Speaker Diarization Pack (Nemotron 3 + Pyannote)",
            category: ModelCategory::Diarization,
            backend: None,
            size_mb: 430,
            description: "Finds out who speaks when, with up to 8 speakers. Other models in it are used when you set the number of speakers.",
            languages: "Language Agnostic",
            speed_hint: "Runs on this PC",
            files: &[
                ModelFileSpec {
                    relative_path: "nemotron-3-diarization/model.onnx",
                    url: "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/model.onnx",
                },
                ModelFileSpec {
                    relative_path: "nemotron-3-diarization/preprocessor_core.onnx",
                    url: "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/preprocessor_core.onnx",
                },
                ModelFileSpec {
                    relative_path: "nemotron-3-diarization/constants.npz",
                    url: "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/main/constants.npz",
                },
                ModelFileSpec {
                    relative_path: "diarize/pyannote-seg-3.0.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx",
                },
                ModelFileSpec {
                    relative_path: "diarize/wespeaker-resnet34.onnx",
                    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
                },
            ],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },

        ModelSpec {
            id: SEPARATION_ID,
            name: "Detailed voice separation (SepFormer)",
            category: ModelCategory::Diarization,
            backend: None,
            size_mb: 106,
            description: "Optional. Isolate overlapping voices for separate transcription in Detailed mode.",
            languages: "Language Agnostic",
            speed_hint: "Runs on this PC",
            files: &[ModelFileSpec {
                relative_path: "diarize/sepformer.onnx",
                url: "https://huggingface.co/codebucketsolutions/sepformer-whamr16k-onnx/resolve/main/sepformer.onnx",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },

        // --- FFmpeg (Gyan.dev essentials build, pinned by SHA-256) ---
        ModelSpec {
            id: FFMPEG_ID,
            name: "FFmpeg 9.1",
            category: ModelCategory::MediaTools,
            backend: None,
            size_mb: 114,
            description: "Needed for Opus, AC3, E-AC3 and DTS audio, and for AVI, WMV and TS files. Most MP4 and MKV files work without it. Also shows each track's title and bitrate.",
            languages: "Any",
            speed_hint: "One-time download",
            files: &[ModelFileSpec {
                relative_path: "tools/ffmpeg-9.1-essentials_build.zip",
                url: "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip",
            }],
            archive_extract_dir: Some("tools/ffmpeg"),
            archive_sha256: Some("b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd"),
            archive_files: &["ffmpeg.exe", "ffprobe.exe", "LICENSE"],
        },

        // --- Optional NVIDIA CUDA runtime for ONNX models (see gpu_pack) ---
        ModelSpec {
            id: NVIDIA_PACK_ID,
            name: "NVIDIA GPU Pack",
            category: ModelCategory::GpuAcceleration,
            backend: None,
            size_mb: gpu_pack::DOWNLOAD_MB,
            description: "Finds out who speaks faster in recordings over 20 minutes, if the number of speakers isn't set. Includes libraries fetched from NVIDIA under NVIDIA's license. 1.2 GB on disk.",
            languages: "Any",
            speed_hint: "NVIDIA RTX 20 / GTX 16 or newer",
            files: &[ModelFileSpec {
                relative_path: "gpu/nvidia/onnxruntime_providers_cuda.dll",
                url: "https://github.com/PixFPS/Verbatim/releases",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },

        // --- Silero VAD v5 ---
        ModelSpec {
            id: SILERO_ID,
            name: "Silero VAD v5",
            category: ModelCategory::Vad,
            backend: None,
            size_mb: 2,
            description: "Finds the speech in a recording, so silence is skipped and Whisper makes up fewer words.",
            languages: "Language Agnostic",
            speed_hint: "Tiny · Instant",
            files: &[ModelFileSpec {
                relative_path: "vad/silero_vad.onnx",
                url: "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
            }],
            archive_extract_dir: None,
            archive_sha256: None,
            archive_files: &[],
        },
    ]
}

pub fn find_spec(id: &str) -> Option<ModelSpec> {
    catalog().into_iter().find(|m| m.id == id)
}

/// An installed Whisper model for tests with real speech, the offered ones first.
#[cfg(test)]
pub fn installed_whisper() -> ModelSpec {
    let mut all = catalog();
    all.sort_by_key(|m| OFFERED_MODEL_IDS.iter().position(|id| *id == m.id).unwrap_or(usize::MAX));
    all.into_iter().find(|m| m.backend == Some(AsrBackend::WhisperCpp) && is_model_installed(m)).expect("a Whisper model in SPEECH_MODELS_DIR")
}

/// Check only the application model folder.
pub fn is_model_installed(spec: &ModelSpec) -> bool {
    if spec.id == FFMPEG_ID {
        return managed_ffmpeg().is_some();
    }
    if spec.id == NVIDIA_PACK_ID {
        return gpu_pack::is_installed();
    }
    let root = models_dir();
    spec.files
        .iter()
        .all(|f| model_file_present(&root.join(f.relative_path)))
}

fn model_file_present(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() > 1024)
}

#[test]
fn empty_or_cut_off_ffmpeg_is_not_installed() {
    let dir = std::env::temp_dir().join(format!("verbatim-ffmpeg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (size, installed) in [(0usize, false), (100, false), (4096, true)] {
        for name in ["ffmpeg.exe", "ffprobe.exe"] {
            std::fs::write(dir.join(name), vec![0u8; size]).unwrap();
        }
        assert_eq!(ffmpeg_in(&dir).is_some(), installed, "{size} bytes");
    }
    std::fs::remove_file(dir.join("ffprobe.exe")).unwrap();
    assert!(ffmpeg_in(&dir).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

pub fn model_primary_path(spec: &ModelSpec) -> PathBuf {
    models_dir().join(spec.files[0].relative_path)
}

pub fn model_dir_for(spec: &ModelSpec) -> PathBuf {
    model_primary_path(spec)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(models_dir)
}

/// Use only explicitly installed speaker models.
pub fn resolve_diarization_models() -> Option<(PathBuf, PathBuf)> {
    let root = models_dir();
    let own_seg = root.join("diarize/pyannote-seg-3.0.onnx");
    let own_emb = root.join("diarize/wespeaker-resnet34.onnx");
    if model_file_present(&own_seg) && model_file_present(&own_emb) {
        return Some((own_seg, own_emb));
    }

    None
}

pub fn resolve_silero_vad() -> Option<PathBuf> {
    let p = models_dir().join("vad/silero_vad.onnx");
    if model_file_present(&p) {
        Some(p)
    } else {
        None
    }
}

pub fn delete_model(spec: &ModelSpec) -> anyhow::Result<()> {
    if spec.is_required() {
        anyhow::bail!("{} is required and cannot be removed.", spec.name);
    }
    if spec.id == NVIDIA_PACK_ID {
        return gpu_pack::remove();
    }
    let root = models_dir();
    let mut failed = None;
    for f in spec.files {
        let p = root.join(f.relative_path);
        match std::fs::remove_file(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => failed = Some(e),
            _ => {}
        }
    }
    if let Some(dir) = spec.archive_extract_dir {
        match std::fs::remove_dir_all(root.join(dir)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => failed = Some(e),
            _ => {}
        }
    }
    match failed {
        // Usually another program has the file open.
        Some(e) => Err(anyhow::anyhow!("Some files of {} could not be deleted: {e}", spec.name)),
        None => Ok(()),
    }
}

#[test]
fn only_speaker_and_voice_detection_models_are_protected() {
    for model in catalog() {
        assert_eq!(
            model.is_required(),
            matches!(model.id, DIARIZATION_ID | SILERO_ID),
            "{}",
            model.id
        );
    }
}

#[derive(Debug)]
pub struct LocalModel {
    pub backend: AsrBackend,
    pub id: String,
    pub name: String,
}

pub fn installed_models() -> Vec<LocalModel> {
    let mut models: Vec<_> = catalog().into_iter().filter_map(|m| {
        let backend = m.backend?;
        is_model_installed(&m).then(|| LocalModel {
            backend, id: m.id.into(), name: m.name.into(),
        })
    }).collect();
    models.extend(list_custom_ggml_models().into_iter().map(|(name, _)| LocalModel {
        backend: AsrBackend::WhisperCpp,
        id: format!("custom:{name}"),
        name: format!("Custom · {name}"),
    }));
    models
}

pub fn model_ready(backend: AsrBackend, id: &str) -> bool {
    backend == AsrBackend::OpenAiApi || installed_models().iter()
        .any(|m| m.backend == backend && m.id == id)
}

/// Scans for any user-imported custom `.bin` GGML models in `models/custom/`.
pub fn list_custom_ggml_models() -> Vec<(String, PathBuf)> {
    let dir = models_dir().join("custom");
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if model_file_present(&path) && path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("bin") || e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    out.push((stem.to_string(), path));
                }
            }
        }
    }
    out
}

pub fn resolve_separator() -> PathBuf {
    models_dir().join("diarize/sepformer.onnx")
}
