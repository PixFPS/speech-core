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
    /// Always one fixed version, so nobody can put another file under the same address.
    pub url: &'static str,
    /// What the file must be. Only the GPU pack has none here: it checks its own files.
    pub sha256: Option<&'static str>,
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
    /// For archive downloads: the folder to unpack into, and the only file names to keep from it.
    pub archive_extract_dir: Option<&'static str>,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.bin",
                sha256: Some("be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin",
                sha256: Some("60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small.bin",
                sha256: Some("1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-medium.bin",
                sha256: Some("6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin",
                sha256: Some("1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo-q5_0.bin",
                sha256: Some("394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3.bin",
                sha256: Some("64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2"),
            }],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/distil-whisper/distil-large-v3-ggml/resolve/0d78dd96ed9fc152325f63b53788fec3b43de031/ggml-distil-large-v3.bin",
                sha256: Some("2883a11b90fb10ed592d826edeaee7d2929bf1ab985109fe9e1e7b4d2b69a298"),
            }],
            archive_extract_dir: None,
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
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/bf2b762c076d8ea61e2af0b3851c9564fb77552e/preprocess.onnx",
                    sha256: Some("f33addce61a143460fe753b5ee5b7db255e5140b5b779c065b94f6c83ff0bf4e"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/encode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/bf2b762c076d8ea61e2af0b3851c9564fb77552e/encode.int8.onnx",
                    sha256: Some("8774dfba578de027ec6595c2c654a0836434489bc963a0db124a7f181f571acb"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/uncached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/bf2b762c076d8ea61e2af0b3851c9564fb77552e/uncached_decode.int8.onnx",
                    sha256: Some("216737000dd5881a17aa043f6bbd286add33e4c3b0ae257153e2ec15438bdc41"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/cached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/bf2b762c076d8ea61e2af0b3851c9564fb77552e/cached_decode.int8.onnx",
                    sha256: Some("2aff28bba6a03d8dcf5c9feac45462629bae37317442299f28115ad09da773f6"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-tiny/tokens.txt",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/bf2b762c076d8ea61e2af0b3851c9564fb77552e/tokens.txt",
                    sha256: Some("1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea"),
                },
            ],
            archive_extract_dir: None,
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
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/052b0798ad1bf046a140fdd4efcd9426530fa3f5/preprocess.onnx",
                    sha256: Some("ffa630d395c5ccf76f5d4954be5b882df76aaf6491519ec01fd82ea7a3819fb2"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/encode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/052b0798ad1bf046a140fdd4efcd9426530fa3f5/encode.int8.onnx",
                    sha256: Some("7e38770f776f2e5583a53b052936005df2ba5c833d7e09c2a5fd796b94bf73e2"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/uncached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/052b0798ad1bf046a140fdd4efcd9426530fa3f5/uncached_decode.int8.onnx",
                    sha256: Some("c01f4b35093bcac20d352d23a75a539e772964579f9d024a90e5e6f09cae9987"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/cached_decode.int8.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/052b0798ad1bf046a140fdd4efcd9426530fa3f5/cached_decode.int8.onnx",
                    sha256: Some("2db74e51cedf64a8b1be3c8192e0bb5e4923af0e90bd9e87f8e8771873f8ea03"),
                },
                ModelFileSpec {
                    relative_path: "moonshine-base/tokens.txt",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/052b0798ad1bf046a140fdd4efcd9426530fa3f5/tokens.txt",
                    sha256: Some("1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea"),
                },
            ],
            archive_extract_dir: None,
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
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/encoder-model.fp16.onnx",
                    sha256: Some("3068105720c871cf31cf00230311fb545e0382c40f9c626d5308213ca75dd4a0"),
                },
                ModelFileSpec {
                    relative_path: "parakeet-tdt-0.6b-v2/decoder_joint-model.int8.onnx",
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/decoder_joint-model.int8.onnx",
                    sha256: Some("097d6c656ab40d266b8030c369a4d836934cb7f3aaea7b8827a37784a1b6ee19"),
                },
                ModelFileSpec {
                    relative_path: "parakeet-tdt-0.6b-v2/vocab.txt",
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/vocab.txt",
                    sha256: Some("ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d"),
                },
            ],
            archive_extract_dir: None,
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
                    url: "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/4a911fc3ca821b76a99fffd5ce5135bd1efca540/model.onnx",
                    sha256: Some("f4338e05a0d1913f387321d2b56bd1cb4985990e3288ce7149e755ea789929bf"),
                },
                ModelFileSpec {
                    relative_path: "nemotron-3-diarization/preprocessor_core.onnx",
                    url: "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/4a911fc3ca821b76a99fffd5ce5135bd1efca540/preprocessor_core.onnx",
                    sha256: Some("28e815a770a8cbe47c351cd36908dd129a0b36ab31461aa8f370a369419703e1"),
                },
                ModelFileSpec {
                    relative_path: "nemotron-3-diarization/constants.npz",
                    url: "https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/resolve/4a911fc3ca821b76a99fffd5ce5135bd1efca540/constants.npz",
                    sha256: Some("fd49737a61e90e1990f4e90a3c0088f2f3ef649860ecdaa4abc76ad2428876df"),
                },
                ModelFileSpec {
                    relative_path: "diarize/pyannote-seg-3.0.onnx",
                    url: "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx",
                    sha256: Some("220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"),
                },
                ModelFileSpec {
                    relative_path: "diarize/wespeaker-resnet34.onnx",
                    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
                    sha256: Some("ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"),
                },
            ],
            archive_extract_dir: None,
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
                url: "https://huggingface.co/codebucketsolutions/sepformer-whamr16k-onnx/resolve/9e2bd8ea10824394f796a1a5229a0478dce3d119/sepformer.onnx",
                sha256: Some("759a0326c99b6fc695bebb7ac9c8037c3d15d44ecf277c07d8d6edfb44db0084"),
            }],
            archive_extract_dir: None,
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
                sha256: Some("b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd"),
            }],
            archive_extract_dir: Some("tools/ffmpeg"),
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
                sha256: None,
            }],
            archive_extract_dir: None,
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
                url: "https://github.com/snakers4/silero-vad/raw/57053ec6ef95ab4704d380e3ff5b98c2f093586c/src/silero_vad/data/silero_vad.onnx",
                sha256: Some("f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
            }],
            archive_extract_dir: None,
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
