//! The speech engine shared by every app in this workspace.
//!
//! It turns audio into timed, speaker-labeled words and owns the compute and
//! model plumbing underneath: GPU/CPU sessions, decoding, VAD, ASR, speaker
//! diarization and voice separation. It holds no UI, no app storage and no app
//! names or paths. Each app passes in what is specific to it, such as its model
//! folder (`models::set_models_dir`).
pub mod audio;
pub mod compute;
pub mod diarize;
pub mod engines;
pub mod features;
pub mod models;
pub mod pipeline;
pub mod profiles;
pub mod separation;
pub mod types;
pub mod wordpacks;
