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
pub mod errors;
pub mod features;
pub mod http;
pub mod models;
pub mod pipeline;
pub mod profiles;
pub mod program;
mod proxy;
pub mod safe_file;
#[cfg(test)]
mod test_server;
pub mod this_pc;
pub mod separation;
pub mod types;
pub mod wordpacks;

/// The engine serves several apps, so what it says must fit all of them.
#[test]
fn the_engine_never_names_an_app() {
    fn check(folder: &std::path::Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(folder).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                check(&path, found);
            } else if path.extension().is_some_and(|e| e == "rs") && !path.ends_with("src/lib.rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                for (n, line) in text.lines().enumerate() {
                    let code = line.trim_start().replace("github.com/PixFPS/Verbatim", "");
                    if !code.starts_with("//") && code.contains("Verbatim") {
                        found.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
                    }
                }
            }
        }
    }
    let mut found = Vec::new();
    check(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut found);
    assert!(found.is_empty(), "Let the app set this text:\n{}", found.join("\n"));
}
