//! What belongs to the person at this PC and not to a test, such as the folders of programs they
//! installed. Only an app gets at it, once it has said that it is one.
use std::sync::atomic::{AtomicBool, Ordering};

static THE_APP: AtomicBool = AtomicBool::new(false);

/// For the start of a program that people use, never for a test.
pub fn this_is_the_app() {
    THE_APP.store(true, Ordering::Relaxed);
}

pub fn is_the_app() -> bool {
    THE_APP.load(Ordering::Relaxed)
}

#[test]
fn tests_use_no_programs_of_this_pc() {
    assert!(!is_the_app());
    crate::models::gpu_pack::add_runtime_to_path();
    let path = std::env::var("PATH").unwrap_or_default().to_lowercase();
    assert!(!path.contains(r"\ollama\cuda_v"), "{path}");
}
