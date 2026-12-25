# speech-core

A speech engine for Windows apps, written in Rust. It turns recordings into timed text and tells the speakers apart, on the GPU or CPU, without sending audio anywhere unless you choose an API.

[Verbatim](https://github.com/PixFPS/Verbatim) is built on it. The engine is developed here, and each Verbatim version pins one exact commit of it.

## Use it

~~~toml
[dependencies]
speech-core = { git = "https://github.com/PixFPS/speech-core", rev = "<full commit>" }
~~~

Pin a commit, because `main` changes without notice. Copy this repository's [`.cargo`](.cargo) folder into your project. It patches a whisper.cpp shader that fails to compile with Vulkan and keeps your PC's own CPU instructions out of the build, so the app also runs on other PCs.

At startup, tell the engine where models live and how to install a missing one:

~~~rust
speech_core::models::set_models_dir(models_folder);
speech_core::models::set_install_hint(|name| format!("Download {name} from Settings"));
~~~

Then run a recording through `speech_core::pipeline::process_track`, or call the modules below for something narrower.

## Build and test

You need Windows, Rust MSVC, Visual Studio Build Tools with C++, CMake, Ninja, LLVM and the Vulkan SDK. Run this from a Visual Studio developer shell:

~~~powershell
$env:LIBCLANG_PATH = 'C:\Program Files\LLVM\bin'
$env:CMAKE_GENERATOR = 'Ninja'
cargo test --release --locked
~~~

This leaves out the tests that need models, a graphics card, FFmpeg, sound or the internet. `./slow-tests.ps1` runs those too, in PowerShell 7. It uses the models Verbatim installed, without changing them, makes its own test speech with the voices of Windows, and says for each group what passed, failed or could not run and why.

In a deeply nested folder, Whisper's build can pass Windows' 260 character path limit. If it stops with "cannot find the path specified", set `CARGO_TARGET_DIR` to a short folder.

Before pushing, run `./check-public.ps1`. It looks for private paths, keys and recordings among the tracked files and in everything not pushed yet.

## Modules

| Module | Contents |
|---|---|
| `pipeline` | `process_track` transcribes one track, groups its voices and, in Detailed mode, separates overlap. `regroup_track` rebuilds the groups for a new speaker count from the saved words and embeddings, without transcribing again. |
| `engines` | Whisper (whisper.cpp, Vulkan), Moonshine and Parakeet (ONNX), and OpenAI-compatible APIs, behind `transcribe_audio`. |
| `diarize` | Pyannote segmentation, WeSpeaker embeddings, clustering and the speaker cache. |
| `separation` | SepFormer separation of two-voice overlap and the word merge. |
| `profiles` | `VoiceEncoder`, `best_match` and `voice_sample` for enrolled voice profiles. |
| `audio` | Decoding to 16 kHz mono through Symphonia or FFmpeg, WAV output and voice activity detection. |
| `compute` | GPU and CPU settings, thread budget and ONNX sessions that fall back to CPU and remember what a graphics card can't run or gets wrong (`graphics-card.json` in the model folder). |
| `wordpacks` | Word packs: JSON lists of names and terms that correct the text after recognition, for every engine. The format is described in [Verbatim's README](https://github.com/PixFPS/Verbatim#word-packs). |
| `features` | Mel filter banks and speaker embedding features. |
| `models` | The model catalog, model folder, hash-checked downloads that go on after an interruption, and install hints. |
| `http` | `client_builder`, the one setup for every download and API call. Clients made directly with `reqwest` panic, because it is built without a default TLS provider. |
| `types` | `TranscriptRow`, `WordTiming` and `ApiProfile`. |

## Files written per track

`process_track` writes three files to the output folder, named after the track's source name: `<source>.words.json`, `<source>.diarize_cache.json` and `<source>.overlap.json`. `regroup_track` reads the first two. Keep them with the session to regroup later. When word packs change anything, the replacements are listed in `<source>.corrections.json`.

## Features

`vulkan` (default) builds Whisper with Vulkan. Apps forward it as `vulkan = ["speech-core/vulkan"]`. On Windows, Parakeet and voice separation use DirectML when available. Speaker identification uses the GPU only with the NVIDIA pack, and Moonshine always runs on the CPU, because that is faster.

## Comparing results across changes

An ignored test writes Fast and Detailed results for a local recording, so an engine change can be compared with the rows from before it. It uses a Whisper model and the speaker models from `SPEECH_MODELS_DIR`.

~~~powershell
$env:SPEECH_MODELS_DIR = "$env:LOCALAPPDATA\verbatim\Verbatim\data\models"
$env:VERBATIM_TEST_WAV = 'D:\clip.wav'
$env:VERBATIM_BASELINE_OUT = "$env:TEMP\baseline\after"
cargo test --release pipeline_baseline -- --ignored
~~~

## License

[0BSD](LICENSE). Models are downloaded separately and have their own licenses.
