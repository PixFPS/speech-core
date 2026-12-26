#requires -Version 7.0
# Runs the tests `cargo test` skips, because they need models, a graphics card, FFmpeg, sound or the internet.
#   ./slow-tests.ps1                      everything this PC can run
#   ./slow-tests.ps1 -Only FFmpeg,Alone   only these groups
#   ./slow-tests.ps1 -Match *parakeet*    only tests with such a name
#   ./slow-tests.ps1 -Models <folder>     other models than the ones Verbatim installed
#   ./slow-tests.ps1 -ThisPC              also the tests that use this PC's sound output or Recycle Bin
# Exit code: 0 all passed, 1 something failed, 2 nothing failed but something could not run.
# Models are only read, through links in a temporary folder. Speech is made with the voices of Windows.
param(
    [string[]]$Only, [string]$Match = '*', [string]$Models, [switch]$ThisPC, [int]$Minutes = 20,
    # For a repository built on this one: its folder, and a block that returns its list of tests.
    [string]$Repository = $PSScriptRoot, [scriptblock]$List
)
$ErrorActionPreference = 'Stop'

# Which tests need what. The first line that fits a test counts.
if (!$List) {
    $List = {
        @{ Group = 'Alone'; Tests = '*::ffmpeg_beside_a_double_clicked_file_is_not_run', '*::a_dll_beside_a_double_clicked_file_is_not_loaded', '*::environment_proxies_are_used' }
        @{ Group = 'Internet'; Tests = '*::real_https_*', '*::gpu_pack_archives_match_pins', '*::failed_downloads_*', '*::every_fixed_version_*'; Needs = 'internet' }
        @{ Group = 'FFmpeg'; Tests = '*::a_real_recording_is_the_same_in_parts', '*::found3_tests::table'; Needs = 'ffmpeg', 'voices' }
        @{ Group = 'Parakeet'; Tests = '*::parts_hear_what_one_run_hears'; Needs = 'vad', 'voices', 'ffmpeg' }
        @{ Group = 'FFmpeg'; Tests = 'audio::*'; Needs = 'ffmpeg'; AtOnce = 5 }
        @{ Group = 'Parakeet'; Tests = 'compute::tests::a_model_that_fails_on_the_card_is_tried_once'; Needs = 'parakeet', 'card' }
        @{ Group = 'Parakeet'; Tests = 'compute::found3::*', '*::parakeet_local_audio'; Needs = 'parakeet', 'vad', 'card', 'voices' }
        @{ Group = 'Parakeet'; Tests = '*::time_and_findings_of_a_model'; Needs = 'parakeet', 'vad', 'voices' }
        @{ Group = 'Whisper'; Tests = 'pipeline::pipeline_baseline'; Needs = 'whisper', 'vad', 'speakers', 'separation', 'card', 'voices' }
        @{ Group = 'Speakers'; Tests = '*::replay_voice_cache'; Needs = 'speakers', 'voices' }
        @{ Group = 'Whisper'; Tests = 'separation::detailed_local_audio'; Needs = 'whisper', 'speakers', 'separation', 'card', 'voices', 'ffmpeg'; Env = @{ VERBATIM_TEST_WAV = "$sounds\overlap.wav" } }
        @{ Group = 'Alone'; Tests = '*::replay_a_saved_transcript' }
    }
}

# Two threads stay free, and other programs go first.
$me = Get-Process -Id $PID
$me.PriorityClass = 'BelowNormal'
$threads = [Environment]::ProcessorCount
if ($threads -gt 4 -and $threads -lt 63) { $me.ProcessorAffinity = [IntPtr]($me.ProcessorAffinity.ToInt64() -band -bnot 3L) }

# The tools a build needs, unless this already is a developer shell.
if (!(Get-Command cl.exe -ErrorAction Ignore)) {
    $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
}
$env:LIBCLANG_PATH ??= "$env:ProgramFiles\LLVM\bin"
$env:CMAKE_GENERATOR ??= 'Ninja'
$env:VULKAN_SDK ??= [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine')

$work = Join-Path ([IO.Path]::GetTempPath()) "slow-$([guid]::NewGuid().ToString('n').Substring(0, 8))"
$sounds = "$work\sounds"
$null = New-Item -ItemType Directory $work, $sounds, "$work\models", "$work\temp"

# The same files under other names: nothing is copied, and whatever a test adds stays in the temporary folder.
function New-Links([string]$From, [string]$To) {
    foreach ($file in Get-ChildItem -LiteralPath $From -Recurse -File | Where-Object Name -NotLike 'graphics-card*') {
        $new = Join-Path $To ([IO.Path]::GetRelativePath($From, $file.FullName))
        $null = New-Item -ItemType Directory -Force (Split-Path $new)
        try { $null = New-Item -ItemType HardLink -Path $new -Target ([WildcardPattern]::Escape($file.FullName)) } catch { Copy-Item -LiteralPath $file.FullName $new }
    }
}
# Lines of [voice, text, pause in seconds before it], as 16 kHz WAV.
function New-Speech([string]$Name, [object[]]$Lines) {
    $prompt = [Speech.Synthesis.PromptBuilder]::new([cultureinfo]'en-US')
    foreach ($line in $Lines) {
        if ($line[2]) { $prompt.AppendBreak([timespan]::FromSeconds($line[2])) }
        $prompt.StartVoice([string]$line[0]); $prompt.AppendText($line[1]); $prompt.EndVoice()
    }
    $speaker = [Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $speaker.SetOutputToWaveFile("$sounds\$Name.wav", [Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, 'Sixteen', 'Mono'))
        $speaker.Speak($prompt)
    } finally { $speaker.Dispose() }
}
# Why each thing is missing. Nothing for what is there.
function Find-Missing {
    $missing = @{}
    $has = { param($what, $files, $why) if (@($files | Where-Object { !(Test-Path "$work\models\$_") }).Count) { $missing[$what] = $why } }
    & $has ffmpeg 'tools\ffmpeg\ffmpeg.exe', 'tools\ffmpeg\ffprobe.exe' 'FFmpeg is not installed'
    & $has vad 'vad\silero_vad.onnx' 'Silero VAD is not installed'
    & $has parakeet 'parakeet-tdt-0.6b-v2\encoder-model.fp16.onnx', 'parakeet-tdt-0.6b-v2\decoder_joint-model.int8.onnx', 'parakeet-tdt-0.6b-v2\vocab.txt' 'Parakeet is not installed'
    & $has speakers 'diarize\pyannote-seg-3.0.onnx', 'diarize\wespeaker-resnet34.onnx', 'nemotron-3-diarization\model.onnx' 'the speaker models are not installed'
    & $has separation 'diarize\sepformer.onnx' 'Detailed voice separation is not installed'
    & $has whisper 'whisper\ggml-*.bin' 'no Whisper model is installed'
    & $has pack 'gpu\nvidia\onnxruntime_providers_cuda.dll' 'the NVIDIA GPU Pack is not installed'
    $cards = @(Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -like 'PCI*' })
    if (!$cards.Count) { $missing.card = 'there is no graphics card' }
    if (!($cards.Name -like '*NVIDIA*')) { $missing.pack = 'there is no NVIDIA graphics card' }
    try { $null = Invoke-WebRequest https://github.com -Method Head -TimeoutSec 15 } catch { $missing.internet = 'github.com can''t be reached' }
    if (!$ThisPC) { $missing.thispc = 'uses this PC''s sound output or Recycle Bin, only with -ThisPC' }
    try {
        Add-Type -AssemblyName System.Speech
        $names = [Speech.Synthesis.SpeechSynthesizer]::new().GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' } | ForEach-Object { $_.VoiceInfo }
        # The same voice can be there twice, as "Desktop" too.
        $script:man = ($names | Where-Object Gender -EQ Male | Select-Object -First 1).Name
        $script:woman = ($names | Where-Object Gender -EQ Female | Select-Object -First 1).Name
        if (!$man -or !$woman) { throw }
        New-Sounds
    } catch { $missing.voices = "Windows can't speak with an English man's and an English woman's voice" }
    $missing
}
function New-Sounds {
    $said = 'The quick brown fox jumps over the lazy dog.', 'She painted the old door purple last night.', 'The meeting was moved to Wednesday afternoon.',
        'He returned three books to the library.', 'They grew tomatoes and beans in the garden.', 'We saw a family of elephants near the river.'
    for ($i = 0; $i -lt $said.Count; $i++) { New-Speech "say$i" @(, ($man, $said[$i], 0)) }
    # Two people, each sentence once in the first call and other ones in the second.
    $more = 'I think we should leave a little earlier than we planned.', 'That sounds good to me, the roads are busy on weekends.', 'Did you remember to call the hotel about the room?',
        'Yes, they are holding it for us until nine in the evening.', 'Then we have enough time for a walk along the river.', 'Bring a warm coat, it gets cold there after sunset.'
    $turns = { param($texts, $times) for ($i = 0; $i -lt $texts.Count * $times; $i++) { , (($i % 2 ? $woman : $man), $texts[$i % $texts.Count], 0.6) } }
    New-Speech call @(& $turns ($said + $more) 2)
    New-Speech call2 @(& $turns ($more + $said) 2)
    New-Speech long @(& $turns ($said + $more) 10)
    New-Speech a @(, ($man, ($said[0..2] -join ' '), 0))
    New-Speech a2 @(, ($man, ($more[0], $more[2], $more[4] -join ' '), 0))
    New-Speech b @(, ($woman, ($more[1], $more[3], $more[5] -join ' '), 0))
    New-Speech left @(for ($i = 0; $i -lt 60; $i++) { , ($man, ($said + $more)[$i % 12], 3) })
    New-Speech right @(for ($i = 0; $i -lt 60; $i++) { , ($woman, ($more + $said)[$i % 12], 3.4) })
    $ffmpeg = "$work\models\tools\ffmpeg\ffmpeg.exe"
    if (Test-Path $ffmpeg) {
        & $ffmpeg -nostdin -v error -i "$sounds\left.wav" -i "$sounds\right.wav" -map 0:a -map 1:a -c:a aac "$sounds\two.mp4"
        # Both talk at once for a good part of it.
        & $ffmpeg -nostdin -v error -i "$sounds\call.wav" -i "$sounds\call2.wav" -filter_complex '[1]adelay=1500[late];[0][late]amix=normalize=0:duration=shortest' -ac 1 "$sounds\overlap.wav"
        if ($LASTEXITCODE) { throw 'FFmpeg could not make the sound files.' }
    }
    Set-Content "$sounds\words.json" '[{"start":0,"end":1,"text":"Two"},{"start":1,"end":2,"text":"elephants"}]'
    Set-Content "$sounds\pack.json" '{"name":"Slow tests","words":[{"word":"Elyphants","heard_as":["elephants"]}]}'
}
# Starts one test in a process of its own, so that none of them changes anything for another.
function Start-Test($Test, $Entry) {
    $data = "$work\data-$([guid]::NewGuid().ToString('n').Substring(0, 6))"
    $null = New-Item -ItemType Directory $data
    if ($Entry.Data) { & $Entry.Data $data }
    $start = [Diagnostics.ProcessStartInfo]::new($Test.Exe)
    foreach ($a in '--ignored', '--exact', $Test.Name, '--nocapture', '--test-threads=1') { $start.ArgumentList.Add($a) }
    $start.WorkingDirectory = $Test.Folder
    $start.RedirectStandardOutput = $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = $start.StandardErrorEncoding = [Text.Encoding]::UTF8
    $vars = @{
        TEMP = "$work\temp"; TMP = "$work\temp"; VERBATIM_DATA_DIR = $data; SPEECH_MODELS_DIR = "$work\models"
        TN_FFMPEG = "$work\models\tools\ffmpeg\ffmpeg.exe"; VERBATIM_TEST_FFMPEG = "$work\models\tools\ffmpeg\ffmpeg.exe"
        FOUND_TTS = $sounds; TI_TTS = $sounds; TC_VOICES = $sounds; T3A_DIR = $sounds
        VERBATIM_TEST_WAV = "$sounds\call.wav"; VERBATIM_TEST_WAV2 = "$sounds\call2.wav"; MEASURE_WAV = "$sounds\long.wav"; MEASURE_VIDEO = "$sounds\two.mp4"
        VERBATIM_TEST_PACK = "$sounds\pack.json"; VERBATIM_TEST_WORDS = "$sounds\words.json"
        VERBATIM_BASELINE_OUT = "$work\baseline"; EXPECTED_VOICES = '2'
        MEASURE_MODEL = "$work\models\parakeet-tdt-0.6b-v2"; MEASURE_GPU = 'on'
        PATH = "$(Split-Path $Test.Exe);$env:PATH"
    }
    foreach ($v in $vars.GetEnumerator()) { $start.Environment[$v.Key] = $v.Value }
    if ($Entry.Env) { foreach ($v in $Entry.Env.GetEnumerator()) { $start.Environment[$v.Key] = $v.Value } }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $p = [Diagnostics.Process]::Start($start)
    @{ Name = $Test.Name; Process = $p; Clock = $clock; Out = $p.StandardOutput.ReadToEndAsync(); Err = $p.StandardError.ReadToEndAsync() }
}
# How a test ended that is over, or has run for too long.
function Complete-Test($Run, [string]$Log) {
    $p = $Run.Process
    $inTime = $p.HasExited
    if (!$inTime) { $p.Kill($true) }
    $p.WaitForExit()
    $said = $Run.Out.Result + $Run.Err.Result
    Set-Content -LiteralPath $Log $said
    # A crash prints no result, and a test that isn't there passes with 0.
    $passed = $inTime -and !$p.ExitCode -and $said -match 'test result: ok\. 1 passed'
    $lines = @($said -split '\r?\n')
    $at = [array]::FindIndex([string[]]$lines, [Predicate[string]] { param($l) $l -match 'panicked at|^Error: ' })
    $why = if (!$inTime) { "stopped after $Minutes minutes" } elseif ($at -ge 0) { ($lines[$at..($at + 1)] -join ' ').Trim() } else { "ended with code $('0x{0:X}' -f $p.ExitCode)" }
    @{ Passed = $passed; Why = $why.Substring(0, [Math]::Min(400, $why.Length)) }
}

$failed = $unable = 0
Push-Location $Repository
try {
    $target = (cargo metadata --no-deps --format-version 1 | ConvertFrom-Json).target_directory
    $built = cargo test --release --no-run --message-format=json-render-diagnostics
    if ($LASTEXITCODE) { throw 'The tests could not be built.' }
    # Only now, because another PATH makes Cargo build the engine again.
    $env:PATH = "$target\release;$env:PATH"
    $tests = foreach ($line in $built) {
        $made = $line | ConvertFrom-Json
        if ($made.reason -ne 'compiler-artifact' -or !$made.executable -or !$made.profile.test) { continue }
        # Through a pipe, or PowerShell doesn't wait for a program without a console.
        & $made.executable --ignored --list | ForEach-Object {
            if ($_ -match '^(.+): test$') { @{ Name = $Matches[1]; Exe = $made.executable; Folder = Split-Path $made.manifest_path } }
        }
        if ($LASTEXITCODE) { throw "$($made.executable) did not list its tests." }
    }
    $logs = "$target\slow-tests"
    $null = New-Item -ItemType Directory -Force $logs

    $Models = @($Models, $env:SPEECH_MODELS_DIR, "$env:LOCALAPPDATA\verbatim\Verbatim\data\models" | Where-Object { $_ -and (Test-Path -LiteralPath $_) }) | Select-Object -First 1
    if ($Models) { New-Links (Resolve-Path -LiteralPath $Models).ProviderPath "$work\models" }
    "Models: $($Models ? $Models : 'none found')"
    $missing = Find-Missing
    $entries = @(. $List)
    $results = foreach ($t in $tests | Where-Object { $_.Name -like $Match }) {
        $entry = $entries | Where-Object { $e = $_; $e.Tests | Where-Object { $t.Name -like $_ } } | Select-Object -First 1
        @{ Test = $t; Entry = $entry; Group = $entry ? $entry.Group : 'New'; Order = $entry ? [array]::IndexOf($entries, $entry) : 999 }
    }
    if ($Only) {
        $unknown = $Only | Where-Object { $_ -notin $entries.Group }
        if ($unknown) { throw "There is no group $($unknown -join ', '). There are: $(($entries.Group | Sort-Object -Unique) -join ', ')" }
        $results = $results | Where-Object { $_.Group -in $Only }
    }
    foreach ($group in $results | Sort-Object { $_.Order } | Group-Object { $_.Group }) {
        $lines = [Collections.Generic.List[string]]::new()
        $count = @{ passed = 0; failed = 0; unable = 0; left = 0 }
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $waiting = [Collections.Generic.Queue[object]]::new()
        foreach ($r in $group.Group) {
            $name = $r.Test.Name
            if (!$r.Entry) { $count.unable++; $lines.Add("  could not run  ${name}: slow-tests.ps1 doesn't say what it needs"); continue }
            if ($r.Entry.LeftOut) { $count.left++; $lines.Add("  left out       ${name}: $($r.Entry.LeftOut)"); continue }
            $lacks = @($r.Entry.Needs | Where-Object { $_ -and $missing[$_] })
            if ($lacks -contains 'thispc') { $count.left++; $lines.Add("  left out       ${name}: $($missing.thispc)"); continue }
            if ($lacks) { $count.unable++; $lines.Add("  could not run  ${name}: $(($lacks | ForEach-Object { $missing[$_] }) -join ', ')"); continue }
            $waiting.Enqueue($r)
        }
        # One at a time, except where it makes no difference to the tests.
        $running = [Collections.Generic.List[object]]::new()
        while ($waiting.Count -or $running.Count) {
            while ($waiting.Count -and $running.Count -lt ($waiting.Peek().Entry.AtOnce ?? 1)) { $r = $waiting.Dequeue(); $running.Add((Start-Test $r.Test $r.Entry)) }
            Start-Sleep -Milliseconds 50
            foreach ($run in @($running | Where-Object { $_.Process.HasExited -or $_.Clock.Elapsed.TotalMinutes -gt $Minutes })) {
                $null = $running.Remove($run)
                $log = "$logs\$($run.Name -replace '::', '.').log"
                $done = Complete-Test $run $log
                if ($done.Passed) { $count.passed++ } else { $count.failed++; $lines.Add("  FAILED         $($run.Name): $($done.Why)`n                 $log") }
            }
        }
        $failed += $count.failed
        $unable += $count.unable
        "$($group.Name): $($count.passed) passed, $($count.failed) failed, $($count.unable) could not run, $($count.left) left out ($([Math]::Round($clock.Elapsed.TotalSeconds)) s)"
        $lines
    }
    "Together: $(@($results).Count) tests, $failed failed, $unable could not run. What they printed: $logs"
} finally {
    Pop-Location
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction Ignore
}
exit $(if ($failed) { 1 } elseif ($unable) { 2 } else { 0 })
