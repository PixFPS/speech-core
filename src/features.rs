//! Audio features and vector helpers shared by ASR, diarization and voice profiles.
use ndarray::Array2;
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

pub fn build_mel_filterbank(
    n_mels: usize,
    n_fft: usize,
    sr: f32,
    f_min: f32,
    f_max: f32,
) -> Vec<Vec<f32>> {
    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10.0f32.powf(mel / 2595.0) - 1.0);

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let n_bins = n_fft / 2 + 1;

    let points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| {
            let m = mel_min + (mel_max - mel_min) * (i as f32 / (n_mels + 1) as f32);
            mel_to_hz(m)
        })
        .collect();

    let mut fb = vec![vec![0.0f32; n_bins]; n_mels];
    for m in 0..n_mels {
        let f_left = points[m];
        let f_center = points[m + 1];
        let f_right = points[m + 2];
        for k in 0..n_bins {
            let freq = k as f32 * sr / n_fft as f32;
            if freq >= f_left && freq <= f_center && f_center > f_left {
                fb[m][k] = (freq - f_left) / (f_center - f_left);
            } else if freq > f_center && freq <= f_right && f_right > f_center {
                fb[m][k] = (f_right - freq) / (f_right - f_center);
            }
        }
    }
    fb
}

/// The features NVIDIA's speech models were trained on, made exactly as NeMo makes them
/// (`AudioToMelSpectrogramPreprocessor`): 128 bands of 25 ms every 10 ms.
struct NemoMel {
    window: Vec<f32>,
    /// The first bin and the weights of each band.
    bands: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn rustfft::Fft<f32>>,
}

impl NemoMel {
    const BANDS: usize = 128;
    const FFT: usize = 512;
    const WINDOW: usize = 400;
    const HOP: usize = 160;
    /// So that silence has a logarithm.
    const GUARD: f32 = 1.0 / (1 << 24) as f32;

    fn new() -> Self {
        // Both ends of the window are 0.
        let window = (0..Self::WINDOW).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / (Self::WINDOW - 1) as f32).cos()).collect();
        // Slaney's scale: straight up to 1000 Hz, logarithmic from there on. Every band has the same area.
        let (step, above) = (200.0 / 3.0, 6.4f64.ln() / 27.0);
        let to_hz = |mel: f64| if mel < 15.0 { mel * step } else { 1000.0 * ((mel - 15.0) * above).exp() };
        let top = 15.0 + 8.0f64.ln() / above; // 8000 Hz
        let edges: Vec<f64> = (0..Self::BANDS + 2).map(|i| to_hz(top * i as f64 / (Self::BANDS + 1) as f64)).collect();
        let bands = edges.windows(3).map(|edge| {
            let weight = |bin: usize| {
                let hz = bin as f64 * 16_000.0 / Self::FFT as f64;
                let height = ((hz - edge[0]) / (edge[1] - edge[0])).min((edge[2] - hz) / (edge[2] - edge[1]));
                (height.max(0.0) * 2.0 / (edge[2] - edge[0])) as f32
            };
            let first = (0..=Self::FFT / 2).find(|&bin| weight(bin) > 0.0).unwrap_or(0);
            (first, (first..=Self::FFT / 2).map(weight).take_while(|&w| w > 0.0).collect())
        });
        Self { window, bands: bands.collect(), fft: FftPlanner::new().plan_fft_forward(Self::FFT) }
    }
}

/// How many frames `nemo_log_mel` makes of that many samples.
pub fn nemo_frames(samples: usize) -> usize {
    samples / NemoMel::HOP
}

/// NeMo's features of 16 kHz audio, shape (128, frames). Several threads bring the same.
pub fn nemo_log_mel(audio: &[f32], threads: usize) -> Array2<f32> {
    static MEL: std::sync::LazyLock<NemoMel> = std::sync::LazyLock::new(NemoMel::new);
    let mel = &*MEL;
    let frames = nemo_frames(audio.len());
    let mut out = Array2::<f32>::zeros((NemoMel::BANDS, frames));
    // Each sample without most of the one before.
    let sample = |i: usize| if i == 0 { audio[0] } else { audio[i] - 0.97 * audio[i - 1] };
    let some_frames = |first: usize, mut out: ndarray::ArrayViewMut2<f32>| {
        let mut buf = vec![Complex::new(0.0f32, 0.0); NemoMel::FFT];
        let mut scratch = vec![Complex::new(0.0f32, 0.0); mel.fft.get_inplace_scratch_len()];
        let mut power = [0.0f32; NemoMel::FFT / 2 + 1];
        for (i, mut column) in out.axis_iter_mut(ndarray::Axis(1)).enumerate() {
            // The middle of the window is at the time of the frame. Before and after the audio is silence.
            let (middle, half) = ((first + i) * NemoMel::HOP, NemoMel::WINDOW / 2);
            buf.fill(Complex::new(0.0, 0.0));
            for (j, (value, weight)) in buf.iter_mut().zip(&mel.window).enumerate() {
                if let Some(at) = (middle + j).checked_sub(half).filter(|&at| at < audio.len()) {
                    value.re = sample(at) * weight;
                }
            }
            mel.fft.process_with_scratch(&mut buf, &mut scratch);
            for (power, value) in power.iter_mut().zip(&buf) {
                *power = value.norm_sqr();
            }
            for (out, (start, weights)) in column.iter_mut().zip(&mel.bands) {
                let sum: f32 = weights.iter().zip(&power[*start..]).map(|(w, p)| w * p).sum();
                *out = (sum + NemoMel::GUARD).ln();
            }
        }
    };
    if threads <= 1 || frames == 0 {
        some_frames(0, out.view_mut());
    } else {
        let each = frames.div_ceil(threads);
        std::thread::scope(|s| {
            for (n, part) in out.axis_chunks_iter_mut(ndarray::Axis(1), each).enumerate() {
                let some_frames = &some_frames;
                s.spawn(move || some_frames(n * each, part));
            }
        });
    }
    // Each band gets a mean of 0 and a deviation of 1.
    if frames > 1 {
        for mut band in out.outer_iter_mut() {
            // In 64 bits. In a band that is always the same, the smallest error would count as sound.
            let mean = band.iter().map(|&v| v as f64).sum::<f64>() / frames as f64;
            let deviation = (band.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (frames - 1) as f64).sqrt() + 1e-5;
            band.mapv_inplace(|v| ((v as f64 - mean) / deviation) as f32);
        }
    }
    out
}

#[test]
fn nemo_features_are_the_same_on_any_number_of_threads() {
    let audio: Vec<f32> = (0..50_000).map(|i| (i as f32 * 0.03).sin() * (i as f32 * 0.0007).cos()).collect();
    for samples in [0, 100, 16_000, 50_000] {
        let one = nemo_log_mel(&audio[..samples], 1);
        assert_eq!(one.ncols(), nemo_frames(samples));
        assert!([2, 5, 500].iter().all(|&n| nemo_log_mel(&audio[..samples], n) == one), "{samples}");
    }
}

#[test]
fn silence_has_no_nemo_features() {
    for samples in [2_000, 63_900, 480_000] {
        let most = nemo_log_mel(&vec![0.0; samples], 1).iter().fold(0.0f32, |most, v| most.max(v.abs()));
        assert!(most < 1e-6, "{samples}: {most}");
    }
}

/// The formulas of torch.stft, librosa.filters.mel and NeMo's normalize_batch written out, slow and in
/// 64 bits.
#[test]
fn nemo_features_follow_the_formulas() {
    use std::f64::consts::PI;
    let mut seed = 7u32;
    let audio: Vec<f64> = (0..3_300).map(|i| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = seed as f64 / u32::MAX as f64 - 0.5;
        // Loud, then very quiet.
        let level = if i < 2_000 { 0.3 } else { 0.0005 };
        ((level * ((i as f64 * 0.21).sin() + 0.4 * (i as f64 * 1.3).sin() + 0.2 * noise)) as f32) as f64
    }).collect();
    let mel_of = |hz: f64| if hz < 1000.0 { 3.0 * hz / 200.0 } else { 15.0 + 27.0 * (hz / 1000.0).ln() / 6.4f64.ln() };
    let hz_of = |mel: f64| if mel < 15.0 { 200.0 * mel / 3.0 } else { 1000.0 * 6.4f64.powf((mel - 15.0) / 27.0) };
    let padded: Vec<f64> = (0..256).map(|_| 0.0).chain((0..audio.len()).map(|i| if i == 0 { audio[0] } else { audio[i] - 0.97 * audio[i - 1] })).chain((0..256).map(|_| 0.0)).collect();
    let frames = audio.len() / 160;
    let mut want = vec![vec![0.0f64; frames]; 128];
    for t in 0..frames {
        let frame: Vec<f64> = (0..512).map(|j| {
            let window = if (56..456).contains(&j) { 0.5 - 0.5 * (2.0 * PI * (j - 56) as f64 / 399.0).cos() } else { 0.0 };
            padded[t * 160 + j] * window
        }).collect();
        let power: Vec<f64> = (0..257).map(|k| {
            let part = |f: fn(f64) -> f64| frame.iter().enumerate().map(|(j, v)| v * f(2.0 * PI * (k * j % 512) as f64 / 512.0)).sum::<f64>();
            part(f64::cos).powi(2) + part(f64::sin).powi(2)
        }).collect();
        for (m, want) in want.iter_mut().enumerate() {
            let edge = |i: usize| hz_of(mel_of(8000.0) * (m + i) as f64 / 129.0);
            let sum: f64 = power.iter().enumerate().map(|(k, p)| {
                let hz = k as f64 * 31.25;
                let (up, down) = ((hz - edge(0)) / (edge(1) - edge(0)), (edge(2) - hz) / (edge(2) - edge(1)));
                p * up.min(down).max(0.0) * 2.0 / (edge(2) - edge(0))
            }).sum();
            want[t] = (sum + 2f64.powi(-24)).ln();
        }
    }
    let audio: Vec<f32> = audio.iter().map(|&v| v as f32).collect();
    let found = nemo_log_mel(&audio, 1);
    assert_eq!(found.dim(), (128, 20));
    for (m, want) in want.iter().enumerate() {
        let mean = want.iter().sum::<f64>() / frames as f64;
        let deviation = (want.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (frames - 1) as f64).sqrt() + 1e-5;
        for (t, v) in want.iter().enumerate() {
            let want = (v - mean) / deviation;
            assert!((found[(m, t)] as f64 - want).abs() < 0.002, "band {m}, frame {t}: {} instead of {want}", found[(m, t)]);
        }
    }
}

/// Kaldi-compatible 80-dim Fbank for WeSpeaker (`normalize_samples=0` => scale by 32768,
/// preemphasis 0.97, 25ms Hamming window, 10ms hop, log mel energy, global-mean subtraction).
pub fn compute_kaldi_fbank_80(
    audio: &[f32],
    mel_fb: &[Vec<f32>],
    fft: &Arc<dyn rustfft::Fft<f32>>,
) -> Array2<f32> {
    let win_len = 400usize;
    let hop_len = 160usize;
    let n_fft = 512usize;
    let n_bins = n_fft / 2 + 1;
    let n_mels = mel_fb.len();

    if audio.len() < win_len {
        return Array2::zeros((0, n_mels));
    }
    let n_frames = (audio.len() - win_len) / hop_len + 1;

    // Povey/Hamming window
    let window: Vec<f32> = (0..win_len)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f32 / (win_len - 1) as f32).cos())
        .collect();

    // Precompute sparse non-zero ranges per mel bin (each triangular filter covers only ~5-20 bins)
    let sparse_fb: Vec<(usize, &[f32])> = mel_fb
        .iter()
        .map(|row| {
            let start = row.iter().position(|&v| v > 0.0).unwrap_or(0);
            let end = row.iter().rposition(|&v| v > 0.0).map(|i| i + 1).unwrap_or(start);
            (start, &row[start..end])
        })
        .collect();

    let mut feats = Array2::<f32>::zeros((n_frames, n_mels));
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let mut power = vec![0.0f32; n_bins];

    for fi in 0..n_frames {
        let start = fi * hop_len;
        let frame = &audio[start..start + win_len];

        // Remove DC offset & scale to int16 range (WeSpeaker `normalize_samples: 0`)
        let mean = frame.iter().copied().sum::<f32>() / win_len as f32;
        let mut prev = (frame[0] - mean) * 32768.0;
        for j in 0..win_len {
            let cur = (frame[j] - mean) * 32768.0;
            let pre = if j == 0 { cur - 0.97 * cur } else { cur - 0.97 * prev };
            prev = cur;
            buf[j] = Complex::new(pre * window[j], 0.0);
        }
        buf[win_len..n_fft].fill(Complex::new(0.0, 0.0));

        fft.process(&mut buf);
        for k in 0..n_bins {
            power[k] = buf[k].norm_sqr();
        }
        for (m, &(k0, weights)) in sparse_fb.iter().enumerate() {
            let mut sum = 0.0f32;
            let p_slice = &power[k0..k0 + weights.len()];
            for (&w, &p) in weights.iter().zip(p_slice.iter()) {
                sum += w * p;
            }
            feats[(fi, m)] = sum.max(1e-10).ln();
        }
    }

    // Global mean subtraction per mel bin (`feature_normalize_type: global-mean`)
    for m in 0..n_mels {
        let mean: f32 = (0..n_frames).map(|t| feats[(t, m)]).sum::<f32>() / n_frames as f32;
        for t in 0..n_frames {
            feats[(t, m)] -= mean;
        }
    }

    feats
}

/// WeSpeaker's 80-band Fbank for 16 kHz audio, as the speaker models expect.
pub fn wespeaker_fbank(audio: &[f32]) -> Array2<f32> {
    compute_kaldi_fbank_80(
        audio,
        &build_mel_filterbank(80, 512, 16000.0, 20.0, 7600.0),
        &FftPlanner::new().plan_fft_forward(512),
    )
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
