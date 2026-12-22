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
