//! Voice profiles: recognizing the same person across recordings.
//!
//! A profile is a unit-length WeSpeaker embedding of someone's voice, made with
//! the same model the diarizer uses, so profiles and speaker groups compare
//! directly by cosine similarity. Storing and naming profiles is up to the app.
use crate::{
    compute::Session,
    diarize::SpeakerSpan,
    features::{dot, l2_normalize, wespeaker_fbank},
    models::resolve_diarization_models,
};
use anyhow::{anyhow, ensure, Result};
use ort::value::TensorRef;

const RATE: usize = 16_000;

/// The model behind [`VoiceEncoder`]. Profiles made by another one can't be compared, so save
/// this with them, and change it here when the model changes.
pub const VOICE_MODEL: &str = "wespeaker-resnet34";
/// How many numbers a profile made by it has.
pub const VOICE_SIZE: usize = 256;

/// Turns speech into a voice embedding.
pub struct VoiceEncoder {
    session: Session,
}

impl VoiceEncoder {
    pub fn new(cpu_threads: usize, use_gpu: bool) -> Result<Self> {
        let (_, embedder) = resolve_diarization_models()
            .ok_or_else(|| anyhow!("Speaker models not found. Install Speaker Identification in Models."))?;
        Ok(Self {
            session: Session::new(&embedder, cpu_threads, use_gpu)?,
        })
    }

    /// Embeds one voice from at least 0.2 s of 16 kHz mono speech.
    pub fn embed(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        ensure!(audio.len() >= RATE / 5, "Not enough speech for a voice sample");
        let fbank = wespeaker_fbank(audio);
        ensure!(fbank.nrows() >= 10, "Not enough speech for a voice sample");
        let input = fbank.insert_axis(ndarray::Axis(0));
        let out = self.session.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
        let mut v = out[0].try_extract_tensor::<f32>()?.1.to_vec();
        l2_normalize(&mut v);
        debug_assert_eq!(v.len(), VOICE_SIZE);
        ensure!((dot(&v, &v) - 1.0).abs() < 0.01, "Unusable voice sample");
        Ok(v)
    }
}

/// The closest profile to `voice` whose similarity reaches `threshold`.
pub fn best_match<'a>(
    profiles: impl IntoIterator<Item = (&'a String, &'a Vec<f32>)>,
    voice: &[f32],
    threshold: f32,
) -> Option<(&'a str, f32)> {
    profiles
        .into_iter()
        .filter(|(_, p)| p.len() == voice.len())
        .map(|(name, p)| (name.as_str(), dot(p, voice)))
        .filter(|(_, s)| *s >= threshold)
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Up to `max_secs` of one speaker's audio, longest stretches first. Each
/// stretch adds at most 3 s, and parts where another voice speaks are skipped
/// unless there is nothing else.
pub fn voice_sample(audio: &[f32], spans: &[SpeakerSpan], speaker: usize, max_secs: f64) -> Vec<f32> {
    let limit = (max_secs * RATE as f64) as usize;
    let mut own: Vec<&SpeakerSpan> = spans.iter().filter(|s| s.speaker == speaker).collect();
    own.sort_by(|a, b| (b.end - b.start).total_cmp(&(a.end - a.start)));
    let mut sample = Vec::new();
    for solo in [true, false] {
        for s in &own {
            if sample.len() >= limit {
                return sample;
            }
            let crowded = spans
                .iter()
                .any(|o| o.speaker != speaker && o.start < s.end && o.end > s.start);
            if crowded == solo {
                continue;
            }
            let a = ((s.start.max(0.0) * RATE as f64) as usize).min(audio.len());
            let b = ((s.end.max(0.0).min(s.start.max(0.0) + 3.0) * RATE as f64) as usize).min(audio.len());
            if b <= a {
                continue;
            }
            sample.extend_from_slice(&audio[a..b.min(a + limit - sample.len())]);
        }
        if sample.len() >= RATE {
            break;
        }
    }
    sample
}

#[cfg(test)]
mod tests {
    use super::*;
    fn span(start: f64, end: f64, speaker: usize) -> SpeakerSpan {
        SpeakerSpan { start, end, speaker }
    }
    #[test]
    fn sample_prefers_solo_speech_and_caps_each_stretch() {
        let audio: Vec<f32> = (0..20 * RATE).map(|i| i as f32).collect();
        // 2 s of solo speech is enough: the crowded stretch is left out.
        let spans = [span(0.0, 5.0, 0), span(4.0, 6.0, 1), span(10.0, 12.0, 0)];
        let s = voice_sample(&audio, &spans, 0, 10.0);
        assert_eq!(s.len(), 2 * RATE);
        assert_eq!(s[0], (10 * RATE) as f32);
        // Under 1 s of solo speech: add the crowded stretch, capped at 3 s.
        let spans = [span(0.0, 5.0, 0), span(4.0, 6.0, 1), span(10.0, 10.5, 0)];
        let s = voice_sample(&audio, &spans, 0, 10.0);
        assert_eq!(s.len(), RATE / 2 + 3 * RATE);
    }
    #[test]
    fn match_needs_the_threshold() {
        let profiles = [("Ana".to_string(), vec![1.0, 0.0]), ("Ben".to_string(), vec![0.0, 1.0])];
        let found = best_match(profiles.iter().map(|(a, b)| (a, b)), &[0.8, 0.6], 0.5);
        assert_eq!(found.map(|f| f.0), Some("Ana"));
        assert!(best_match(profiles.iter().map(|(a, b)| (a, b)), &[0.8, 0.6], 0.9).is_none());
    }
}
