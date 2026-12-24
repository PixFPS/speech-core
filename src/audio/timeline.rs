//! Puts decoded audio where the file says it belongs, so a track stays in step with the video
//! and with the file's other tracks.
use super::resample::Resampler;
use super::TARGET_SAMPLE_RATE;

/// A track's start is left alone within this. Encoders add a lead-in of 20 to 50 ms, which
/// has always been part of the audio.
const START_SLACK_SECS: f64 = 0.05;
/// Recorders' timestamps wander by less than this around the audio's real time.
const JITTER_SECS: f64 = 0.1;
/// Where a file is known to be damaged, a smaller step already means lost audio.
const DAMAGED_JITTER_SECS: f64 = 0.04;
/// The most silence to add on the word of timestamps alone. One broken timestamp must not
/// turn a short file into hours of nothing.
pub const MAX_SILENCE_SECS: f64 = 3600.0;
const CHUNK: usize = 1 << 20;

/// 16 kHz mono audio in the making. In chunks, because growing one long buffer would need
/// twice the memory for a moment.
#[derive(Default)]
pub struct Audio {
    chunks: Vec<Vec<f32>>,
    resampler: Option<(u32, Resampler)>,
    /// Seconds put in so far, silence included.
    pub secs: f64,
    /// Seconds of real audio among them.
    pub real_secs: f64,
}

impl Audio {
    pub fn push(&mut self, mono: &[f32], rate: u32) {
        self.add(mono, rate);
        self.real_secs += mono.len() as f64 / rate.max(1) as f64;
    }

    /// Stands in for audio that is there but can't be decoded.
    pub fn push_silence(&mut self, secs: f64) {
        let rate = self.resampler.as_ref().map_or(TARGET_SAMPLE_RATE, |(rate, _)| *rate);
        self.add(&vec![0.0; (secs * rate as f64).round() as usize], rate);
    }

    /// Counts time without keeping any audio.
    pub fn skip(&mut self, secs: f64) {
        self.secs += secs;
    }

    /// Puts another file's audio after this one.
    pub fn append(&mut self, mut next: Audio) {
        self.flush();
        next.flush();
        self.chunks.append(&mut next.chunks);
        self.secs += next.secs;
        self.real_secs += next.real_secs;
    }

    fn add(&mut self, mono: &[f32], rate: u32) {
        if self.resampler.as_ref().is_none_or(|(from, _)| *from != rate) {
            self.flush();
            self.resampler = Some((rate, Resampler::new(rate, TARGET_SAMPLE_RATE)));
        }
        for piece in mono.chunks(CHUNK / 16) {
            if self.chunks.last().is_none_or(|c| c.len() > CHUNK) {
                self.chunks.push(Vec::with_capacity(CHUNK + CHUNK / 4));
            }
            if let (Some((_, resampler)), Some(chunk)) = (&mut self.resampler, self.chunks.last_mut()) {
                resampler.push(piece, chunk);
            }
        }
        self.secs += mono.len() as f64 / rate.max(1) as f64;
    }

    fn flush(&mut self) {
        if let (Some((_, resampler)), Some(chunk)) = (self.resampler.take(), self.chunks.last_mut()) {
            resampler.finish(chunk);
        }
    }

    /// The finished audio, with silence added or samples left out where `changes` says:
    /// seconds into the audio, and seconds to add (or, if negative, to leave out).
    pub fn finish(mut self, changes: &[(f64, f64)]) -> Vec<f32> {
        self.flush();
        let samples = |secs: f64| (secs * TARGET_SAMPLE_RATE as f64).round() as i64;
        let len: usize = self.chunks.iter().map(Vec::len).sum();
        let added: i64 = changes.iter().map(|(_, by)| samples(*by).max(0)).sum();
        let mut out = Vec::with_capacity(len + added as usize);
        let (mut at, mut leave_out) = (0, 0);
        let mut changes = changes.iter().map(|(at, by)| ((samples(*at).max(0) as usize).min(len), samples(*by))).peekable();
        // Each chunk is freed once it is copied.
        for chunk in self.chunks {
            let mut rest = &chunk[..];
            loop {
                while let Some((_, by)) = changes.next_if(|(when, _)| *when <= at) {
                    out.resize(out.len() + by.max(0) as usize, 0.0);
                    leave_out += (-by).max(0) as usize;
                }
                if rest.is_empty() {
                    break;
                }
                let next = changes.peek().map_or(usize::MAX, |(when, _)| when - at);
                let (now, later) = rest.split_at(rest.len().min(next));
                let skip = leave_out.min(now.len());
                out.extend_from_slice(&now[skip..]);
                leave_out -= skip;
                at += now.len();
                rest = later;
            }
        }
        out.extend(std::iter::repeat_n(0.0, changes.map(|(_, by)| by.max(0) as usize).sum()));
        out
    }
}

/// What one packet says: its time in the file, and how much audio came before it.
#[derive(Clone, Copy)]
pub struct Mark {
    pub time: f64,
    pub at: f64,
}

#[derive(Clone, Default)]
pub struct Placement {
    pub changes: Vec<(f64, f64)>,
    /// Seconds of silence added inside the track, and where the first of it is.
    pub gaps: f64,
    pub first_gap: Option<f64>,
    /// From here on, times may be too early: the timestamps ask for more silence than is
    /// believable.
    pub unsure_from: Option<f64>,
}

impl Placement {
    pub fn added(&self) -> f64 {
        self.changes.iter().map(|(_, by)| by).sum()
    }

    /// Where a point in the decoded audio ends up.
    pub fn shown_at(&self, at: f64) -> f64 {
        at + self.changes.iter().filter(|(when, _)| *when <= at).map(|(_, by)| by).sum::<f64>()
    }
}

/// Works out where silence belongs. `file_start` is time zero, `lead_in` what the encoder put
/// before the track's real start, and `length` how long the file says it is.
pub fn place(marks: &[Mark], file_start: f64, lead_in: f64, length: Option<f64>, damaged: bool) -> Placement {
    let mut placement = Placement::default();
    let believable = |m: &&Mark| length.is_none_or(|length| m.time - file_start <= length + 1.0);
    let marks = rising(marks.iter().filter(believable).copied());
    let Some(first) = marks.first() else { return placement };
    let limit = length.unwrap_or(f64::MAX).min(MAX_SILENCE_SECS.max(length.unwrap_or(0.0)));

    let start = first.time - first.at - file_start - lead_in;
    if start > limit {
        placement.unsure_from = Some(0.0);
    } else if start.abs() > START_SLACK_SECS {
        placement.changes.push((0.0, start));
    }
    let late = |m: &Mark| (m.time - first.time) - (m.at - first.at);
    // Some decoders give nothing for the first packet and lag behind by that much.
    let lag = match marks.get(1) {
        Some(second) if second.at == first.at => {
            marks.iter().find(|m| m.at > first.at).map_or(0.0, |m| late(m).clamp(0.0, JITTER_SECS))
        }
        _ => 0.0,
    };
    let jitter = if damaged { DAMAGED_JITTER_SECS } else { JITTER_SECS };
    for mark in &marks {
        let gap = late(mark) - lag - placement.gaps;
        if gap <= jitter {
            continue;
        }
        let shown_at = mark.at + placement.added();
        if placement.gaps + gap > limit {
            placement.unsure_from.get_or_insert(shown_at);
            break;
        }
        placement.changes.push((mark.at, gap));
        placement.gaps += gap;
        placement.first_gap.get_or_insert(shown_at);
    }
    placement
}

/// The longest run of marks whose times never go back. A broken timestamp, too early or too
/// late, isn't part of it.
fn rising(marks: impl Iterator<Item = Mark>) -> Vec<Mark> {
    let marks: Vec<Mark> = marks.filter(|m| m.time.is_finite()).collect();
    if marks.windows(2).all(|pair| pair[0].time <= pair[1].time) {
        return marks;
    }
    // For each length, the mark that ends such a run earliest.
    let mut ends: Vec<usize> = Vec::new();
    let mut before = vec![usize::MAX; marks.len()];
    for (i, mark) in marks.iter().enumerate() {
        let len = ends.partition_point(|&end| marks[end].time <= mark.time);
        if len > 0 {
            before[i] = ends[len - 1];
        }
        if len == ends.len() { ends.push(i) } else { ends[len] = i }
    }
    let mut run: Vec<Mark> = std::iter::successors(ends.last().copied(), |&i| Some(before[i]).filter(|&b| b != usize::MAX)).map(|i| marks[i]).collect();
    run.reverse();
    run
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 20 ms packets back to back, as in a good file.
    fn steady(count: usize) -> Vec<Mark> {
        (0..count).map(|i| Mark { time: i as f64 * 0.02, at: i as f64 * 0.02 }).collect()
    }

    #[test]
    fn jitter_and_rounding_change_nothing() {
        let mut marks = steady(5000);
        for (i, mark) in marks.iter_mut().enumerate() {
            mark.time = ((mark.time + [0.0, 0.031, -0.02, 0.055, 0.008][i % 5]) * 1000.0).round() / 1000.0;
        }
        for damaged in [false, true] {
            let placed = place(&marks, 0.0, 0.021, None, damaged);
            assert!(damaged || placed.changes.is_empty(), "{:?}", placed.changes);
            assert!(placed.added() < 0.06);
        }
    }

    #[test]
    fn a_broken_timestamp_adds_no_silence() {
        for broken in [36_000.0, -5.0, 0.0] {
            for packets in [500..501, 500..550] {
                let mut marks = steady(1000);
                marks[packets].iter_mut().for_each(|m| m.time = broken);
                let placed = place(&marks, 0.0, 0.0, None, true);
                assert!(placed.changes.is_empty() && placed.unsure_from.is_none(), "{broken}: {:?}", placed.changes);
            }
        }
        // Nothing after it says it is wrong, so the limit has to.
        let mut marks = steady(1000);
        marks[900..].iter_mut().for_each(|m| m.time += 36_000.0);
        let placed = place(&marks, 0.0, 0.0, None, false);
        assert!(placed.changes.is_empty());
        assert_eq!(placed.unsure_from, Some(18.0));
        assert!(place(&marks, 0.0, 0.0, Some(20.0), false).unsure_from.is_none());
    }

    #[test]
    fn gaps_and_late_starts_are_filled_and_lead_in_is_left_out() {
        let mut marks = steady(100);
        marks.iter_mut().for_each(|m| m.time += 3.0);
        marks[50..].iter_mut().for_each(|m| m.time += 1.5);
        let placed = place(&marks, 0.0, 0.0, None, false);
        assert_eq!(placed.changes.len(), 2);
        let mut audio = Audio::default();
        audio.push(&vec![0.5; 32_000], 16_000);
        let out = audio.finish(&placed.changes);
        assert_eq!(out.len(), 48_000 + 32_000 + 24_000);
        assert!(out[..48_000].iter().chain(&out[64_000..88_000]).all(|s| *s == 0.0));
        assert!(out[48_000..64_000].iter().chain(&out[88_000..]).all(|s| *s == 0.5));
        // 128 ms before the start, as in 8 kHz AAC.
        let mut audio = Audio::default();
        audio.push(&vec![0.5; 32_000], 16_000);
        assert_eq!(audio.finish(&place(&steady(100), 0.0, 0.128, None, false).changes).len(), 32_000 - 2048);
    }
}
