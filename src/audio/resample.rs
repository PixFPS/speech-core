/// Changes the sample rate of audio that arrives in pieces. The result doesn't depend on how
/// it was cut up, so long recordings don't drift: linear between samples, or the average of a
/// window when going down far (such as 48 to 16 kHz), which keeps aliasing out.
pub struct Resampler {
    ratio: f64,
    /// The end of the input so far, as much as is still needed.
    recent: Vec<f32>,
    /// Input samples dropped from the front of `recent`.
    dropped: usize,
    /// Output samples made so far.
    made: usize,
}

impl Resampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Self {
        let ratio = if from_rate == 0 || to_rate == 0 { 1.0 } else { from_rate as f64 / to_rate as f64 };
        Self { ratio, recent: Vec::new(), dropped: 0, made: 0 }
    }

    /// Adds mono input and appends the output that is ready.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.ratio == 1.0 {
            out.extend_from_slice(input);
            return;
        }
        self.recent.extend_from_slice(input);
        let total = self.dropped + self.recent.len();
        while self.window(self.made).1 < total as f64 {
            out.push(self.sample(self.made, total - 1));
            self.made += 1;
        }
        let unused = (self.window(self.made).0 as usize).clamp(self.dropped, total) - self.dropped;
        // Moving the rest to the front costs more than it saves after every small packet.
        if unused > 4096 {
            self.recent.drain(..unused);
            self.dropped += unused;
        }
    }

    /// Appends what is left when the input ends.
    pub fn finish(self, out: &mut Vec<f32>) {
        let total = self.dropped + self.recent.len();
        for i in self.made..(total as f64 / self.ratio).ceil() as usize {
            out.push(self.sample(i, total - 1));
        }
    }

    /// The first and last input position that output `i` is made from.
    fn window(&self, i: usize) -> (f64, f64) {
        let center = i as f64 * self.ratio;
        if self.ratio > 1.5 {
            let half = (self.ratio * 0.5).max(1.0);
            ((center - half).max(0.0).floor(), (center + half).ceil())
        } else {
            (center.floor(), center.floor() + 1.0)
        }
    }

    fn sample(&self, i: usize, last: usize) -> f32 {
        let (from, to) = self.window(i);
        let (from, to) = ((from as usize).min(last) - self.dropped, (to as usize).min(last) - self.dropped);
        if self.ratio > 1.5 {
            let window = &self.recent[from..=to];
            window.iter().sum::<f32>() / window.len() as f32
        } else {
            let part = (i as f64 * self.ratio).fract() as f32;
            self.recent[from] * (1.0 - part) + self.recent[to] * part
        }
    }
}

/// Resamples a whole recording at once.
pub fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    let mut resampler = Resampler::new(from_rate, to_rate);
    let mut out = Vec::with_capacity((input.len() as f64 / resampler.ratio) as usize + 1);
    resampler.push(input, &mut out);
    resampler.finish(&mut out);
    out
}

#[test]
fn pieces_give_the_same_audio_as_the_whole() {
    let input: Vec<f32> = (0..50_000).map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0).collect();
    for rate in [8_000, 11_025, 16_000, 22_050, 24_000, 44_100, 48_000, 96_000, 192_000] {
        for len in [0, 1, 2, 3, 5, 479, 50_000] {
            let whole = resample_linear(&input[..len], rate, 16_000);
            assert_eq!(whole.len(), (len as f64 * 16_000.0 / rate as f64).ceil() as usize, "{rate} Hz, {len} samples");
            for piece in [1, 7, 441, 480, 4096] {
                let (mut resampler, mut out) = (Resampler::new(rate, 16_000), Vec::new());
                input[..len].chunks(piece).for_each(|c| resampler.push(c, &mut out));
                resampler.finish(&mut out);
                assert!(out == whole, "{rate} Hz, {len} samples, pieces of {piece}");
            }
        }
    }
}
