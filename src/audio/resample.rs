/// Changes the sample rate of audio that arrives in pieces. The result doesn't depend on how it was
/// cut up, and long recordings don't drift. Going down, a windowed sinc keeps out what the new rate
/// has no room for, which would come back as a wrong tone. Going up is linear between samples.
pub struct Resampler {
    /// Input samples for each output sample, as a fraction.
    step: (u64, u64),
    /// How many samples count on each side.
    half: usize,
    /// So many places between two samples have weights of their own, `2 * half` each.
    places: u64,
    weights: Vec<f32>,
    /// The end of the input so far, as much as is still needed. The first sample also stands for what
    /// was before it, and the last one for what comes after.
    recent: Vec<f32>,
    /// Where the next output sample is: the first sample in `recent` that counts, and how far it is
    /// past the middle one, in parts of `step.1`.
    at: usize,
    past: u64,
    /// Input samples dropped from the front of `recent`, and output samples made so far.
    dropped: u64,
    made: u64,
}

impl Resampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Self {
        let (from, to) = if from_rate == 0 || to_rate == 0 { (1, 1) } else { (from_rate as u64, to_rate as u64) };
        let both = common(from, to);
        let step = (from / both, to / both);
        let ratio = from as f64 / to as f64;
        // Nobody hears a thousandth of a sample, and odd rates would need megabytes.
        let places = step.1.min(1024);
        let half = if ratio > 1.0 { ((16.0 * ratio).ceil() as usize).next_multiple_of(8).min(4096) } else { 1 };
        let mut weights = Vec::with_capacity(places as usize * 2 * half);
        for place in 0..places {
            let past = place as f64 / places as f64;
            let own = (0..2 * half).map(|i| {
                let away = i as f64 + 1.0 - half as f64 - past;
                if ratio > 1.0 { sinc(away * 0.94 / ratio) * kaiser(away / half as f64) } else { 1.0 - away.abs() }
            });
            let own: Vec<f64> = own.collect();
            let sum: f64 = own.iter().sum();
            weights.extend(own.iter().map(|w| (w / sum) as f32));
        }
        Self { step, half, places, weights, recent: Vec::new(), at: 0, past: 0, dropped: 0, made: 0 }
    }

    /// Adds mono input and appends the output that is ready.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        // Damaged files have samples that are no number or far too big, and one would spoil all around it.
        let input = input.iter().map(|s| if s.abs() < 1e6 { *s } else { 0.0 });
        if self.step.0 == self.step.1 {
            out.extend(input);
            return;
        }
        if self.dropped == 0 && self.recent.is_empty() {
            let first = input.clone().next();
            self.recent.resize(first.map_or(0, |_| self.half - 1), first.unwrap_or(0.0));
        }
        self.recent.extend(input);
        self.make(u64::MAX, out);
        let unused = self.at.min(self.recent.len());
        // Moving the rest to the front costs more than it saves after every small packet.
        if unused > 4096 {
            self.recent.drain(..unused);
            self.at -= unused;
            self.dropped += unused as u64;
        }
    }

    /// Appends what is left when the input ends.
    pub fn finish(mut self, out: &mut Vec<f32>) {
        let total = (self.dropped + self.recent.len() as u64).saturating_sub(self.half as u64 - 1);
        self.recent.resize(self.recent.len() + self.half, self.recent.last().copied().unwrap_or(0.0));
        self.make((total * self.step.1).div_ceil(self.step.0), out);
    }

    /// Makes what the input is there for, but not more than `most` in all.
    fn make(&mut self, most: u64, out: &mut Vec<f32>) {
        let count = 2 * self.half;
        let (whole, part) = ((self.step.0 / self.step.1) as usize, self.step.0 % self.step.1);
        while self.made < most {
            let Some(samples) = self.recent.get(self.at..self.at + count) else { break };
            let place = if self.places == self.step.1 { self.past } else { self.past * self.places / self.step.1 } as usize;
            out.push(sum_of_products(samples, &self.weights[place * count..][..count]));
            self.made += 1;
            self.at += whole;
            self.past += part;
            if self.past >= self.step.1 {
                self.past -= self.step.1;
                self.at += 1;
            }
        }
    }
}

fn common(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { common(b, a % b) }
}

fn sinc(x: f64) -> f64 {
    let x = x * std::f64::consts::PI;
    if x.abs() < 1e-9 { 1.0 } else { x.sin() / x }
}

/// A window that is 1 in the middle and ends at -1 and 1. What the filter keeps out is 70 dB quieter.
fn kaiser(x: f64) -> f64 {
    let bessel = |x: f64| {
        let (mut sum, mut term) = (1.0, 1.0);
        for k in 1..40 {
            term *= (x / 2.0 / k as f64).powi(2);
            sum += term;
        }
        sum
    };
    bessel(7.0 * (1.0 - x * x).max(0.0).sqrt()) / bessel(7.0)
}

/// In sixteen sums side by side, which the processor does four or more at a time.
#[inline]
fn sum_of_products(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let mut fours = [0.0f32; 4];
    for i in 0..16 {
        fours[i % 4] += sums[i];
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    fours.iter().sum::<f32>() + rest
}

/// Resamples a whole recording at once.
pub fn resample(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    let mut resampler = Resampler::new(from_rate, to_rate);
    let mut out = Vec::with_capacity((input.len() as u64 * resampler.step.1 / resampler.step.0) as usize + 1);
    resampler.push(input, &mut out);
    resampler.finish(&mut out);
    out
}

#[test]
fn pieces_give_the_same_audio_as_the_whole() {
    let input: Vec<f32> = (0..50_000).map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0).collect();
    for rate in [8_000, 11_025, 16_000, 22_050, 24_000, 44_100, 44_101, 48_000, 96_000, 192_000] {
        for len in [0, 1, 2, 3, 5, 479, 50_000] {
            let whole = resample(&input[..len], rate, 16_000);
            assert_eq!(whole.len(), (len as f64 * 16_000.0 / rate as f64).ceil() as usize, "{rate} Hz, {len} samples");
            for piece in [1, 7, 441, 480, 4096] {
                let (mut resampler, mut out) = (Resampler::new(rate, 16_000), Vec::new());
                input[..len].chunks(piece).for_each(|c| resampler.push(c, &mut out));
                resampler.finish(&mut out);
                assert!(out == whole, "{rate} Hz, {len} samples, pieces of {piece}");
            }
        }
    }
    // Whatever a damaged file says.
    for rate in [0, 1, 7, 999_983, u32::MAX] {
        assert!(resample(&input, rate, 16_000).len() <= 50_000 * 16_000);
    }
}

#[test]
fn a_tone_keeps_its_place_and_one_too_high_is_kept_out() {
    let tone = |hz: f64, rate: u32| -> Vec<f32> { (0..rate).map(|i| (i as f64 * hz * std::f64::consts::TAU / rate as f64).sin() as f32).collect() };
    for rate in [22_050, 24_000, 44_100, 48_000, 96_000, 192_000] {
        for hz in [100.0, 1_000.0, 4_000.0, 6_000.0] {
            let (found, want) = (resample(&tone(hz, rate), rate, 16_000), tone(hz, 16_000));
            let off = (100..15_900).map(|i| (found[i] - want[i]).abs()).fold(0.0, f32::max);
            assert!(off < 0.01, "{hz} Hz at {rate} Hz: {off}");
        }
        for hz in [9_000.0, 10_500.0] {
            let loudest = resample(&tone(hz, rate), rate, 16_000)[100..15_900].iter().fold(0.0f32, |m, s| m.max(s.abs()));
            assert!(loudest < 0.01, "{hz} Hz at {rate} Hz: {loudest}");
        }
    }
}

#[test]
fn a_damaged_sample_spoils_nothing_around_it() {
    for rate in [8_000, 16_000, 44_100, 48_000] {
        let mut input = vec![0.25f32; 9_000];
        for (i, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN].into_iter().enumerate() {
            input[i * 2_000] = bad;
        }
        let out = resample(&input, rate, 16_000);
        assert!(out.iter().all(|s| s.abs() < 1.0), "{rate} Hz");
        assert!(out.iter().filter(|s| (**s - 0.25).abs() > 0.01).count() < 200, "{rate} Hz");
    }
}

/// Two hours at 48 kHz, as they come from a file.
#[test]
#[ignore = "measures"]
fn time_to_resample_two_hours() {
    let minute: Vec<f32> = (0..48_000 * 60).map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0).collect();
    for rate in [48_000, 44_100] {
        let (started, mut resampler, mut out) = (std::time::Instant::now(), Resampler::new(rate, 16_000), Vec::new());
        for _ in 0..120 {
            out.clear();
            minute.chunks(1024).for_each(|c| resampler.push(c, &mut out));
        }
        println!("{rate} Hz: {:.3} s", started.elapsed().as_secs_f64());    }
}
