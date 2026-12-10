//! CPU sampling of the target's final FP32 logits, only in opt-in requests.
use std::hash::{BuildHasher, RandomState};

#[derive(Debug)]
pub(crate) struct Config {
    temperature: f64,
    top_p: f64,
    repeat_penalty: f64,
    seed: Option<u64>,
}

impl Config {
    pub(crate) fn from_options(temperature: Option<f64>, top_p: Option<f64>, repeat_penalty: Option<f64>, seed: Option<u64>)
        -> Result<Option<Self>, String>
    {
        let temperature = temperature.unwrap_or(0.0);
        if temperature <= 0.0 { return Ok(None); }
        if !temperature.is_finite() { return Err("temperature must be finite".into()); }
        let top_p = top_p.unwrap_or(1.0);
        if !(0.0 < top_p && top_p <= 1.0) { return Err("top_p must be in (0, 1]".into()); }
        let repeat_penalty = repeat_penalty.unwrap_or(1.0);
        if !repeat_penalty.is_finite() || repeat_penalty < 1.0 { return Err("repeat_penalty must be finite and >= 1".into()); }
        Ok(Some(Self { temperature, top_p, repeat_penalty, seed }))
    }
}

pub(crate) struct Sampler {
    config: Config,
    seen: Vec<bool>,
    weights: Vec<(usize, f64)>,
    rng: u64,
}

impl Sampler {
    pub(crate) fn new(config: Config, vocab: usize, prompt: &[usize]) -> Self {
        let rng = config.seed.unwrap_or_else(|| RandomState::new().hash_one(0u8));
        let mut sampler = Self { config, seen: vec![false; vocab], weights: Vec::with_capacity(vocab), rng };
        for &token in prompt { sampler.observe(token); }
        sampler
    }

    pub(crate) fn observe(&mut self, token: usize) { self.seen[token] = true; }

    pub(crate) fn draw(&mut self, logits: &[f32]) -> Result<usize, String> {
        // SplitMix64; the high 53 bits give a uniform value in [0, 1).
        self.rng = self.rng.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.rng ^ (self.rng >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        self.draw_at(logits, ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64))
    }

    fn draw_at(&mut self, logits: &[f32], uniform: f64) -> Result<usize, String> {
        assert_eq!(logits.len(), self.seen.len());
        let mut peak = f64::NEG_INFINITY;
        self.weights.clear();
        for (id, &raw) in logits.iter().enumerate() {
            if raw == f32::NEG_INFINITY { continue; }
            if !raw.is_finite() { return Err("Non-finite target logits in sampling".into()); }
            let mut logit = f64::from(raw);
            if self.seen[id] {
                logit = if logit < 0.0 { logit * self.config.repeat_penalty } else { logit / self.config.repeat_penalty };
            }
            peak = peak.max(logit);
            if logit.is_finite() { self.weights.push((id, logit)); }
        }
        if self.weights.is_empty() { return Err("No finite target logits to sample".into()); }
        if self.config.top_p < 1.0 {
            // Sort logits, not rounded exp() values; equal logits keep ascending IDs.
            self.weights.sort_unstable_by(|(a, x), (b, y)| y.partial_cmp(x).unwrap().then(a.cmp(b)));
        }
        let mut total = 0.0;
        for (_, w) in &mut self.weights {
            // Subtract before temperature scaling to keep tiny temperatures stable.
            *w = ((*w - peak) / self.config.temperature).exp();
            total += *w;
        }
        let mut retained = self.weights.as_slice();
        if self.config.top_p < 1.0 {
            let cutoff = total * self.config.top_p;
            let mut mass = 0.0;
            let count = retained.iter().position(|&(_, w)| { mass += w; mass >= cutoff }).map_or(retained.len(), |i| i + 1);
            retained = &retained[..count];
            total = mass;
        }
        let pick = uniform * total;
        let mut cumulative = 0.0;
        let mut last = retained[0].0;
        for &(id, w) in retained {
            cumulative += w;
            if w > 0.0 { last = id; }
            if cumulative > pick { return Ok(id); }
        }
        Ok(last) // Rounding at the top of the interval.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_does_not_consult_other_sampling_options() {
        for temperature in [None, Some(0.0), Some(-0.1)] {
            assert!(Config::from_options(temperature, Some(0.0), Some(0.0), None).unwrap().is_none());
        }
        assert!(Config::from_options(Some(1.0), Some(0.0), None, None).is_err());
        assert!(Config::from_options(Some(1.0), None, Some(0.5), None).is_err());
    }

    #[test]
    fn nucleus_includes_boundary_and_penalizes_repeats_once() {
        let cfg = |top_p, penalty| Config::from_options(Some(1.0), Some(top_p), penalty, None).unwrap().unwrap();
        let mut sampler = Sampler::new(cfg(0.6, None), 3, &[]);
        assert_eq!(sampler.draw_at(&[0.0; 3], 0.49), Ok(0));
        assert_eq!(sampler.draw_at(&[0.0; 3], 0.99), Ok(1));
        let mut sampler = Sampler::new(cfg(0.01, Some(2.0)), 2, &[0, 0]);
        assert_eq!(sampler.draw_at(&[4.0, 1.9], 0.0), Ok(0));
        assert_eq!(sampler.draw_at(&[4.0, 2.1], 0.0), Ok(1));
        assert_eq!(sampler.draw_at(&[-2.0, -3.0], 0.0), Ok(1));
        sampler.observe(1);
        assert_eq!(sampler.draw_at(&[-2.0, -3.0], 0.0), Ok(0));
    }

    #[test]
    fn tiny_temperature_and_seeded_draws_are_stable() {
        let cfg = |temperature, seed| Config::from_options(Some(temperature), None, None, seed).unwrap().unwrap();
        let mut cold = Sampler::new(cfg(1e-300, None), 3, &[]);
        assert_eq!(cold.draw_at(&[f32::NEG_INFINITY, 1e30, 1e29], 0.99999), Ok(1));
        let make = || Sampler::new(cfg(1.0, Some(42)), 3, &[]);
        let mut a = make();
        let mut b = make();
        for _ in 0..10 { assert_eq!(a.draw(&[0.0; 3]), b.draw(&[0.0; 3])); }
        assert!(a.draw(&[f32::NEG_INFINITY; 3]).is_err());
    }
}
