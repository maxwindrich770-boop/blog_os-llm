//! Token sampling: temperature + top-p (nucleus), xorshift RNG.
//! Port of llama2.c's `Sampler`.

use super::model::softmax;
use alloc::vec::Vec;

pub struct Sampler {
    temperature: f32,
    topp: f32,
    rng: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Sampler {
        Sampler {
            temperature: 1.0,
            topp: 0.9,
            rng: seed.max(1), // xorshift must not start at 0
        }
    }

    fn random_f32(&mut self) -> f32 {
        // xorshift64*, top 24 bits -> [0, 1)
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let r = self.rng.wrapping_mul(0x2545F4914F6CDD1D);
        (r >> 40) as f32 / 16777216.0
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature == 0.0 {
            // Greedy argmax.
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            return best;
        }

        for v in logits.iter_mut() {
            *v /= self.temperature;
        }
        softmax(logits);
        let coin = self.random_f32();

        // Top-p: sort candidates above the cutoff, sample from the smallest
        // prefix whose cumulative probability exceeds topp.
        let cutoff = (1.0 - self.topp) / (logits.len() - 1) as f32;
        let mut candidates: Vec<(f32, usize)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, p)| p >= cutoff)
            .map(|(i, p)| (p, i))
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        // Truncate to the smallest prefix with cumulative probability > topp,
        // then sample within that renormalized mass.
        let mut truncated = 0.0;
        let mut last = candidates.len() - 1;
        for (i, &(p, _)) in candidates.iter().enumerate() {
            truncated += p;
            if truncated > self.topp {
                last = i;
                break;
            }
        }

        let target = coin * truncated;
        let mut acc = 0.0;
        for &(p, i) in candidates.iter().take(last + 1) {
            acc += p;
            if acc > target {
                return i;
            }
        }
        candidates[last].1
    }
}
