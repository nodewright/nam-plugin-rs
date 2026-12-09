//! Allocation-free smooth guitar input noise gate.

use crate::calibration::db_to_linear;

/// Smooth soft-knee guitar input gate.
#[derive(Debug, Clone)]
pub struct NoiseGate {
    envelope: f32,
    gain: f32,
    env_attack: f32,
    env_release: f32,
    gain_attack: f32,
    gain_release: f32,
}

impl Default for NoiseGate {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl NoiseGate {
    #[must_use]
    pub fn new(sample_rate_hz: f32) -> Self {
        let mut gate = Self {
            envelope: 0.0,
            gain: 1.0,
            env_attack: 0.0,
            env_release: 0.0,
            gain_attack: 0.0,
            gain_release: 0.0,
        };
        gate.prepare(sample_rate_hz);
        gate
    }

    pub fn prepare(&mut self, sample_rate_hz: f32) {
        let fs = if sample_rate_hz.is_finite() && sample_rate_hz > 1000.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        self.env_attack = time_coeff(0.001, fs);
        self.env_release = time_coeff(0.050, fs);
        self.gain_attack = time_coeff(0.0015, fs);
        self.gain_release = time_coeff(0.080, fs);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.envelope = 0.0;
        self.gain = 1.0;
    }

    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32], threshold_db: f32) {
        let open_thresh = db_to_linear(threshold_db.clamp(-100.0, -5.0));
        let close_thresh = open_thresh * 0.5; // ~6 dB hysteresis avoids chatter

        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let level = libm::fabsf(x);

            let env_coeff = if level > self.envelope {
                self.env_attack
            } else {
                self.env_release
            };
            self.envelope = level + env_coeff * (self.envelope - level);

            let target_gain = if self.envelope >= open_thresh {
                1.0
            } else if self.envelope <= close_thresh {
                0.0
            } else {
                (self.envelope - close_thresh) / (open_thresh - close_thresh)
            };

            let g_coeff = if target_gain > self.gain {
                self.gain_attack
            } else {
                self.gain_release
            };
            self.gain = target_gain + g_coeff * (self.gain - target_gain);
            if self.gain < 1.0e-6 {
                self.gain = 0.0;
            }
            *s = x * self.gain;
        }
    }
}

fn time_coeff(seconds: f32, sample_rate: f32) -> f32 {
    if seconds <= 0.0 || sample_rate <= 0.0 {
        return 0.0;
    }
    libm::expf(-1.0 / (seconds * sample_rate)).clamp(0.0, 0.99999)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_on_quiet_hum_and_opens_on_signal() {
        let mut gate = NoiseGate::new(48_000.0);
        // Very small -80 dBFS hum with -45 dB threshold
        let mut hum = vec![0.0001_f32; 24_000];
        gate.process_in_place(&mut hum, -45.0);
        assert!(hum[23_999].abs() < 1e-6);

        let mut pick = vec![0.25_f32; 24_000];
        gate.process_in_place(&mut pick, -45.0);
        assert!(pick[23_999] > 0.24);
    }
}
