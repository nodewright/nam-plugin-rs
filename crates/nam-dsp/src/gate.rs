//! Allocation-free smooth guitar input noise gate.

use crate::calibration::db_to_linear;

/// Pure target-gain curve for a hysteresis + hold noise gate.
///
/// Returns `1.0` when `holding` or `envelope >= open_thresh`, `0.0` at or below
/// `close_thresh` (or when thresholds are invalid), and linearly interpolates
/// inside the `-10 dB` hysteresis zone.
#[must_use]
pub fn compute_gate_target_gain(
    envelope: f32,
    open_thresh: f32,
    close_thresh: f32,
    holding: bool,
) -> f32 {
    if !open_thresh.is_finite()
        || !close_thresh.is_finite()
        || open_thresh <= close_thresh
        || close_thresh < 0.0
    {
        return 0.0;
    }
    if holding {
        return 1.0;
    }
    if !envelope.is_finite() || envelope <= close_thresh {
        return 0.0;
    }
    if envelope >= open_thresh {
        return 1.0;
    }
    ((envelope - close_thresh) / (open_thresh - close_thresh)).clamp(0.0, 1.0)
}

/// Smooth soft-knee guitar input gate with 150 ms hold and -10 dB hysteresis.
#[derive(Debug, Clone)]
pub struct NoiseGate {
    envelope: f32,
    gain: f32,
    env_attack: f32,
    env_release: f32,
    gain_attack: f32,
    gain_release: f32,
    hold_samples: u32,
    hold_remaining: u32,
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
            hold_samples: 0,
            hold_remaining: 0,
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
        self.env_release = time_coeff(0.080, fs);
        self.gain_attack = time_coeff(0.0015, fs);
        self.gain_release = time_coeff(0.100, fs);
        self.hold_samples = (0.150 * fs).round().clamp(1.0, fs) as u32;
        self.reset();
    }

    pub fn reset(&mut self) {
        self.envelope = 0.0;
        self.gain = 1.0;
        self.hold_remaining = 0;
    }

    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32], threshold_db: f32) {
        let open_thresh = db_to_linear(threshold_db.clamp(-100.0, -5.0));
        let close_thresh = open_thresh * 0.316_227_76; // -10 dB hysteresis preserves sustain

        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let level = libm::fabsf(x);

            let env_coeff = if level > self.envelope {
                self.env_attack
            } else {
                self.env_release
            };
            self.envelope = level + env_coeff * (self.envelope - level);

            if self.envelope >= open_thresh {
                self.hold_remaining = self.hold_samples;
            } else if self.hold_remaining > 0 {
                self.hold_remaining -= 1;
            }
            let holding = self.hold_remaining > 0;
            let target_gain =
                compute_gate_target_gain(self.envelope, open_thresh, close_thresh, holding);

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

    #[test]
    fn sustains_decaying_chord_through_hold_and_hysteresis_before_closing() {
        let mut gate = NoiseGate::new(48_000.0);
        // Strum at -12 dBFS opens the gate against -45 dB threshold.
        let mut strum = vec![0.251_f32; 2_400];
        gate.process_in_place(&mut strum, -45.0);

        // Decaying chord at -52 dBFS (-7 dB below -45 dB open threshold) must
        // stay open (>= 0.95 gain) through the 150 ms hold window (100 ms tested).
        let decay_amp = db_to_linear(-52.0);
        let mut sustain = vec![decay_amp; 4_800];
        gate.process_in_place(&mut sustain, -45.0);
        let hold_gain = sustain[4_799] / decay_amp;
        assert!(
            hold_gain >= 0.95,
            "expected chord sustain gain >= 0.95 during 150 ms hold, got {hold_gain}"
        );

        // -10 dB hysteresis band keeps target gain active at -52 dBFS even after hold.
        let open = db_to_linear(-45.0);
        let close = open * 0.316_227_76;
        let hyst_gain = compute_gate_target_gain(decay_amp, open, close, false);
        assert!(
            hyst_gain > 0.15,
            "expected non-zero target gain in -10 dB hysteresis band, got {hyst_gain}"
        );

        // Quiet -80 dBFS floor still closes cleanly to < 1e-6 after hold + release.
        let mut silence = vec![0.0001_f32; 48_000];
        gate.process_in_place(&mut silence, -45.0);
        assert!(silence[47_999].abs() < 1e-6);
    }
}
