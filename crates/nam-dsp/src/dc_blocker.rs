//! First-order DC blocking high-pass filter with strict pole stability and denormal flush.

use crate::calibration::dc_blocker_pole;

const DEFAULT_CUTOFF_HZ: f32 = 7.0;
const DENORMAL_THRESHOLD: f32 = 1.0e-24;

/// 1-pole DC blocker: `y[n] = x[n] - x[n-1] + r * y[n-1]`.
#[derive(Debug, Clone)]
pub struct DcBlocker {
    pole: f32,
    prev_x: f32,
    prev_y: f32,
}

impl Default for DcBlocker {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl DcBlocker {
    #[must_use]
    pub fn new(sample_rate_hz: f32) -> Self {
        Self {
            pole: dc_blocker_pole(DEFAULT_CUTOFF_HZ, sample_rate_hz),
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    pub fn prepare(&mut self, sample_rate_hz: f32) {
        self.pole = dc_blocker_pole(DEFAULT_CUTOFF_HZ, sample_rate_hz);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
    }

    #[must_use]
    pub const fn pole(&self) -> f32 {
        self.pole
    }

    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        let r = self.pole;
        let mut x1 = self.prev_x;
        let mut y1 = self.prev_y;

        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let mut y = (x - x1) + r * y1;
            if libm::fabsf(y) < DENORMAL_THRESHOLD || !y.is_finite() {
                y = 0.0;
            }
            x1 = x;
            y1 = y;
            *s = y;
        }

        self.prev_x = x1;
        self.prev_y = y1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attenuates_constant_dc_offset_to_near_zero() {
        let mut dc = DcBlocker::new(48_000.0);
        let mut buf = vec![0.5_f32; 48_000];
        dc.process_in_place(&mut buf);
        let tail = buf[47_999].abs();
        assert!(tail < 1e-4, "expected DC tail < 1e-4, got {tail}");
    }
}
