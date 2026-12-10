//! Zero-latency `-1.0 dBFS` peak-safety output soft-knee limiter.
//!
//! Bit-exact transparent below `-2.0 dBFS` and algebraically bounded within
//! `[-SAFETY_CEILING_LINEAR, SAFETY_CEILING_LINEAR]` without allocating or adding latency.

/// Hard peak ceiling in dBFS (`-1.0 dBFS`).
pub const SAFETY_CEILING_DB: f32 = -1.0;

/// Linear amplitude corresponding to `-1.0 dBFS` (`10^(-1 / 20)`).
pub const SAFETY_CEILING_LINEAR: f32 = 0.891_250_9;

/// Soft-knee onset in linear amplitude corresponding to `-2.0 dBFS` (`10^(-2 / 20)`).
pub const SAFETY_KNEE_START_LINEAR: f32 = 0.794_328_2;

/// Shapes an arbitrary sample safely under `-1.0 dBFS` with zero latency.
///
/// Signals at or below `-2.0 dBFS` pass bit-for-bit untouched; non-finite
/// values are zeroed cleanly; extreme transients asymptotically saturate
/// below `SAFETY_CEILING_LINEAR`.
#[inline]
#[must_use]
pub fn safety_limit_sample(sample: f32) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    let ax = libm::fabsf(sample);
    if ax <= SAFETY_KNEE_START_LINEAR {
        return sample;
    }
    let headroom = SAFETY_CEILING_LINEAR - SAFETY_KNEE_START_LINEAR;
    let excess = ax - SAFETY_KNEE_START_LINEAR;
    let limited = (SAFETY_KNEE_START_LINEAR + headroom * (excess / (headroom + excess)))
        .min(SAFETY_CEILING_LINEAR);
    if sample.is_sign_negative() {
        -limited
    } else {
        limited
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_linearly_below_knee_and_caps_hot_peaks_under_ceiling() {
        for &x in &[
            0.0_f32,
            0.25,
            -0.5,
            SAFETY_KNEE_START_LINEAR,
            -SAFETY_KNEE_START_LINEAR,
        ] {
            assert_eq!(safety_limit_sample(x).to_bits(), x.to_bits());
        }

        for &hot in &[0.85_f32, -1.0, 2.5, -16.0, 1.0e6, f32::MAX, -f32::MAX] {
            let y = safety_limit_sample(hot);
            assert!(y.is_finite());
            assert!(
                y.abs() <= SAFETY_CEILING_LINEAR,
                "sample {hot} exceeded ceiling: {y}"
            );
            assert_eq!(y.is_sign_negative(), hot.is_sign_negative());
        }

        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(safety_limit_sample(bad), 0.0);
        }
    }
}
