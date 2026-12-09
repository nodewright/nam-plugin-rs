//! Second-order Butterworth cabinet HPF/LPF filters (`f64` state) and dual-IR blend helper.

pub const MIN_CAB_HPF_HZ: f32 = 20.0;
pub const MAX_CAB_HPF_HZ: f32 = 300.0;
pub const DEFAULT_CAB_HPF_HZ: f32 = 80.0;

pub const MIN_CAB_LPF_HZ: f32 = 2_000.0;
pub const MAX_CAB_LPF_HZ: f32 = 18_000.0;
pub const DEFAULT_CAB_LPF_HZ: f32 = 10_000.0;

/// Normalized 2nd-order IIR biquad coefficients (`a0 = 1.0`), computed and
/// stored in `f64` so low-frequency HPFs stay strictly inside the Jury stability
/// region even at 384 kHz without `f32` coefficient quantization errors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };
}

/// Checks Jury stability criteria for a normalized 2nd-order causal IIR filter:
/// all coefficients finite, `|a2| < 1`, `1 + a1 + a2 > 0`, `1 - a1 + a2 > 0`.
#[must_use]
pub fn biquad_is_jury_stable(c: BiquadCoeffs) -> bool {
    c.b0.is_finite()
        && c.b1.is_finite()
        && c.b2.is_finite()
        && c.a1.is_finite()
        && c.a2.is_finite()
        && c.a2.abs() < 1.0
        && (1.0 + c.a1 + c.a2) > 0.0
        && (1.0 - c.a1 + c.a2) > 0.0
}

#[inline]
fn clamp_sample_rate(sample_rate: f32) -> f64 {
    if sample_rate.is_finite() {
        f64::from(sample_rate).clamp(8_000.0, 384_000.0)
    } else {
        48_000.0
    }
}

/// Unnormalized 2nd-order Butterworth denominator coefficients `(a0, a1_raw, a2_raw)`
/// from precomputed `(cos(omega), sin(omega))`.
#[must_use]
pub fn butterworth_unnormalized_den(cos_w: f64, sin_w: f64) -> (f64, f64, f64) {
    let alpha = sin_w * core::f64::consts::FRAC_1_SQRT_2;
    (1.0 + alpha, -2.0 * cos_w, 1.0 - alpha)
}

#[inline]
fn shared_butterworth_den(cos_w: f64, sin_w: f64) -> (f64, f64, f64) {
    let (a0, a1_raw, a2_raw) = butterworth_unnormalized_den(cos_w, sin_w);
    let inv_a0 = 1.0 / a0;
    (inv_a0, a1_raw * inv_a0, a2_raw * inv_a0)
}

/// Guards a biquad coefficient set, falling back to unity passthrough if Jury stability fails.
#[must_use]
pub fn sanitize_biquad_coeffs(c: BiquadCoeffs) -> BiquadCoeffs {
    if biquad_is_jury_stable(c) {
        c
    } else {
        BiquadCoeffs::IDENTITY
    }
}

/// Computes normalized angular frequency `omega` (radians/sample) for the cabinet HPF.
#[must_use]
pub fn normalized_hpf_omega(cutoff_hz: f32, sample_rate: f32) -> f64 {
    let sr = clamp_sample_rate(sample_rate);
    let fc = if cutoff_hz.is_finite() {
        f64::from(cutoff_hz).clamp(f64::from(MIN_CAB_HPF_HZ), f64::from(MAX_CAB_HPF_HZ))
    } else {
        f64::from(DEFAULT_CAB_HPF_HZ)
    };
    core::f64::consts::TAU * fc / sr
}

/// Computes normalized angular frequency `omega` (radians/sample) for the cabinet LPF.
#[must_use]
pub fn normalized_lpf_omega(cutoff_hz: f32, sample_rate: f32) -> f64 {
    let sr = clamp_sample_rate(sample_rate);
    let min_lpf = f64::from(MIN_CAB_LPF_HZ);
    let max_lpf = (0.45 * sr).min(f64::from(MAX_CAB_LPF_HZ)).max(min_lpf);
    let fc = if cutoff_hz.is_finite() {
        f64::from(cutoff_hz).clamp(min_lpf, max_lpf)
    } else {
        f64::from(DEFAULT_CAB_LPF_HZ).min(max_lpf)
    };
    core::f64::consts::TAU * fc / sr
}

/// Computes 2nd-order Butterworth HPF coefficients from precomputed `(cos(omega), sin(omega))`.
#[must_use]
pub fn butterworth_hpf_from_trig(cos_w: f64, sin_w: f64) -> BiquadCoeffs {
    let (inv_a0, a1, a2) = shared_butterworth_den(cos_w, sin_w);
    let b0 = ((1.0 + cos_w) * 0.5) * inv_a0;
    BiquadCoeffs {
        b0,
        b1: -(1.0 + cos_w) * inv_a0,
        b2: b0,
        a1,
        a2,
    }
}

/// Computes 2nd-order Butterworth LPF coefficients from precomputed `(cos(omega), sin(omega))`.
#[must_use]
pub fn butterworth_lpf_from_trig(cos_w: f64, sin_w: f64) -> BiquadCoeffs {
    let (inv_a0, a1, a2) = shared_butterworth_den(cos_w, sin_w);
    let b0 = ((1.0 - cos_w) * 0.5) * inv_a0;
    BiquadCoeffs {
        b0,
        b1: (1.0 - cos_w) * inv_a0,
        b2: b0,
        a1,
        a2,
    }
}

/// Computes a 2nd-order Butterworth high-pass biquad (`Q = 1/sqrt(2)`).
#[must_use]
pub fn compute_butterworth_hpf(cutoff_hz: f32, sample_rate: f32) -> BiquadCoeffs {
    let omega = normalized_hpf_omega(cutoff_hz, sample_rate);
    sanitize_biquad_coeffs(butterworth_hpf_from_trig(
        libm::cos(omega),
        libm::sin(omega),
    ))
}

/// Computes a 2nd-order Butterworth low-pass biquad (`Q = 1/sqrt(2)`).
#[must_use]
pub fn compute_butterworth_lpf(cutoff_hz: f32, sample_rate: f32) -> BiquadCoeffs {
    let omega = normalized_lpf_omega(cutoff_hz, sample_rate);
    sanitize_biquad_coeffs(butterworth_lpf_from_trig(
        libm::cos(omega),
        libm::sin(omega),
    ))
}

/// Convex linear IR blend weights `(w_a, w_b)` clamped to `[0.0, 1.0]` with `w_a + w_b == 1.0`.
#[must_use]
pub fn compute_ir_blend_weights(blend: f32) -> (f32, f32) {
    let w_b = if blend.is_finite() {
        blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (1.0 - w_b, w_b)
}

#[derive(Debug, Clone, Default)]
struct BiquadSection {
    coeffs: BiquadCoeffs,
    z1: f64,
    z2: f64,
}

impl Default for BiquadCoeffs {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl BiquadSection {
    #[inline]
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process_sample(&mut self, x: f64) -> f64 {
        let y = self.coeffs.b0 * x + self.z1;
        self.z1 = self.coeffs.b1 * x - self.coeffs.a1 * y + self.z2;
        self.z2 = self.coeffs.b2 * x - self.coeffs.a2 * y;
        if y.is_finite() {
            y
        } else {
            self.reset();
            0.0
        }
    }
}

/// Cascaded 2nd-order Butterworth HPF + LPF cabinet post-filter.
#[derive(Debug, Clone)]
pub struct CabFilter {
    sample_rate: f32,
    last_hpf_hz: f32,
    last_lpf_hz: f32,
    hpf: BiquadSection,
    lpf: BiquadSection,
}

impl CabFilter {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = clamp_sample_rate(sample_rate) as f32;
        Self {
            sample_rate: sr,
            last_hpf_hz: DEFAULT_CAB_HPF_HZ,
            last_lpf_hz: DEFAULT_CAB_LPF_HZ,
            hpf: BiquadSection {
                coeffs: compute_butterworth_hpf(DEFAULT_CAB_HPF_HZ, sr),
                z1: 0.0,
                z2: 0.0,
            },
            lpf: BiquadSection {
                coeffs: compute_butterworth_lpf(DEFAULT_CAB_LPF_HZ, sr),
                z1: 0.0,
                z2: 0.0,
            },
        }
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        self.sample_rate = clamp_sample_rate(sample_rate) as f32;
        self.hpf.coeffs = compute_butterworth_hpf(self.last_hpf_hz, self.sample_rate);
        self.lpf.coeffs = compute_butterworth_lpf(self.last_lpf_hz, self.sample_rate);
        self.reset();
    }

    #[inline]
    pub fn reset(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
    }

    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32], hpf_hz: f32, lpf_hz: f32) {
        let clean_hpf = if hpf_hz.is_finite() {
            hpf_hz
        } else {
            DEFAULT_CAB_HPF_HZ
        };
        let clean_lpf = if lpf_hz.is_finite() {
            lpf_hz
        } else {
            DEFAULT_CAB_LPF_HZ
        };

        if (clean_hpf - self.last_hpf_hz).abs() > 1.0e-3 {
            self.last_hpf_hz = clean_hpf;
            self.hpf.coeffs = compute_butterworth_hpf(clean_hpf, self.sample_rate);
        }
        if (clean_lpf - self.last_lpf_hz).abs() > 1.0e-2 {
            self.last_lpf_hz = clean_lpf;
            self.lpf.coeffs = compute_butterworth_lpf(clean_lpf, self.sample_rate);
        }

        for s in samples.iter_mut() {
            let x = if s.is_finite() { f64::from(*s) } else { 0.0 };
            let hp = self.hpf.process_sample(x);
            let lp = self.lpf.process_sample(hp);
            *s = lp as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trig_bounds_and_jury_stability_across_sample_rate_grid() {
        let rates = [
            f32::NAN,
            0.0,
            8_000.0,
            44_100.0,
            48_000.0,
            88_200.0,
            96_000.0,
            192_000.0,
            384_000.0,
            f32::INFINITY,
        ];
        let cutoffs_hpf = [f32::NAN, -10.0, 20.0, 80.0, 300.0, 20_000.0];
        let cutoffs_lpf = [f32::NAN, 100.0, 2_000.0, 10_000.0, 18_000.0, 99_000.0];

        for &sr in &rates {
            for &hp in &cutoffs_hpf {
                let w = normalized_hpf_omega(hp, sr);
                let (c, s) = (libm::cos(w), libm::sin(w));
                assert!((-0.96..=0.99999996).contains(&c), "hp cos={c} w={w}");
                assert!((3.0e-4..=1.0).contains(&s), "hp sin={s} w={w}");
                let raw = butterworth_hpf_from_trig(c, s);
                assert!(biquad_is_jury_stable(raw));
                assert_eq!(compute_butterworth_hpf(hp, sr), raw);
            }
            for &lp in &cutoffs_lpf {
                let w = normalized_lpf_omega(lp, sr);
                let (c, s) = (libm::cos(w), libm::sin(w));
                assert!((-0.96..=0.99999996).contains(&c), "lp cos={c} w={w}");
                assert!((3.0e-4..=1.0).contains(&s), "lp sin={s} w={w}");
                let raw = butterworth_lpf_from_trig(c, s);
                assert!(biquad_is_jury_stable(raw));
                assert_eq!(compute_butterworth_lpf(lp, sr), raw);
            }
        }
    }

    #[test]
    fn butterworth_hpf_and_lpf_attenuate_stopbands_cleanly() {
        assert!(biquad_is_jury_stable(compute_butterworth_hpf(
            20.0, 384_000.0
        )));
        assert!(biquad_is_jury_stable(compute_butterworth_lpf(
            18_000.0, 44_100.0
        )));

        let mut flt = CabFilter::new(48_000.0);
        // 30 Hz sub-rumble should be strongly attenuated by 100 Hz HPF.
        let mut low = [0.0_f32; 4096];
        for (i, s) in low.iter_mut().enumerate() {
            *s = (core::f32::consts::TAU * 30.0 * (i as f32) / 48_000.0).sin();
        }
        flt.process_in_place(&mut low, 100.0, 10_000.0);
        let peak_low = low[2048..].iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(peak_low < 0.15, "30 Hz leaked too much: {peak_low}");

        // 1 kHz midrange should pass near unity.
        flt.reset();
        let mut mid = [0.0_f32; 2048];
        for (i, s) in mid.iter_mut().enumerate() {
            *s = (core::f32::consts::TAU * 1_000.0 * (i as f32) / 48_000.0).sin();
        }
        flt.process_in_place(&mut mid, 80.0, 10_000.0);
        let peak_mid = mid[1024..].iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(peak_mid > 0.95, "1 kHz attenuated unexpectedly: {peak_mid}");
    }
}
