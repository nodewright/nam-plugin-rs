//! Formal Kani verification proofs for `nam-dsp` safety-critical invariants.

use crate::cab_filter::{
    BiquadCoeffs, biquad_is_jury_stable, butterworth_unnormalized_den, compute_ir_blend_weights,
    normalized_hpf_omega, normalized_lpf_omega, sanitize_biquad_coeffs,
};
use crate::calibration::{
    GearType, MAX_TRIM_DB, MIN_TRIM_DB, compute_auto_input_trim_db, compute_auto_loudness_trim_db,
    dc_blocker_pole, resolve_effective_includes_cab, should_auto_bypass_ir,
};
use crate::engine::compute_stereo_pan_gains;
use crate::gate::compute_gate_target_gain;
use crate::ir::fdl_ring_slot;
use crate::safety_limiter::{SAFETY_CEILING_LINEAR, SAFETY_KNEE_START_LINEAR, safety_limit_sample};

#[kani::proof]
fn proof_auto_input_trim_bounded_and_finite() {
    let headroom: f32 = kani::any();
    let input_dbu: Option<f32> = kani::any();
    let trim = compute_auto_input_trim_db(headroom, input_dbu);
    assert!(trim.is_finite());
    assert!(trim >= MIN_TRIM_DB);
    assert!(trim <= MAX_TRIM_DB);
}

#[kani::proof]
fn proof_auto_loudness_trim_bounded_and_finite() {
    let target: f32 = kani::any();
    let loudness: Option<f32> = kani::any();
    let max_boost: f32 = kani::any();
    let trim = compute_auto_loudness_trim_db(target, loudness, max_boost);
    assert!(trim.is_finite());
    assert!(trim >= MIN_TRIM_DB);
    assert!(trim <= MAX_TRIM_DB);
    if max_boost.is_finite() {
        let cap = max_boost.clamp(0.0, MAX_TRIM_DB);
        assert!(trim <= cap);
    }
}

#[kani::proof]
fn proof_dc_blocker_pole_strictly_stable() {
    let cutoff: f32 = kani::any();
    let fs: f32 = kani::any();
    let pole = dc_blocker_pole(cutoff, fs);
    assert!(pole.is_finite());
    assert!(pole >= 0.90);
    assert!(pole <= 0.9999);
    assert!(pole > 0.0 && pole < 1.0);
}

#[kani::proof]
fn proof_ir_auto_bypass_prevents_double_cab() {
    let raw_flag: Option<bool> = kani::any();
    let effective_amp_cab = resolve_effective_includes_cab(None, GearType::AmpCab);
    assert!(effective_amp_cab);
    assert!(should_auto_bypass_ir(true, effective_amp_cab));

    let effective_full_rig = resolve_effective_includes_cab(None, GearType::FullRig);
    assert!(effective_full_rig);
    assert!(should_auto_bypass_ir(true, effective_full_rig));

    if raw_flag == Some(true) {
        assert!(should_auto_bypass_ir(
            true,
            resolve_effective_includes_cab(raw_flag, GearType::Amp)
        ));
    }
}

#[kani::proof]
fn proof_partition_ring_index_in_bounds() {
    let count: usize = kani::any();
    kani::assume((1..=512).contains(&count));
    let head: usize = kani::any();
    kani::assume(head < count);
    let j: usize = kani::any();
    kani::assume(j < count);

    let slot = fdl_ring_slot(head, count, j);
    assert!(slot < count);
    if j == 0 {
        assert!(slot == head);
    }
}

/// Proves normalized cabinet HPF/LPF angular frequencies stay finite and bounded
/// inside `(0, 0.9 * pi]` across all arbitrary `f32` inputs (including NaN and inf).
#[kani::proof]
fn proof_cab_omega_within_strict_nyquist_band() {
    let hpf_hz: f32 = kani::any();
    let lpf_hz: f32 = kani::any();
    let sample_rate: f32 = kani::any();

    let w_hp = normalized_hpf_omega(hpf_hz, sample_rate);
    assert!(w_hp.is_finite());
    assert!((3.0e-4..=0.25).contains(&w_hp));

    let w_lp = normalized_lpf_omega(lpf_hz, sample_rate);
    assert!(w_lp.is_finite());
    assert!((0.03..=2.85).contains(&w_lp));
}

/// Proves unnormalized 2nd-order Butterworth denominator coefficients preserve strict
/// Jury stability margins over `cos_w in [-0.96, 0.99999996]`, `sin_w in [3e-4, 1.0]`.
/// Combined with the `trig_bounds_and_jury_stability_across_sample_rate_grid` test and Z3
/// `QF_NRA` `f64` rounding proof (checking `1.0 / a0` under `|delta| <= 1e-15`), all
/// production filter coefficients remain strictly Jury-stable.
#[kani::proof]
fn proof_cab_unnormalized_butterworth_strict_jury_margin() {
    let cos_w: f64 = kani::any();
    let sin_w: f64 = kani::any();
    kani::assume(cos_w.is_finite() && (-0.96..=0.99999996).contains(&cos_w));
    kani::assume(sin_w.is_finite() && (3.0e-4..=1.0).contains(&sin_w));

    let (a0, a1_raw, a2_raw) = butterworth_unnormalized_den(cos_w, sin_w);
    assert!(a0.is_finite() && (1.0002..=1.71).contains(&a0));
    assert!(a1_raw.is_finite() && a2_raw.is_finite());
    assert!(a0 - a2_raw.abs() >= 4.0e-4);
    assert!(a0 + a1_raw + a2_raw >= 7.0e-8);
    assert!(a0 - a1_raw + a2_raw >= 0.07);
}

/// Proves `sanitize_biquad_coeffs` never emits an unstable or non-finite biquad across
/// arbitrary symbolic `f64` coefficients.
#[kani::proof]
fn proof_cab_biquad_guard_never_emits_unstable_coeffs() {
    let c = BiquadCoeffs {
        b0: kani::any(),
        b1: kani::any(),
        b2: kani::any(),
        a1: kani::any(),
        a2: kani::any(),
    };
    assert!(biquad_is_jury_stable(sanitize_biquad_coeffs(c)));
}

#[kani::proof]
fn proof_ir_blend_weight_clamped_and_convex() {
    let blend: f32 = kani::any();
    let (w_a, w_b) = compute_ir_blend_weights(blend);
    assert!(w_a.is_finite() && w_b.is_finite());
    assert!(w_a >= 0.0 && w_a <= 1.0);
    assert!(w_b >= 0.0 && w_b <= 1.0);
    let sum = w_a + w_b;
    assert!((sum - 1.0).abs() <= 1.0e-6);
}

#[kani::proof]
fn proof_noise_gate_target_gain_bounded_and_finite() {
    let envelope: f32 = kani::any();
    let open_thresh: f32 = kani::any();
    let close_thresh: f32 = kani::any();
    let holding: bool = kani::any();

    let gain = compute_gate_target_gain(envelope, open_thresh, close_thresh, holding);
    assert!(gain.is_finite());
    assert!(gain >= 0.0 && gain <= 1.0);
}

#[kani::proof]
fn proof_safety_limiter_strictly_bounded_and_transparent() {
    let sample: f32 = kani::any();
    let limited = safety_limit_sample(sample);
    assert!(limited.is_finite());
    assert!(limited.abs() <= SAFETY_CEILING_LINEAR);
    if !sample.is_finite() {
        assert!(limited == 0.0);
    } else if sample.abs() <= SAFETY_KNEE_START_LINEAR {
        assert!(limited.to_bits() == sample.to_bits());
    } else {
        assert!(limited.is_sign_negative() == sample.is_sign_negative());
    }
}

#[kani::proof]
fn proof_stereo_pan_gains_bounded_and_finite() {
    let pan: f32 = kani::any();
    let (gain_l, gain_r) = compute_stereo_pan_gains(pan);
    assert!(gain_l.is_finite() && gain_r.is_finite());
    assert!((0.0..=1.0).contains(&gain_l));
    assert!((0.0..=1.0).contains(&gain_r));
    assert!(gain_l == 1.0 || gain_r == 1.0);
    if !pan.is_finite() || pan == 0.0 {
        assert!(gain_l == 1.0 && gain_r == 1.0);
    }
}
