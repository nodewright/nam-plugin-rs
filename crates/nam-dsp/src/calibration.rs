//! Calibration math, metadata normalization, and cab auto-bypass rules.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Input headroom of a Focusrite Scarlett Solo 3rd Gen Inst input (dBu at 0 dBFS).
pub const SCARLETT_SOLO_3RD_GEN_MAX_DBU: f32 = 12.5;

/// Canonical NAM target normalized output loudness (dBFS RMS).
pub const TARGET_LOUDNESS_DB: f32 = -18.0;

/// Lower safety bound on automatic trim adjustments (dB).
pub const MIN_TRIM_DB: f32 = -36.0;

/// Upper safety bound on manual/input trim adjustments (dB).
pub const MAX_TRIM_DB: f32 = 24.0;

/// Default peak-safe maximum automatic output loudness boost (dB).
///
/// Quiet clean captures (e.g. `-27.28 dB` loudness -> `+9.28 dB` raw boost)
/// can clip pick transients when paired with resonant cabinet IRs unless
/// positive makeup gain is capped.
pub const DEFAULT_LOUDNESS_MAX_BOOST_DB: f32 = 6.0;

/// Normalized NAM gear category derived from `metadata.gear_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GearType {
    Amp,
    Preamp,
    Pedal,
    PedalAmp,
    AmpCab,
    FullRig,
    Cab,
    Ir,
    Outboard,
    Space,
    #[default]
    Unknown,
}

/// Parses raw NAM/TONE3000 `metadata.gear_type` strings into `GearType`.
#[must_use]
pub fn parse_gear_type(raw: Option<&str>) -> GearType {
    let Some(s) = raw else {
        return GearType::Unknown;
    };
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("amp") {
        GearType::Amp
    } else if trimmed.eq_ignore_ascii_case("preamp") {
        GearType::Preamp
    } else if trimmed.eq_ignore_ascii_case("pedal") {
        GearType::Pedal
    } else if trimmed.eq_ignore_ascii_case("pedal_amp") || trimmed.eq_ignore_ascii_case("pedal-amp")
    {
        GearType::PedalAmp
    } else if trimmed.eq_ignore_ascii_case("amp_cab")
        || trimmed.eq_ignore_ascii_case("amp-cab")
        || trimmed.eq_ignore_ascii_case("amp_pedal_cab")
        || trimmed.eq_ignore_ascii_case("amp-pedal-cab")
    {
        GearType::AmpCab
    } else if trimmed.eq_ignore_ascii_case("full_rig") || trimmed.eq_ignore_ascii_case("full-rig") {
        GearType::FullRig
    } else if trimmed.eq_ignore_ascii_case("cab") {
        GearType::Cab
    } else if trimmed.eq_ignore_ascii_case("ir") {
        GearType::Ir
    } else if trimmed.eq_ignore_ascii_case("outboard") {
        GearType::Outboard
    } else if trimmed.eq_ignore_ascii_case("space") {
        GearType::Space
    } else if has_cab_token(trimmed) {
        GearType::AmpCab
    } else {
        GearType::Unknown
    }
}

fn has_cab_token(raw: &str) -> bool {
    raw.split(['_', '-'])
        .any(|tok| tok.eq_ignore_ascii_case("cab"))
}

/// Resolves whether a `GearType` includes a baked-in cabinet response.
#[must_use]
pub const fn gear_type_includes_cab(gear: GearType) -> Option<bool> {
    match gear {
        GearType::Amp | GearType::Preamp | GearType::Pedal | GearType::PedalAmp => Some(false),
        GearType::Outboard | GearType::Space => Some(false),
        GearType::AmpCab | GearType::FullRig | GearType::Cab | GearType::Ir => Some(true),
        GearType::Unknown => None,
    }
}

/// Snapshot of loaded NAM model metadata for UI display and host inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub path: PathBuf,
    pub version: String,
    pub architecture: String,
    pub name: Option<String>,
    pub gear_type_raw: Option<String>,
    pub gear_type: GearType,
    pub includes_cab_raw: Option<bool>,
    pub effective_includes_cab: bool,
    pub expected_sample_rate: f64,
    pub host_sample_rate: f64,
    pub sample_rate_mismatch: bool,
    pub input_level_dbu: Option<f32>,
    pub output_level_dbu: Option<f32>,
    pub loudness: Option<f32>,
    pub slimmable: bool,
    pub slimmable_submodels: usize,
    pub slimmable_breakpoints: Vec<f32>,
}

/// Converts decibels to linear gain cleanly without non-finite outputs.
#[must_use]
pub fn db_to_linear(db: f32) -> f32 {
    if !db.is_finite() {
        return 1.0;
    }
    let clamped = f64::from(db.clamp(-120.0, 48.0));
    libm::pow(10.0, clamped / 20.0) as f32
}

/// Computes input calibration trim in dB so interface 0 dBFS aligns with the
/// capture's `input_level_dbu`.
#[must_use]
pub fn compute_auto_input_trim_db(
    interface_max_dbu: f32,
    model_input_level_dbu: Option<f32>,
) -> f32 {
    let Some(level) = model_input_level_dbu else {
        return 0.0;
    };
    if !interface_max_dbu.is_finite() || !level.is_finite() {
        return 0.0;
    }
    (interface_max_dbu - level).clamp(MIN_TRIM_DB, MAX_TRIM_DB)
}

/// Computes output loudness makeup/attenuation trim in dB toward `target_loudness_db`,
/// clamping positive boost to `max_boost_db.clamp(0.0, MAX_TRIM_DB)`.
#[must_use]
pub fn compute_auto_loudness_trim_db(
    target_loudness_db: f32,
    model_loudness_db: Option<f32>,
    max_boost_db: f32,
) -> f32 {
    let Some(loudness) = model_loudness_db else {
        return 0.0;
    };
    if !target_loudness_db.is_finite() || !loudness.is_finite() || !max_boost_db.is_finite() {
        return 0.0;
    }
    let upper = max_boost_db.clamp(0.0, MAX_TRIM_DB);
    (target_loudness_db - loudness).clamp(MIN_TRIM_DB, upper)
}

/// Resolves effective cab inclusion from raw NAM flags and `GearType`.
#[must_use]
pub const fn resolve_effective_includes_cab(
    includes_cab_raw: Option<bool>,
    gear_type: GearType,
) -> bool {
    if let Some(flag) = includes_cab_raw {
        flag
    } else if let Some(from_gear) = gear_type_includes_cab(gear_type) {
        from_gear
    } else {
        false
    }
}

/// Determines whether the built-in cabinet IR convolver must auto-bypass to
/// prevent stacked cabinets.
#[must_use]
pub const fn should_auto_bypass_ir(
    ir_auto_bypass_enabled: bool,
    effective_includes_cab: bool,
) -> bool {
    ir_auto_bypass_enabled && effective_includes_cab
}

/// Detects whether a capture's expected sample rate diverges from host rate.
#[must_use]
pub fn is_sample_rate_mismatch(expected_hz: f64, host_hz: f64) -> bool {
    if !expected_hz.is_finite() || !host_hz.is_finite() || expected_hz <= 0.0 || host_hz <= 0.0 {
        return false;
    }
    libm::fabs(expected_hz - host_hz) > 1.0
}

/// Computes a strictly stable 1-pole DC blocker feedback coefficient in `[0.90, 0.9999]`.
#[must_use]
pub fn dc_blocker_pole(cutoff_hz: f32, sample_rate_hz: f32) -> f32 {
    if !cutoff_hz.is_finite()
        || !sample_rate_hz.is_finite()
        || cutoff_hz <= 0.0
        || sample_rate_hz <= 0.0
    {
        return 0.999;
    }
    let ratio = (2.0 * core::f32::consts::PI * cutoff_hz) / sample_rate_hz;
    if !ratio.is_finite() {
        return 0.999;
    }
    (1.0 - ratio).clamp(0.90, 0.9999)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_tone3000_amp_cab_even_when_includes_cab_raw_is_none() {
        let gear = parse_gear_type(Some("amp-cab"));
        assert_eq!(gear, GearType::AmpCab);
        assert!(resolve_effective_includes_cab(None, gear));
        assert!(should_auto_bypass_ir(true, true));
        assert!(!should_auto_bypass_ir(false, true));
    }

    #[test]
    fn parses_head_only_and_pedal_without_auto_bypass() {
        for raw in ["amp", "pedal", "preamp", "pedal_amp"] {
            let gear = parse_gear_type(Some(raw));
            assert!(!resolve_effective_includes_cab(None, gear));
        }
    }

    #[test]
    fn cable_substring_is_not_treated_as_cab() {
        let gear = parse_gear_type(Some("cable_test"));
        assert_eq!(gear, GearType::Unknown);
        assert!(!resolve_effective_includes_cab(None, gear));
    }

    #[test]
    fn computes_scarlett_input_calibration_trims() {
        let trim_12 = compute_auto_input_trim_db(12.5, Some(12.2418));
        assert!((trim_12 - 0.2582).abs() < 1e-4);
        let trim_19 = compute_auto_input_trim_db(12.5, Some(18.995));
        assert!((trim_19 - (-6.495)).abs() < 1e-4);
        assert_eq!(compute_auto_input_trim_db(12.5, None), 0.0);
    }

    #[test]
    fn clamps_clean_capture_loudness_boost_to_peak_safe_ceiling() {
        // Dumble Clean fixture has loudness -27.28 -> raw +9.28 dB boost; default cap is +6.0 dB
        let capped = compute_auto_loudness_trim_db(-18.0, Some(-27.27956), 6.0);
        assert!((capped - 6.0).abs() < 1e-5);
        let attenuated = compute_auto_loudness_trim_db(-18.0, Some(-13.1746), 6.0);
        assert!((attenuated - (-4.8254)).abs() < 1e-4);
    }

    #[test]
    fn detects_sample_rate_mismatch() {
        assert!(!is_sample_rate_mismatch(48_000.0, 48_000.0));
        assert!(is_sample_rate_mismatch(44_100.0, 48_000.0));
    }
}
