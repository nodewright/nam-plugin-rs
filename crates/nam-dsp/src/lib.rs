//! Pure-Rust real-time DSP engine for Neural Amp Modeler (NAM) plugins.
//!
//! All heap allocations, file I/O, JSON parsing, FFT planning, and model
//! prewarming occur exclusively on background worker threads or during
//! `prepare()`. Audio processing callbacks are lock-free and allocation-free.

pub mod cab_filter;
pub mod calibration;
pub mod dc_blocker;
pub mod engine;
pub mod gate;
pub mod ir;
pub mod loader;
pub mod safety_limiter;

#[cfg(kani)]
mod kani_proofs;

pub use cab_filter::{
    BiquadCoeffs, CabFilter, DEFAULT_CAB_HPF_HZ, DEFAULT_CAB_LPF_HZ, MAX_CAB_HPF_HZ,
    MAX_CAB_LPF_HZ, MIN_CAB_HPF_HZ, MIN_CAB_LPF_HZ, biquad_is_jury_stable, compute_butterworth_hpf,
    compute_butterworth_lpf, compute_ir_blend_weights,
};
pub use calibration::{
    DEFAULT_LOUDNESS_MAX_BOOST_DB, GearType, MAX_TRIM_DB, MIN_TRIM_DB, ModelSummary,
    SCARLETT_SOLO_3RD_GEN_MAX_DBU, TARGET_LOUDNESS_DB, compute_auto_input_trim_db,
    compute_auto_loudness_trim_db, db_to_linear, dc_blocker_pole, gear_type_includes_cab,
    is_sample_rate_mismatch, parse_gear_type, should_auto_bypass_ir,
};
pub use engine::{
    DspParams, EngineSnapshot, IrStatus, NamEngine, StereoInputMode, compute_stereo_pan_gains,
};
pub use ir::{CabinetIr, IR_PARTITION_SIZE, MAX_IR_SAMPLES};
pub use loader::{AssetError, AssetKind, LoaderHandle, LoaderStatus, Slot};
pub use safety_limiter::{
    SAFETY_CEILING_DB, SAFETY_CEILING_LINEAR, SAFETY_KNEE_START_LINEAR, safety_limit_sample,
};
