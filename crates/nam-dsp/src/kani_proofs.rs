//! Formal Kani verification proofs for `nam-dsp` safety-critical invariants.

use crate::calibration::{
    GearType, MAX_TRIM_DB, MIN_TRIM_DB, compute_auto_input_trim_db, compute_auto_loudness_trim_db,
    dc_blocker_pole, resolve_effective_includes_cab, should_auto_bypass_ir,
};
use crate::ir::fdl_ring_slot;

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
