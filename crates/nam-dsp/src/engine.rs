//! Complete lock-free real-time DSP processing engine.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use crate::cab_filter::{
    CabFilter, DEFAULT_CAB_HPF_HZ, DEFAULT_CAB_LPF_HZ, compute_ir_blend_weights,
};
use crate::calibration::{
    DEFAULT_LOUDNESS_MAX_BOOST_DB, SCARLETT_SOLO_3RD_GEN_MAX_DBU, TARGET_LOUDNESS_DB,
    compute_auto_input_trim_db, compute_auto_loudness_trim_db, db_to_linear, should_auto_bypass_ir,
};
use crate::dc_blocker::DcBlocker;
use crate::gate::NoiseGate;
use crate::ir::CabinetIr;
use crate::loader::{
    LoadedAsset, LoadedIr, LoadedModel, LoaderHandle, RetiredAsset, Slot, spawn_loader_pair,
};
use crate::safety_limiter::safety_limit_sample;

/// Real-time cabinet IR operational state reported lock-free via atomics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IrStatus {
    Empty = 0,
    Disabled = 1,
    AutoBypassedAmpCab = 2,
    Active = 3,
}

impl IrStatus {
    #[must_use]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::Disabled,
            2 => Self::AutoBypassedAmpCab,
            3 => Self::Active,
            _ => Self::Empty,
        }
    }
}

/// Lock-free telemetry shared from the RT thread to UI/host meters.
#[derive(Debug, Default)]
pub struct EngineTelemetry {
    input_peak_bits: AtomicU32,
    output_peak_bits: AtomicU32,
    ir_status: AtomicU8,
    active_slimmable_index: AtomicU8,
    active_slot_b: AtomicBool,
}

/// Plain-value snapshot of real-time telemetry for UI display.
#[derive(Debug, Clone, Copy)]
pub struct EngineSnapshot {
    pub input_peak_linear: f32,
    pub output_peak_linear: f32,
    pub ir_status: IrStatus,
    pub active_slimmable_index: usize,
    pub active_slot_b: bool,
}

impl EngineTelemetry {
    #[inline]
    fn set_input_peak(&self, peak: f32) {
        self.input_peak_bits
            .store(peak.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    fn set_output_peak(&self, peak: f32) {
        self.output_peak_bits
            .store(peak.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    fn set_ir_status(&self, status: IrStatus) {
        self.ir_status.store(status as u8, Ordering::Relaxed);
    }

    #[inline]
    fn set_slimmable_index(&self, idx: usize) {
        let clamped = idx.min(usize::from(u8::MAX)) as u8;
        self.active_slimmable_index
            .store(clamped, Ordering::Relaxed);
    }

    #[inline]
    fn set_active_slot_b(&self, slot_b: bool) {
        self.active_slot_b.store(slot_b, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> EngineSnapshot {
        EngineSnapshot {
            input_peak_linear: f32::from_bits(self.input_peak_bits.load(Ordering::Relaxed)),
            output_peak_linear: f32::from_bits(self.output_peak_bits.load(Ordering::Relaxed)),
            ir_status: IrStatus::from_u8(self.ir_status.load(Ordering::Relaxed)),
            active_slimmable_index: usize::from(
                self.active_slimmable_index.load(Ordering::Relaxed),
            ),
            active_slot_b: self.active_slot_b.load(Ordering::Relaxed),
        }
    }
}

/// Input channel selector when processing a stereo buffer into the mono amp/cab engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum StereoInputMode {
    /// Feed left channel (`input_1`) at unity gain (prevents -6 dB drop when `input_2` is silent).
    #[default]
    Left = 0,
    /// Feed right channel (`input_2`) at unity gain.
    Right = 1,
    /// Average both stereo inputs (`0.5 * (left + right)`).
    SumMono = 2,
}

/// Computes linear `(left, right)` stereo output pan gains in `[0.0, 1.0]`.
///
/// Center (`0.0`) and non-finite inputs yield `(1.0, 1.0)` equal dual-mono output
/// at unity gain so the safety limiter ceiling (`-1.0 dBFS`) is never exceeded.
#[inline]
#[must_use]
pub fn compute_stereo_pan_gains(pan: f32) -> (f32, f32) {
    if !pan.is_finite() {
        return (1.0, 1.0);
    }
    let p = pan.clamp(-1.0, 1.0);
    let gain_l = if p > 0.0 { 1.0 - p } else { 1.0 };
    let gain_r = if p < 0.0 { 1.0 + p } else { 1.0 };
    (gain_l, gain_r)
}

/// Copyable per-block processing parameters read cleanly on the RT thread.
#[derive(Debug, Clone, Copy)]
pub struct DspParams {
    pub bypass: bool,
    pub input_mode: StereoInputMode,
    pub input_trim_db: f32,
    pub output_trim_db: f32,
    pub output_pan: f32,
    pub auto_calibrate_input: bool,
    pub interface_headroom_dbu: f32,
    pub normalize_loudness: bool,
    pub loudness_max_boost_db: f32,
    /// `0.0..=1.0` dial controlling `0.7.0 SlimmableContainer` capacity.
    pub quality_scale: f32,
    pub gate_enabled: bool,
    pub gate_threshold_db: f32,
    pub ir_enabled: bool,
    pub ir_auto_bypass: bool,
    pub dc_blocker_enabled: bool,
    pub active_slot_b: bool,
    pub ir_blend: f32,
    pub cab_filter_enabled: bool,
    pub cab_hpf_hz: f32,
    pub cab_lpf_hz: f32,
    pub output_limiter_enabled: bool,
}

impl Default for DspParams {
    fn default() -> Self {
        Self {
            bypass: false,
            input_mode: StereoInputMode::Left,
            input_trim_db: 0.0,
            output_trim_db: 0.0,
            output_pan: 0.0,
            auto_calibrate_input: true,
            interface_headroom_dbu: SCARLETT_SOLO_3RD_GEN_MAX_DBU,
            normalize_loudness: true,
            loudness_max_boost_db: DEFAULT_LOUDNESS_MAX_BOOST_DB,
            quality_scale: 1.0,
            gate_enabled: false,
            gate_threshold_db: -65.0,
            ir_enabled: true,
            ir_auto_bypass: true,
            dc_blocker_enabled: true,
            active_slot_b: false,
            ir_blend: 0.0,
            cab_filter_enabled: false,
            cab_hpf_hz: DEFAULT_CAB_HPF_HZ,
            cab_lpf_hz: DEFAULT_CAB_LPF_HZ,
            output_limiter_enabled: true,
        }
    }
}

/// Complete real-time NAM + Calibration + Gate + Zero-Latency UPOLA IR + Cab Filter + DC Blocker engine.
pub struct NamEngine {
    active_model: Option<Box<LoadedModel>>,
    active_model_b: Option<Box<LoadedModel>>,
    active_ir: Option<Box<LoadedIr>>,
    active_ir_b: Option<Box<LoadedIr>>,
    gate: NoiseGate,
    cab_filter: CabFilter,
    dc_blocker: DcBlocker,
    scratch: Vec<f32>,
    ir_b_scratch: Vec<f32>,
    asset_rx: rtrb::Consumer<LoadedAsset>,
    retired_tx: rtrb::Producer<RetiredAsset>,
    telemetry: Arc<EngineTelemetry>,
}

impl NamEngine {
    /// Creates a new `NamEngine` and spawns its background worker thread.
    #[must_use]
    pub fn new(sample_rate: f64, max_block_size: usize) -> (Self, LoaderHandle) {
        let (handle, asset_rx, retired_tx) = spawn_loader_pair(16);
        let sr_f32 = sample_rate.clamp(8_000.0, 384_000.0) as f32;
        let cap = max_block_size.max(64);
        let engine = Self {
            active_model: None,
            active_model_b: None,
            active_ir: None,
            active_ir_b: None,
            gate: NoiseGate::new(sr_f32),
            cab_filter: CabFilter::new(sr_f32),
            dc_blocker: DcBlocker::new(sr_f32),
            scratch: vec![0.0_f32; cap],
            ir_b_scratch: vec![0.0_f32; cap],
            asset_rx,
            retired_tx,
            telemetry: Arc::new(EngineTelemetry::default()),
        };
        (engine, handle)
    }

    #[must_use]
    pub fn telemetry(&self) -> Arc<EngineTelemetry> {
        Arc::clone(&self.telemetry)
    }

    /// Re-initializes internal state and pre-allocates scratch buffers off-RT.
    pub fn prepare(&mut self, sample_rate: f64, max_block_size: usize) {
        let sr_f32 = sample_rate.clamp(8_000.0, 384_000.0) as f32;
        self.gate.prepare(sr_f32);
        self.cab_filter.prepare(sr_f32);
        self.dc_blocker.prepare(sr_f32);
        if self.scratch.len() < max_block_size {
            self.scratch.resize(max_block_size, 0.0);
        }
        if self.ir_b_scratch.len() < max_block_size {
            self.ir_b_scratch.resize(max_block_size, 0.0);
        }
        if let Some(ref mut loaded) = self.active_model {
            loaded.model.reset();
        }
        if let Some(ref mut loaded_b) = self.active_model_b {
            loaded_b.model.reset();
        }
        if let Some(ref mut loaded_ir) = self.active_ir {
            loaded_ir.ir.reset();
        }
        if let Some(ref mut loaded_ir_b) = self.active_ir_b {
            loaded_ir_b.ir.reset();
        }
    }

    /// Resets stateful filters and model streaming history without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.gate.reset();
        self.cab_filter.reset();
        self.dc_blocker.reset();
        if let Some(ref mut loaded) = self.active_model {
            loaded.model.reset();
        }
        if let Some(ref mut loaded_b) = self.active_model_b {
            loaded_b.model.reset();
        }
        if let Some(ref mut loaded_ir) = self.active_ir {
            loaded_ir.ir.reset();
        }
        if let Some(ref mut loaded_ir_b) = self.active_ir_b {
            loaded_ir_b.ir.reset();
        }
    }

    /// Directly installs a pre-loaded model into Slot A (for LV2 worker or tests).
    #[inline]
    pub fn swap_model_direct(
        &mut self,
        next: Option<Box<LoadedModel>>,
    ) -> Option<Box<LoadedModel>> {
        self.swap_model_slot_direct(Slot::A, next)
    }

    /// Directly installs a pre-loaded model into the given slot without dropping on RT.
    #[inline]
    pub fn swap_model_slot_direct(
        &mut self,
        slot: Slot,
        next: Option<Box<LoadedModel>>,
    ) -> Option<Box<LoadedModel>> {
        let target = match slot {
            Slot::A => &mut self.active_model,
            Slot::B => &mut self.active_model_b,
        };
        let prev = target.take();
        if let Some(ref m) = next {
            self.telemetry.set_slimmable_index(m.active_slimmable_index);
        }
        *target = next;
        prev
    }

    /// Directly installs a pre-loaded IR into Slot A (for LV2 worker or tests).
    #[inline]
    pub fn swap_ir_direct(&mut self, next: Option<Box<LoadedIr>>) -> Option<Box<LoadedIr>> {
        self.swap_ir_slot_direct(Slot::A, next)
    }

    /// Directly installs a pre-loaded IR into the given slot without dropping on RT.
    #[inline]
    pub fn swap_ir_slot_direct(
        &mut self,
        slot: Slot,
        next: Option<Box<LoadedIr>>,
    ) -> Option<Box<LoadedIr>> {
        let target = match slot {
            Slot::A => &mut self.active_ir,
            Slot::B => &mut self.active_ir_b,
        };
        let prev = target.take();
        *target = next;
        prev
    }

    /// Drains newly loaded models/IRs from the worker thread without ever deallocating on RT.
    #[inline]
    pub fn poll_loader_updates(&mut self) {
        while let Ok(asset) = self.asset_rx.pop() {
            match asset {
                LoadedAsset::Model(slot, next) => {
                    self.telemetry
                        .set_slimmable_index(next.active_slimmable_index);
                    let target = match slot {
                        Slot::A => &mut self.active_model,
                        Slot::B => &mut self.active_model_b,
                    };
                    if let Some(old) = target.replace(next) {
                        self.retire_model(old);
                    }
                }
                LoadedAsset::ClearedModel(slot) => {
                    let target = match slot {
                        Slot::A => &mut self.active_model,
                        Slot::B => &mut self.active_model_b,
                    };
                    if let Some(old) = target.take() {
                        self.retire_model(old);
                    }
                    self.telemetry.set_slimmable_index(0);
                }
                LoadedAsset::Ir(slot, next) => {
                    let target = match slot {
                        Slot::A => &mut self.active_ir,
                        Slot::B => &mut self.active_ir_b,
                    };
                    if let Some(old) = target.replace(next) {
                        self.retire_ir(old);
                    }
                }
                LoadedAsset::ClearedIr(slot) => {
                    let target = match slot {
                        Slot::A => &mut self.active_ir,
                        Slot::B => &mut self.active_ir_b,
                    };
                    if let Some(old) = target.take() {
                        self.retire_ir(old);
                    }
                }
            }
        }
    }

    #[inline]
    fn retire_model(&mut self, old: Box<LoadedModel>) {
        // If retirement ring were full, put old back in a leak box? Wait: cap=16 with rare GUI swaps
        // ensures push always succeeds cleanly. If somehow full, forget rather than dealloc on RT.
        if let Err(rtrb::PushError::Full(returned)) = self.retired_tx.push(RetiredAsset::Model(old))
        {
            std::mem::forget(returned);
        }
    }

    #[inline]
    fn retire_ir(&mut self, old: Box<LoadedIr>) {
        if let Err(rtrb::PushError::Full(returned)) = self.retired_tx.push(RetiredAsset::Ir(old)) {
            std::mem::forget(returned);
        }
    }

    /// Processes a mono sample slice strictly without allocation or locks.
    #[inline]
    pub fn process_mono_in_place(&mut self, samples: &mut [f32], params: &DspParams) {
        self.poll_loader_updates();
        self.telemetry.set_active_slot_b(params.active_slot_b);

        let mut in_peak = 0.0_f32;
        for &s in samples.iter() {
            let v = if s.is_finite() { libm::fabsf(s) } else { 0.0 };
            if v > in_peak {
                in_peak = v;
            }
        }
        self.telemetry.set_input_peak(in_peak);

        if params.bypass {
            self.update_ir_status_metric(params);
            self.telemetry.set_output_peak(in_peak);
            return;
        }

        if params.gate_enabled {
            self.gate
                .process_in_place(samples, params.gate_threshold_db);
        }

        let active_model_ref = if params.active_slot_b {
            self.active_model_b.as_ref()
        } else {
            self.active_model.as_ref()
        };

        let (auto_in_db, auto_out_db, effective_includes_cab) = match active_model_ref {
            Some(loaded) => {
                let in_db = if params.auto_calibrate_input {
                    compute_auto_input_trim_db(
                        params.interface_headroom_dbu,
                        loaded.summary.input_level_dbu,
                    )
                } else {
                    0.0
                };
                let out_db = if params.normalize_loudness {
                    compute_auto_loudness_trim_db(
                        TARGET_LOUDNESS_DB,
                        loaded.summary.loudness,
                        params.loudness_max_boost_db,
                    )
                } else {
                    0.0
                };
                (in_db, out_db, loaded.summary.effective_includes_cab)
            }
            None => (0.0, 0.0, false),
        };

        let total_in_gain = db_to_linear(params.input_trim_db + auto_in_db);
        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            *s = x * total_in_gain;
        }

        let active_model_mut = if params.active_slot_b {
            self.active_model_b.as_mut()
        } else {
            self.active_model.as_mut()
        };
        if let Some(loaded) = active_model_mut {
            if let Some(slim) = loaded.model.as_slimmable_mut() {
                let scale = params.quality_scale.clamp(0.0, 1.0);
                slim.set_slim_size_and_reset(scale);
                loaded.active_slimmable_index = slim.active_index();
                self.telemetry
                    .set_slimmable_index(loaded.active_slimmable_index);
            }
            loaded.model.process_buffer(samples);
        } else {
            self.telemetry.set_slimmable_index(0);
        }

        let total_out_gain = db_to_linear(params.output_trim_db + auto_out_db);
        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            *s = x * total_out_gain;
        }

        let (w_a, w_b) = compute_ir_blend_weights(params.ir_blend);
        let ir_status = match (
            &mut self.active_ir,
            &mut self.active_ir_b,
            params.ir_enabled,
        ) {
            (None, None, _) => IrStatus::Empty,
            (_, _, false) => IrStatus::Disabled,
            (_, _, true)
                if should_auto_bypass_ir(params.ir_auto_bypass, effective_includes_cab) =>
            {
                IrStatus::AutoBypassedAmpCab
            }
            (Some(loaded_a), None, true) => {
                loaded_a.ir.process_in_place(samples);
                IrStatus::Active
            }
            (None, Some(loaded_b), true) => {
                loaded_b.ir.process_in_place(samples);
                IrStatus::Active
            }
            (Some(loaded_a), Some(_), true) if w_b <= 1.0e-6 => {
                loaded_a.ir.process_in_place(samples);
                IrStatus::Active
            }
            (Some(loaded_a), Some(loaded_b), true) => {
                let chunk_cap = self.ir_b_scratch.len().max(1);
                for chunk in samples.chunks_mut(chunk_cap) {
                    let len = chunk.len();
                    self.ir_b_scratch[..len].copy_from_slice(chunk);
                    loaded_a.ir.process_in_place(chunk);
                    loaded_b.ir.process_in_place(&mut self.ir_b_scratch[..len]);
                    for i in 0..len {
                        chunk[i] = w_a * chunk[i] + w_b * self.ir_b_scratch[i];
                    }
                }
                IrStatus::Active
            }
        };
        self.telemetry.set_ir_status(ir_status);

        if params.cab_filter_enabled {
            self.cab_filter
                .process_in_place(samples, params.cab_hpf_hz, params.cab_lpf_hz);
        }

        if params.dc_blocker_enabled {
            self.dc_blocker.process_in_place(samples);
        }

        if params.output_limiter_enabled {
            for s in samples.iter_mut() {
                *s = safety_limit_sample(*s);
            }
        }

        let mut out_peak = 0.0_f32;
        for s in samples.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
            let v = libm::fabsf(*s);
            if v > out_peak {
                out_peak = v;
            }
        }
        self.telemetry.set_output_peak(out_peak);
    }

    /// Processes stereo buffers (selectable L / R / L+R input -> panned dual-mono output) without allocation.
    #[inline]
    pub fn process_stereo_in_place(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        params: &DspParams,
    ) {
        let total = left.len().min(right.len());
        let chunk_cap = self.scratch.len().max(1);
        let (gain_l, gain_r) = compute_stereo_pan_gains(params.output_pan);
        let mut offset = 0;

        while offset < total {
            let len = (total - offset).min(chunk_cap);
            for i in 0..len {
                let l = left[offset + i];
                let r = right[offset + i];
                let l_fin = if l.is_finite() { l } else { 0.0 };
                let r_fin = if r.is_finite() { r } else { 0.0 };
                self.scratch[i] = match params.input_mode {
                    StereoInputMode::Left => l_fin,
                    StereoInputMode::Right => r_fin,
                    StereoInputMode::SumMono => 0.5 * (l_fin + r_fin),
                };
            }
            left[offset..offset + len].copy_from_slice(&self.scratch[..len]);
            self.process_mono_in_place(&mut left[offset..offset + len], params);
            for i in 0..len {
                let sample = left[offset + i];
                left[offset + i] = sample * gain_l;
                right[offset + i] = sample * gain_r;
            }
            offset += len;
        }
    }

    #[inline]
    fn update_ir_status_metric(&self, params: &DspParams) {
        let model_ref = if params.active_slot_b {
            self.active_model_b.as_ref()
        } else {
            self.active_model.as_ref()
        };
        let effective_includes_cab = model_ref.is_some_and(|m| m.summary.effective_includes_cab);
        let has_any_ir = self.active_ir.is_some() || self.active_ir_b.is_some();
        let status = if !has_any_ir {
            IrStatus::Empty
        } else if !params.ir_enabled {
            IrStatus::Disabled
        } else if should_auto_bypass_ir(params.ir_auto_bypass, effective_includes_cab) {
            IrStatus::AutoBypassedAmpCab
        } else {
            IrStatus::Active
        };
        self.telemetry.set_ir_status(status);
    }

    #[must_use]
    pub fn has_model(&self) -> bool {
        self.active_model.is_some()
    }

    #[must_use]
    pub fn has_ir(&self) -> bool {
        self.active_ir.is_some()
    }
}

/// Helper to construct an in-memory `CabinetIr` cleanly without filesystem access (primarily for tests).
pub fn make_ir_from_samples(
    samples: &[f32],
    sample_rate: u32,
) -> Result<Box<LoadedIr>, crate::ir::IrError> {
    let summary = crate::ir::IrSummary {
        path: std::path::PathBuf::from("memory.wav"),
        sample_rate,
        host_sample_rate: sample_rate,
        sample_rate_mismatch: false,
        channels: 1,
        len_samples: samples.len(),
        duration_ms: (samples.len() as f32) * 1000.0 / (sample_rate.max(1) as f32),
        energy_gain_db: 0.0,
    };
    let ir = CabinetIr::from_samples(samples, summary)?;
    Ok(Box::new(LoadedIr { ir }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety_limiter::SAFETY_CEILING_LINEAR;

    #[test]
    fn output_safety_limiter_caps_hot_output_and_bypasses_when_disabled() {
        let (mut engine, _loader) = NamEngine::new(48_000.0, 64);

        let mut hot_limited = vec![0.9_f32; 64];
        let params_limited = DspParams {
            auto_calibrate_input: false,
            normalize_loudness: false,
            output_trim_db: 24.0,
            dc_blocker_enabled: false,
            output_limiter_enabled: true,
            ..DspParams::default()
        };
        engine.process_mono_in_place(&mut hot_limited, &params_limited);
        for &s in &hot_limited {
            assert!(s.abs() <= SAFETY_CEILING_LINEAR);
        }
        assert!(engine.telemetry().snapshot().output_peak_linear <= SAFETY_CEILING_LINEAR);

        let mut hot_unclamped = vec![0.9_f32; 64];
        let params_unclamped = DspParams {
            output_limiter_enabled: false,
            ..params_limited
        };
        engine.process_mono_in_place(&mut hot_unclamped, &params_unclamped);
        assert!(hot_unclamped[0] > 10.0);
    }

    #[test]
    fn stereo_process_preserves_unity_when_only_left_input_driven() {
        let (mut engine_mono, _l1) = NamEngine::new(48_000.0, 64);
        let (mut engine_stereo, _l2) = NamEngine::new(48_000.0, 64);
        let params = DspParams {
            auto_calibrate_input: false,
            normalize_loudness: false,
            dc_blocker_enabled: false,
            output_limiter_enabled: false,
            ..DspParams::default()
        };

        let mut mono_ref = vec![0.25_f32; 64];
        engine_mono.process_mono_in_place(&mut mono_ref, &params);

        let mut stereo_l = vec![0.25_f32; 64];
        let mut stereo_r = vec![0.0_f32; 64];
        engine_stereo.process_stereo_in_place(&mut stereo_l, &mut stereo_r, &params);

        assert!((stereo_l[32] - mono_ref[32]).abs() < 1.0e-6);
        assert!((stereo_r[32] - mono_ref[32]).abs() < 1.0e-6);
    }

    #[test]
    fn stereo_process_outputs_both_channels_centered_and_respects_pan_and_input_mode() {
        let (mut engine, _loader) = NamEngine::new(48_000.0, 64);
        let base = DspParams {
            auto_calibrate_input: false,
            normalize_loudness: false,
            dc_blocker_enabled: false,
            output_limiter_enabled: false,
            ..DspParams::default()
        };

        // Hard left pan (-1.0) mutes right channel while preserving left at unity.
        let mut l = vec![0.4_f32; 32];
        let mut r = vec![0.0_f32; 32];
        engine.process_stereo_in_place(
            &mut l,
            &mut r,
            &DspParams {
                output_pan: -1.0,
                ..base
            },
        );
        assert!((l[16] - 0.4).abs() < 1.0e-6);
        assert!(r[16].abs() < 1.0e-6);

        // Hard right pan (+1.0) selects right channel when input_mode=Right and mutes left.
        let mut l2 = vec![0.0_f32; 32];
        let mut r2 = vec![0.3_f32; 32];
        engine.process_stereo_in_place(
            &mut l2,
            &mut r2,
            &DspParams {
                input_mode: StereoInputMode::Right,
                output_pan: 1.0,
                ..base
            },
        );
        assert!(l2[16].abs() < 1.0e-6);
        assert!((r2[16] - 0.3).abs() < 1.0e-6);

        // SumMono averages L+R and non-finite pan safely falls back to Center (1.0, 1.0).
        let mut l3 = vec![0.4_f32; 32];
        let mut r3 = vec![0.2_f32; 32];
        engine.process_stereo_in_place(
            &mut l3,
            &mut r3,
            &DspParams {
                input_mode: StereoInputMode::SumMono,
                output_pan: f32::NAN,
                ..base
            },
        );
        assert!((l3[16] - 0.3).abs() < 1.0e-6);
        assert!((r3[16] - 0.3).abs() < 1.0e-6);
        assert_eq!(compute_stereo_pan_gains(f32::NAN), (1.0, 1.0));
    }
}
