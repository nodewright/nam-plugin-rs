//! Complete lock-free real-time DSP processing engine.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use crate::calibration::{
    DEFAULT_LOUDNESS_MAX_BOOST_DB, SCARLETT_SOLO_3RD_GEN_MAX_DBU, TARGET_LOUDNESS_DB,
    compute_auto_input_trim_db, compute_auto_loudness_trim_db, db_to_linear, should_auto_bypass_ir,
};
use crate::dc_blocker::DcBlocker;
use crate::gate::NoiseGate;
use crate::ir::CabinetIr;
use crate::loader::{
    LoadedAsset, LoadedIr, LoadedModel, LoaderHandle, RetiredAsset, spawn_loader_pair,
};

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
}

/// Plain-value snapshot of real-time telemetry for UI display.
#[derive(Debug, Clone, Copy)]
pub struct EngineSnapshot {
    pub input_peak_linear: f32,
    pub output_peak_linear: f32,
    pub ir_status: IrStatus,
    pub active_slimmable_index: usize,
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

    #[must_use]
    pub fn snapshot(&self) -> EngineSnapshot {
        EngineSnapshot {
            input_peak_linear: f32::from_bits(self.input_peak_bits.load(Ordering::Relaxed)),
            output_peak_linear: f32::from_bits(self.output_peak_bits.load(Ordering::Relaxed)),
            ir_status: IrStatus::from_u8(self.ir_status.load(Ordering::Relaxed)),
            active_slimmable_index: usize::from(
                self.active_slimmable_index.load(Ordering::Relaxed),
            ),
        }
    }
}

/// Copyable per-block processing parameters read cleanly on the RT thread.
#[derive(Debug, Clone, Copy)]
pub struct DspParams {
    pub bypass: bool,
    pub input_trim_db: f32,
    pub output_trim_db: f32,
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
}

impl Default for DspParams {
    fn default() -> Self {
        Self {
            bypass: false,
            input_trim_db: 0.0,
            output_trim_db: 0.0,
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
        }
    }
}

/// Complete real-time NAM + Calibration + Gate + Zero-Latency UPOLA IR + DC Blocker engine.
pub struct NamEngine {
    active_model: Option<Box<LoadedModel>>,
    active_ir: Option<Box<LoadedIr>>,
    gate: NoiseGate,
    dc_blocker: DcBlocker,
    scratch: Vec<f32>,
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
        let engine = Self {
            active_model: None,
            active_ir: None,
            gate: NoiseGate::new(sr_f32),
            dc_blocker: DcBlocker::new(sr_f32),
            scratch: vec![0.0_f32; max_block_size.max(64)],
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
        self.dc_blocker.prepare(sr_f32);
        if self.scratch.len() < max_block_size {
            self.scratch.resize(max_block_size, 0.0);
        }
        if let Some(ref mut loaded) = self.active_model {
            loaded.model.reset();
        }
        if let Some(ref mut loaded_ir) = self.active_ir {
            loaded_ir.ir.reset();
        }
    }

    /// Resets stateful filters and model streaming history without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.gate.reset();
        self.dc_blocker.reset();
        if let Some(ref mut loaded) = self.active_model {
            loaded.model.reset();
        }
        if let Some(ref mut loaded_ir) = self.active_ir {
            loaded_ir.ir.reset();
        }
    }

    /// Directly installs a pre-loaded model (intended for LV2 worker_response or tests).
    /// Returns any displaced model so the caller drops it off the RT thread.
    #[inline]
    pub fn swap_model_direct(
        &mut self,
        next: Option<Box<LoadedModel>>,
    ) -> Option<Box<LoadedModel>> {
        let prev = self.active_model.take();
        if let Some(ref m) = next {
            self.telemetry.set_slimmable_index(m.active_slimmable_index);
        }
        self.active_model = next;
        prev
    }

    /// Directly installs a pre-loaded IR (intended for LV2 worker_response or tests).
    /// Returns any displaced IR so the caller drops it off the RT thread.
    #[inline]
    pub fn swap_ir_direct(&mut self, next: Option<Box<LoadedIr>>) -> Option<Box<LoadedIr>> {
        let prev = self.active_ir.take();
        self.active_ir = next;
        prev
    }

    /// Drains newly loaded models/IRs from the worker thread without ever deallocating on RT.
    #[inline]
    pub fn poll_loader_updates(&mut self) {
        while let Ok(asset) = self.asset_rx.pop() {
            match asset {
                LoadedAsset::Model(next) => {
                    self.telemetry
                        .set_slimmable_index(next.active_slimmable_index);
                    if let Some(old) = self.active_model.replace(next) {
                        self.retire_model(old);
                    }
                }
                LoadedAsset::ClearedModel => {
                    if let Some(old) = self.active_model.take() {
                        self.retire_model(old);
                    }
                    self.telemetry.set_slimmable_index(0);
                }
                LoadedAsset::Ir(next) => {
                    if let Some(old) = self.active_ir.replace(next) {
                        self.retire_ir(old);
                    }
                }
                LoadedAsset::ClearedIr => {
                    if let Some(old) = self.active_ir.take() {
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

        let (auto_in_db, auto_out_db, effective_includes_cab) = match self.active_model.as_ref() {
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

        if let Some(ref mut loaded) = self.active_model {
            if let Some(slim) = loaded.model.as_slimmable_mut() {
                let scale = params.quality_scale.clamp(0.0, 1.0);
                slim.set_slim_size_and_reset(scale);
                loaded.active_slimmable_index = slim.active_index();
                self.telemetry
                    .set_slimmable_index(loaded.active_slimmable_index);
            }
            loaded.model.process_buffer(samples);
        }

        let total_out_gain = db_to_linear(params.output_trim_db + auto_out_db);
        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            *s = x * total_out_gain;
        }

        let ir_status = match (&mut self.active_ir, params.ir_enabled) {
            (None, _) => IrStatus::Empty,
            (Some(_), false) => IrStatus::Disabled,
            (Some(_), true)
                if should_auto_bypass_ir(params.ir_auto_bypass, effective_includes_cab) =>
            {
                IrStatus::AutoBypassedAmpCab
            }
            (Some(loaded_ir), true) => {
                loaded_ir.ir.process_in_place(samples);
                IrStatus::Active
            }
        };
        self.telemetry.set_ir_status(ir_status);

        if params.dc_blocker_enabled {
            self.dc_blocker.process_in_place(samples);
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

    /// Processes stereo buffers (dual-mono or stereo summed DI -> dual-mono output) without allocation.
    #[inline]
    pub fn process_stereo_in_place(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        params: &DspParams,
    ) {
        let total = left.len().min(right.len());
        let chunk_cap = self.scratch.len().max(1);
        let mut offset = 0;

        while offset < total {
            let len = (total - offset).min(chunk_cap);
            for i in 0..len {
                let l = left[offset + i];
                let r = right[offset + i];
                self.scratch[i] = 0.5
                    * ((if l.is_finite() { l } else { 0.0 })
                        + (if r.is_finite() { r } else { 0.0 }));
            }
            // Temporarily process in scratch via raw split borrow avoidance by processing left slice!
            // Better: copy mono sum directly into `left[offset..offset+len]` and mirror to `right`!
            left[offset..offset + len].copy_from_slice(&self.scratch[..len]);
            self.process_mono_in_place(&mut left[offset..offset + len], params);
            right[offset..offset + len].copy_from_slice(&left[offset..offset + len]);
            offset += len;
        }
    }

    #[inline]
    fn update_ir_status_metric(&self, params: &DspParams) {
        let effective_includes_cab = self
            .active_model
            .as_ref()
            .is_some_and(|m| m.summary.effective_includes_cab);
        let status = match (&self.active_ir, params.ir_enabled) {
            (None, _) => IrStatus::Empty,
            (Some(_), false) => IrStatus::Disabled,
            (Some(_), true)
                if should_auto_bypass_ir(params.ir_auto_bypass, effective_includes_cab) =>
            {
                IrStatus::AutoBypassedAmpCab
            }
            (Some(_), true) => IrStatus::Active,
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
