//! Pure-Rust Neural Amp Modeler VST3 + CLAP plugin with lock-free dual-slot loading,
//! MIDI PC/CC footswitch control, dual-IR blend, cab filters, and `egui` studio UI.

#![allow(semicolon_in_expressions_from_non_local_macros)]

mod editor;
pub mod gl_editor;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub mod glibc_compat;
mod presets;
pub mod soft_renderer;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub use glibc_compat::{__wrap_acosf, __wrap_atan2f, __wrap_log10f};

use std::path::Path;
use std::sync::atomic::{AtomicI8, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nam_dsp::engine::EngineTelemetry;
use nam_dsp::loader::Slot;
use nam_dsp::{
    DEFAULT_CAB_HPF_HZ, DEFAULT_CAB_LPF_HZ, DEFAULT_LOUDNESS_MAX_BOOST_DB, DspParams, LoaderHandle,
    MAX_CAB_HPF_HZ, MAX_CAB_LPF_HZ, MIN_CAB_HPF_HZ, MIN_CAB_LPF_HZ, NamEngine,
    SCARLETT_SOLO_3RD_GEN_MAX_DBU, StereoInputMode,
};
use nih_plug::params::persist::PersistentField;
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;

use crate::presets::load_sound_kits;

const OVERRIDE_NONE: i8 = -1;

/// Plugin-level stereo input selector backed by `nih_plug::Enum`.
#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum PluginInputMode {
    #[name = "Left (Ch 1)"]
    Left,
    #[name = "Right (Ch 2)"]
    Right,
    #[name = "Sum (L+R)"]
    SumMono,
}

impl From<PluginInputMode> for StereoInputMode {
    fn from(mode: PluginInputMode) -> Self {
        match mode {
            PluginInputMode::Left => Self::Left,
            PluginInputMode::Right => Self::Right,
            PluginInputMode::SumMono => Self::SumMono,
        }
    }
}

fn format_pan_value(pan: f32) -> String {
    if pan.abs() < 0.005 {
        String::from("Center (L+R)")
    } else if pan < 0.0 {
        format!("{:.0}% L", -pan * 100.0)
    } else {
        format!("{:.0}% R", pan * 100.0)
    }
}

fn parse_pan_value(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("c")
        || trimmed.eq_ignore_ascii_case("center")
        || trimmed.eq_ignore_ascii_case("center (l+r)")
    {
        return Some(0.0);
    }
    let upper = trimmed.to_ascii_uppercase();
    if let Some(num) = upper
        .strip_suffix("% L")
        .or_else(|| upper.strip_suffix('L'))
    {
        let pct = num.trim().parse::<f32>().ok()?;
        let norm = if pct.abs() > 1.0 { pct / 100.0 } else { pct };
        return Some((-norm.abs()).clamp(-1.0, 1.0));
    }
    if let Some(num) = upper
        .strip_suffix("% R")
        .or_else(|| upper.strip_suffix('R'))
    {
        let pct = num.trim().parse::<f32>().ok()?;
        let norm = if pct.abs() > 1.0 { pct / 100.0 } else { pct };
        return Some(norm.abs().clamp(-1.0, 1.0));
    }
    let cleaned = trimmed.trim_end_matches('%').trim();
    let val = cleaned.parse::<f32>().ok()?;
    let norm = if trimmed.contains('%') || val.abs() > 1.0 {
        val / 100.0
    } else {
        val
    };
    norm.is_finite().then(|| norm.clamp(-1.0, 1.0))
}

/// Lock-free atomic MIDI override bank + pending Sound Kit recall index.
#[derive(Debug)]
pub struct MidiControlState {
    pending_kit_index: AtomicI32,
    slot_b: AtomicI8,
    gate_enabled: AtomicI8,
    ir_enabled: AtomicI8,
    cab_filter_enabled: AtomicI8,
    bypass: AtomicI8,
    quality_scale_bits: AtomicU32,
    ir_blend_bits: AtomicU32,
}

impl Default for MidiControlState {
    fn default() -> Self {
        Self {
            pending_kit_index: AtomicI32::new(-1),
            slot_b: AtomicI8::new(OVERRIDE_NONE),
            gate_enabled: AtomicI8::new(OVERRIDE_NONE),
            ir_enabled: AtomicI8::new(OVERRIDE_NONE),
            cab_filter_enabled: AtomicI8::new(OVERRIDE_NONE),
            bypass: AtomicI8::new(OVERRIDE_NONE),
            quality_scale_bits: AtomicU32::new(u32::MAX),
            ir_blend_bits: AtomicU32::new(u32::MAX),
        }
    }
}

impl MidiControlState {
    #[inline]
    fn set_bool(slot: &AtomicI8, val: bool) {
        slot.store(i8::from(val), Ordering::Release);
    }

    #[inline]
    fn clear_bool(slot: &AtomicI8) {
        slot.store(OVERRIDE_NONE, Ordering::Release);
    }

    #[inline]
    fn resolve_bool(slot: &AtomicI8, host_val: bool, host_changed: bool) -> bool {
        if host_changed {
            Self::clear_bool(slot);
            return host_val;
        }
        match slot.load(Ordering::Acquire) {
            0 => false,
            1 => true,
            _ => host_val,
        }
    }

    #[inline]
    fn set_f32(slot: &AtomicU32, val: f32) {
        slot.store(val.clamp(0.0, 1.0).to_bits(), Ordering::Release);
    }

    #[inline]
    fn clear_f32(slot: &AtomicU32) {
        slot.store(u32::MAX, Ordering::Release);
    }

    #[inline]
    fn resolve_f32(slot: &AtomicU32, host_val: f32, host_changed: bool) -> f32 {
        if host_changed {
            Self::clear_f32(slot);
            return host_val;
        }
        let bits = slot.load(Ordering::Acquire);
        if bits == u32::MAX {
            host_val
        } else {
            f32::from_bits(bits).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HostParamSnapshot {
    slot_b: bool,
    gate_enabled: bool,
    ir_enabled: bool,
    cab_filter_enabled: bool,
    bypass: bool,
    quality_scale: f32,
    ir_blend: f32,
}

impl HostParamSnapshot {
    fn from_params(params: &NamPluginParams) -> Self {
        Self {
            slot_b: params.active_slot_b.value(),
            gate_enabled: params.gate_enabled.value(),
            ir_enabled: params.ir_enabled.value(),
            cab_filter_enabled: params.cab_filter_enabled.value(),
            bypass: params.bypass.value(),
            quality_scale: params.quality_scale.value(),
            ir_blend: params.ir_blend.value(),
        }
    }
}

/// Applies one incoming MIDI event into `MidiControlState` strictly lock-free.
/// Returns `true` if a background Sound Kit load should be scheduled.
#[inline]
pub fn apply_midi_event<S>(event: NoteEvent<S>, midi: &MidiControlState) -> bool {
    match event {
        NoteEvent::MidiProgramChange { program, .. } => {
            midi.pending_kit_index
                .store(i32::from(program), Ordering::Release);
            true
        }
        NoteEvent::MidiCC { cc: 20, value, .. } => {
            MidiControlState::set_bool(&midi.slot_b, value >= 0.5);
            false
        }
        NoteEvent::MidiCC { cc: 21, value, .. } => {
            MidiControlState::set_bool(&midi.gate_enabled, value >= 0.5);
            false
        }
        NoteEvent::MidiCC { cc: 22, value, .. } => {
            MidiControlState::set_bool(&midi.ir_enabled, value >= 0.5);
            false
        }
        NoteEvent::MidiCC { cc: 23, value, .. } => {
            MidiControlState::set_bool(&midi.cab_filter_enabled, value >= 0.5);
            false
        }
        NoteEvent::MidiCC { cc: 24, value, .. } => {
            MidiControlState::set_f32(&midi.quality_scale_bits, value);
            false
        }
        NoteEvent::MidiCC { cc: 25, value, .. } => {
            MidiControlState::set_f32(&midi.ir_blend_bits, value);
            false
        }
        NoteEvent::MidiCC { cc: 26, value, .. } => {
            MidiControlState::set_bool(&midi.bypass, value >= 0.5);
            false
        }
        NoteEvent::MidiCC { cc: 27, value, .. } => {
            let idx = (value.clamp(0.0, 1.0) * 127.0).round() as i32;
            midi.pending_kit_index.store(idx, Ordering::Release);
            true
        }
        _ => false,
    }
}

/// Persisted file path with a lock-free monotonic revision counter so the audio
/// thread can schedule background reloads without acquiring any mutex.
#[derive(Debug, Default)]
struct PersistedPathInner {
    value: Mutex<String>,
    revision: AtomicU64,
}

#[derive(Debug, Clone, Default)]
pub struct PersistedPath(Arc<PersistedPathInner>);

impl PersistedPath {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn get(&self) -> String {
        match self.0.value.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    pub fn update(&self, next: String) {
        let changed = match self.0.value.lock() {
            Ok(mut g) => {
                let diff = *g != next;
                *g = next;
                diff
            }
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                let diff = *g != next;
                *g = next;
                diff
            }
        };
        if changed {
            self.0.revision.fetch_add(1, Ordering::Release);
        }
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.0.revision.load(Ordering::Acquire)
    }
}

impl<'a> PersistentField<'a, String> for PersistedPath {
    fn set(&self, new_value: String) {
        self.update(new_value);
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&String) -> R,
    {
        match self.0.value.lock() {
            Ok(g) => f(&g),
            Err(poisoned) => f(&poisoned.into_inner()),
        }
    }
}

#[derive(Params)]
pub struct NamPluginParams {
    #[persist = "editor-state"]
    pub editor_state: Arc<EguiState>,
    #[persist = "model-path"]
    pub model_path: PersistedPath,
    #[persist = "ir-path"]
    pub ir_path: PersistedPath,
    #[persist = "model-b-path"]
    pub model_b_path: PersistedPath,
    #[persist = "ir-b-path"]
    pub ir_b_path: PersistedPath,

    #[id = "bypass"]
    pub bypass: BoolParam,
    #[id = "slot_b"]
    pub active_slot_b: BoolParam,
    #[id = "in_mode"]
    pub input_mode: EnumParam<PluginInputMode>,
    #[id = "in_trim"]
    pub input_trim_db: FloatParam,
    #[id = "out_trim"]
    pub output_trim_db: FloatParam,
    #[id = "out_pan"]
    pub output_pan: FloatParam,
    #[id = "auto_cal"]
    pub auto_calibrate_input: BoolParam,
    #[id = "headroom"]
    pub interface_headroom_dbu: FloatParam,
    #[id = "norm_loud"]
    pub normalize_loudness: BoolParam,
    #[id = "loud_cap"]
    pub loudness_max_boost_db: FloatParam,
    #[id = "quality"]
    pub quality_scale: FloatParam,
    #[id = "gate_on"]
    pub gate_enabled: BoolParam,
    #[id = "gate_thr"]
    pub gate_threshold_db: FloatParam,
    #[id = "ir_on"]
    pub ir_enabled: BoolParam,
    #[id = "ir_auto"]
    pub ir_auto_bypass: BoolParam,
    #[id = "ir_blend"]
    pub ir_blend: FloatParam,
    #[id = "cab_flt"]
    pub cab_filter_enabled: BoolParam,
    #[id = "cab_hpf"]
    pub cab_hpf_hz: FloatParam,
    #[id = "cab_lpf"]
    pub cab_lpf_hz: FloatParam,
    #[id = "dc_block"]
    pub dc_blocker_enabled: BoolParam,
    #[id = "safety_lim"]
    pub output_limiter_enabled: BoolParam,
}

impl Default for NamPluginParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(860, 635),
            model_path: PersistedPath::new(),
            ir_path: PersistedPath::new(),
            model_b_path: PersistedPath::new(),
            ir_b_path: PersistedPath::new(),
            bypass: BoolParam::new("Bypass", false).make_bypass(),
            active_slot_b: BoolParam::new("Active Slot B", false),
            input_mode: EnumParam::new("Input Mode", PluginInputMode::Left),
            input_trim_db: FloatParam::new(
                "Input Trim",
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 24.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.1)
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            output_trim_db: FloatParam::new(
                "Output Trim",
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 24.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.1)
            .with_value_to_string(formatters::v2s_f32_rounded(2)),
            output_pan: FloatParam::new(
                "Output Pan",
                0.0,
                FloatRange::Linear {
                    min: -1.0,
                    max: 1.0,
                },
            )
            .with_step_size(0.01)
            .with_value_to_string(Arc::new(format_pan_value))
            .with_string_to_value(Arc::new(parse_pan_value)),
            auto_calibrate_input: BoolParam::new("Auto Input Cal", true),
            interface_headroom_dbu: FloatParam::new(
                "Interface Headroom",
                SCARLETT_SOLO_3RD_GEN_MAX_DBU,
                FloatRange::Linear {
                    min: 0.0,
                    max: 24.0,
                },
            )
            .with_unit(" dBu")
            .with_step_size(0.1)
            .with_value_to_string(formatters::v2s_f32_rounded(1)),
            normalize_loudness: BoolParam::new("Normalize -18 dB", true),
            loudness_max_boost_db: FloatParam::new(
                "Max Loudness Boost",
                DEFAULT_LOUDNESS_MAX_BOOST_DB,
                FloatRange::Linear {
                    min: 0.0,
                    max: 18.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.5)
            .with_value_to_string(formatters::v2s_f32_rounded(1)),
            quality_scale: FloatParam::new(
                "A2 Slim Quality",
                1.0,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_step_size(0.01)
            .with_value_to_string(formatters::v2s_f32_percentage(0)),
            gate_enabled: BoolParam::new("Noise Gate", false),
            gate_threshold_db: FloatParam::new(
                "Gate Threshold",
                -65.0,
                FloatRange::Linear {
                    min: -90.0,
                    max: -20.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.5)
            .with_value_to_string(formatters::v2s_f32_rounded(1)),
            ir_enabled: BoolParam::new("Cab IR Enabled", true),
            ir_auto_bypass: BoolParam::new("Auto Bypass Cab IR", true),
            ir_blend: FloatParam::new(
                "IR A/B Blend",
                0.0,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_step_size(0.01)
            .with_value_to_string(formatters::v2s_f32_percentage(0)),
            cab_filter_enabled: BoolParam::new("Cab Filter", false),
            cab_hpf_hz: FloatParam::new(
                "Cab HPF",
                DEFAULT_CAB_HPF_HZ,
                FloatRange::Linear {
                    min: MIN_CAB_HPF_HZ,
                    max: MAX_CAB_HPF_HZ,
                },
            )
            .with_unit(" Hz")
            .with_step_size(1.0)
            .with_value_to_string(formatters::v2s_f32_rounded(0)),
            cab_lpf_hz: FloatParam::new(
                "Cab LPF",
                DEFAULT_CAB_LPF_HZ,
                FloatRange::Linear {
                    min: MIN_CAB_LPF_HZ,
                    max: MAX_CAB_LPF_HZ,
                },
            )
            .with_unit(" Hz")
            .with_step_size(50.0)
            .with_value_to_string(formatters::v2s_f32_rounded(0)),
            dc_blocker_enabled: BoolParam::new("DC Blocker", true),
            output_limiter_enabled: BoolParam::new("Safety Limiter (-1 dB)", true),
        }
    }
}

pub enum BackgroundTask {
    SyncAssets,
    LoadMidiKit,
}

pub struct NamPlugin {
    params: Arc<NamPluginParams>,
    engine: NamEngine,
    loader: Arc<LoaderHandle>,
    telemetry: Arc<EngineTelemetry>,
    midi_state: Arc<MidiControlState>,
    sample_rate_bits: Arc<AtomicU64>,
    seen_model_rev: u64,
    seen_ir_rev: u64,
    seen_model_b_rev: u64,
    seen_ir_b_rev: u64,
    active_input_channels: u32,
    last_host_params: HostParamSnapshot,
}

impl Default for NamPlugin {
    fn default() -> Self {
        let (engine, loader) = NamEngine::new(48_000.0, 2048);
        let telemetry = engine.telemetry();
        let params = Arc::new(NamPluginParams::default());
        let last_host_params = HostParamSnapshot::from_params(&params);
        Self {
            params,
            engine,
            loader: Arc::new(loader),
            telemetry,
            midi_state: Arc::new(MidiControlState::default()),
            sample_rate_bits: Arc::new(AtomicU64::new(48_000.0_f64.to_bits())),
            seen_model_rev: 0,
            seen_ir_rev: 0,
            seen_model_b_rev: 0,
            seen_ir_b_rev: 0,
            active_input_channels: 2,
            last_host_params,
        }
    }
}

impl NamPlugin {
    fn sync_model_slot(
        slot: Slot,
        want: &str,
        current: Option<&str>,
        loader: &LoaderHandle,
        sr: f64,
    ) {
        if want != current.unwrap_or_default() {
            if want.is_empty() {
                loader.request_unload_model_slot(slot);
            } else {
                loader.request_load_model_slot(slot, Path::new(want), sr);
            }
        }
    }

    fn sync_ir_slot(slot: Slot, want: &str, current: Option<&str>, loader: &LoaderHandle, sr: f64) {
        if want != current.unwrap_or_default() {
            if want.is_empty() {
                loader.request_unload_ir_slot(slot);
            } else {
                loader.request_load_ir_slot(slot, Path::new(want), sr.round().max(1.0) as u32);
            }
        }
    }

    fn sync_persisted_assets(
        params: &NamPluginParams,
        loader: &LoaderHandle,
        sample_rate_bits: &AtomicU64,
    ) {
        let host_sr = f64::from_bits(sample_rate_bits.load(Ordering::Relaxed)).max(1.0);
        let snapshot = loader.status_snapshot();

        let cur_model_a = snapshot
            .model_summary
            .as_ref()
            .map(|s| s.path.to_string_lossy().into_owned());
        Self::sync_model_slot(
            Slot::A,
            &params.model_path.get(),
            cur_model_a.as_deref(),
            loader,
            host_sr,
        );

        let cur_model_b = snapshot
            .model_b_summary
            .as_ref()
            .map(|s| s.path.to_string_lossy().into_owned());
        Self::sync_model_slot(
            Slot::B,
            &params.model_b_path.get(),
            cur_model_b.as_deref(),
            loader,
            host_sr,
        );

        let cur_ir_a = snapshot
            .ir_summary
            .as_ref()
            .map(|s| s.path.to_string_lossy().into_owned());
        Self::sync_ir_slot(
            Slot::A,
            &params.ir_path.get(),
            cur_ir_a.as_deref(),
            loader,
            host_sr,
        );

        let cur_ir_b = snapshot
            .ir_b_summary
            .as_ref()
            .map(|s| s.path.to_string_lossy().into_owned());
        Self::sync_ir_slot(
            Slot::B,
            &params.ir_b_path.get(),
            cur_ir_b.as_deref(),
            loader,
            host_sr,
        );
    }

    fn load_midi_kit(
        params: &NamPluginParams,
        loader: &LoaderHandle,
        midi: &MidiControlState,
        sample_rate_bits: &AtomicU64,
    ) {
        let idx = midi.pending_kit_index.swap(-1, Ordering::AcqRel);
        if idx < 0 {
            return;
        }
        let kits = load_sound_kits();
        let Some(kit) = kits.get(idx as usize) else {
            return;
        };
        let host_sr = f64::from_bits(sample_rate_bits.load(Ordering::Relaxed)).max(1.0);
        params.model_path.update(kit.nam_path.clone());
        loader.request_load_model_slot(Slot::A, Path::new(&kit.nam_path), host_sr);
        if kit.ir_path.trim().is_empty() {
            params.ir_path.update(String::new());
            loader.request_unload_ir_slot(Slot::A);
        } else {
            params.ir_path.update(kit.ir_path.clone());
            loader.request_load_ir_slot(
                Slot::A,
                Path::new(&kit.ir_path),
                host_sr.round().max(1.0) as u32,
            );
        }
        MidiControlState::set_bool(&midi.slot_b, false);
        MidiControlState::set_bool(&midi.gate_enabled, kit.gate_enabled);
        MidiControlState::set_bool(&midi.ir_enabled, true);
    }
}

impl Plugin for NamPlugin {
    const NAME: &'static str = "NAM-RS";
    const VENDOR: &'static str = "EpicBlackWolfZ";
    const URL: &'static str = "https://github.com/EpicBlackWolfZ/nam-plugin-rs";
    const EMAIL: &'static str = "opensource@epicblackwolfz.invalid";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
    ];

    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ();
    type BackgroundTask = BackgroundTask;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn task_executor(&mut self) -> TaskExecutor<Self> {
        let params = self.params.clone();
        let loader = self.loader.clone();
        let midi = self.midi_state.clone();
        let sr_bits = self.sample_rate_bits.clone();
        Box::new(move |task| match task {
            BackgroundTask::SyncAssets => Self::sync_persisted_assets(&params, &loader, &sr_bits),
            BackgroundTask::LoadMidiKit => Self::load_midi_kit(&params, &loader, &midi, &sr_bits),
        })
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        editor::create_editor(
            self.params.clone(),
            self.loader.clone(),
            self.telemetry.clone(),
            self.sample_rate_bits.clone(),
        )
    }

    fn initialize(
        &mut self,
        audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        self.active_input_channels = audio_io_layout
            .main_input_channels
            .map_or(0, NonZeroU32::get);
        let sr = f64::from(buffer_config.sample_rate.max(8000.0));
        self.sample_rate_bits.store(sr.to_bits(), Ordering::Relaxed);
        self.engine
            .prepare(sr, buffer_config.max_buffer_size.max(64) as usize);
        self.loader.update_host_sample_rate(sr);
        self.seen_model_rev = self.params.model_path.revision();
        self.seen_ir_rev = self.params.ir_path.revision();
        self.seen_model_b_rev = self.params.model_b_path.revision();
        self.seen_ir_b_rev = self.params.ir_b_path.revision();
        self.last_host_params = HostParamSnapshot::from_params(&self.params);
        Self::sync_persisted_assets(&self.params, &self.loader, &self.sample_rate_bits);
        true
    }

    fn reset(&mut self) {
        self.engine.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let m_rev = self.params.model_path.revision();
        let ir_rev = self.params.ir_path.revision();
        let mb_rev = self.params.model_b_path.revision();
        let irb_rev = self.params.ir_b_path.revision();
        if m_rev != self.seen_model_rev
            || ir_rev != self.seen_ir_rev
            || mb_rev != self.seen_model_b_rev
            || irb_rev != self.seen_ir_b_rev
        {
            self.seen_model_rev = m_rev;
            self.seen_ir_rev = ir_rev;
            self.seen_model_b_rev = mb_rev;
            self.seen_ir_b_rev = irb_rev;
            context.execute_background(BackgroundTask::SyncAssets);
        }

        let mut want_midi_kit = false;
        while let Some(ev) = context.next_event() {
            if apply_midi_event(ev, &self.midi_state) {
                want_midi_kit = true;
            }
        }
        if want_midi_kit {
            context.execute_background(BackgroundTask::LoadMidiKit);
        }

        let cur = HostParamSnapshot::from_params(&self.params);
        let prev = self.last_host_params;
        self.last_host_params = cur;

        let dsp_params = DspParams {
            bypass: MidiControlState::resolve_bool(
                &self.midi_state.bypass,
                cur.bypass,
                cur.bypass != prev.bypass,
            ),
            active_slot_b: MidiControlState::resolve_bool(
                &self.midi_state.slot_b,
                cur.slot_b,
                cur.slot_b != prev.slot_b,
            ),
            input_mode: if self.active_input_channels <= 1 {
                StereoInputMode::Left
            } else {
                self.params.input_mode.value().into()
            },
            input_trim_db: self.params.input_trim_db.value(),
            output_trim_db: self.params.output_trim_db.value(),
            output_pan: self.params.output_pan.value(),
            auto_calibrate_input: self.params.auto_calibrate_input.value(),
            interface_headroom_dbu: self.params.interface_headroom_dbu.value(),
            normalize_loudness: self.params.normalize_loudness.value(),
            loudness_max_boost_db: self.params.loudness_max_boost_db.value(),
            quality_scale: MidiControlState::resolve_f32(
                &self.midi_state.quality_scale_bits,
                cur.quality_scale,
                (cur.quality_scale - prev.quality_scale).abs() > 1.0e-6,
            ),
            gate_enabled: MidiControlState::resolve_bool(
                &self.midi_state.gate_enabled,
                cur.gate_enabled,
                cur.gate_enabled != prev.gate_enabled,
            ),
            gate_threshold_db: self.params.gate_threshold_db.value(),
            ir_enabled: MidiControlState::resolve_bool(
                &self.midi_state.ir_enabled,
                cur.ir_enabled,
                cur.ir_enabled != prev.ir_enabled,
            ),
            ir_auto_bypass: self.params.ir_auto_bypass.value(),
            ir_blend: MidiControlState::resolve_f32(
                &self.midi_state.ir_blend_bits,
                cur.ir_blend,
                (cur.ir_blend - prev.ir_blend).abs() > 1.0e-6,
            ),
            cab_filter_enabled: MidiControlState::resolve_bool(
                &self.midi_state.cab_filter_enabled,
                cur.cab_filter_enabled,
                cur.cab_filter_enabled != prev.cab_filter_enabled,
            ),
            cab_hpf_hz: self.params.cab_hpf_hz.value(),
            cab_lpf_hz: self.params.cab_lpf_hz.value(),
            dc_blocker_enabled: self.params.dc_blocker_enabled.value(),
            output_limiter_enabled: self.params.output_limiter_enabled.value(),
        };

        let channels = buffer.as_slice();
        match channels {
            [] => {}
            [mono] => self.engine.process_mono_in_place(mono, &dsp_params),
            [left, right, ..] => {
                self.engine
                    .process_stereo_in_place(left, right, &dsp_params);
            }
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for NamPlugin {
    const CLAP_ID: &'static str = "io.epicblackwolfz.nam-plugin-rs";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Pure-Rust Neural Amp Modeler with calibrated gain & zero-latency cab IR");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Mono,
        ClapFeature::Stereo,
        ClapFeature::Distortion,
    ];
}

impl Vst3Plugin for NamPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"NamPluginRs00001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Distortion];
}

nih_export_clap!(NamPlugin);
nih_export_vst3!(NamPlugin);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_pc_and_cc_update_lock_free_overrides_and_host_changes_take_precedence() {
        let state = MidiControlState::default();

        assert!(apply_midi_event(
            NoteEvent::MidiProgramChange::<()> {
                timing: 0,
                channel: 0,
                program: 3,
            },
            &state
        ));
        assert_eq!(state.pending_kit_index.swap(-1, Ordering::AcqRel), 3);

        assert!(apply_midi_event(
            NoteEvent::MidiCC::<()> {
                timing: 0,
                channel: 0,
                cc: 27,
                value: 2.0 / 127.0,
            },
            &state
        ));
        assert_eq!(state.pending_kit_index.swap(-1, Ordering::AcqRel), 2);

        assert!(!apply_midi_event(
            NoteEvent::MidiCC::<()> {
                timing: 0,
                channel: 0,
                cc: 20,
                value: 1.0,
            },
            &state
        ));
        assert!(MidiControlState::resolve_bool(&state.slot_b, false, false));
        // Host UI/DAW toggle clears the MIDI override immediately.
        assert!(!MidiControlState::resolve_bool(&state.slot_b, false, true));
        assert!(!MidiControlState::resolve_bool(&state.slot_b, false, false));

        assert!(!apply_midi_event(
            NoteEvent::MidiCC::<()> {
                timing: 0,
                channel: 0,
                cc: 25,
                value: 0.75,
            },
            &state
        ));
        assert!(
            (MidiControlState::resolve_f32(&state.ir_blend_bits, 0.0, false) - 0.75).abs() < 1e-6
        );
        assert!(
            (MidiControlState::resolve_f32(&state.ir_blend_bits, 0.2, true) - 0.2).abs() < 1e-6
        );
    }

    #[test]
    fn default_audio_io_layout_is_stereo_for_dual_ear_monitoring() {
        let default_layout = NamPlugin::AUDIO_IO_LAYOUTS[0];
        assert_eq!(default_layout.main_input_channels, NonZeroU32::new(2));
        assert_eq!(default_layout.main_output_channels, NonZeroU32::new(2));

        let params = NamPluginParams::default();
        assert_eq!(params.input_mode.value(), PluginInputMode::Left);
        assert!(params.output_pan.value().abs() < 1.0e-6);
        assert_eq!(format_pan_value(0.0), "Center (L+R)");
        assert_eq!(parse_pan_value("center"), Some(0.0));
        assert_eq!(parse_pan_value("50% L"), Some(-0.5));
        assert_eq!(parse_pan_value("25% R"), Some(0.25));
    }
}
