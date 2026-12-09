//! Pure-Rust Neural Amp Modeler VST3 + CLAP plugin with lock-free asset loading and egui studio UI.

#![allow(semicolon_in_expressions_from_non_local_macros)]

mod editor;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nam_dsp::engine::EngineTelemetry;
use nam_dsp::{
    DEFAULT_LOUDNESS_MAX_BOOST_DB, DspParams, LoaderHandle, NamEngine,
    SCARLETT_SOLO_3RD_GEN_MAX_DBU,
};
use nih_plug::params::persist::PersistentField;
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;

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

    #[id = "bypass"]
    pub bypass: BoolParam,
    #[id = "in_trim"]
    pub input_trim_db: FloatParam,
    #[id = "out_trim"]
    pub output_trim_db: FloatParam,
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
    #[id = "dc_block"]
    pub dc_blocker_enabled: BoolParam,
}

impl Default for NamPluginParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(780, 520),
            model_path: PersistedPath::new(),
            ir_path: PersistedPath::new(),
            bypass: BoolParam::new("Bypass", false).make_bypass(),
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
            dc_blocker_enabled: BoolParam::new("DC Blocker", true),
        }
    }
}

pub enum BackgroundTask {
    SyncAssets,
}

pub struct NamPlugin {
    params: Arc<NamPluginParams>,
    engine: NamEngine,
    loader: Arc<LoaderHandle>,
    telemetry: Arc<EngineTelemetry>,
    sample_rate_bits: Arc<AtomicU64>,
    seen_model_rev: u64,
    seen_ir_rev: u64,
}

impl Default for NamPlugin {
    fn default() -> Self {
        let (engine, loader) = NamEngine::new(48_000.0, 2048);
        let telemetry = engine.telemetry();
        Self {
            params: Arc::new(NamPluginParams::default()),
            engine,
            loader: Arc::new(loader),
            telemetry,
            sample_rate_bits: Arc::new(AtomicU64::new(48_000.0_f64.to_bits())),
            seen_model_rev: 0,
            seen_ir_rev: 0,
        }
    }
}

impl NamPlugin {
    fn sync_persisted_assets(
        params: &NamPluginParams,
        loader: &LoaderHandle,
        sample_rate_bits: &AtomicU64,
    ) {
        let host_sr = f64::from_bits(sample_rate_bits.load(Ordering::Relaxed)).max(1.0);
        let snapshot = loader.status_snapshot();

        let want_model = params.model_path.get();
        let current_model = snapshot
            .model_summary
            .as_ref()
            .map(|s| s.path.to_string_lossy().into_owned())
            .unwrap_or_default();

        if want_model != current_model {
            if want_model.is_empty() {
                loader.request_unload_model();
            } else {
                loader.request_load_model(Path::new(&want_model), host_sr);
            }
        }

        let want_ir = params.ir_path.get();
        let current_ir = snapshot
            .ir_summary
            .as_ref()
            .map(|s| s.path.to_string_lossy().into_owned())
            .unwrap_or_default();

        if want_ir != current_ir {
            if want_ir.is_empty() {
                loader.request_unload_ir();
            } else {
                loader.request_load_ir(Path::new(&want_ir), host_sr.round().max(1.0) as u32);
            }
        }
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
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
    ];

    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ();
    type BackgroundTask = BackgroundTask;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn task_executor(&mut self) -> TaskExecutor<Self> {
        let params = self.params.clone();
        let loader = self.loader.clone();
        let sr_bits = self.sample_rate_bits.clone();
        Box::new(move |task| match task {
            BackgroundTask::SyncAssets => Self::sync_persisted_assets(&params, &loader, &sr_bits),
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
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        let sr = f64::from(buffer_config.sample_rate.max(8000.0));
        self.sample_rate_bits.store(sr.to_bits(), Ordering::Relaxed);
        self.engine
            .prepare(sr, buffer_config.max_buffer_size.max(64) as usize);
        self.loader.update_host_sample_rate(sr);
        self.seen_model_rev = self.params.model_path.revision();
        self.seen_ir_rev = self.params.ir_path.revision();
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
        if m_rev != self.seen_model_rev || ir_rev != self.seen_ir_rev {
            self.seen_model_rev = m_rev;
            self.seen_ir_rev = ir_rev;
            context.execute_background(BackgroundTask::SyncAssets);
        }

        let dsp_params = DspParams {
            bypass: self.params.bypass.value(),
            input_trim_db: self.params.input_trim_db.value(),
            output_trim_db: self.params.output_trim_db.value(),
            auto_calibrate_input: self.params.auto_calibrate_input.value(),
            interface_headroom_dbu: self.params.interface_headroom_dbu.value(),
            normalize_loudness: self.params.normalize_loudness.value(),
            loudness_max_boost_db: self.params.loudness_max_boost_db.value(),
            quality_scale: self.params.quality_scale.value(),
            gate_enabled: self.params.gate_enabled.value(),
            gate_threshold_db: self.params.gate_threshold_db.value(),
            ir_enabled: self.params.ir_enabled.value(),
            ir_auto_bypass: self.params.ir_auto_bypass.value(),
            dc_blocker_enabled: self.params.dc_blocker_enabled.value(),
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
