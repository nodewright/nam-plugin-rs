//! `nih_plug_egui` studio editor for `nam-plugin-rs`.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nam_dsp::engine::EngineTelemetry;
use nam_dsp::{
    IrStatus, LoaderHandle, TARGET_LOUDNESS_DB, compute_auto_input_trim_db,
    compute_auto_loudness_trim_db,
};
use nih_plug::prelude::*;
use nih_plug_egui::egui::{self, Color32, RichText};
use nih_plug_egui::{create_egui_editor, widgets};
use serde::Deserialize;

use crate::NamPluginParams;

const SOUND_KITS_PATH: &str = "/home/nanoninja/Music/Templates/sound-kits.json";

#[derive(Deserialize)]
struct SoundKitsFile {
    kits: Vec<SoundKitPreset>,
}

#[derive(Clone, Deserialize)]
struct SoundKitPreset {
    id: String,
    name: String,
    style: String,
    nam_path: String,
    ir_path: String,
    gate_enabled: bool,
}

struct EditorState {
    kits: Vec<SoundKitPreset>,
    selected_kit: Option<usize>,
}

fn load_sound_kits() -> Vec<SoundKitPreset> {
    let path = Path::new(SOUND_KITS_PATH);
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    serde_json::from_reader::<_, SoundKitsFile>(BufReader::new(file))
        .map(|doc| doc.kits)
        .unwrap_or_default()
}

pub fn create_editor(
    params: Arc<NamPluginParams>,
    loader: Arc<LoaderHandle>,
    telemetry: Arc<EngineTelemetry>,
    sample_rate_bits: Arc<AtomicU64>,
) -> Option<Box<dyn Editor>> {
    let kits = load_sound_kits();
    let editor_state = params.editor_state.clone();
    let local_state = EditorState {
        kits,
        selected_kit: None,
    };

    create_egui_editor(
        editor_state,
        local_state,
        |egui_ctx, _| {
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = Color32::from_rgb(17, 20, 26);
            visuals.window_fill = Color32::from_rgb(24, 28, 36);
            egui_ctx.set_visuals(visuals);
        },
        move |egui_ctx, setter, state| {
            let host_sr = f64::from_bits(sample_rate_bits.load(Ordering::Relaxed)).max(1.0);
            let status = loader.status_snapshot();
            let rt_snap = telemetry.snapshot();

            egui::CentralPanel::default().show(egui_ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);

                // Top Bar: Title, Sound Kit Recall, Bypass
                ui.horizontal(|ui| {
                    ui.heading(
                        RichText::new("NAM-RS")
                            .strong()
                            .color(Color32::from_rgb(72, 224, 210)),
                    );
                    ui.label(
                        RichText::new("Pure-Rust Neural Amp Modeler")
                            .color(Color32::from_rgb(156, 166, 182)),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        param_toggle(ui, setter, &params.bypass, "BYPASS");

                        if !state.kits.is_empty() {
                            let label = state
                                .selected_kit
                                .and_then(|idx| state.kits.get(idx))
                                .map_or_else(
                                    || String::from("Sound Kits..."),
                                    |k| format!("{} - {}", k.id, k.name),
                                );
                            egui::ComboBox::from_id_salt("sound_kit_picker")
                                .selected_text(label)
                                .width(220.0)
                                .show_ui(ui, |ui| {
                                    for idx in 0..state.kits.len() {
                                        let kit = &state.kits[idx];
                                        let selected = state.selected_kit == Some(idx);
                                        if ui
                                            .selectable_label(
                                                selected,
                                                format!("{} | {}", kit.id, kit.style),
                                            )
                                            .clicked()
                                        {
                                            let kit = kit.clone();
                                            state.selected_kit = Some(idx);
                                            apply_sound_kit(
                                                &kit, &params, setter, &loader, host_sr,
                                            );
                                        }
                                    }
                                });
                        }
                    });
                });

                ui.separator();

                // Model & Cabinet IR Row
                ui.columns(2, |cols| {
                    draw_model_panel(&mut cols[0], &params, &loader, &status, &rt_snap, host_sr);
                    draw_ir_panel(
                        &mut cols[1],
                        &params,
                        setter,
                        &loader,
                        &status,
                        &rt_snap,
                        host_sr,
                    );
                });

                ui.separator();

                // Tone & Calibration Strip
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.columns(3, |cols| {
                        // Col 1: Gate + Input Cal
                        cols[0].label(RichText::new("Input & Gate").strong());
                        cols[0].horizontal(|ui| {
                            param_toggle(ui, setter, &params.gate_enabled, "Gate");
                            param_toggle(ui, setter, &params.auto_calibrate_input, "Auto Cal dBu");
                        });
                        cols[0].label("Gate Threshold");
                        cols[0].add(widgets::ParamSlider::for_param(
                            &params.gate_threshold_db,
                            setter,
                        ));
                        cols[0].label("Interface Headroom (dBu)");
                        cols[0].add(widgets::ParamSlider::for_param(
                            &params.interface_headroom_dbu,
                            setter,
                        ));
                        cols[0].label("Manual Input Trim");
                        cols[0].add(widgets::ParamSlider::for_param(
                            &params.input_trim_db,
                            setter,
                        ));

                        // Col 2: A2 Slimmable & Calibration Readout
                        cols[1].label(RichText::new("Model Quality & Gain").strong());
                        cols[1].label("A2 Slimmable Quality");
                        cols[1].add(widgets::ParamSlider::for_param(
                            &params.quality_scale,
                            setter,
                        ));
                        param_toggle(
                            &mut cols[1],
                            setter,
                            &params.dc_blocker_enabled,
                            "DC Blocker",
                        );
                        if let Some(ref ms) = status.model_summary {
                            let auto_in = if params.auto_calibrate_input.value() {
                                compute_auto_input_trim_db(
                                    params.interface_headroom_dbu.value(),
                                    ms.input_level_dbu,
                                )
                            } else {
                                0.0
                            };
                            let auto_out = if params.normalize_loudness.value() {
                                compute_auto_loudness_trim_db(
                                    TARGET_LOUDNESS_DB,
                                    ms.loudness,
                                    params.loudness_max_boost_db.value(),
                                )
                            } else {
                                0.0
                            };
                            cols[1].label(format!(
                                "Applied Auto Trim: In {:+.2} dB | Out {:+.2} dB",
                                auto_in, auto_out
                            ));
                        } else {
                            cols[1].label("No model loaded (passthrough)");
                        }

                        // Col 3: Output & Loudness Normalization
                        cols[2].label(RichText::new("Output & Loudness").strong());
                        param_toggle(
                            &mut cols[2],
                            setter,
                            &params.normalize_loudness,
                            "Normalize -18 dB",
                        );
                        cols[2].label("Max Loudness Boost");
                        cols[2].add(widgets::ParamSlider::for_param(
                            &params.loudness_max_boost_db,
                            setter,
                        ));
                        cols[2].label("Output Trim");
                        cols[2].add(widgets::ParamSlider::for_param(
                            &params.output_trim_db,
                            setter,
                        ));
                    });
                });

                ui.add_space(4.0);

                // Bottom Meters
                ui.columns(2, |cols| {
                    draw_peak_meter(&mut cols[0], "Input", rt_snap.input_peak_linear);
                    draw_peak_meter(&mut cols[1], "Output", rt_snap.output_peak_linear);
                });
            });
        },
    )
}

fn draw_model_panel(
    ui: &mut egui::Ui,
    params: &NamPluginParams,
    loader: &LoaderHandle,
    status: &nam_dsp::LoaderStatus,
    rt_snap: &nam_dsp::EngineSnapshot,
    host_sr: f64,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("NAM Capture (.nam)").strong());
            if ui.button("Load .nam...").clicked()
                && let Some(picked) = rfd::FileDialog::new()
                    .add_filter("NAM Capture", &["nam"])
                    .pick_file()
            {
                let path_str = picked.to_string_lossy().into_owned();
                params.model_path.update(path_str);
                loader.request_load_model(&picked, host_sr);
            }
            if ui.button("Clear").clicked() {
                params.model_path.update(String::new());
                loader.request_unload_model();
            }
        });

        if let Some(ref ms) = status.model_summary {
            let filename = ms
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            ui.label(RichText::new(filename).strong().color(Color32::WHITE));
            let gear = ms.gear_type_raw.as_deref().unwrap_or("unspecified");
            ui.label(format!(
                "v{} | {} | gear={} | cab_baked={}",
                ms.version, ms.architecture, gear, ms.effective_includes_cab
            ));
            if ms.slimmable {
                ui.label(format!(
                    "Slimmable A2: active tier {}/{}",
                    rt_snap.active_slimmable_index + 1,
                    ms.slimmable_submodels
                ));
            }
            if ms.sample_rate_mismatch {
                ui.label(
                    RichText::new(format!(
                        "WARNING: Model expects {:.0} Hz, host is {:.0} Hz",
                        ms.expected_sample_rate, ms.host_sample_rate
                    ))
                    .color(Color32::from_rgb(255, 196, 64)),
                );
            }
        } else {
            ui.label(RichText::new("No .nam file loaded").weak());
        }

        if let Some(ref err) = status.model_error {
            ui.label(RichText::new(err).color(Color32::LIGHT_RED));
        }
    });
}

fn draw_ir_panel(
    ui: &mut egui::Ui,
    params: &NamPluginParams,
    setter: &ParamSetter,
    loader: &LoaderHandle,
    status: &nam_dsp::LoaderStatus,
    rt_snap: &nam_dsp::EngineSnapshot,
    host_sr: f64,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Cabinet IR (.wav, 0-lat FFT)").strong());
            if ui.button("Load IR...").clicked()
                && let Some(picked) = rfd::FileDialog::new()
                    .add_filter("WAV Impulse Response", &["wav"])
                    .pick_file()
            {
                let path_str = picked.to_string_lossy().into_owned();
                params.ir_path.update(path_str);
                loader.request_load_ir(&picked, host_sr.round().max(1.0) as u32);
            }
            if ui.button("Clear").clicked() {
                params.ir_path.update(String::new());
                loader.request_unload_ir();
            }
        });

        ui.horizontal(|ui| {
            param_toggle(ui, setter, &params.ir_enabled, "IR Enabled");
            param_toggle(ui, setter, &params.ir_auto_bypass, "Auto-Bypass amp_cab");
        });

        let (badge_text, badge_color) = match rt_snap.ir_status {
            IrStatus::Empty => ("IR: EMPTY", Color32::GRAY),
            IrStatus::Disabled => ("IR: BYPASSED", Color32::GRAY),
            IrStatus::AutoBypassedAmpCab => (
                "IR: AUTO-BYPASSED (amp_cab detected)",
                Color32::from_rgb(255, 196, 64),
            ),
            IrStatus::Active => (
                "IR: ACTIVE (0-latency UPOLA)",
                Color32::from_rgb(80, 220, 120),
            ),
        };
        ui.label(RichText::new(badge_text).strong().color(badge_color));

        if let Some(ref ir) = status.ir_summary {
            let filename = ir
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            ui.label(format!(
                "{} ({:.0} ms @ {} Hz, gain {:+.1} dB)",
                filename, ir.duration_ms, ir.sample_rate, ir.energy_gain_db
            ));
            if ir.sample_rate_mismatch {
                ui.label(
                    RichText::new(format!(
                        "WARNING: IR {} Hz != host {} Hz",
                        ir.sample_rate, ir.host_sample_rate
                    ))
                    .color(Color32::from_rgb(255, 196, 64)),
                );
            }
        }

        if let Some(ref err) = status.ir_error {
            ui.label(RichText::new(err).color(Color32::LIGHT_RED));
        }
    });
}

fn draw_peak_meter(ui: &mut egui::Ui, label: &str, peak_linear: f32) {
    let db = util::gain_to_db(peak_linear).clamp(-72.0, 6.0);
    let norm = ((db + 72.0) / 72.0).clamp(0.0, 1.0);
    let text = if peak_linear <= 1.0e-5 {
        format!("{label}: -inf dBFS")
    } else {
        format!("{label}: {db:.1} dBFS")
    };
    ui.add(egui::ProgressBar::new(norm).text(text));
}

fn param_toggle(ui: &mut egui::Ui, setter: &ParamSetter, param: &BoolParam, label: &str) {
    let mut val = param.value();
    if ui.checkbox(&mut val, label).changed() {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, val);
        setter.end_set_parameter(param);
    }
}

fn apply_sound_kit(
    kit: &SoundKitPreset,
    params: &NamPluginParams,
    setter: &ParamSetter,
    loader: &LoaderHandle,
    host_sr: f64,
) {
    params.model_path.update(kit.nam_path.clone());
    params.ir_path.update(kit.ir_path.clone());
    loader.request_load_model(Path::new(&kit.nam_path), host_sr);
    loader.request_load_ir(Path::new(&kit.ir_path), host_sr.round().max(1.0) as u32);

    setter.begin_set_parameter(&params.gate_enabled);
    setter.set_parameter(&params.gate_enabled, kit.gate_enabled);
    setter.end_set_parameter(&params.gate_enabled);

    setter.begin_set_parameter(&params.ir_enabled);
    setter.set_parameter(&params.ir_enabled, true);
    setter.end_set_parameter(&params.ir_enabled);

    setter.begin_set_parameter(&params.auto_calibrate_input);
    setter.set_parameter(&params.auto_calibrate_input, true);
    setter.end_set_parameter(&params.auto_calibrate_input);

    setter.begin_set_parameter(&params.normalize_loudness);
    setter.set_parameter(&params.normalize_loudness, true);
    setter.end_set_parameter(&params.normalize_loudness);
}
