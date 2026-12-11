//! `nih_plug_egui` studio editor for `nam-plugin-rs`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nam_dsp::engine::EngineTelemetry;
use nam_dsp::loader::Slot;
use nam_dsp::{
    IrStatus, LoaderHandle, TARGET_LOUDNESS_DB, compute_auto_input_trim_db,
    compute_auto_loudness_trim_db,
};
use nih_plug::prelude::*;
use nih_plug_egui::egui::{self, Color32, RichText};
use nih_plug_egui::widgets;

use crate::gl_editor::create_visibility_gated_editor;

use crate::presets::{SoundKitPreset, load_sound_kits};
use crate::{NamPluginParams, PersistedPath, PluginInputMode};

struct EditorState {
    kits: Vec<SoundKitPreset>,
    selected_kit: Option<usize>,
    picker_open: Arc<AtomicBool>,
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
        picker_open: Arc::new(AtomicBool::new(false)),
    };

    create_visibility_gated_editor(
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
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                let picker_open = Arc::clone(&state.picker_open);

                egui::ScrollArea::both()
                    .auto_shrink([false, false])
                    .scroll_bar_visibility(
                        egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                    )
                    .show(ui, |ui| {
                        const MIN_CONSOLE_WIDTH: f32 = 820.0;
                        const MAX_CONSOLE_WIDTH: f32 = 1280.0;
                        let avail_w = ui.available_width();
                        let console_w = avail_w.clamp(MIN_CONSOLE_WIDTH, MAX_CONSOLE_WIDTH);
                        let left_pad = ((avail_w - console_w) * 0.5).max(0.0);

                        ui.horizontal_top(|ui| {
                            if left_pad > 0.0 {
                                ui.add_space((left_pad - ui.spacing().item_spacing.x).max(0.0));
                            }
                            ui.vertical(|ui| {
                                ui.set_min_width(console_w);
                                ui.set_max_width(console_w);

                                // Top Bar: Title, A/B Compare, Sound Kit Recall, Bypass
                                ui.horizontal(|ui| {
                                    ui.heading(
                                        RichText::new("NAM-RS")
                                            .strong()
                                            .color(Color32::from_rgb(72, 224, 210)),
                                    );
                                    ui.label(
                                        RichText::new("Pure-Rust Studio")
                                            .color(Color32::from_rgb(156, 166, 182)),
                                    );

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            param_toggle(ui, setter, &params.bypass, "BYPASS");

                                            let slot_b_active = rt_snap.active_slot_b;
                                            let ab_label = if slot_b_active {
                                                "Compare: SLOT B (-18 dB)"
                                            } else {
                                                "Compare: SLOT A (-18 dB)"
                                            };
                                            let ab_color = if slot_b_active {
                                                Color32::from_rgb(255, 190, 72)
                                            } else {
                                                Color32::from_rgb(72, 224, 210)
                                            };
                                            if ui
                                                .button(
                                                    RichText::new(ab_label)
                                                        .strong()
                                                        .color(ab_color),
                                                )
                                                .clicked()
                                            {
                                                let next = !params.active_slot_b.value();
                                                setter.begin_set_parameter(&params.active_slot_b);
                                                setter.set_parameter(&params.active_slot_b, next);
                                                setter.end_set_parameter(&params.active_slot_b);
                                            }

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
                                                    .width(200.0)
                                                    .show_ui(ui, |ui| {
                                                        for idx in 0..state.kits.len() {
                                                            let kit = &state.kits[idx];
                                                            let selected =
                                                                state.selected_kit == Some(idx);
                                                            if ui
                                                                .selectable_label(
                                                                    selected,
                                                                    format!(
                                                                        "{} | {}",
                                                                        kit.id, kit.style
                                                                    ),
                                                                )
                                                                .clicked()
                                                            {
                                                                let kit = kit.clone();
                                                                state.selected_kit = Some(idx);
                                                                apply_sound_kit(
                                                                    &kit, &params, setter, &loader,
                                                                    host_sr,
                                                                );
                                                            }
                                                        }
                                                    });
                                            }
                                        },
                                    );
                                });

                                ui.separator();

                                // Dual-Slot Model & Dual-Slot Cabinet IR Row
                                ui.columns(2, |cols| {
                                    draw_model_panel(
                                        &mut cols[0],
                                        &params,
                                        &loader,
                                        &status,
                                        &rt_snap,
                                        host_sr,
                                        &picker_open,
                                    );
                                    draw_ir_panel(
                                        &mut cols[1],
                                        &params,
                                        setter,
                                        &loader,
                                        &status,
                                        &rt_snap,
                                        host_sr,
                                        &picker_open,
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
                                            param_toggle(
                                                ui,
                                                setter,
                                                &params.auto_calibrate_input,
                                                "Auto Cal dBu",
                                            );
                                        });
                                        cols[0].horizontal(|ui| {
                                            ui.label("Input:");
                                            let cur_mode = params.input_mode.value();
                                            for (mode, label) in [
                                                (PluginInputMode::Left, "L"),
                                                (PluginInputMode::Right, "R"),
                                                (PluginInputMode::SumMono, "L+R"),
                                            ] {
                                                if ui
                                                    .selectable_label(cur_mode == mode, label)
                                                    .clicked()
                                                {
                                                    setter.begin_set_parameter(&params.input_mode);
                                                    setter
                                                        .set_parameter(&params.input_mode, mode);
                                                    setter.end_set_parameter(&params.input_mode);
                                                }
                                            }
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

                                        // Col 2: A2 Slimmable & Active Slot Calibration
                                        cols[1]
                                            .label(RichText::new("Model Quality & Gain").strong());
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
                                        let active_summary = if rt_snap.active_slot_b {
                                            status.model_b_summary.as_ref()
                                        } else {
                                            status.model_summary.as_ref()
                                        };
                                        if let Some(ms) = active_summary {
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
                                                "Active Trim ({}): In {:+.2} dB | Out {:+.2} dB",
                                                if rt_snap.active_slot_b { "B" } else { "A" },
                                                auto_in,
                                                auto_out
                                            ));
                                        } else {
                                            cols[1].label(format!(
                                                "Slot {} empty (passthrough)",
                                                if rt_snap.active_slot_b { "B" } else { "A" }
                                            ));
                                        }

                                        // Col 3: Output & Loudness Normalization
                                        cols[2].label(RichText::new("Output & Loudness").strong());
                                        param_toggle(
                                            &mut cols[2],
                                            setter,
                                            &params.normalize_loudness,
                                            "Normalize -18 dB",
                                        );
                                        param_toggle(
                                            &mut cols[2],
                                            setter,
                                            &params.output_limiter_enabled,
                                            "Safety Limiter (-1 dB)",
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
                                        cols[2].horizontal(|ui| {
                                            ui.label("Output Pan");
                                            let cur_pan = params.output_pan.value();
                                            for (val, label, active) in [
                                                (-1.0_f32, "L", cur_pan <= -0.99),
                                                (0.0_f32, "C", cur_pan.abs() < 0.005),
                                                (1.0_f32, "R", cur_pan >= 0.99),
                                            ] {
                                                if ui.selectable_label(active, label).clicked() {
                                                    setter.begin_set_parameter(&params.output_pan);
                                                    setter.set_parameter(&params.output_pan, val);
                                                    setter.end_set_parameter(&params.output_pan);
                                                }
                                            }
                                        });
                                        cols[2].add(widgets::ParamSlider::for_param(
                                            &params.output_pan,
                                            setter,
                                        ));
                                    });
                                });

                                // Bottom Meters + Collapsible MIDI Footswitch Legend
                                ui.columns(2, |cols| {
                                    draw_peak_meter(&mut cols[0], "Input", rt_snap.input_peak_linear);
                                    draw_peak_meter(
                                        &mut cols[1],
                                        "Output",
                                        rt_snap.output_peak_linear,
                                    );
                                });

                                egui::CollapsingHeader::new(
                                    "MIDI Footswitch Map (PC / CC 20-27)",
                                )
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(
                                            "PC 0..127 / CC 27: Sound Kit | CC 20: Slot A/B | CC 21: Gate | CC 22: Cab IR | CC 23: Cab Filter | CC 24: A2 Slim | CC 25: IR Blend | CC 26: Bypass",
                                        )
                                        .small()
                                        .color(Color32::from_rgb(168, 178, 196)),
                                    );
                                });
                            });
                        });
                    });
            });
        },
    )
}

struct ModelSlotView<'a> {
    slot: Slot,
    label: &'a str,
    is_active: bool,
    persisted: &'a PersistedPath,
    summary: Option<&'a nam_dsp::ModelSummary>,
    error: Option<&'a str>,
    active_slimmable_index: usize,
}

fn draw_model_slot(
    ui: &mut egui::Ui,
    view: ModelSlotView<'_>,
    loader: &Arc<LoaderHandle>,
    host_sr: f64,
    picker_open: &Arc<AtomicBool>,
) {
    ui.horizontal(|ui| {
        let color = if view.is_active {
            Color32::from_rgb(72, 224, 210)
        } else {
            Color32::from_rgb(156, 166, 182)
        };
        ui.label(RichText::new(view.label).strong().color(color));
        let busy = picker_open.load(Ordering::Acquire);
        if ui
            .add_enabled(!busy, egui::Button::new("Load..."))
            .on_disabled_hover_text("File picker is already open")
            .clicked()
        {
            spawn_file_picker(
                picker_open,
                PickerKind::Model,
                view.slot,
                view.persisted.clone(),
                Arc::clone(loader),
                host_sr,
            );
        }
        if ui.button("Clear").clicked() {
            view.persisted.update(String::new());
            loader.request_unload_model_slot(view.slot);
        }
    });

    if let Some(ms) = view.summary {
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
        if view.is_active && ms.slimmable {
            ui.label(format!(
                "Slimmable A2: tier {}/{}",
                view.active_slimmable_index + 1,
                ms.slimmable_submodels
            ));
        }
        if ms.sample_rate_mismatch {
            ui.label(
                RichText::new(format!(
                    "WARNING: {:.0} Hz != host {:.0} Hz",
                    ms.expected_sample_rate, ms.host_sample_rate
                ))
                .color(Color32::from_rgb(255, 196, 64)),
            );
        }
    } else {
        ui.label(RichText::new("Empty").weak());
    }
    if let Some(err) = view.error {
        ui.label(RichText::new(err).color(Color32::LIGHT_RED));
    }
}

fn draw_model_panel(
    ui: &mut egui::Ui,
    params: &NamPluginParams,
    loader: &Arc<LoaderHandle>,
    status: &nam_dsp::LoaderStatus,
    rt_snap: &nam_dsp::EngineSnapshot,
    host_sr: f64,
    picker_open: &Arc<AtomicBool>,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.label(RichText::new("NAM Captures (.nam A / B)").strong());
        draw_model_slot(
            ui,
            ModelSlotView {
                slot: Slot::A,
                label: if !rt_snap.active_slot_b {
                    "[A] ACTIVE"
                } else {
                    "[A]"
                },
                is_active: !rt_snap.active_slot_b,
                persisted: &params.model_path,
                summary: status.model_summary.as_ref(),
                error: status.model_error.as_deref(),
                active_slimmable_index: rt_snap.active_slimmable_index,
            },
            loader,
            host_sr,
            picker_open,
        );
        ui.separator();
        draw_model_slot(
            ui,
            ModelSlotView {
                slot: Slot::B,
                label: if rt_snap.active_slot_b {
                    "[B] ACTIVE"
                } else {
                    "[B]"
                },
                is_active: rt_snap.active_slot_b,
                persisted: &params.model_b_path,
                summary: status.model_b_summary.as_ref(),
                error: status.model_b_error.as_deref(),
                active_slimmable_index: rt_snap.active_slimmable_index,
            },
            loader,
            host_sr,
            picker_open,
        );
    });
}

struct IrSlotView<'a> {
    slot: Slot,
    label: &'a str,
    persisted: &'a PersistedPath,
    summary: Option<&'a nam_dsp::ir::IrSummary>,
    error: Option<&'a str>,
}

fn draw_ir_slot(
    ui: &mut egui::Ui,
    view: IrSlotView<'_>,
    loader: &Arc<LoaderHandle>,
    host_sr: f64,
    picker_open: &Arc<AtomicBool>,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(view.label).strong());
        let busy = picker_open.load(Ordering::Acquire);
        if ui
            .add_enabled(!busy, egui::Button::new("Load IR..."))
            .on_disabled_hover_text("File picker is already open")
            .clicked()
        {
            spawn_file_picker(
                picker_open,
                PickerKind::Ir,
                view.slot,
                view.persisted.clone(),
                Arc::clone(loader),
                host_sr,
            );
        }
        if ui.button("Clear").clicked() {
            view.persisted.update(String::new());
            loader.request_unload_ir_slot(view.slot);
        }
    });
    if let Some(ir) = view.summary {
        let filename = ir
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        ui.label(format!(
            "{} ({:.0} ms @ {} Hz, {:+.1} dB)",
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
    } else {
        ui.label(RichText::new("Empty").weak());
    }
    if let Some(err) = view.error {
        ui.label(RichText::new(err).color(Color32::LIGHT_RED));
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_ir_panel(
    ui: &mut egui::Ui,
    params: &NamPluginParams,
    setter: &ParamSetter,
    loader: &Arc<LoaderHandle>,
    status: &nam_dsp::LoaderStatus,
    rt_snap: &nam_dsp::EngineSnapshot,
    host_sr: f64,
    picker_open: &Arc<AtomicBool>,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Cabinet IR Blend & Filters").strong());
            param_toggle(ui, setter, &params.ir_enabled, "IR On");
            param_toggle(ui, setter, &params.ir_auto_bypass, "Auto-Bypass");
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

        draw_ir_slot(
            ui,
            IrSlotView {
                slot: Slot::A,
                label: "[IR A]",
                persisted: &params.ir_path,
                summary: status.ir_summary.as_ref(),
                error: status.ir_error.as_deref(),
            },
            loader,
            host_sr,
            picker_open,
        );
        draw_ir_slot(
            ui,
            IrSlotView {
                slot: Slot::B,
                label: "[IR B]",
                persisted: &params.ir_b_path,
                summary: status.ir_b_summary.as_ref(),
                error: status.ir_b_error.as_deref(),
            },
            loader,
            host_sr,
            picker_open,
        );

        ui.label("IR Blend (0% = A, 100% = B)");
        ui.add(widgets::ParamSlider::for_param(&params.ir_blend, setter));

        ui.horizontal(|ui| {
            param_toggle(ui, setter, &params.cab_filter_enabled, "Cab Filter");
            ui.label("HPF:");
            ui.add(widgets::ParamSlider::for_param(&params.cab_hpf_hz, setter));
        });
        ui.horizontal(|ui| {
            ui.label("LPF:");
            ui.add(widgets::ParamSlider::for_param(&params.cab_lpf_hz, setter));
        });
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

struct PickerGuard(Arc<AtomicBool>);

impl Drop for PickerGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy)]
enum PickerKind {
    Model,
    Ir,
}

fn spawn_file_picker(
    picker_open: &Arc<AtomicBool>,
    kind: PickerKind,
    slot: Slot,
    persisted: PersistedPath,
    loader: Arc<LoaderHandle>,
    host_sr: f64,
) {
    if picker_open
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let flag = Arc::clone(picker_open);
    if std::thread::Builder::new()
        .name(String::from("nam-file-picker"))
        .spawn(move || {
            let _guard = PickerGuard(flag);
            let dialog = match kind {
                PickerKind::Model => {
                    let d = rfd::FileDialog::new().add_filter("NAM Capture", &["nam"]);
                    if let Some(dir) = default_samples_dir("NAM Captures") {
                        d.set_directory(dir)
                    } else {
                        d
                    }
                }
                PickerKind::Ir => {
                    let d = rfd::FileDialog::new().add_filter("WAV Impulse Response", &["wav"]);
                    if let Some(dir) = default_samples_dir("Impulse Responses") {
                        d.set_directory(dir)
                    } else {
                        d
                    }
                }
            };
            if let Some(picked) = dialog.pick_file() {
                persisted.update(picked.to_string_lossy().into_owned());
                match kind {
                    PickerKind::Model => {
                        loader.request_load_model_slot(slot, &picked, host_sr);
                    }
                    PickerKind::Ir => {
                        loader.request_load_ir_slot(slot, &picked, host_sr.round().max(1.0) as u32);
                    }
                }
            }
        })
        .is_err()
    {
        picker_open.store(false, Ordering::Release);
    }
}

fn default_samples_dir(subdir: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = Path::new(&home).join("Music/Samples").join(subdir);
    dir.is_dir().then_some(dir)
}

fn apply_sound_kit(
    kit: &SoundKitPreset,
    params: &NamPluginParams,
    setter: &ParamSetter,
    loader: &LoaderHandle,
    host_sr: f64,
) {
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

    setter.begin_set_parameter(&params.active_slot_b);
    setter.set_parameter(&params.active_slot_b, false);
    setter.end_set_parameter(&params.active_slot_b);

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
