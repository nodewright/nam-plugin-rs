use std::path::PathBuf;
use std::time::{Duration, Instant};

use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use nam_dsp::engine::make_ir_from_samples;
use nam_dsp::loader::{Slot, load_model_sync};
use nam_dsp::{DspParams, IrStatus, NamEngine};

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

const SYNTHETIC_LINEAR_NAM: &str = r#"{
  "version": "0.5.4",
  "architecture": "Linear",
  "config": {
    "receptive_field": 4,
    "bias": false
  },
  "weights": [0.5, 0.25, -0.1, 0.05],
  "sample_rate": 48000,
  "metadata": {
    "gear_type": "amp",
    "input_level_dbu": 12.0,
    "loudness": -19.0
  }
}"#;

#[test]
fn audio_process_is_strictly_allocation_and_deallocation_free() {
    let tmp_dir = std::env::temp_dir().join(format!("nam-dsp-rt-test-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");
    let nam_path = tmp_dir.join("synthetic.nam");
    std::fs::write(&nam_path, SYNTHETIC_LINEAR_NAM).expect("write synthetic nam");

    let (mut engine, loader) = NamEngine::new(48_000.0, 512);
    let loaded_a = load_model_sync(&nam_path, 48_000.0).expect("load synthetic nam A");
    let _ = engine.swap_model_slot_direct(Slot::A, Some(loaded_a));
    let loaded_b = load_model_sync(&nam_path, 48_000.0).expect("load synthetic nam B");
    let _ = engine.swap_model_slot_direct(Slot::B, Some(loaded_b));

    let ir_samples: Vec<f32> = (0..1024)
        .map(|i| (((i as f32) * 0.11).sin()) * (-0.004 * (i as f32)).exp())
        .collect();
    let ir_a = make_ir_from_samples(&ir_samples, 48_000).expect("build ir A");
    let _ = engine.swap_ir_slot_direct(Slot::A, Some(ir_a));
    let ir_b = make_ir_from_samples(&ir_samples, 48_000).expect("build ir B");
    let _ = engine.swap_ir_slot_direct(Slot::B, Some(ir_b));

    // Request background hot-swaps through double-rtrb across Slot A and Slot B.
    loader.request_load_model_slot(Slot::A, &nam_path, 48_000.0);
    loader.request_load_model_slot(Slot::B, &nam_path, 48_000.0);
    let ir_path = PathBuf::from(&nam_path);
    let _ = &ir_path;
    let deadline = Instant::now() + Duration::from_secs(2);
    while (loader.status_snapshot().model_summary.is_none()
        || loader.status_snapshot().model_b_summary.is_none())
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(5));
    }

    let mut params = DspParams {
        gate_enabled: true,
        ir_enabled: true,
        ir_blend: 0.5,
        cab_filter_enabled: true,
        cab_hpf_hz: 90.0,
        cab_lpf_hz: 9_500.0,
        dc_blocker_enabled: true,
        output_limiter_enabled: true,
        ..DspParams::default()
    };

    let mut stereo_l = vec![0.15_f32; 256];
    let mut stereo_r = vec![0.15_f32; 256];

    assert_no_alloc(|| {
        // First pass drains loaded replacements over rtrb and retires old models off-RT.
        for block in 0..16 {
            for (i, s) in stereo_l.iter_mut().enumerate() {
                *s = 0.25 * (((block * 256 + i) as f32) * 0.05).sin();
            }
            stereo_r.copy_from_slice(&stereo_l);
            params.active_slot_b = block % 2 == 1;
            engine.process_stereo_in_place(&mut stereo_l, &mut stereo_r, &params);
        }

        params.bypass = true;
        engine.process_mono_in_place(&mut stereo_l[..64], &params);
        params.bypass = false;
        params.active_slot_b = true;
        engine.process_mono_in_place(&mut stereo_l[..128], &params);
    });

    let snap = engine.telemetry().snapshot();
    assert_eq!(snap.ir_status, IrStatus::Active);
    assert!(snap.active_slot_b);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
