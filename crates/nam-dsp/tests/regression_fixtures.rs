use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::{Duration, Instant};

use hound::SampleFormat;
use nam_dsp::loader::load_model_sync;
use nam_dsp::{DspParams, IrStatus, NamEngine};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const FIXTURES_PATH: &str = "/home/nanoninja/Music/Templates/nam-regression-fixtures.json";
const KITS_PATH: &str = "/home/nanoninja/Music/Templates/sound-kits.json";

#[derive(Deserialize)]
struct RegressionDoc {
    reference_di: ReferenceDi,
    fixtures: Vec<FixtureEntry>,
}

#[derive(Deserialize)]
struct ReferenceDi {
    path: String,
    sha256: String,
}

#[derive(Deserialize)]
struct FixtureEntry {
    id: String,
    model_path: String,
    pcm_f32_sha256: String,
}

#[derive(Deserialize)]
struct SoundKitsDoc {
    kits: Vec<SoundKitEntry>,
}

#[derive(Deserialize)]
struct SoundKitEntry {
    id: String,
    nam_path: String,
    ir_path: String,
    gate_enabled: bool,
}

fn read_mono_wav_f32(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open reference WAV");
    let spec = reader.spec();
    match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
        SampleFormat::Int => {
            let scale = 1.0 / (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| (s.expect("sample") as f32) * scale)
                .collect()
        }
    }
}

fn pcm_f32_sha256(samples: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &s in samples {
        hasher.update(s.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

#[test]
fn workstation_regression_fixtures_and_kits_match_if_present() {
    let fixtures_file = Path::new(FIXTURES_PATH);
    if !fixtures_file.exists() {
        eprintln!("skipping workstation fixture check (file absent on host)");
        return;
    }

    let doc: RegressionDoc = serde_json::from_reader(BufReader::new(
        File::open(fixtures_file).expect("open fixtures json"),
    ))
    .expect("parse fixtures json");

    let di_path = Path::new(&doc.reference_di.path);
    if !di_path.exists() {
        eprintln!("skipping workstation fixture check (DI WAV absent on host)");
        return;
    }

    let di_bytes = std::fs::read(di_path).expect("read DI bytes");
    let di_sha = format!("{:x}", Sha256::digest(&di_bytes));
    assert_eq!(di_sha, doc.reference_di.sha256, "DI file digest mismatch");
    let di_samples = read_mono_wav_f32(di_path);

    let calibrated_params = DspParams {
        bypass: false,
        input_trim_db: 0.0,
        output_trim_db: 0.0,
        auto_calibrate_input: true,
        interface_headroom_dbu: 12.5,
        normalize_loudness: true,
        // Benchmark JSON applies uncapped -18 dB loudness matching before SHA-256.
        loudness_max_boost_db: 24.0,
        quality_scale: 1.0,
        gate_enabled: false,
        ir_enabled: false,
        dc_blocker_enabled: false,
        ..DspParams::default()
    };

    for fixture in &doc.fixtures {
        let model_path = Path::new(&fixture.model_path);
        assert!(
            model_path.exists(),
            "missing fixture model: {}",
            fixture.model_path
        );

        let (mut engine, _loader) = NamEngine::new(48_000.0, 256);
        let loaded = load_model_sync(model_path, 48_000.0).expect("load fixture model");
        let _ = engine.swap_model_direct(Some(loaded));

        let mut buf = di_samples.clone();
        for chunk in buf.chunks_mut(128) {
            engine.process_mono_in_place(chunk, &calibrated_params);
        }

        let got_sha = pcm_f32_sha256(&buf);
        assert_eq!(
            got_sha, fixture.pcm_f32_sha256,
            "PCM digest mismatch for fixture {}",
            fixture.id
        );
    }

    // Check amp_cab auto-bypass when IR is loaded.
    if let Some(amp_cab) = doc
        .fixtures
        .iter()
        .find(|f| f.id == "v0.7.0-slimmable-ampcab")
    {
        let (mut engine, loader) = NamEngine::new(48_000.0, 256);
        loader.request_load_model(&amp_cab.model_path, 48_000.0);
        if let Some(first_kit) = Path::new(KITS_PATH).exists().then(|| {
            serde_json::from_reader::<_, SoundKitsDoc>(BufReader::new(
                File::open(KITS_PATH).expect("open kits"),
            ))
            .expect("parse kits")
        }) && let Some(kit0) = first_kit.kits.first()
        {
            loader.request_load_ir(&kit0.ir_path, 48_000);
        }

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            let st = loader.status_snapshot();
            if st.model_summary.is_some() && st.ir_summary.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let mut tiny = vec![0.0_f32; 128];
        engine.process_mono_in_place(&mut tiny, &DspParams::default());
        assert_eq!(
            engine.telemetry().snapshot().ir_status,
            IrStatus::AutoBypassedAmpCab
        );
    }

    // Verify all 5 Sound Kits stay finite and unclipped with full calibrated chain + UPOLA IR.
    let kits_file = Path::new(KITS_PATH);
    if kits_file.exists() {
        let kits_doc: SoundKitsDoc = serde_json::from_reader(BufReader::new(
            File::open(kits_file).expect("open sound kits json"),
        ))
        .expect("parse sound kits json");

        for kit in &kits_doc.kits {
            let (mut engine, loader) = NamEngine::new(48_000.0, 256);
            loader.request_load_model(&kit.nam_path, 48_000.0);
            loader.request_load_ir(&kit.ir_path, 48_000);

            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                let st = loader.status_snapshot();
                if st.model_summary.is_some() && st.ir_summary.is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }

            let params = DspParams {
                gate_enabled: kit.gate_enabled,
                ..DspParams::default()
            };

            let mut out = di_samples.clone();
            for chunk in out.chunks_mut(128) {
                engine.process_mono_in_place(chunk, &params);
            }

            assert_eq!(
                engine.telemetry().snapshot().ir_status,
                IrStatus::Active,
                "expected active IR for kit {}",
                kit.id
            );

            let peak = out.iter().copied().fold(0.0_f32, |m, s| {
                assert!(s.is_finite(), "non-finite sample in kit {}", kit.id);
                m.max(s.abs())
            });
            let peak_db = 20.0 * peak.max(1e-12).log10();
            assert!(
                peak_db < 0.0,
                "kit {} clipped: peak={peak_db:.2} dBFS",
                kit.id
            );
        }
    }
}
