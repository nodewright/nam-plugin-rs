use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use hound::SampleFormat;
use nam_dsp::loader::{Slot, load_model_sync};
use nam_dsp::{CabinetIr, DspParams, NamEngine};
use serde::Deserialize;

const TOTAL_FRAMES_10S: usize = 480_000;

fn resolve_template_json(env_key: &str, filename: &str) -> Result<PathBuf, Box<dyn Error>> {
    if let Ok(custom) = std::env::var(env_key)
        && !custom.is_empty()
    {
        return Ok(PathBuf::from(custom));
    }
    let home = std::env::var("HOME")
        .map_err(|_| format!("set {env_key} or HOME to locate Music/Templates/{filename}"))?;
    Ok(PathBuf::from(home).join("Music/Templates").join(filename))
}

#[derive(Deserialize)]
struct RegressionDoc {
    reference_di: ReferenceDi,
    fixtures: Vec<FixtureEntry>,
}

#[derive(Deserialize)]
struct ReferenceDi {
    path: String,
}

#[derive(Deserialize)]
struct FixtureEntry {
    id: String,
    architecture: String,
    model_path: String,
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

fn read_mono_wav_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let samples = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            let scale = 1.0 / (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32) * scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok(samples)
}

fn run_bench_case(
    name: &str,
    engine: &mut NamEngine,
    di: &[f32],
    block_size: usize,
    params: &DspParams,
) {
    let blocks = TOTAL_FRAMES_10S / block_size;
    let budget_us = (block_size as f64) * 1_000_000.0 / 48_000.0;
    let mut block_buf = vec![0.0_f32; block_size];
    let mut timings_us = Vec::with_capacity(blocks);

    // Warmup 16 blocks off the clock.
    for w in 0..16 {
        let start = (w * block_size) % di.len().max(1);
        for (i, out) in block_buf.iter_mut().enumerate() {
            *out = di[(start + i) % di.len()];
        }
        engine.process_mono_in_place(&mut block_buf, params);
    }

    for b in 0..blocks {
        let start = (b * block_size) % di.len();
        for (i, out) in block_buf.iter_mut().enumerate() {
            *out = di[(start + i) % di.len()];
        }
        let t0 = Instant::now();
        engine.process_mono_in_place(&mut block_buf, params);
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        timings_us.push(us);
    }

    timings_us.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = timings_us.iter().sum();
    let mean = sum / (timings_us.len() as f64);
    let p95 = timings_us[((timings_us.len() - 1) * 95) / 100];
    let p99 = timings_us[((timings_us.len() - 1) * 99) / 100];
    let max = timings_us[timings_us.len() - 1];
    let pct_budget = (mean / budget_us) * 100.0;
    let headroom = budget_us / mean.max(1e-6);

    println!(
        "| {name:<28} | {block_size:>4} | {mean:>7.2} | {p95:>7.2} | {p99:>7.2} | {max:>7.2} | {pct_budget:>6.2}% | {headroom:>6.1}x |"
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    println!(
        "=== nam-plugin-rs [M5] 10s @ 48 kHz Benchmark (avx2={}, fma={}) ===",
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "fma")
    );
    println!(
        "| Scenario                     | Blk  | Mean us |  p95 us |  p99 us |  Max us | RT Load | Headroom |"
    );
    println!(
        "|------------------------------|------|---------|---------|---------|---------|---------|----------|"
    );

    let fixtures_path =
        resolve_template_json("NAM_REGRESSION_FIXTURES", "nam-regression-fixtures.json")?;
    let kits_path = resolve_template_json("NAM_SOUND_KITS_PATH", "sound-kits.json")?;
    let fixtures_doc: RegressionDoc =
        serde_json::from_reader(BufReader::new(File::open(&fixtures_path)?))?;
    let di = read_mono_wav_f32(Path::new(&fixtures_doc.reference_di.path))?;
    let kits_doc: SoundKitsDoc = serde_json::from_reader(BufReader::new(File::open(&kits_path)?))?;

    for block_size in [64usize, 128usize] {
        for fixture in &fixtures_doc.fixtures {
            let (mut engine, _loader) = NamEngine::new(48_000.0, 256);
            let loaded = load_model_sync(Path::new(&fixture.model_path), 48_000.0)?;
            let _ = engine.swap_model_slot_direct(Slot::A, Some(loaded));
            let label = format!(
                "{} ({})",
                fixture.id,
                &fixture.architecture[..fixture.architecture.len().min(5)]
            );
            let params = DspParams {
                ir_enabled: false,
                ..DspParams::default()
            };
            run_bench_case(&label, &mut engine, &di, block_size, &params);
        }

        if let Some(kit0) = kits_doc.kits.first() {
            let ir_path_b = kits_doc
                .kits
                .get(1)
                .map_or(kit0.ir_path.as_str(), |k| k.ir_path.as_str());

            let (mut engine, _loader) = NamEngine::new(48_000.0, 256);
            let model = load_model_sync(Path::new(&kit0.nam_path), 48_000.0)?;
            let _ = engine.swap_model_slot_direct(Slot::A, Some(model));
            let ir_a = CabinetIr::from_wav_file(Path::new(&kit0.ir_path), 48_000)?;
            let _ = engine.swap_ir_slot_direct(
                Slot::A,
                Some(Box::new(nam_dsp::loader::LoadedIr { ir: ir_a })),
            );

            let single_params = DspParams {
                gate_enabled: kit0.gate_enabled,
                ir_enabled: true,
                ..DspParams::default()
            };
            run_bench_case(
                &format!("kit:{}+1IR", kit0.id),
                &mut engine,
                &di,
                block_size,
                &single_params,
            );

            let ir_b = CabinetIr::from_wav_file(Path::new(ir_path_b), 48_000)?;
            let _ = engine.swap_ir_slot_direct(
                Slot::B,
                Some(Box::new(nam_dsp::loader::LoadedIr { ir: ir_b })),
            );
            let dual_params = DspParams {
                gate_enabled: kit0.gate_enabled,
                ir_enabled: true,
                ir_blend: 0.5,
                cab_filter_enabled: true,
                cab_hpf_hz: 80.0,
                cab_lpf_hz: 10_000.0,
                ..DspParams::default()
            };
            run_bench_case(
                &format!("kit:{}+2IR+Fltr", kit0.id),
                &mut engine,
                &di,
                block_size,
                &dual_params,
            );
        }
    }

    Ok(())
}
