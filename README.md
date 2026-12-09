# nam-plugin-rs

Pure-Rust **Neural Amp Modeler** audio plugin suite (`VST3`, `CLAP`, and `LV2`) powered by [`nam-rs`](https://crates.io/crates/nam-rs) (`0.5.1`, `fma`), [`nih-plug`](https://github.com/robbert-vdh/nih-plug) (`nih_plug_egui`), `rtrb`, and a zero-latency uniform partitioned FFT cabinet IR convolver (`realfft`).

## Features
- **Formats (`N-P0-2`):** VST3 (`~/.vst3/nam-plugin-rs.vst3`), CLAP (`~/.clap/nam-plugin-rs.clap`), and pure-Rust LV2 (`~/.lv2/nam_plugin_rs.lv2`).
- **Lock-free real-time core (`[M2]`):** Double-`rtrb` SPSC queues load, prewarm, hot-swap, and retire `.nam` models and `.wav` IRs off the audio thread (`assert_no_alloc` verified).
- **Calibrated gain & A2 Slimmable (`[M3]`):**
  - Default `+12.5 dBu` Focusrite Scarlett Solo 3rd Gen Inst headroom compensation (`input_trim_db = headroom_dbu - input_level_dbu`).
  - `-18.0 dB` NAM loudness normalization with configurable peak-safe boost ceiling (`+6.0 dB` default).
  - Sample-rate mismatch detection (`expected_sample_rate != host_sample_rate`).
  - Real-time `0.7.0` `SlimmableContainer` quality dial (`width` / submodel selection).
- **Zero-latency partitioned FFT cabinet IR loader (`[M4]`):** Hybrid direct-FIR + `realfft` UPOLA convolver with automatic cab bypass when `gear_type == "amp_cab"` or `includes_cab == true`.

## Verification & Installation
```bash
task check    # cargo fmt, clippy -D warnings, tests + rt_no_alloc + fixtures, Kani proofs, bundles
task install  # install VST3, CLAP, and LV2 bundles into ~/.vst3, ~/.clap, ~/.lv2
```
