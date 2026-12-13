# nam-plugin-rs

Pure-Rust **Neural Amp Modeler** audio plugin suite (`VST3`, `CLAP`, and `LV2`) powered by [`nam-rs`](https://crates.io/crates/nam-rs) (`0.5.1`, `fma`), [`nih-plug`](https://github.com/robbert-vdh/nih-plug) (`nih_plug_egui`), `rtrb`, and a zero-latency uniform partitioned FFT cabinet IR convolver (`realfft`).

## Features
- **Formats (`N-P0-2`):** VST3 (`~/.vst3/nam_plugin.vst3`), CLAP (`~/.clap/nam_plugin.clap`), and pure-Rust LV2 (`~/.lv2/nam_plugin_rs.lv2`).
- **Lock-free real-time core (`[M2]`):** Double-`rtrb` SPSC queues load, prewarm, hot-swap, and retire `.nam` models and `.wav` IRs off the audio thread (`assert_no_alloc` verified).
- **Calibrated gain & A2 Slimmable (`[M3]`):**
  - Default `+12.5 dBu` Focusrite Scarlett Solo 3rd Gen Inst headroom compensation (`input_trim_db = headroom_dbu - input_level_dbu`).
  - `-18.0 dB` NAM loudness normalization with configurable peak-safe boost ceiling (`+6.0 dB` default).
  - Sample-rate mismatch detection (`expected_sample_rate != host_sample_rate`).
  - Real-time `0.7.0` `SlimmableContainer` quality dial (`width` / submodel selection).
- **Zero-latency partitioned FFT cabinet IR loader (`[M4]`):** Hybrid direct-FIR + `realfft` UPOLA convolver with automatic cab bypass when `gear_type == "amp_cab"` or `includes_cab == true`.
- **Dual-slot rig, cab EQ & MIDI control (`[NAM-Plus]`):** Independent Model A/B slots (`Slot::{A,B}`) for loudness-matched A/B switching, dual-slot IR blend, `f64`-state 2nd-order Butterworth HPF/LPF cabinet filters (Jury-stable across `8..=384 kHz`), and lock-free MIDI Program Change + CC 20–27 footswitch control.
- **Release optimization & packaging (`[M5]`):** Fat LTO (`codegen-units = 1`), pinned CCX 3 portable vs `znver2` AVX2/FMA benchmarks (`task bench`), portable release tarball + `SHA256SUMS` (`task package`), and native Zen 2 (`znver2`) installation (`task install:znver2`).

## Verification & Installation
```bash
task check          # cargo fmt, clippy -D warnings, tests + rt_no_alloc + fixtures, Kani proofs, portable bundles
task bench          # CCX 3 pinned portable vs native znver2 64/128-frame throughput benchmark
task package        # portable VST3 + CLAP + LV2 release archive & SHA256SUMS under dist/
task install        # install portable VST3, CLAP, and LV2 bundles into ~/.vst3, ~/.clap, ~/.lv2
task install:znver2 # install Zen 2 (AVX2+FMA) locally optimized bundles
```

See [docs/adr/ADR-0001-pure-rust-nam-plugin.md](docs/adr/ADR-0001-pure-rust-nam-plugin.md) for architecture and formal verification details.

## References & Attribution

- [**Neural Amp Modeler (`NeuralAmpModelerCore`)**](https://github.com/sdatkinson/NeuralAmpModelerCore) (MIT, Steven Atkinson) — Original NAM architecture, `.nam` format, calibration conventions, and Slimmable models.
- [**`nam-rs`**](https://crates.io/crates/nam-rs) — Pure-Rust NAM neural inference library used by `nam-dsp`.
- [**`nih-plug` & `nih_plug_egui`**](https://github.com/robbert-vdh/nih-plug) (ISC, Robbert van der Helm) — VST3/CLAP framework, `nih_plug_xtask` bundler, and `egui` integration.
- [**`egui`**](https://github.com/emilk/egui), [**`rtrb`**](https://github.com/mgeier/rtrb), [**`realfft`**](https://github.com/HEnquist/realfft), **`assert_no_alloc`**, **`hound`**, **`rfd`**, and [**Kani**](https://github.com/model-checking/kani) + [**Z3**](https://github.com/Z3Prover/z3).

See [NOTICE](NOTICE) for full third-party acknowledgments.

## Licensing & Trademarks

- **Source code, `CLAP`, and `LV2` binaries** are dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- **Compiled `.vst3` binaries** link `robbert-vdh/vst3-sys` (`GPLv3`), so distributed `.vst3` plugin binaries are governed by **`GPL-3.0-or-later`** ([LICENSE-GPL-3.0](LICENSE-GPL-3.0)).

`nam-plugin-rs` is an independent community Rust implementation and is not affiliated with, endorsed by, or sponsored by Steven Atkinson / Neural Amp Modeler, Steinberg Media Technologies GmbH, or Focusrite Audio Engineering Ltd. "VST" is a trademark of Steinberg Media Technologies GmbH, registered in Europe and other countries. "Focusrite" and "Scarlett" are registered trademarks of Focusrite Audio Engineering Ltd., referenced strictly for input headroom calibration compatibility.
