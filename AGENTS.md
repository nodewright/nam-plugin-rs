# AGENTS.md — `nam-plugin-rs`

## Engineering Contract
- **Workspace crates:**
  - `crates/nam-dsp` — pure-Rust real-time DSP engine (`nam-rs 0.5.1` + calibration + gate + zero-latency partitioned FFT IR + double-`rtrb` asset loader).
  - `crates/nam-plugin` — `nih-plug` VST3 + CLAP wrapper and `nih_plug_egui` studio UI.
  - `crates/nam-lv2` — pure-Rust `#[repr(C)]` LV2 `cdylib` sharing `nam-dsp` (`LV2_Worker_Interface`, `LV2_State_Interface`, `patch:writable` `#model` and `#ir`).
- **Real-time audio thread rules:**
  - Never allocate, deallocate, lock a mutex, perform file I/O, or panic in `NamEngine::process_mono_in_place` or any audio plugin `process` callback.
  - Every `Model` / `CabinetIr` replacement must retire dropped objects back to the worker thread over the retired `rtrb` channel.
- **Safety & verification gates:**
  - Avoid `unwrap()` / `expect()` outside `#[cfg(test)]`.
  - Run `task check` (`fmt`, `clippy -- -D warnings`, `cargo test --workspace`, `cargo kani --package nam-dsp`, release bundles) before committing.
  - Never commit `.nam`, `.wav`, or proprietary host files to git; keep tests synthetic or conditioned cleanly on local workstation fixtures.
