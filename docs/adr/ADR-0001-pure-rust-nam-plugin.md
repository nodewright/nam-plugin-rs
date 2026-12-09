# ADR-0001: Pure-Rust Neural Amp Modeler Plugin (`nam-plugin-rs`)

- **Status:** Accepted
- **Date:** 2026-12-09
- **Decisions:** `N-P0-1`, `N-P0-2`, `N-P0-3`, `N-P0-4`

## Context
Workstation evaluation across 1,909 `.nam` captures established zero parse errors in `nam-rs 0.5.1` (`fma`), `~1.3–1.9 ms` model load latency, and `~45–61 us / 64 frames` inference cost, alongside two host integration requirements:
1. Ardour 9.11 (Flatpak `26.08`) scans VST3/LV2 natively via user-space `VST3_PATH` / `LV2_PATH`.
2. Carla 2.5.10 (Flatpak `25.08` runtime) hosts LV2 plugins directly; C++ `.so` plugins linked against Fedora 44 `GLIBC_2.43` fail to load in `25.08` unless `GLIBC_2.4x` math symbols are avoided.
3. TONE3000 `0.7.0` captures leave `includes_cab = null` and encode cab presence in `metadata.gear_type` (`"amp_cab"`), requiring explicit resolution to avoid double-cabbing.

## Decision
1. **`N-P0-1` — Standalone Pure-Rust Repo & License:** Host `nam-plugin-rs` at `/home/nanoninja/Documents/code/EpicBlackWolfZ/nam-plugin-rs` under `MIT OR Apache-2.0`, pinning Rust `1.100.1`.
2. **`N-P0-2` — VST3 + CLAP + LV2:** Build VST3 + CLAP via `nih-plug` (`crates/nam-plugin`) AND a pure-Rust `#[repr(C)]` LV2 `cdylib` (`crates/nam-lv2`) sharing the exact `crates/nam-dsp` crate.
3. **`N-P0-3` — GUI Toolkit:** Use `nih_plug_egui` for the VST3/CLAP editor with native file dialogs (`rfd`), Sound Kit quick-preset selector, live metadata/SR-mismatch badges, and lock-free peak meters.
4. **`N-P0-4` — Signal Chain & Optional M4 IR Loader:** Implement Noise Gate -> Calibrated Input Trim (`12.5 dBu`) -> `nam-rs 0.5.1` (`fma` + A2 Slimmable) -> Peak-Safe `-18 dB` Loudness Trim -> Optional Single-Slot Zero-Latency Partitioned FFT Cabinet IR (`realfft`, auto-bypassed when `amp_cab`/`includes_cab`) -> 1-pole DC Blocker.

## Verification & Rollback
- **Invariants proven with Kani:** finite bounded input/loudness trims, DC blocker pole stability (`0 < r < 1`), `gear_type == amp_cab` auto-bypass guard, and partitioned FFT FDL circular indexing bounds.
- **RT safety verified with `assert_no_alloc`:** zero allocations/deallocations in `NamEngine::process_mono_in_place` including live model/IR swaps via double-`rtrb`.
- **Parity verified against workstation fixtures:** raw `nam-rs` inference matches curated `pcm_f32_sha256` digests in `nam-regression-fixtures.json`; calibrated DI+IR runs across all 5 Sound Kits stay finite and below `0 dBFS`.
- **Rollback:** User-space installation only (`~/.vst3`, `~/.clap`, `~/.lv2`); removing those three bundle directories restores prior workstation plugin state cleanly.
