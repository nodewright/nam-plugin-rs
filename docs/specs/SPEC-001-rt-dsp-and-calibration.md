# SPEC-001: Real-Time DSP Engine, Calibration & Formal Guarantees

## 1. Signal Chain
For each mono audio buffer slice `x[0..N]` (or stereo input summed/mirrored to dual-mono):
1. **Lock-free asset drain:** Consume pending `LoadedAsset` messages from the worker->RT `rtrb` ring buffer; move displaced `Box<LoadedModel>` / `Box<LoadedIr>` into the RT->worker `rtrb` retirement queue (never dropped on the RT thread).
2. **Bypass guard:** Track input peak meter regardless of bypass; if `bypass == true`, return immediately.
3. **Noise gate (optional):** Smooth attack/release envelope against `gate_threshold_db`.
4. **Input gain stage:**
   $$\text{auto\_in\_db} = \mathrm{clamp}(\text{interface\_headroom\_dbu} - \text{model.input\_level\_dbu},\ [-36.0,\ +24.0])$$
   Total input gain is `input_trim_db + auto_in_db` (when `auto_calibrate_input == true`).
5. **NAM neural inference (`nam-rs 0.5.1`, `fma`):**
   - Models are constructed and prewarmed (`Model::from_nam`) exclusively on the worker thread.
   - If the model is a `0.7.0` `SlimmableContainer`, `quality_scale` (`0.0..=1.0`) maps deterministically across available submodels only when the target submodel index changes.
6. **Output / loudness gain stage:**
   $$\text{auto\_out\_db} = \mathrm{clamp}(-18.0 - \text{model.loudness},\ [-36.0,\ \text{loudness\_max\_boost\_db}])$$
   Default `loudness_max_boost_db = 6.0` prevents dynamic clean captures (e.g., `-27.28 dB` loudness = `+9.28 dB` raw boost) from clipping transients when paired with cabinet IRs.
7. **Zero-latency cabinet IR convolver (optional, M4):**
   - `effective_includes_cab = model.includes_cab.unwrap_or(model.gear_type == GearType::AmpCab)`.
   - IR runs only when `ir_enabled && !(ir_auto_bypass && effective_includes_cab)`.
   - Hybrid direct-FIR (first `B = 128` taps) + Uniform Partitioned Overlap-Add FFT (`realfft`, `FFT_SIZE = 256`) yields exact linear convolution at `0` samples algorithmic latency for arbitrary host block sizes.
8. **1-pole DC blocker (optional):**
   - $y[n] = x[n] - x[n-1] + r \cdot y[n-1]$, with pole $r \in [0.90, 0.9999]$ strictly inside the unit circle and denormal flush (`|y| < 1e-24 -> 0.0`).
9. **Non-finite guard & output meter:** Replace any non-finite sample with `0.0` before updating the lock-free output peak atomic.

## 2. Kani Verification Harnesses (`crates/nam-dsp/src/kani_proofs.rs`)
- `proof_auto_input_trim_bounded_and_finite`
- `proof_auto_loudness_trim_bounded_and_finite`
- `proof_dc_blocker_pole_strictly_stable`
- `proof_ir_auto_bypass_prevents_double_cab`
- `proof_partition_ring_index_in_bounds`
