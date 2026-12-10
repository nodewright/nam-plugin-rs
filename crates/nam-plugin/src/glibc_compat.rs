//! Pure-Rust `libm` wrappers for `GLIBC_2.43` math symbols so Linux GNU VST3/CLAP
//! `cdylib` bundles remain compatible with older Flatpak runtimes (Carla, Ardour).

/// Linker `--wrap=acosf` trampoline delegating to `libm::acosf`.
#[unsafe(no_mangle)]
pub extern "C" fn __wrap_acosf(x: f32) -> f32 {
    libm::acosf(x)
}

/// Linker `--wrap=atan2f` trampoline delegating to `libm::atan2f`.
#[unsafe(no_mangle)]
pub extern "C" fn __wrap_atan2f(y: f32, x: f32) -> f32 {
    libm::atan2f(y, x)
}

/// Linker `--wrap=log10f` trampoline delegating to `libm::log10f`.
#[unsafe(no_mangle)]
pub extern "C" fn __wrap_log10f(x: f32) -> f32 {
    libm::log10f(x)
}
