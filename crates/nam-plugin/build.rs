//! Wraps recent GNU `libm` symbol versions in pure-Rust `libm` for Flatpak portability.

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ENV");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "linux" && target_env == "gnu" {
        println!("cargo:rustc-cdylib-link-arg=-Wl,--wrap=acosf");
        println!("cargo:rustc-cdylib-link-arg=-Wl,--wrap=atan2f");
        println!("cargo:rustc-cdylib-link-arg=-Wl,--wrap=log10f");
    }
}
