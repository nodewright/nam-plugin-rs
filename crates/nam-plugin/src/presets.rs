//! Curated Sound Kits loader shared between GUI presets and MIDI PC/CC recall.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::Deserialize;

pub const SOUND_KITS_PATH: &str = "/home/nanoninja/Music/Templates/sound-kits.json";

#[derive(Deserialize)]
struct SoundKitsFile {
    kits: Vec<SoundKitPreset>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SoundKitPreset {
    pub id: String,
    pub name: String,
    pub style: String,
    pub nam_path: String,
    pub ir_path: String,
    pub gate_enabled: bool,
}

#[must_use]
pub fn load_sound_kits() -> Vec<SoundKitPreset> {
    let path = Path::new(SOUND_KITS_PATH);
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    serde_json::from_reader::<_, SoundKitsFile>(BufReader::new(file))
        .map(|doc| doc.kits)
        .unwrap_or_default()
}
