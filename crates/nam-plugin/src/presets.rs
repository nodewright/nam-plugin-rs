//! Curated Sound Kits loader shared between GUI presets and MIDI PC/CC recall.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Deserialize)]
struct SoundKitsFile {
    kits: Vec<SoundKitPreset>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct SoundKitPreset {
    pub id: String,
    pub name: String,
    pub style: String,
    pub nam_path: String,
    #[serde(default)]
    pub ir_path: String,
    pub gate_enabled: bool,
}

/// Resolves the user Sound Kits JSON path from `NAM_SOUND_KITS_PATH` or `$HOME/Music/Templates/sound-kits.json`.
#[must_use]
pub fn default_sound_kits_path() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("NAM_SOUND_KITS_PATH")
        && !custom.is_empty()
    {
        return Some(PathBuf::from(custom));
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|home| PathBuf::from(home).join("Music/Templates/sound-kits.json"))
}

/// Loads curated Sound Kit presets from `path`, returning an empty list if missing or invalid.
#[must_use]
pub fn load_sound_kits_from(path: &Path) -> Vec<SoundKitPreset> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    serde_json::from_reader::<_, SoundKitsFile>(BufReader::new(file))
        .map(|doc| doc.kits)
        .unwrap_or_default()
}

#[must_use]
pub fn load_sound_kits() -> Vec<SoundKitPreset> {
    default_sound_kits_path()
        .as_deref()
        .map_or_else(Vec::new, load_sound_kits_from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_valid_json_and_handles_missing_file() {
        let missing = std::env::temp_dir().join("nam-plugin-missing-kits.json");
        let _ = std::fs::remove_file(&missing);
        assert!(load_sound_kits_from(&missing).is_empty());

        let tmp = std::env::temp_dir().join(format!("nam-kits-{}.json", std::process::id()));
        let payload = r#"{
  "kits": [
    {
      "id": "01-Clean",
      "name": "Clean",
      "style": "Clean",
      "nam_path": "/models/clean.nam",
      "ir_path": "/irs/cab.wav",
      "gate_enabled": false
    }
  ]
}"#;
        std::fs::write(&tmp, payload).expect("write temp kits");
        let parsed = load_sound_kits_from(&tmp);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].id, "01-Clean");
        assert!(!parsed[0].gate_enabled);
        let _ = std::fs::remove_file(&tmp);

        let full_rig_payload = r#"{
  "kits": [
    {
      "id": "06-Metal-5150-Fortin33",
      "name": "5150 III + Fortin 33",
      "style": "Metal Full Rig",
      "nam_path": "/models/5150.nam",
      "gate_enabled": true
    }
  ]
}"#;
        std::fs::write(&tmp, full_rig_payload).expect("write full-rig kits");
        let full_rig = load_sound_kits_from(&tmp);
        assert_eq!(full_rig.len(), 1);
        assert!(full_rig[0].ir_path.is_empty());
        assert!(full_rig[0].gate_enabled);
        let _ = std::fs::remove_file(&tmp);
    }
}
