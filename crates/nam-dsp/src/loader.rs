//! Lock-free double-`rtrb` background loader for `.nam` models and `.wav` IRs.
//!
//! All file parsing, JSON deserialization, FFT planning, `Model::from_nam`
//! prewarming, and old-asset dropping happen exclusively on the worker thread.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

use nam_rs::{Model, NamModel};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::calibration::{
    ModelSummary, is_sample_rate_mismatch, parse_gear_type, resolve_effective_includes_cab,
};
use crate::ir::{CabinetIr, IrSummary};

/// Which capture / cabinet IR slot is targeted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Slot {
    A,
    B,
}

/// Which asset kind produced a background load error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssetKind {
    Model,
    CabinetIr,
}

#[derive(Debug, Error)]
pub enum AssetError {
    #[error("failed to load NAM model {path}: {source}")]
    ModelLoad {
        path: PathBuf,
        #[source]
        source: nam_rs::Error,
    },
    #[error("failed to load cabinet IR: {0}")]
    IrLoad(#[from] crate::ir::IrError),
}

/// Completely initialized and settled NAM model ready for RT swap.
#[derive(Debug)]
pub struct LoadedModel {
    pub summary: ModelSummary,
    pub model: Model,
    pub active_slimmable_index: usize,
}

/// Pre-allocated cabinet IR ready for RT swap.
#[derive(Debug)]
pub struct LoadedIr {
    pub ir: CabinetIr,
}

pub(crate) enum LoadCommand {
    LoadModel {
        slot: Slot,
        path: PathBuf,
        host_sample_rate: f64,
    },
    UnloadModel {
        slot: Slot,
    },
    LoadIr {
        slot: Slot,
        path: PathBuf,
        host_sample_rate: u32,
    },
    UnloadIr {
        slot: Slot,
    },
    UpdateHostRate {
        host_sample_rate: f64,
    },
    Shutdown,
}

pub(crate) enum LoadedAsset {
    Model(Slot, Box<LoadedModel>),
    ClearedModel(Slot),
    Ir(Slot, Box<LoadedIr>),
    ClearedIr(Slot),
}

pub(crate) enum RetiredAsset {
    Model(#[allow(dead_code)] Box<LoadedModel>),
    Ir(#[allow(dead_code)] Box<LoadedIr>),
}

/// Non-RT status snapshot read by GUI / LV2 state threads.
#[derive(Debug, Clone, Default)]
pub struct LoaderStatus {
    pub model_summary: Option<ModelSummary>,
    pub model_error: Option<String>,
    pub model_b_summary: Option<ModelSummary>,
    pub model_b_error: Option<String>,
    pub ir_summary: Option<IrSummary>,
    pub ir_error: Option<String>,
    pub ir_b_summary: Option<IrSummary>,
    pub ir_b_error: Option<String>,
}

/// Control-plane handle to the background asset loader thread.
pub struct LoaderHandle {
    cmd_tx: mpsc::Sender<LoadCommand>,
    status: Arc<Mutex<LoaderStatus>>,
    worker: Option<JoinHandle<()>>,
}

impl LoaderHandle {
    pub fn request_load_model(&self, path: impl AsRef<Path>, host_sample_rate: f64) {
        self.request_load_model_slot(Slot::A, path, host_sample_rate);
    }

    pub fn request_load_model_slot(
        &self,
        slot: Slot,
        path: impl AsRef<Path>,
        host_sample_rate: f64,
    ) {
        let _ = self.cmd_tx.send(LoadCommand::LoadModel {
            slot,
            path: path.as_ref().to_path_buf(),
            host_sample_rate,
        });
    }

    pub fn request_unload_model(&self) {
        self.request_unload_model_slot(Slot::A);
    }

    pub fn request_unload_model_slot(&self, slot: Slot) {
        let _ = self.cmd_tx.send(LoadCommand::UnloadModel { slot });
    }

    pub fn request_load_ir(&self, path: impl AsRef<Path>, host_sample_rate: u32) {
        self.request_load_ir_slot(Slot::A, path, host_sample_rate);
    }

    pub fn request_load_ir_slot(&self, slot: Slot, path: impl AsRef<Path>, host_sample_rate: u32) {
        let _ = self.cmd_tx.send(LoadCommand::LoadIr {
            slot,
            path: path.as_ref().to_path_buf(),
            host_sample_rate,
        });
    }

    pub fn request_unload_ir(&self) {
        self.request_unload_ir_slot(Slot::A);
    }

    pub fn request_unload_ir_slot(&self, slot: Slot) {
        let _ = self.cmd_tx.send(LoadCommand::UnloadIr { slot });
    }

    pub fn update_host_sample_rate(&self, host_sample_rate: f64) {
        let _ = self
            .cmd_tx
            .send(LoadCommand::UpdateHostRate { host_sample_rate });
    }

    /// Reads the latest model/IR metadata and load error messages (off-RT only).
    #[must_use]
    pub fn status_snapshot(&self) -> LoaderStatus {
        match self.status.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl Drop for LoaderHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(LoadCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Spawns the worker thread and returns `(LoaderHandle, RT endpoints)`.
pub(crate) fn spawn_loader_pair(
    queue_capacity: usize,
) -> (
    LoaderHandle,
    rtrb::Consumer<LoadedAsset>,
    rtrb::Producer<RetiredAsset>,
) {
    let cap = queue_capacity.max(8);
    let (mut asset_tx, asset_rx) = rtrb::RingBuffer::<LoadedAsset>::new(cap);
    let (retired_tx, mut retired_rx) = rtrb::RingBuffer::<RetiredAsset>::new(cap);
    let (cmd_tx, cmd_rx) = mpsc::channel::<LoadCommand>();
    let status = Arc::new(Mutex::new(LoaderStatus::default()));
    let worker_status = Arc::clone(&status);

    let worker = thread::Builder::new()
        .name("nam-asset-loader".to_string())
        .spawn(move || {
            loop {
                drain_retired(&mut retired_rx);

                match cmd_rx.recv() {
                    Ok(LoadCommand::Shutdown) | Err(_) => {
                        drain_retired(&mut retired_rx);
                        break;
                    }
                    Ok(LoadCommand::UpdateHostRate {
                        host_sample_rate: sr,
                    }) => {
                        if let Ok(mut guard) = worker_status.lock() {
                            let LoaderStatus {
                                model_summary,
                                model_b_summary,
                                ir_summary,
                                ir_b_summary,
                                ..
                            } = &mut *guard;
                            for ms in [model_summary, model_b_summary].into_iter().flatten() {
                                ms.host_sample_rate = sr;
                                ms.sample_rate_mismatch =
                                    is_sample_rate_mismatch(ms.expected_sample_rate, sr);
                            }
                            let host_u32 = sr.round().max(1.0) as u32;
                            for irs in [ir_summary, ir_b_summary].into_iter().flatten() {
                                irs.host_sample_rate = host_u32;
                                irs.sample_rate_mismatch = irs.sample_rate != host_u32;
                            }
                        }
                    }
                    Ok(LoadCommand::UnloadModel { slot }) => {
                        let _ = push_with_reclaim(
                            &mut asset_tx,
                            &mut retired_rx,
                            LoadedAsset::ClearedModel(slot),
                        );
                        if let Ok(mut guard) = worker_status.lock() {
                            match slot {
                                Slot::A => {
                                    guard.model_summary = None;
                                    guard.model_error = None;
                                }
                                Slot::B => {
                                    guard.model_b_summary = None;
                                    guard.model_b_error = None;
                                }
                            }
                        }
                    }
                    Ok(LoadCommand::UnloadIr { slot }) => {
                        let _ = push_with_reclaim(
                            &mut asset_tx,
                            &mut retired_rx,
                            LoadedAsset::ClearedIr(slot),
                        );
                        if let Ok(mut guard) = worker_status.lock() {
                            match slot {
                                Slot::A => {
                                    guard.ir_summary = None;
                                    guard.ir_error = None;
                                }
                                Slot::B => {
                                    guard.ir_b_summary = None;
                                    guard.ir_b_error = None;
                                }
                            }
                        }
                    }
                    Ok(LoadCommand::LoadModel {
                        slot,
                        path,
                        host_sample_rate: sr,
                    }) => match load_model_sync(&path, sr) {
                        Ok(loaded) => {
                            let summary = loaded.summary.clone();
                            let _ = push_with_reclaim(
                                &mut asset_tx,
                                &mut retired_rx,
                                LoadedAsset::Model(slot, loaded),
                            );
                            if let Ok(mut guard) = worker_status.lock() {
                                match slot {
                                    Slot::A => {
                                        guard.model_summary = Some(summary);
                                        guard.model_error = None;
                                    }
                                    Slot::B => {
                                        guard.model_b_summary = Some(summary);
                                        guard.model_b_error = None;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            if let Ok(mut guard) = worker_status.lock() {
                                match slot {
                                    Slot::A => guard.model_error = Some(err.to_string()),
                                    Slot::B => guard.model_b_error = Some(err.to_string()),
                                }
                            }
                        }
                    },
                    Ok(LoadCommand::LoadIr {
                        slot,
                        path,
                        host_sample_rate: sr,
                    }) => match CabinetIr::from_wav_file(&path, sr) {
                        Ok(ir) => {
                            let summary = ir.summary().clone();
                            let _ = push_with_reclaim(
                                &mut asset_tx,
                                &mut retired_rx,
                                LoadedAsset::Ir(slot, Box::new(LoadedIr { ir })),
                            );
                            if let Ok(mut guard) = worker_status.lock() {
                                match slot {
                                    Slot::A => {
                                        guard.ir_summary = Some(summary);
                                        guard.ir_error = None;
                                    }
                                    Slot::B => {
                                        guard.ir_b_summary = Some(summary);
                                        guard.ir_b_error = None;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            if let Ok(mut guard) = worker_status.lock() {
                                match slot {
                                    Slot::A => guard.ir_error = Some(err.to_string()),
                                    Slot::B => guard.ir_b_error = Some(err.to_string()),
                                }
                            }
                        }
                    },
                }
            }
        })
        .ok();

    (
        LoaderHandle {
            cmd_tx,
            status,
            worker,
        },
        asset_rx,
        retired_tx,
    )
}

fn drain_retired(retired_rx: &mut rtrb::Consumer<RetiredAsset>) {
    while let Ok(retired) = retired_rx.pop() {
        drop(retired);
    }
}

fn push_with_reclaim(
    tx: &mut rtrb::Producer<LoadedAsset>,
    retired_rx: &mut rtrb::Consumer<RetiredAsset>,
    mut item: LoadedAsset,
) -> Result<(), ()> {
    for _ in 0..32 {
        drain_retired(retired_rx);
        match tx.push(item) {
            Ok(()) => return Ok(()),
            Err(rtrb::PushError::Full(returned)) => {
                item = returned;
                thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }
    Err(())
}

/// Synchronously loads and prewarms a `.nam` model (for worker thread, CLI, or LV2 worker).
pub fn load_model_sync(path: &Path, host_sample_rate: f64) -> Result<Box<LoadedModel>, AssetError> {
    let nam = NamModel::from_file(path).map_err(|source| AssetError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })?;
    let meta = nam.metadata_typed();
    let expected_sr = nam.expected_sample_rate();
    let gear_type = parse_gear_type(meta.gear_type.as_deref());
    let includes_cab_raw = meta.includes_cab();
    let effective_includes_cab = resolve_effective_includes_cab(includes_cab_raw, gear_type);

    let model = Model::from_nam(&nam).map_err(|source| AssetError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })?;

    let (slimmable, submodels, breakpoints, active_idx) = match model.as_slimmable() {
        Some(slim) => (
            true,
            slim.len(),
            slim.size_breakpoints().to_vec(),
            slim.active_index(),
        ),
        None => (false, 0, Vec::new(), 0),
    };

    let summary = ModelSummary {
        path: path.to_path_buf(),
        version: nam.version,
        architecture: nam.architecture,
        name: meta.name,
        gear_type_raw: meta.gear_type,
        gear_type,
        includes_cab_raw,
        effective_includes_cab,
        expected_sample_rate: expected_sr,
        host_sample_rate,
        sample_rate_mismatch: is_sample_rate_mismatch(expected_sr, host_sample_rate),
        input_level_dbu: meta.input_level_dbu,
        output_level_dbu: meta.output_level_dbu,
        loudness: meta.loudness,
        slimmable,
        slimmable_submodels: submodels,
        slimmable_breakpoints: breakpoints,
    };

    Ok(Box::new(LoadedModel {
        summary,
        model,
        active_slimmable_index: active_idx,
    }))
}
