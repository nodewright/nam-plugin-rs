//! Pure-Rust LV2 1.18 `cdylib` target wrapping `nam-dsp` with `LV2_Worker_Interface`,
//! `LV2_State_Interface`, and `patch:writable` `#model` and `#ir` parameters.

mod lv2_ffi;

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use lv2_ffi::*;
use nam_dsp::ir::CabinetIr;
use nam_dsp::loader::{LoadedIr, LoadedModel, load_model_sync};
use nam_dsp::{DspParams, NamEngine};

unsafe extern "C" {
    fn free(ptr: *mut c_void);
}

#[derive(Clone, Copy)]
struct Urids {
    atom_object: Lv2Urid,
    atom_blank: Lv2Urid,
    atom_urid: Lv2Urid,
    atom_path: Lv2Urid,
    atom_string: Lv2Urid,
    patch_set: Lv2Urid,
    patch_get: Lv2Urid,
    patch_property: Lv2Urid,
    patch_value: Lv2Urid,
    param_model: Lv2Urid,
    param_ir: Lv2Urid,
}

impl Urids {
    unsafe fn map_all(map: &Lv2UridMap) -> Option<Self> {
        let map_fn = map.map?;
        let map_uri = |uri: &CStr| unsafe { map_fn(map.handle, uri.as_ptr()) };
        Some(Self {
            atom_object: map_uri(ATOM_OBJECT_URI),
            atom_blank: map_uri(ATOM_BLANK_URI),
            atom_urid: map_uri(ATOM_URID_URI),
            atom_path: map_uri(ATOM_PATH_URI),
            atom_string: map_uri(ATOM_STRING_URI),
            patch_set: map_uri(PATCH_SET_URI),
            patch_get: map_uri(PATCH_GET_URI),
            patch_property: map_uri(PATCH_PROPERTY_URI),
            patch_value: map_uri(PATCH_VALUE_URI),
            param_model: map_uri(PARAM_MODEL_URI),
            param_ir: map_uri(PARAM_IR_URI),
        })
    }
}

const OP_LOAD_MODEL: u8 = 1;
const OP_UNLOAD_MODEL: u8 = 2;
const OP_LOAD_IR: u8 = 3;
const OP_UNLOAD_IR: u8 = 4;
const OP_DROP_MODEL: u8 = 5;
const OP_DROP_IR: u8 = 6;

const RESP_MODEL_LOADED: u8 = 1;
const RESP_MODEL_CLEARED: u8 = 2;
const RESP_IR_LOADED: u8 = 3;
const RESP_IR_CLEARED: u8 = 4;

struct NamLv2Instance {
    engine: NamEngine,
    _loader_unused: nam_dsp::LoaderHandle,
    sample_rate: f64,
    urids: Urids,
    schedule_handle: *mut c_void,
    schedule_fn: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void) -> i32>,
    active: AtomicBool,
    pending_notify: bool,

    model_path: Mutex<String>,
    ir_path: Mutex<String>,

    control_port: *const Lv2AtomSequence,
    notify_port: *mut Lv2AtomSequence,
    audio_in: *const f32,
    audio_out: *mut f32,
    ctrl_input_trim_db: *const f32,
    ctrl_output_trim_db: *const f32,
    ctrl_auto_calibrate: *const f32,
    ctrl_headroom_dbu: *const f32,
    ctrl_normalize_loudness: *const f32,
    ctrl_loudness_max_boost_db: *const f32,
    ctrl_quality_scale: *const f32,
    ctrl_gate_enabled: *const f32,
    ctrl_gate_threshold_db: *const f32,
    ctrl_ir_enabled: *const f32,
    ctrl_ir_auto_bypass: *const f32,
    ctrl_dc_blocker_enabled: *const f32,
    ctrl_bypass: *const f32,
    ctrl_output_limiter_enabled: *const f32,
}

impl NamLv2Instance {
    #[inline]
    unsafe fn schedule_msg(&self, bytes: &[u8]) {
        if let Some(sched) = self.schedule_fn
            && !self.schedule_handle.is_null()
        {
            unsafe {
                let _ = sched(
                    self.schedule_handle,
                    bytes.len() as u32,
                    bytes.as_ptr().cast(),
                );
            }
        }
    }

    #[inline]
    fn schedule_path_op(&self, op: u8, path_bytes: &[u8]) {
        let mut stack = [0_u8; 4096];
        let capped = path_bytes.len().min(stack.len() - 1);
        stack[0] = op;
        stack[1..1 + capped].copy_from_slice(&path_bytes[..capped]);
        unsafe { self.schedule_msg(&stack[..1 + capped]) };
    }

    #[inline]
    fn schedule_ptr_drop(&self, op: u8, ptr_val: usize) {
        let mut stack = [0_u8; 1 + size_of::<usize>()];
        stack[0] = op;
        stack[1..].copy_from_slice(&ptr_val.to_ne_bytes());
        unsafe { self.schedule_msg(&stack) };
    }

    #[inline]
    unsafe fn read_ctrl(&self, ptr: *const f32, default: f32) -> f32 {
        if ptr.is_null() {
            default
        } else {
            let v = unsafe { *ptr };
            if v.is_finite() { v } else { default }
        }
    }
}

unsafe extern "C" fn instantiate(
    _descriptor: *const Lv2Descriptor,
    sample_rate: f64,
    _bundle_path: *const c_char,
    features: *const *const Lv2Feature,
) -> *mut c_void {
    if features.is_null() {
        return ptr::null_mut();
    }

    let mut urid_map_ptr: Option<&Lv2UridMap> = None;
    let mut worker_sched_ptr: Option<&Lv2WorkerSchedule> = None;

    let mut idx = 0usize;
    loop {
        let feat = unsafe { *features.add(idx) };
        if feat.is_null() {
            break;
        }
        let feat_ref = unsafe { &*feat };
        if !feat_ref.uri.is_null() && !feat_ref.data.is_null() {
            let uri = unsafe { CStr::from_ptr(feat_ref.uri) };
            if uri == LV2_URID_MAP_URI {
                urid_map_ptr = Some(unsafe { &*feat_ref.data.cast::<Lv2UridMap>() });
            } else if uri == LV2_WORKER_SCHEDULE_URI {
                worker_sched_ptr = Some(unsafe { &*feat_ref.data.cast::<Lv2WorkerSchedule>() });
            }
        }
        idx += 1;
    }

    let Some(urid_map) = urid_map_ptr else {
        return ptr::null_mut();
    };
    let Some(urids) = (unsafe { Urids::map_all(urid_map) }) else {
        return ptr::null_mut();
    };

    let (schedule_handle, schedule_fn) = match worker_sched_ptr {
        Some(w) => (w.handle, w.schedule_work),
        None => (ptr::null_mut(), None),
    };

    let (engine, loader) = NamEngine::new(sample_rate, 4096);
    let inst = Box::new(NamLv2Instance {
        engine,
        _loader_unused: loader,
        sample_rate: sample_rate.max(8000.0),
        urids,
        schedule_handle,
        schedule_fn,
        active: AtomicBool::new(false),
        pending_notify: false,
        model_path: Mutex::new(String::new()),
        ir_path: Mutex::new(String::new()),
        control_port: ptr::null(),
        notify_port: ptr::null_mut(),
        audio_in: ptr::null(),
        audio_out: ptr::null_mut(),
        ctrl_input_trim_db: ptr::null(),
        ctrl_output_trim_db: ptr::null(),
        ctrl_auto_calibrate: ptr::null(),
        ctrl_headroom_dbu: ptr::null(),
        ctrl_normalize_loudness: ptr::null(),
        ctrl_loudness_max_boost_db: ptr::null(),
        ctrl_quality_scale: ptr::null(),
        ctrl_gate_enabled: ptr::null(),
        ctrl_gate_threshold_db: ptr::null(),
        ctrl_ir_enabled: ptr::null(),
        ctrl_ir_auto_bypass: ptr::null(),
        ctrl_dc_blocker_enabled: ptr::null(),
        ctrl_bypass: ptr::null(),
        ctrl_output_limiter_enabled: ptr::null(),
    });

    Box::into_raw(inst).cast()
}

unsafe extern "C" fn connect_port(instance: *mut c_void, port: u32, data_location: *mut c_void) {
    if instance.is_null() {
        return;
    }
    let inst = unsafe { &mut *instance.cast::<NamLv2Instance>() };
    match port {
        0 => inst.control_port = data_location.cast(),
        1 => inst.notify_port = data_location.cast(),
        2 => inst.audio_in = data_location.cast(),
        3 => inst.audio_out = data_location.cast(),
        4 => inst.ctrl_input_trim_db = data_location.cast(),
        5 => inst.ctrl_output_trim_db = data_location.cast(),
        6 => inst.ctrl_auto_calibrate = data_location.cast(),
        7 => inst.ctrl_headroom_dbu = data_location.cast(),
        8 => inst.ctrl_normalize_loudness = data_location.cast(),
        9 => inst.ctrl_loudness_max_boost_db = data_location.cast(),
        10 => inst.ctrl_quality_scale = data_location.cast(),
        11 => inst.ctrl_gate_enabled = data_location.cast(),
        12 => inst.ctrl_gate_threshold_db = data_location.cast(),
        13 => inst.ctrl_ir_enabled = data_location.cast(),
        14 => inst.ctrl_ir_auto_bypass = data_location.cast(),
        15 => inst.ctrl_dc_blocker_enabled = data_location.cast(),
        16 => inst.ctrl_bypass = data_location.cast(),
        17 => inst.ctrl_output_limiter_enabled = data_location.cast(),
        _ => {}
    }
}

unsafe extern "C" fn activate(instance: *mut c_void) {
    if instance.is_null() {
        return;
    }
    let inst = unsafe { &mut *instance.cast::<NamLv2Instance>() };
    inst.engine.reset();
    inst.active.store(true, Ordering::Release);
}

unsafe extern "C" fn deactivate(instance: *mut c_void) {
    if instance.is_null() {
        return;
    }
    let inst = unsafe { &mut *instance.cast::<NamLv2Instance>() };
    inst.active.store(false, Ordering::Release);
}

unsafe extern "C" fn cleanup(instance: *mut c_void) {
    if !instance.is_null() {
        unsafe { drop(Box::from_raw(instance.cast::<NamLv2Instance>())) };
    }
}

unsafe extern "C" fn run(instance: *mut c_void, sample_count: u32) {
    if instance.is_null() {
        return;
    }
    let inst = unsafe { &mut *instance.cast::<NamLv2Instance>() };

    // Handle incoming patch:Set / patch:Get messages from the control AtomPort.
    if !inst.control_port.is_null() {
        unsafe { process_atom_control_events(inst) };
    }

    if !inst.notify_port.is_null() {
        unsafe {
            let seq = &mut *inst.notify_port;
            if seq.atom.size as usize >= size_of::<Lv2AtomSequenceBody>() {
                seq.atom.size = size_of::<Lv2AtomSequenceBody>() as u32;
            }
        }
        inst.pending_notify = false;
    }

    let n = sample_count as usize;
    if n == 0 || inst.audio_in.is_null() || inst.audio_out.is_null() {
        return;
    }

    let in_slice = unsafe { std::slice::from_raw_parts(inst.audio_in, n) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(inst.audio_out, n) };
    out_slice.copy_from_slice(in_slice);

    let params = DspParams {
        input_trim_db: unsafe { inst.read_ctrl(inst.ctrl_input_trim_db, 0.0) },
        output_trim_db: unsafe { inst.read_ctrl(inst.ctrl_output_trim_db, 0.0) },
        auto_calibrate_input: unsafe { inst.read_ctrl(inst.ctrl_auto_calibrate, 1.0) >= 0.5 },
        interface_headroom_dbu: unsafe { inst.read_ctrl(inst.ctrl_headroom_dbu, 12.5) },
        normalize_loudness: unsafe { inst.read_ctrl(inst.ctrl_normalize_loudness, 1.0) >= 0.5 },
        loudness_max_boost_db: unsafe { inst.read_ctrl(inst.ctrl_loudness_max_boost_db, 6.0) },
        quality_scale: unsafe { inst.read_ctrl(inst.ctrl_quality_scale, 1.0) },
        gate_enabled: unsafe { inst.read_ctrl(inst.ctrl_gate_enabled, 0.0) >= 0.5 },
        gate_threshold_db: unsafe { inst.read_ctrl(inst.ctrl_gate_threshold_db, -65.0) },
        ir_enabled: unsafe { inst.read_ctrl(inst.ctrl_ir_enabled, 1.0) >= 0.5 },
        ir_auto_bypass: unsafe { inst.read_ctrl(inst.ctrl_ir_auto_bypass, 1.0) >= 0.5 },
        dc_blocker_enabled: unsafe { inst.read_ctrl(inst.ctrl_dc_blocker_enabled, 1.0) >= 0.5 },
        bypass: unsafe { inst.read_ctrl(inst.ctrl_bypass, 0.0) >= 0.5 },
        output_limiter_enabled: unsafe {
            inst.read_ctrl(inst.ctrl_output_limiter_enabled, 1.0) >= 0.5
        },
        ..DspParams::default()
    };

    inst.engine.process_mono_in_place(out_slice, &params);
}

unsafe fn process_atom_control_events(inst: &mut NamLv2Instance) {
    let seq = unsafe { &*inst.control_port };
    let total_body_bytes = seq.atom.size as usize;
    if total_body_bytes <= size_of::<Lv2AtomSequenceBody>() {
        return;
    }

    let base = inst.control_port.cast::<u8>();
    let mut offset = size_of::<Lv2Atom>();
    let end = offset + total_body_bytes;
    offset += size_of::<Lv2AtomSequenceBody>();

    while offset + size_of::<Lv2AtomEvent>() <= end {
        let ev = unsafe { &*base.add(offset).cast::<Lv2AtomEvent>() };
        let body_start = offset + size_of::<Lv2AtomEvent>();
        let body_size = ev.body.size as usize;
        if body_start + body_size > end {
            break;
        }

        if ev.body.type_ == inst.urids.atom_object || ev.body.type_ == inst.urids.atom_blank {
            unsafe { handle_patch_object(inst, base.add(offset + size_of::<i64>()), body_size) };
        }

        offset += size_of::<i64>() + lv2_atom_pad_size(size_of::<Lv2Atom>() + body_size);
    }
}

unsafe fn handle_patch_object(inst: &mut NamLv2Instance, obj_ptr: *const u8, body_size: usize) {
    if body_size < size_of::<Lv2AtomObjectBody>() {
        return;
    }
    let obj_body = unsafe {
        &*obj_ptr
            .add(size_of::<Lv2Atom>())
            .cast::<Lv2AtomObjectBody>()
    };
    if obj_body.otype == inst.urids.patch_get {
        inst.pending_notify = true;
        return;
    }
    if obj_body.otype != inst.urids.patch_set {
        return;
    }

    let total_obj = size_of::<Lv2Atom>() + body_size;
    let mut prop_off = size_of::<Lv2AtomObject>();
    let mut property_urid: Lv2Urid = 0;
    let mut value_bytes: Option<&[u8]> = None;

    while prop_off + size_of::<Lv2AtomPropertyBody>() <= total_obj {
        let prop = unsafe { &*obj_ptr.add(prop_off).cast::<Lv2AtomPropertyBody>() };
        let val_start = prop_off + size_of::<Lv2AtomPropertyBody>();
        let val_size = prop.value.size as usize;
        if val_start + val_size > total_obj {
            break;
        }
        let payload = unsafe { std::slice::from_raw_parts(obj_ptr.add(val_start), val_size) };
        if prop.key == inst.urids.patch_property
            && prop.value.type_ == inst.urids.atom_urid
            && payload.len() >= 4
        {
            property_urid = u32::from_ne_bytes([payload[0], payload[1], payload[2], payload[3]]);
        } else if prop.key == inst.urids.patch_value
            && (prop.value.type_ == inst.urids.atom_path
                || prop.value.type_ == inst.urids.atom_string)
        {
            value_bytes = Some(trim_nul(payload));
        }

        prop_off += lv2_atom_pad_size(size_of::<Lv2AtomPropertyBody>() + val_size);
    }

    if let Some(raw_path) = value_bytes {
        if property_urid == inst.urids.param_model {
            if raw_path.is_empty() {
                unsafe { inst.schedule_msg(&[OP_UNLOAD_MODEL]) };
            } else {
                inst.schedule_path_op(OP_LOAD_MODEL, raw_path);
            }
        } else if property_urid == inst.urids.param_ir {
            if raw_path.is_empty() {
                unsafe { inst.schedule_msg(&[OP_UNLOAD_IR]) };
            } else {
                inst.schedule_path_op(OP_LOAD_IR, raw_path);
            }
        }
    }
}

fn trim_nul(bytes: &[u8]) -> &[u8] {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    &bytes[..end]
}

unsafe extern "C" fn work(
    instance: *mut c_void,
    respond: Lv2WorkerRespondFunction,
    handle: *mut c_void,
    size: u32,
    data: *const c_void,
) -> i32 {
    if instance.is_null() || data.is_null() || size == 0 {
        return 0;
    }
    let inst = unsafe { &*instance.cast::<NamLv2Instance>() };
    let msg = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) };

    match msg[0] {
        OP_LOAD_MODEL => {
            let path_str = String::from_utf8_lossy(trim_nul(&msg[1..])).into_owned();
            if let Ok(loaded) = load_model_sync(Path::new(&path_str), inst.sample_rate) {
                set_mutex_str(&inst.model_path, path_str);
                let ptr_val = Box::into_raw(loaded) as usize;
                let mut reply = [0_u8; 1 + size_of::<usize>()];
                reply[0] = RESP_MODEL_LOADED;
                reply[1..].copy_from_slice(&ptr_val.to_ne_bytes());
                unsafe { respond(handle, reply.len() as u32, reply.as_ptr().cast()) };
            }
        }
        OP_UNLOAD_MODEL => {
            set_mutex_str(&inst.model_path, String::new());
            let reply = [RESP_MODEL_CLEARED];
            unsafe { respond(handle, 1, reply.as_ptr().cast()) };
        }
        OP_LOAD_IR => {
            let path_str = String::from_utf8_lossy(trim_nul(&msg[1..])).into_owned();
            let sr = inst.sample_rate.round().max(1.0) as u32;
            if let Ok(ir) = CabinetIr::from_wav_file(Path::new(&path_str), sr) {
                set_mutex_str(&inst.ir_path, path_str);
                let loaded = Box::new(LoadedIr { ir });
                let ptr_val = Box::into_raw(loaded) as usize;
                let mut reply = [0_u8; 1 + size_of::<usize>()];
                reply[0] = RESP_IR_LOADED;
                reply[1..].copy_from_slice(&ptr_val.to_ne_bytes());
                unsafe { respond(handle, reply.len() as u32, reply.as_ptr().cast()) };
            }
        }
        OP_UNLOAD_IR => {
            set_mutex_str(&inst.ir_path, String::new());
            let reply = [RESP_IR_CLEARED];
            unsafe { respond(handle, 1, reply.as_ptr().cast()) };
        }
        OP_DROP_MODEL if msg.len() > size_of::<usize>() => {
            let mut raw = [0_u8; size_of::<usize>()];
            raw.copy_from_slice(&msg[1..1 + size_of::<usize>()]);
            let ptr_val = usize::from_ne_bytes(raw);
            if ptr_val != 0 {
                unsafe { drop(Box::from_raw(ptr_val as *mut LoadedModel)) };
            }
        }
        OP_DROP_IR if msg.len() > size_of::<usize>() => {
            let mut raw = [0_u8; size_of::<usize>()];
            raw.copy_from_slice(&msg[1..1 + size_of::<usize>()]);
            let ptr_val = usize::from_ne_bytes(raw);
            if ptr_val != 0 {
                unsafe { drop(Box::from_raw(ptr_val as *mut LoadedIr)) };
            }
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn work_response(instance: *mut c_void, size: u32, body: *const c_void) -> i32 {
    if instance.is_null() || body.is_null() || size == 0 {
        return 0;
    }
    let inst = unsafe { &mut *instance.cast::<NamLv2Instance>() };
    let msg = unsafe { std::slice::from_raw_parts(body.cast::<u8>(), size as usize) };

    match msg[0] {
        RESP_MODEL_LOADED if msg.len() > size_of::<usize>() => {
            let mut raw = [0_u8; size_of::<usize>()];
            raw.copy_from_slice(&msg[1..1 + size_of::<usize>()]);
            let ptr_val = usize::from_ne_bytes(raw);
            if ptr_val != 0 {
                let loaded = unsafe { Box::from_raw(ptr_val as *mut LoadedModel) };
                if let Some(old) = inst.engine.swap_model_direct(Some(loaded)) {
                    inst.schedule_ptr_drop(OP_DROP_MODEL, Box::into_raw(old) as usize);
                }
            }
        }
        RESP_MODEL_CLEARED => {
            if let Some(old) = inst.engine.swap_model_direct(None) {
                inst.schedule_ptr_drop(OP_DROP_MODEL, Box::into_raw(old) as usize);
            }
        }
        RESP_IR_LOADED if msg.len() > size_of::<usize>() => {
            let mut raw = [0_u8; size_of::<usize>()];
            raw.copy_from_slice(&msg[1..1 + size_of::<usize>()]);
            let ptr_val = usize::from_ne_bytes(raw);
            if ptr_val != 0 {
                let loaded = unsafe { Box::from_raw(ptr_val as *mut LoadedIr) };
                if let Some(old) = inst.engine.swap_ir_direct(Some(loaded)) {
                    inst.schedule_ptr_drop(OP_DROP_IR, Box::into_raw(old) as usize);
                }
            }
        }
        RESP_IR_CLEARED => {
            if let Some(old) = inst.engine.swap_ir_direct(None) {
                inst.schedule_ptr_drop(OP_DROP_IR, Box::into_raw(old) as usize);
            }
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn state_save(
    instance: *mut c_void,
    store: Lv2StateStoreFunction,
    handle: *mut c_void,
    _flags: u32,
    features: *const *const Lv2Feature,
) -> i32 {
    if instance.is_null() {
        return 1;
    }
    let inst = unsafe { &*instance.cast::<NamLv2Instance>() };
    let map_path = unsafe { find_map_path(features) };

    let store_path = |key: Lv2Urid, path: &str| {
        if path.is_empty() {
            return;
        }
        let Ok(c_abs) = CString::new(path) else {
            return;
        };
        if let Some(mp) = map_path
            && let Some(abs_fn) = mp.abstract_path
        {
            let mapped = unsafe { abs_fn(mp.handle, c_abs.as_ptr()) };
            if !mapped.is_null() {
                let bytes = unsafe { CStr::from_ptr(mapped) }.to_bytes_with_nul();
                unsafe {
                    let _ = store(
                        handle,
                        key,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        inst.urids.atom_path,
                        LV2_STATE_IS_POD | LV2_STATE_IS_PORTABLE,
                    );
                    free(mapped.cast());
                }
                return;
            }
        }
        let bytes = c_abs.as_bytes_with_nul();
        unsafe {
            let _ = store(
                handle,
                key,
                bytes.as_ptr().cast(),
                bytes.len(),
                inst.urids.atom_path,
                LV2_STATE_IS_POD | LV2_STATE_IS_PORTABLE,
            );
        }
    };

    store_path(inst.urids.param_model, &get_mutex_str(&inst.model_path));
    store_path(inst.urids.param_ir, &get_mutex_str(&inst.ir_path));
    0
}

unsafe extern "C" fn state_restore(
    instance: *mut c_void,
    retrieve: Lv2StateRetrieveFunction,
    handle: *mut c_void,
    _flags: u32,
    features: *const *const Lv2Feature,
) -> i32 {
    if instance.is_null() {
        return 1;
    }
    let inst = unsafe { &mut *instance.cast::<NamLv2Instance>() };
    let map_path = unsafe { find_map_path(features) };

    let retrieve_path = |key: Lv2Urid| -> Option<String> {
        let mut size: usize = 0;
        let mut typ: u32 = 0;
        let mut flags: u32 = 0;
        let ptr = unsafe { retrieve(handle, key, &mut size, &mut typ, &mut flags) };
        if ptr.is_null() || size == 0 {
            return None;
        }
        if typ != inst.urids.atom_path && typ != inst.urids.atom_string {
            return None;
        }
        let raw = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size) };
        let clean = String::from_utf8_lossy(trim_nul(raw)).into_owned();
        if let Some(mp) = map_path
            && let Some(abs_fn) = mp.absolute_path
            && let Ok(c_in) = CString::new(clean.as_str())
        {
            let resolved = unsafe { abs_fn(mp.handle, c_in.as_ptr()) };
            if !resolved.is_null() {
                let s = unsafe { CStr::from_ptr(resolved) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { free(resolved.cast()) };
                return Some(s);
            }
        }
        Some(clean)
    };

    if let Some(model_path) = retrieve_path(inst.urids.param_model) {
        set_mutex_str(&inst.model_path, model_path.clone());
        if !model_path.is_empty() {
            if inst.active.load(Ordering::Acquire) {
                inst.schedule_path_op(OP_LOAD_MODEL, model_path.as_bytes());
            } else if let Ok(loaded) = load_model_sync(Path::new(&model_path), inst.sample_rate) {
                drop(inst.engine.swap_model_direct(Some(loaded)));
            }
        }
    }

    if let Some(ir_path) = retrieve_path(inst.urids.param_ir) {
        set_mutex_str(&inst.ir_path, ir_path.clone());
        if !ir_path.is_empty() {
            if inst.active.load(Ordering::Acquire) {
                inst.schedule_path_op(OP_LOAD_IR, ir_path.as_bytes());
            } else {
                let sr = inst.sample_rate.round().max(1.0) as u32;
                if let Ok(ir) = CabinetIr::from_wav_file(Path::new(&ir_path), sr) {
                    drop(inst.engine.swap_ir_direct(Some(Box::new(LoadedIr { ir }))));
                }
            }
        }
    }
    0
}

unsafe fn find_map_path<'a>(features: *const *const Lv2Feature) -> Option<&'a Lv2StateMapPath> {
    if features.is_null() {
        return None;
    }
    let mut idx = 0usize;
    loop {
        let feat = unsafe { *features.add(idx) };
        if feat.is_null() {
            return None;
        }
        let feat_ref = unsafe { &*feat };
        if !feat_ref.uri.is_null() && !feat_ref.data.is_null() {
            let uri = unsafe { CStr::from_ptr(feat_ref.uri) };
            if uri == LV2_STATE_MAP_PATH_URI {
                return Some(unsafe { &*feat_ref.data.cast::<Lv2StateMapPath>() });
            }
        }
        idx += 1;
    }
}

fn get_mutex_str(m: &Mutex<String>) -> String {
    match m.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    }
}

fn set_mutex_str(m: &Mutex<String>, val: String) {
    match m.lock() {
        Ok(mut g) => *g = val,
        Err(p) => *p.into_inner() = val,
    }
}

static WORKER_INTERFACE: Lv2WorkerInterface = Lv2WorkerInterface {
    work,
    work_response,
    end_run: None,
};

static STATE_INTERFACE: Lv2StateInterface = Lv2StateInterface {
    save: state_save,
    restore: state_restore,
};

unsafe extern "C" fn extension_data(uri: *const c_char) -> *const c_void {
    if uri.is_null() {
        return ptr::null();
    }
    let c_uri = unsafe { CStr::from_ptr(uri) };
    if c_uri == LV2_WORKER_INTERFACE_URI {
        (&raw const WORKER_INTERFACE).cast()
    } else if c_uri == LV2_STATE_INTERFACE_URI {
        (&raw const STATE_INTERFACE).cast()
    } else {
        ptr::null()
    }
}

static DESCRIPTOR: Lv2Descriptor = Lv2Descriptor {
    uri: PLUGIN_URI.as_ptr(),
    instantiate,
    connect_port,
    activate: Some(activate),
    run,
    deactivate: Some(deactivate),
    cleanup,
    extension_data: Some(extension_data),
};

/// LV2 discovery entry point exported by `nam_plugin_rs.so`.
///
/// # Safety
/// Must be called by an LV2 host per the LV2 Core C ABI specification.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lv2_descriptor(index: u32) -> *const Lv2Descriptor {
    if index == 0 {
        &raw const DESCRIPTOR
    } else {
        ptr::null()
    }
}
