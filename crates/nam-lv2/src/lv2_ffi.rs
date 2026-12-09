//! Audited minimal LV2 1.18 C ABI definitions (`#[repr(C)]`) — zero external C headers needed.

use std::ffi::{CStr, c_char, c_void};

pub const LV2_URID_MAP_URI: &CStr = c"http://lv2plug.in/ns/ext/urid#map";
pub const LV2_WORKER_SCHEDULE_URI: &CStr = c"http://lv2plug.in/ns/ext/worker#schedule";
pub const LV2_WORKER_INTERFACE_URI: &CStr = c"http://lv2plug.in/ns/ext/worker#interface";
pub const LV2_STATE_INTERFACE_URI: &CStr = c"http://lv2plug.in/ns/ext/state#interface";
pub const LV2_STATE_MAP_PATH_URI: &CStr = c"http://lv2plug.in/ns/ext/state#mapPath";

pub const LV2_STATE_IS_POD: u32 = 1;
pub const LV2_STATE_IS_PORTABLE: u32 = 1 << 1;

pub const PLUGIN_URI: &CStr = c"http://epicblackwolfz.io/plugins/nam-plugin-rs";
pub const PARAM_MODEL_URI: &CStr = c"http://epicblackwolfz.io/plugins/nam-plugin-rs#model";
pub const PARAM_IR_URI: &CStr = c"http://epicblackwolfz.io/plugins/nam-plugin-rs#ir";

pub const ATOM_OBJECT_URI: &CStr = c"http://lv2plug.in/ns/ext/atom#Object";
pub const ATOM_BLANK_URI: &CStr = c"http://lv2plug.in/ns/ext/atom#Blank";
pub const ATOM_URID_URI: &CStr = c"http://lv2plug.in/ns/ext/atom#URID";
pub const ATOM_PATH_URI: &CStr = c"http://lv2plug.in/ns/ext/atom#Path";
pub const ATOM_STRING_URI: &CStr = c"http://lv2plug.in/ns/ext/atom#String";

pub const PATCH_SET_URI: &CStr = c"http://lv2plug.in/ns/ext/patch#Set";
pub const PATCH_GET_URI: &CStr = c"http://lv2plug.in/ns/ext/patch#Get";
pub const PATCH_PROPERTY_URI: &CStr = c"http://lv2plug.in/ns/ext/patch#property";
pub const PATCH_VALUE_URI: &CStr = c"http://lv2plug.in/ns/ext/patch#value";

#[repr(C)]
pub struct Lv2Feature {
    pub uri: *const c_char,
    pub data: *mut c_void,
}

pub type Lv2Urid = u32;

#[repr(C)]
pub struct Lv2UridMap {
    pub handle: *mut c_void,
    pub map: Option<unsafe extern "C" fn(handle: *mut c_void, uri: *const c_char) -> Lv2Urid>,
}

pub type Lv2WorkerRespondFunction =
    unsafe extern "C" fn(handle: *mut c_void, size: u32, data: *const c_void) -> i32;

#[repr(C)]
pub struct Lv2WorkerSchedule {
    pub handle: *mut c_void,
    pub schedule_work:
        Option<unsafe extern "C" fn(handle: *mut c_void, size: u32, data: *const c_void) -> i32>,
}

#[repr(C)]
pub struct Lv2WorkerInterface {
    pub work: unsafe extern "C" fn(
        instance: *mut c_void,
        respond: Lv2WorkerRespondFunction,
        handle: *mut c_void,
        size: u32,
        data: *const c_void,
    ) -> i32,
    pub work_response:
        unsafe extern "C" fn(instance: *mut c_void, size: u32, body: *const c_void) -> i32,
    pub end_run: Option<unsafe extern "C" fn(instance: *mut c_void) -> i32>,
}

pub type Lv2StateStoreFunction = unsafe extern "C" fn(
    handle: *mut c_void,
    key: u32,
    value: *const c_void,
    size: usize,
    type_: u32,
    flags: u32,
) -> i32;

pub type Lv2StateRetrieveFunction = unsafe extern "C" fn(
    handle: *mut c_void,
    key: u32,
    size: *mut usize,
    type_: *mut u32,
    flags: *mut u32,
) -> *const c_void;

#[repr(C)]
pub struct Lv2StateInterface {
    pub save: unsafe extern "C" fn(
        instance: *mut c_void,
        store: Lv2StateStoreFunction,
        handle: *mut c_void,
        flags: u32,
        features: *const *const Lv2Feature,
    ) -> i32,
    pub restore: unsafe extern "C" fn(
        instance: *mut c_void,
        retrieve: Lv2StateRetrieveFunction,
        handle: *mut c_void,
        flags: u32,
        features: *const *const Lv2Feature,
    ) -> i32,
}

#[repr(C)]
pub struct Lv2StateMapPath {
    pub handle: *mut c_void,
    pub abstract_path: Option<
        unsafe extern "C" fn(handle: *mut c_void, absolute_path: *const c_char) -> *mut c_char,
    >,
    pub absolute_path: Option<
        unsafe extern "C" fn(handle: *mut c_void, abstract_path: *const c_char) -> *mut c_char,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2Atom {
    pub size: u32,
    pub type_: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2AtomSequenceBody {
    pub unit: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2AtomSequence {
    pub atom: Lv2Atom,
    pub body: Lv2AtomSequenceBody,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2AtomEvent {
    pub time_frames: i64,
    pub body: Lv2Atom,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2AtomObjectBody {
    pub id: u32,
    pub otype: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2AtomObject {
    pub atom: Lv2Atom,
    pub body: Lv2AtomObjectBody,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lv2AtomPropertyBody {
    pub key: u32,
    pub context: u32,
    pub value: Lv2Atom,
}

#[repr(C)]
pub struct Lv2Descriptor {
    pub uri: *const c_char,
    pub instantiate: unsafe extern "C" fn(
        descriptor: *const Lv2Descriptor,
        sample_rate: f64,
        bundle_path: *const c_char,
        features: *const *const Lv2Feature,
    ) -> *mut c_void,
    pub connect_port:
        unsafe extern "C" fn(instance: *mut c_void, port: u32, data_location: *mut c_void),
    pub activate: Option<unsafe extern "C" fn(instance: *mut c_void)>,
    pub run: unsafe extern "C" fn(instance: *mut c_void, sample_count: u32),
    pub deactivate: Option<unsafe extern "C" fn(instance: *mut c_void)>,
    pub cleanup: unsafe extern "C" fn(instance: *mut c_void),
    pub extension_data: Option<unsafe extern "C" fn(uri: *const c_char) -> *const c_void>,
}

unsafe impl Sync for Lv2Descriptor {}
unsafe impl Sync for Lv2WorkerInterface {}
unsafe impl Sync for Lv2StateInterface {}

#[inline]
pub const fn lv2_atom_pad_size(size: usize) -> usize {
    (size + 7) & !7
}
