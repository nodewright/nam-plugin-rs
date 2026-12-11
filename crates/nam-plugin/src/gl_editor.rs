//! Visibility-gated `egui` editor backed by `baseview`.
//!
//! - On Linux: uses pure-Rust software rendering ([`crate::soft_renderer::SoftRenderer`])
//!   and an offscreen X11 `Pixmap` backbuffer + atomic `CopyArea` + `Expose` handling via
//!   `x11rb` with `gl_config: None`, completely eliminating GLX / `libGLX_nvidia` / DRI3
//!   `drm_syncobj_array_wait_timeout` deadlocks and partial strip tears when hosts destroy,
//!   resize, or respawn embedded editor windows.
//! - On non-Linux (macOS/Windows): uses `egui_glow` over `baseview`'s OpenGL context
//!   (`vsync: false`) gated on window size/visibility.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(not(target_os = "linux"))]
use baseview::gl::GlConfig;
use baseview::{
    Event, EventStatus, MouseButton, MouseEvent, PhySize, ScrollDelta, Size, Window, WindowEvent,
    WindowHandle, WindowHandler, WindowOpenOptions, WindowScalePolicy,
};
use crossbeam::atomic::AtomicCell;
#[cfg(not(target_os = "linux"))]
use egui_glow::Painter;
#[cfg(not(target_os = "linux"))]
use egui_glow::glow::{self, HasContext as _};
use keyboard_types::{Code, Key, KeyState, Modifiers};
use nih_plug::prelude::{Editor, GuiContext, ParamSetter, ParentWindowHandle};
use nih_plug_egui::EguiState;
#[cfg(not(target_os = "linux"))]
use nih_plug_egui::egui::Rgba;
use nih_plug_egui::egui::{self, Color32, Context, FullOutput, Pos2, Rect, pos2, vec2};
use parking_lot::RwLock;
use raw_window_handle::{HasRawWindowHandle, RawWindowHandle};

#[cfg(target_os = "linux")]
use crate::soft_renderer::{SoftRenderer, compute_strip_rows};

const STEADY_REPAINT_INTERVAL: Duration = Duration::from_millis(32);

pub const MIN_HOST_DIM: u32 = 240;
pub const MAX_HOST_DIM: u32 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RectI32 {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub primary: bool,
}

/// Resolves desired plugin size `(width, height)` from host container geometry,
/// preferring the sole parent container (`JucePluginWindow`) when present and ignoring
/// transient `1x1` initialization windows.
#[must_use]
pub fn resolve_target_host_size(
    parent_size: (u32, u32),
    sole_child_container_size: Option<(u32, u32)>,
) -> Option<(u32, u32)> {
    let raw = match sole_child_container_size {
        Some((w, h)) if w >= 64 && h >= 64 => (w, h),
        _ => {
            if parent_size.0 >= 64 && parent_size.1 >= 64 {
                parent_size
            } else {
                return None;
            }
        }
    };
    Some((
        raw.0.clamp(MIN_HOST_DIM, MAX_HOST_DIM),
        raw.1.clamp(MIN_HOST_DIM, MAX_HOST_DIM),
    ))
}

/// If a floating popup window straddles multiple monitors, returns `(new_x, new_y)`
/// clamped cleanly onto a single target monitor. Returns `None` if already inside one
/// monitor or on single-monitor setups.
#[must_use]
pub fn compute_single_monitor_clamp(win: RectI32, monitors: &[MonitorRect]) -> Option<(i32, i32)> {
    if monitors.len() < 2 || win.width <= 0 || win.height <= 0 {
        return None;
    }

    let win_right = i64::from(win.x) + i64::from(win.width);
    let win_bottom = i64::from(win.y) + i64::from(win.height);

    let already_contained = monitors.iter().any(|m| {
        m.width > 0
            && m.height > 0
            && i64::from(win.x) >= i64::from(m.x)
            && i64::from(win.y) >= i64::from(m.y)
            && win_right <= i64::from(m.x) + i64::from(m.width)
            && win_bottom <= i64::from(m.y) + i64::from(m.height)
    });
    if already_contained {
        return None;
    }

    let anchor_x = i64::from(win.x) + i64::from(win.width / 2);
    let anchor_y = i64::from(win.y);
    let target = monitors
        .iter()
        .find(|m| {
            m.width > 0
                && m.height > 0
                && anchor_x >= i64::from(m.x)
                && anchor_x < i64::from(m.x) + i64::from(m.width)
                && anchor_y >= i64::from(m.y)
                && anchor_y < i64::from(m.y) + i64::from(m.height)
        })
        .or_else(|| {
            monitors
                .iter()
                .filter(|m| m.width > 0 && m.height > 0)
                .max_by_key(|m| {
                    let ix0 = i64::from(win.x).max(i64::from(m.x));
                    let iy0 = i64::from(win.y).max(i64::from(m.y));
                    let ix1 = win_right.min(i64::from(m.x) + i64::from(m.width));
                    let iy1 = win_bottom.min(i64::from(m.y) + i64::from(m.height));
                    (ix1 - ix0).max(0) * (iy1 - iy0).max(0)
                })
        })
        .or_else(|| monitors.iter().find(|m| m.primary))
        .unwrap_or(&monitors[0]);

    if target.width <= 0 || target.height <= 0 {
        return None;
    }

    let nx = if win.width >= target.width {
        target.x
    } else {
        win.x.clamp(target.x, target.x + target.width - win.width)
    };

    let ny = if win.height >= target.height {
        target.y
    } else {
        let slack = target.height - win.height;
        let (top_margin, bottom_margin) = if slack >= 88 { (40, 48) } else { (0, 0) };
        let min_y = target.y + top_margin;
        let max_y = target.y + slack - bottom_margin;
        win.y.clamp(min_y, max_y.max(min_y))
    };

    (nx != win.x || ny != win.y).then_some((nx, ny))
}

/// Tracks window visibility transitions so hidden windows skip all rendering/presents
/// and hidden -> viewable transitions always force an immediate frame.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VisibilityRenderGate {
    was_viewable: bool,
}

impl VisibilityRenderGate {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            was_viewable: false,
        }
    }

    #[must_use]
    pub fn should_render(&mut self, is_viewable: bool, repaint_due: bool) -> bool {
        if !is_viewable {
            self.was_viewable = false;
            return false;
        }
        let just_became_viewable = !self.was_viewable;
        self.was_viewable = true;
        just_became_viewable || repaint_due
    }
}

/// Returns the `gl_config` passed to `baseview::WindowOpenOptions`.
///
/// On Linux this returns `None` so X11/XWayland never initializes GLX or touches
/// `drm_syncobj`. On macOS/Windows it returns a `vsync: false` 3.2 core context.
#[cfg(target_os = "linux")]
#[must_use]
pub const fn open_options_gl_config() -> Option<baseview::gl::GlConfig> {
    None
}

#[cfg(not(target_os = "linux"))]
#[must_use]
pub fn open_options_gl_config() -> Option<GlConfig> {
    Some(GlConfig {
        version: (3, 2),
        red_bits: 8,
        blue_bits: 8,
        green_bits: 8,
        alpha_bits: 8,
        depth_bits: 24,
        stencil_bits: 8,
        samples: None,
        srgb: true,
        double_buffer: true,
        vsync: false,
        ..GlConfig::default()
    })
}

/// Creates a visibility-gated `egui` editor for `nih-plug`.
pub fn create_visibility_gated_editor<T, B, U>(
    egui_state: Arc<EguiState>,
    user_state: T,
    build: B,
    update: U,
) -> Option<Box<dyn Editor>>
where
    T: 'static + Send + Sync,
    B: Fn(&Context, &mut T) + 'static + Send + Sync,
    U: Fn(&Context, &ParamSetter, &mut T) + 'static + Send + Sync,
{
    Some(create_visibility_gated_editor_with_counter(
        egui_state,
        user_state,
        build,
        update,
        Arc::new(AtomicU64::new(0)),
    ))
}

/// Variant exposing the rendered frame counter for live X11 hide/reopen/respawn tests.
#[must_use]
pub fn create_visibility_gated_editor_with_counter<T, B, U>(
    egui_state: Arc<EguiState>,
    user_state: T,
    build: B,
    update: U,
    rendered_frames: Arc<AtomicU64>,
) -> Box<dyn Editor>
where
    T: 'static + Send + Sync,
    B: Fn(&Context, &mut T) + 'static + Send + Sync,
    U: Fn(&Context, &ParamSetter, &mut T) + 'static + Send + Sync,
{
    let default_size = egui_state.size();
    Box::new(GlEguiEditor {
        egui_state,
        user_state: Arc::new(RwLock::new(user_state)),
        build: Arc::new(build),
        update: Arc::new(update),
        #[cfg(target_os = "macos")]
        scaling_factor: AtomicCell::new(None),
        #[cfg(not(target_os = "macos"))]
        scaling_factor: AtomicCell::new(Some(1.0)),
        is_open: Arc::new(AtomicBool::new(false)),
        current_logical_size: Arc::new(AtomicCell::new(default_size)),
        rendered_frames,
    })
}

type BuildFn<T> = Arc<dyn Fn(&Context, &mut T) + 'static + Send + Sync>;
type UpdateFn<T> = Arc<dyn Fn(&Context, &ParamSetter, &mut T) + 'static + Send + Sync>;

struct GlEguiEditor<T> {
    egui_state: Arc<EguiState>,
    user_state: Arc<RwLock<T>>,
    build: BuildFn<T>,
    update: UpdateFn<T>,
    scaling_factor: AtomicCell<Option<f32>>,
    is_open: Arc<AtomicBool>,
    current_logical_size: Arc<AtomicCell<(u32, u32)>>,
    rendered_frames: Arc<AtomicU64>,
}

struct ParentWindowHandleAdapter(ParentWindowHandle);

unsafe impl HasRawWindowHandle for ParentWindowHandleAdapter {
    fn raw_window_handle(&self) -> RawWindowHandle {
        match self.0 {
            ParentWindowHandle::X11Window(window) => {
                let mut handle = raw_window_handle::XcbWindowHandle::empty();
                handle.window = window;
                RawWindowHandle::Xcb(handle)
            }
            ParentWindowHandle::AppKitNsView(ns_view) => {
                let mut handle = raw_window_handle::AppKitWindowHandle::empty();
                handle.ns_view = ns_view;
                RawWindowHandle::AppKit(handle)
            }
            ParentWindowHandle::Win32Hwnd(hwnd) => {
                let mut handle = raw_window_handle::Win32WindowHandle::empty();
                handle.hwnd = hwnd;
                RawWindowHandle::Win32(handle)
            }
        }
    }
}

impl<T> Editor for GlEguiEditor<T>
where
    T: 'static + Send + Sync,
{
    fn spawn(
        &self,
        parent: ParentWindowHandle,
        context: Arc<dyn GuiContext>,
    ) -> Box<dyn Any + Send> {
        let build = Arc::clone(&self.build);
        let update = Arc::clone(&self.update);
        let state = Arc::clone(&self.user_state);
        let rendered_frames = Arc::clone(&self.rendered_frames);
        let (unscaled_width, unscaled_height) = self.egui_state.size();
        self.current_logical_size
            .store((unscaled_width, unscaled_height));
        let current_logical_size = Arc::clone(&self.current_logical_size);
        let parent_xid = match parent {
            ParentWindowHandle::X11Window(w) => w,
            _ => 0,
        };
        let scaling_factor = self.scaling_factor.load();
        let scale_policy = scaling_factor.map_or(WindowScalePolicy::SystemScaleFactor, |factor| {
            WindowScalePolicy::ScaleFactor(f64::from(factor))
        });

        let open_options = WindowOpenOptions {
            title: String::from("NAM-RS"),
            size: Size::new(f64::from(unscaled_width), f64::from(unscaled_height)),
            scale: scale_policy,
            gl_config: open_options_gl_config(),
        };

        let window = Window::open_parented(
            &ParentWindowHandleAdapter(parent),
            open_options,
            move |window| {
                GlEguiWindow::new(
                    window,
                    parent_xid,
                    scale_policy,
                    f64::from(unscaled_width),
                    f64::from(unscaled_height),
                    state,
                    build,
                    update,
                    context,
                    current_logical_size,
                    rendered_frames,
                )
            },
        );

        self.is_open.store(true, Ordering::Release);
        Box::new(GlEditorHandle {
            is_open: Arc::clone(&self.is_open),
            current_logical_size: Arc::clone(&self.current_logical_size),
            default_logical_size: (unscaled_width, unscaled_height),
            window,
        })
    }

    fn size(&self) -> (u32, u32) {
        self.current_logical_size.load()
    }

    fn set_scale_factor(&self, factor: f32) -> bool {
        if self.is_open.load(Ordering::Acquire) {
            return false;
        }
        self.scaling_factor.store(Some(factor));
        true
    }

    fn param_value_changed(&self, _id: &str, _normalized_value: f32) {}

    fn param_modulation_changed(&self, _id: &str, _modulation_offset: f32) {}

    fn param_values_changed(&self) {}
}

struct GlEditorHandle {
    is_open: Arc<AtomicBool>,
    current_logical_size: Arc<AtomicCell<(u32, u32)>>,
    default_logical_size: (u32, u32),
    window: WindowHandle,
}

unsafe impl Send for GlEditorHandle {}

impl Drop for GlEditorHandle {
    fn drop(&mut self) {
        self.is_open.store(false, Ordering::Release);
        self.current_logical_size.store(self.default_logical_size);
        self.window.close();
    }
}

#[cfg(target_os = "linux")]
struct X11SoftPresenter {
    conn: Option<x11rb::rust_connection::RustConnection>,
    root_xid: u32,
    parent_xid: u32,
    child_xid: u32,
    gc: u32,
    pixmap: u32,
    pixmap_width: u32,
    pixmap_height: u32,
    depth: u8,
    max_request_bytes: usize,
    prev_bgra: Vec<u8>,
    has_valid_frame: bool,
    initial_blit_frames: u8,
    did_clamp_monitor: bool,
    last_requested_host_size: Option<(u32, u32)>,
}

#[cfg(target_os = "linux")]
impl X11SoftPresenter {
    fn new(window: &Window<'_>, parent_xid: u32) -> Self {
        use x11rb::connection::{Connection as _, RequestConnection as _};
        use x11rb::protocol::xproto::{
            ChangeWindowAttributesAux, ConnectionExt as _, CreateGCAux, EventMask,
        };

        let child_xid = match window.raw_window_handle() {
            RawWindowHandle::Xlib(handle) => u32::try_from(handle.window).unwrap_or(0),
            RawWindowHandle::Xcb(handle) => handle.window,
            _ => 0,
        };

        let Ok((conn, screen_num)) = x11rb::rust_connection::RustConnection::connect(None) else {
            return Self {
                conn: None,
                root_xid: 0,
                parent_xid,
                child_xid,
                gc: 0,
                pixmap: 0,
                pixmap_width: 0,
                pixmap_height: 0,
                depth: 24,
                max_request_bytes: 65_536,
                prev_bgra: Vec::new(),
                has_valid_frame: false,
                initial_blit_frames: 4,
                did_clamp_monitor: false,
                last_requested_host_size: None,
            };
        };

        let root_xid = conn
            .setup()
            .roots
            .get(screen_num)
            .map_or(0, |screen| screen.root);
        let max_request_bytes = conn.maximum_request_bytes();
        let depth = if child_xid != 0 {
            conn.get_geometry(child_xid)
                .ok()
                .and_then(|c| c.reply().ok())
                .map_or(24, |g| g.depth)
        } else {
            24
        };

        if child_xid != 0 {
            let _ = conn.change_window_attributes(
                child_xid,
                &ChangeWindowAttributesAux::new().event_mask(EventMask::EXPOSURE),
            );
        }

        let gc = if child_xid != 0 {
            match conn.generate_id() {
                Ok(id) => {
                    if conn
                        .create_gc(id, child_xid, &CreateGCAux::new().graphics_exposures(0))
                        .is_ok()
                    {
                        id
                    } else {
                        0
                    }
                }
                Err(_) => 0,
            }
        } else {
            0
        };

        let _ = conn.flush();

        Self {
            conn: Some(conn),
            root_xid,
            parent_xid,
            child_xid,
            gc,
            pixmap: 0,
            pixmap_width: 0,
            pixmap_height: 0,
            depth,
            max_request_bytes,
            prev_bgra: Vec::new(),
            has_valid_frame: false,
            initial_blit_frames: 4,
            did_clamp_monitor: false,
            last_requested_host_size: None,
        }
    }

    fn is_viewable(&self) -> bool {
        use x11rb::protocol::xproto::{ConnectionExt as _, MapState};

        if let Some(conn) = &self.conn
            && self.child_xid != 0
        {
            return match conn.get_window_attributes(self.child_xid) {
                Ok(cookie) => match cookie.reply() {
                    Ok(attrs) => attrs.map_state == MapState::VIEWABLE,
                    Err(_) => false,
                },
                Err(_) => false,
            };
        }
        false
    }

    fn drain_expose(&mut self) -> bool {
        use x11rb::connection::Connection as _;
        use x11rb::protocol::Event as XEvent;

        let Some(conn) = &self.conn else {
            return false;
        };
        let mut exposed = false;
        while let Ok(Some(ev)) = conn.poll_for_event() {
            if matches!(ev, XEvent::Expose(_)) {
                exposed = true;
            }
        }
        exposed
    }

    fn blit_existing_pixmap(&self) -> bool {
        use x11rb::connection::Connection as _;
        use x11rb::protocol::xproto::ConnectionExt as _;

        let Some(conn) = &self.conn else {
            return false;
        };
        if !self.has_valid_frame
            || self.pixmap == 0
            || self.child_xid == 0
            || self.gc == 0
            || self.pixmap_width == 0
            || self.pixmap_height == 0
        {
            return false;
        }
        if conn
            .copy_area(
                self.pixmap,
                self.child_xid,
                self.gc,
                0,
                0,
                0,
                0,
                self.pixmap_width as u16,
                self.pixmap_height as u16,
            )
            .is_err()
        {
            return false;
        }
        let _ = conn.flush();
        true
    }

    fn inspect_sole_child_container(&self) -> Option<(u32, (u32, u32))> {
        use x11rb::protocol::xproto::ConnectionExt as _;

        let conn = self.conn.as_ref()?;
        if self.parent_xid == 0 || self.root_xid == 0 {
            return None;
        }
        let parent_geom = conn.get_geometry(self.parent_xid).ok()?.reply().ok()?;
        let parent_tree = conn.query_tree(self.parent_xid).ok()?.reply().ok()?;
        if parent_tree.parent == 0
            || parent_tree.parent == self.root_xid
            || parent_geom.x != 0
            || parent_geom.y != 0
        {
            return None;
        }
        let container_tree = conn.query_tree(parent_tree.parent).ok()?.reply().ok()?;
        if container_tree.children.len() == 1 && container_tree.children[0] == self.parent_xid {
            let cg = conn.get_geometry(parent_tree.parent).ok()?.reply().ok()?;
            return Some((
                parent_tree.parent,
                (u32::from(cg.width), u32::from(cg.height)),
            ));
        }
        None
    }

    fn maybe_clamp_to_single_monitor(&mut self) {
        use x11rb::connection::Connection as _;
        use x11rb::protocol::randr;
        use x11rb::protocol::xproto::{ConfigureWindowAux, ConnectionExt as _};

        if self.did_clamp_monitor || self.root_xid == 0 {
            return;
        }
        let Some((top_xid, (tw, th))) = self.inspect_sole_child_container() else {
            return;
        };
        if tw < 64 || th < 64 {
            return;
        }
        self.did_clamp_monitor = true;

        let Some(conn) = &self.conn else {
            return;
        };
        let Ok(tc_cookie) = conn.translate_coordinates(top_xid, self.root_xid, 0, 0) else {
            return;
        };
        let Ok(tc) = tc_cookie.reply() else {
            return;
        };
        let Ok(mon_cookie) = randr::get_monitors(conn, self.root_xid, true) else {
            return;
        };
        let Ok(mon_reply) = mon_cookie.reply() else {
            return;
        };
        let monitors: Vec<MonitorRect> = mon_reply
            .monitors
            .iter()
            .map(|m| MonitorRect {
                x: i32::from(m.x),
                y: i32::from(m.y),
                width: i32::from(m.width),
                height: i32::from(m.height),
                primary: m.primary,
            })
            .collect();

        let win = RectI32 {
            x: i32::from(tc.dst_x),
            y: i32::from(tc.dst_y),
            width: tw as i32,
            height: th as i32,
        };
        if let Some((nx, ny)) = compute_single_monitor_clamp(win, &monitors) {
            let _ = conn.configure_window(top_xid, &ConfigureWindowAux::new().x(nx).y(ny));
            let _ = conn.flush();
        }
    }

    fn poll_host_resize_target(&self) -> Option<(u32, u32, bool)> {
        use x11rb::protocol::xproto::ConnectionExt as _;

        let conn = self.conn.as_ref()?;
        if self.parent_xid == 0 {
            return None;
        }
        let pg = conn.get_geometry(self.parent_xid).ok()?.reply().ok()?;
        let parent_size = (u32::from(pg.width), u32::from(pg.height));
        let container_size = self.inspect_sole_child_container().map(|(_, s)| s);
        let target = resolve_target_host_size(parent_size, container_size)?;
        let parent_matches = parent_size == target;
        Some((target.0, target.1, parent_matches))
    }

    fn present(&mut self, width: u32, height: u32, bgra: &[u8], force_full: bool) -> bool {
        use x11rb::connection::Connection as _;
        use x11rb::protocol::xproto::{ConnectionExt as _, ImageFormat};

        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if width == 0
            || height == 0
            || width > MAX_HOST_DIM
            || height > MAX_HOST_DIM
            || bgra.len() != expected
        {
            return false;
        }
        if self.conn.is_none() || self.child_xid == 0 || self.gc == 0 {
            return false;
        }

        let exposed = self.drain_expose();
        let Some(conn) = &self.conn else {
            return false;
        };

        if self.pixmap == 0 || self.pixmap_width != width || self.pixmap_height != height {
            if self.pixmap != 0 {
                let _ = conn.free_pixmap(self.pixmap);
                self.pixmap = 0;
            }
            let Ok(new_pixmap) = conn.generate_id() else {
                return false;
            };
            if conn
                .create_pixmap(
                    self.depth,
                    new_pixmap,
                    self.child_xid,
                    width as u16,
                    height as u16,
                )
                .is_err()
            {
                return false;
            }
            self.pixmap = new_pixmap;
            self.pixmap_width = width;
            self.pixmap_height = height;
            self.prev_bgra.clear();
            self.has_valid_frame = false;
        }

        let mut do_full = force_full || !self.has_valid_frame || self.prev_bgra.len() != bgra.len();
        if self.prev_bgra.len() != bgra.len() {
            self.prev_bgra.resize(bgra.len(), 0);
            do_full = true;
        }

        let strip_rows = compute_strip_rows(width, self.max_request_bytes);
        let row_bytes = (width as usize) * 4;
        let mut dirty_y_min = u32::MAX;
        let mut dirty_y_max = 0_u32;

        let mut y = 0_u32;
        while y < height {
            let strip_h = (height - y).min(strip_rows);
            let start = (y as usize) * row_bytes;
            let end = start + (strip_h as usize) * row_bytes;

            if do_full || self.prev_bgra[start..end] != bgra[start..end] {
                if conn
                    .put_image(
                        ImageFormat::Z_PIXMAP,
                        self.pixmap,
                        self.gc,
                        width as u16,
                        strip_h as u16,
                        0,
                        y as i16,
                        0,
                        self.depth,
                        &bgra[start..end],
                    )
                    .is_err()
                {
                    return false;
                }
                self.prev_bgra[start..end].copy_from_slice(&bgra[start..end]);
                dirty_y_min = dirty_y_min.min(y);
                dirty_y_max = dirty_y_max.max(y + strip_h);
            }

            y += strip_h;
        }

        let mut blitted = false;
        if do_full || exposed || self.initial_blit_frames > 0 {
            self.initial_blit_frames = self.initial_blit_frames.saturating_sub(1);
            if conn
                .copy_area(
                    self.pixmap,
                    self.child_xid,
                    self.gc,
                    0,
                    0,
                    0,
                    0,
                    width as u16,
                    height as u16,
                )
                .is_err()
            {
                return false;
            }
            blitted = true;
        } else if dirty_y_min < dirty_y_max {
            if conn
                .copy_area(
                    self.pixmap,
                    self.child_xid,
                    self.gc,
                    0,
                    dirty_y_min as i16,
                    0,
                    dirty_y_min as i16,
                    width as u16,
                    (dirty_y_max - dirty_y_min) as u16,
                )
                .is_err()
            {
                return false;
            }
            blitted = true;
        }

        if blitted {
            let _ = conn.flush();
        }
        self.has_valid_frame = true;
        true
    }

    fn free_resources(&mut self) {
        use x11rb::connection::Connection as _;
        use x11rb::protocol::xproto::ConnectionExt as _;

        if let Some(conn) = &self.conn {
            if self.pixmap != 0 {
                let _ = conn.free_pixmap(self.pixmap);
                self.pixmap = 0;
            }
            if self.gc != 0 {
                let _ = conn.free_gc(self.gc);
                self.gc = 0;
            }
            let _ = conn.flush();
        }
        self.pixmap_width = 0;
        self.pixmap_height = 0;
        self.has_valid_frame = false;
    }
}

#[cfg(target_os = "linux")]
impl Drop for X11SoftPresenter {
    fn drop(&mut self) {
        self.free_resources();
    }
}

#[cfg(target_os = "linux")]
struct RenderBackend {
    renderer: SoftRenderer,
    presenter: X11SoftPresenter,
}

#[cfg(not(target_os = "linux"))]
struct RenderBackend {
    glow_context: Option<Arc<glow::Context>>,
    painter: Option<Painter>,
}

struct GlEguiWindow<T> {
    user_state: Arc<RwLock<T>>,
    update: UpdateFn<T>,
    gui_context: Arc<dyn GuiContext>,

    egui_ctx: Context,
    viewport_id: egui::ViewportId,
    start_time: Instant,
    egui_input: egui::RawInput,
    pointer_pos_in_points: Option<Pos2>,
    current_cursor_icon: baseview::MouseCursor,

    backend: RenderBackend,
    render_gate: VisibilityRenderGate,
    current_logical_size: Arc<AtomicCell<(u32, u32)>>,
    rendered_frames: Arc<AtomicU64>,
    dirty_input_pending: bool,
    egui_wants_immediate_repaint: bool,
    force_full_present: bool,
    last_render: Option<Instant>,

    physical_size: PhySize,
    scale_policy: WindowScalePolicy,
    pixels_per_point: f32,
    points_per_pixel: f32,
    bg_color: Color32,
}

impl<T> GlEguiWindow<T>
where
    T: 'static + Send + Sync,
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        window: &mut Window<'_>,
        parent_xid: u32,
        scale_policy: WindowScalePolicy,
        logical_width: f64,
        logical_height: f64,
        user_state: Arc<RwLock<T>>,
        build: BuildFn<T>,
        update: UpdateFn<T>,
        gui_context: Arc<dyn GuiContext>,
        current_logical_size: Arc<AtomicCell<(u32, u32)>>,
        rendered_frames: Arc<AtomicU64>,
    ) -> Self {
        let (backend, max_texture_side) = init_backend(window, parent_xid);
        let egui_ctx = Context::default();

        let pixels_per_point = match scale_policy {
            WindowScalePolicy::ScaleFactor(scale) => scale as f32,
            WindowScalePolicy::SystemScaleFactor => 1.0,
        };
        let points_per_pixel = if pixels_per_point > 0.0 {
            pixels_per_point.recip()
        } else {
            1.0
        };

        let screen_rect = Rect::from_min_size(
            Pos2::ZERO,
            vec2(logical_width as f32, logical_height as f32),
        );
        let viewport_info = egui::ViewportInfo {
            parent: None,
            title: Some(String::from("NAM-RS")),
            native_pixels_per_point: Some(pixels_per_point),
            focused: Some(true),
            inner_rect: Some(screen_rect),
            ..Default::default()
        };
        let viewport_id = egui::ViewportId::default();

        let mut egui_input = egui::RawInput {
            max_texture_side,
            screen_rect: Some(screen_rect),
            ..Default::default()
        };
        let _ = egui_input.viewports.insert(viewport_id, viewport_info);

        let physical_size = PhySize {
            width: (logical_width * f64::from(pixels_per_point)).round() as u32,
            height: (logical_height * f64::from(pixels_per_point)).round() as u32,
        };

        build(&egui_ctx, &mut user_state.write());

        Self {
            user_state,
            update,
            gui_context,
            egui_ctx,
            viewport_id,
            start_time: Instant::now(),
            egui_input,
            pointer_pos_in_points: None,
            current_cursor_icon: baseview::MouseCursor::Default,
            backend,
            render_gate: VisibilityRenderGate::new(),
            current_logical_size,
            rendered_frames,
            dirty_input_pending: true,
            egui_wants_immediate_repaint: false,
            force_full_present: true,
            last_render: None,
            physical_size,
            scale_policy,
            pixels_per_point,
            points_per_pixel,
            bg_color: Color32::from_rgb(17, 20, 26),
        }
    }

    fn update_modifiers(&mut self, modifiers: &Modifiers) {
        self.egui_input.modifiers.alt = !(*modifiers & Modifiers::ALT).is_empty();
        self.egui_input.modifiers.shift = !(*modifiers & Modifiers::SHIFT).is_empty();
        self.egui_input.modifiers.command = !(*modifiers & Modifiers::CONTROL).is_empty();
    }

    #[cfg(target_os = "linux")]
    fn is_window_viewable(&self) -> bool {
        self.backend.presenter.is_viewable()
            && self.physical_size.width > 0
            && self.physical_size.height > 0
    }

    #[cfg(not(target_os = "linux"))]
    fn is_window_viewable(&self) -> bool {
        self.physical_size.width > 0 && self.physical_size.height > 0
    }

    #[cfg(target_os = "linux")]
    fn render_and_present(&mut self, _window: &Window<'_>, full_output: &mut FullOutput) {
        let shapes = std::mem::take(&mut full_output.shapes);
        let textures_delta = &mut full_output.textures_delta;

        for (id, image_delta) in &textures_delta.set {
            self.backend.renderer.set_texture(*id, image_delta);
        }

        let clipped_primitives = self.egui_ctx.tessellate(shapes, self.pixels_per_point);
        let width = self.physical_size.width;
        let height = self.physical_size.height;
        let force_full = std::mem::take(&mut self.force_full_present);
        let bgra = self.backend.renderer.render(
            width,
            height,
            self.bg_color,
            self.pixels_per_point,
            &clipped_primitives,
        );

        let ok = self
            .backend
            .presenter
            .present(width, height, bgra, force_full);

        for id in textures_delta.free.drain(..) {
            self.backend.renderer.free_texture(id);
        }

        if ok {
            self.rendered_frames.fetch_add(1, Ordering::Release);
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn render_and_present(&mut self, window: &Window<'_>, full_output: &mut FullOutput) {
        let (Some(glow), Some(painter), Some(gl_ctx)) = (
            self.backend.glow_context.as_ref(),
            self.backend.painter.as_mut(),
            window.gl_context(),
        ) else {
            return;
        };

        let shapes = std::mem::take(&mut full_output.shapes);
        let textures_delta = &mut full_output.textures_delta;
        let bg = Rgba::from(self.bg_color);

        unsafe {
            gl_ctx.make_current();
            glow.clear_color(bg.r(), bg.g(), bg.b(), bg.a());
            glow.clear(glow::COLOR_BUFFER_BIT);
        }

        for (id, image_delta) in &textures_delta.set {
            painter.set_texture(*id, image_delta);
        }

        let clipped_primitives = self.egui_ctx.tessellate(shapes, self.pixels_per_point);
        let dimensions = [self.physical_size.width, self.physical_size.height];
        painter.paint_primitives(dimensions, self.pixels_per_point, &clipped_primitives);

        for id in textures_delta.free.drain(..) {
            painter.free_texture(id);
        }

        gl_ctx.swap_buffers();
        unsafe {
            gl_ctx.make_not_current();
        }
        self.rendered_frames.fetch_add(1, Ordering::Release);
    }

    #[cfg(target_os = "linux")]
    fn cleanup_on_close(&mut self, _window: &Window<'_>) {
        self.backend.presenter.free_resources();
    }

    #[cfg(not(target_os = "linux"))]
    fn cleanup_on_close(&mut self, window: &Window<'_>) {
        if let (Some(mut painter), Some(gl_ctx)) =
            (self.backend.painter.take(), window.gl_context())
        {
            unsafe {
                gl_ctx.make_current();
            }
            painter.destroy();
            unsafe {
                gl_ctx.make_not_current();
            }
        }
    }
}

impl<T> WindowHandler for GlEguiWindow<T>
where
    T: 'static + Send + Sync,
{
    fn on_frame(&mut self, window: &mut Window) {
        let viewable = self.is_window_viewable();
        #[cfg(target_os = "linux")]
        if viewable {
            self.backend.presenter.maybe_clamp_to_single_monitor();
            if let Some((tw, th, parent_matches)) = self.backend.presenter.poll_host_resize_target()
                && (tw, th) != (self.physical_size.width, self.physical_size.height)
                && self.backend.presenter.last_requested_host_size != Some((tw, th))
            {
                self.backend.presenter.last_requested_host_size = Some((tw, th));
                let logical_w = (tw as f32 * self.points_per_pixel).round().max(1.0) as u32;
                let logical_h = (th as f32 * self.points_per_pixel).round().max(1.0) as u32;
                self.current_logical_size.store((logical_w, logical_h));
                let accepted = self.gui_context.request_resize();
                if !accepted && parent_matches {
                    window.resize(Size::new(f64::from(logical_w), f64::from(logical_h)));
                }
            }
        }

        let was_viewable = self.render_gate.was_viewable;
        let timer_due = self
            .last_render
            .is_none_or(|prev| prev.elapsed() >= STEADY_REPAINT_INTERVAL);
        let repaint_due =
            self.dirty_input_pending || self.egui_wants_immediate_repaint || timer_due;

        #[cfg(target_os = "linux")]
        if viewable && was_viewable && !repaint_due && self.backend.presenter.drain_expose() {
            let _ = self.backend.presenter.blit_existing_pixmap();
        }

        if !self.render_gate.should_render(viewable, repaint_due) {
            return;
        }

        if !was_viewable {
            self.force_full_present = true;
            #[cfg(target_os = "linux")]
            {
                self.backend.presenter.initial_blit_frames = 4;
            }
            self.egui_ctx.request_repaint();
        }

        self.egui_input.time = Some(self.start_time.elapsed().as_secs_f64());
        self.egui_input.screen_rect = Some(calculate_screen_rect(
            self.physical_size,
            self.points_per_pixel,
        ));

        self.egui_ctx.begin_pass(self.egui_input.take());
        let setter = ParamSetter::new(self.gui_context.as_ref());
        (self.update)(&self.egui_ctx, &setter, &mut self.user_state.write());

        let mut full_output = self.egui_ctx.end_pass();
        self.egui_wants_immediate_repaint = full_output
            .viewport_output
            .get(&self.viewport_id)
            .is_some_and(|vp| vp.repaint_delay.is_zero());
        self.render_and_present(window, &mut full_output);
        self.last_render = Some(Instant::now());
        self.dirty_input_pending = false;

        let cursor_icon = translate_cursor_icon(full_output.platform_output.cursor_icon);
        if self.current_cursor_icon != cursor_icon {
            self.current_cursor_icon = cursor_icon;
            #[cfg(not(target_os = "macos"))]
            window.set_mouse_cursor(cursor_icon);
        }
    }

    fn on_event(&mut self, window: &mut Window, event: Event) -> EventStatus {
        match &event {
            Event::Mouse(mouse) => {
                self.dirty_input_pending = true;
                match mouse {
                    MouseEvent::CursorMoved {
                        position,
                        modifiers,
                    } => {
                        self.update_modifiers(modifiers);
                        let pos = pos2(position.x as f32, position.y as f32);
                        self.pointer_pos_in_points = Some(pos);
                        self.egui_input.events.push(egui::Event::PointerMoved(pos));
                    }
                    MouseEvent::ButtonPressed { button, modifiers } => {
                        self.update_modifiers(modifiers);
                        if let (Some(pos), Some(btn)) =
                            (self.pointer_pos_in_points, translate_mouse_button(*button))
                        {
                            self.egui_input.events.push(egui::Event::PointerButton {
                                pos,
                                button: btn,
                                pressed: true,
                                modifiers: self.egui_input.modifiers,
                            });
                        }
                    }
                    MouseEvent::ButtonReleased { button, modifiers } => {
                        self.update_modifiers(modifiers);
                        if let (Some(pos), Some(btn)) =
                            (self.pointer_pos_in_points, translate_mouse_button(*button))
                        {
                            self.egui_input.events.push(egui::Event::PointerButton {
                                pos,
                                button: btn,
                                pressed: false,
                                modifiers: self.egui_input.modifiers,
                            });
                        }
                    }
                    MouseEvent::WheelScrolled { delta, modifiers } => {
                        self.update_modifiers(modifiers);
                        let (unit, mut scroll) = match delta {
                            ScrollDelta::Lines { x, y } => {
                                (egui::MouseWheelUnit::Line, vec2(*x, *y))
                            }
                            ScrollDelta::Pixels { x, y } => (
                                egui::MouseWheelUnit::Point,
                                vec2(*x, *y) * self.points_per_pixel,
                            ),
                        };
                        if cfg!(target_os = "macos") {
                            scroll.x *= -1.0;
                        }
                        self.egui_input.events.push(egui::Event::MouseWheel {
                            unit,
                            delta: scroll,
                            modifiers: self.egui_input.modifiers,
                        });
                    }
                    MouseEvent::CursorLeft => {
                        self.pointer_pos_in_points = None;
                        self.egui_input.events.push(egui::Event::PointerGone);
                    }
                    _ => {}
                }
            }
            Event::Keyboard(key_event) => {
                self.dirty_input_pending = true;
                let pressed = key_event.state == KeyState::Down;
                match key_event.code {
                    Code::ShiftLeft | Code::ShiftRight => {
                        self.egui_input.modifiers.shift = pressed;
                    }
                    Code::ControlLeft | Code::ControlRight => {
                        self.egui_input.modifiers.ctrl = pressed;
                        #[cfg(not(target_os = "macos"))]
                        {
                            self.egui_input.modifiers.command = pressed;
                        }
                    }
                    Code::AltLeft | Code::AltRight => {
                        self.egui_input.modifiers.alt = pressed;
                    }
                    Code::MetaLeft | Code::MetaRight => {
                        #[cfg(target_os = "macos")]
                        {
                            self.egui_input.modifiers.mac_cmd = pressed;
                            self.egui_input.modifiers.command = pressed;
                        }
                    }
                    _ => {}
                }

                if let Some(key) = translate_virtual_key(&key_event.key) {
                    self.egui_input.events.push(egui::Event::Key {
                        key,
                        physical_key: None,
                        pressed,
                        repeat: key_event.repeat,
                        modifiers: self.egui_input.modifiers,
                    });
                }

                if pressed
                    && let Key::Character(written) = &key_event.key
                    && !self.egui_input.modifiers.ctrl
                    && !self.egui_input.modifiers.command
                {
                    self.egui_input
                        .events
                        .push(egui::Event::Text(written.clone()));
                }
            }
            Event::Window(win_event) => match win_event {
                WindowEvent::Resized(window_info) => {
                    self.pixels_per_point = match self.scale_policy {
                        WindowScalePolicy::ScaleFactor(scale) => scale as f32,
                        WindowScalePolicy::SystemScaleFactor => window_info.scale() as f32,
                    };
                    self.points_per_pixel = if self.pixels_per_point > 0.0 {
                        self.pixels_per_point.recip()
                    } else {
                        1.0
                    };
                    self.physical_size = window_info.physical_size();
                    let screen_rect =
                        calculate_screen_rect(self.physical_size, self.points_per_pixel);
                    self.egui_input.screen_rect = Some(screen_rect);
                    if let Some(vp) = self.egui_input.viewports.get_mut(&self.viewport_id) {
                        vp.native_pixels_per_point = Some(self.pixels_per_point);
                        vp.inner_rect = Some(screen_rect);
                    }
                    #[cfg(target_os = "linux")]
                    {
                        self.backend.presenter.last_requested_host_size =
                            Some((self.physical_size.width, self.physical_size.height));
                        self.backend.presenter.initial_blit_frames = 2;
                    }
                    self.dirty_input_pending = true;
                    self.force_full_present = true;
                }
                WindowEvent::Focused => {
                    self.egui_input
                        .events
                        .push(egui::Event::WindowFocused(true));
                    if let Some(vp) = self.egui_input.viewports.get_mut(&self.viewport_id) {
                        vp.focused = Some(true);
                    }
                    self.dirty_input_pending = true;
                    self.force_full_present = true;
                }
                WindowEvent::Unfocused => {
                    self.egui_input
                        .events
                        .push(egui::Event::WindowFocused(false));
                    if let Some(vp) = self.egui_input.viewports.get_mut(&self.viewport_id) {
                        vp.focused = Some(false);
                    }
                }
                WindowEvent::WillClose => {
                    self.cleanup_on_close(window);
                }
            },
        }
        EventStatus::Captured
    }
}

#[cfg(target_os = "linux")]
fn init_backend(window: &Window<'_>, parent_xid: u32) -> (RenderBackend, Option<usize>) {
    (
        RenderBackend {
            renderer: SoftRenderer::new(),
            presenter: X11SoftPresenter::new(window, parent_xid),
        },
        Some(4096),
    )
}

#[cfg(not(target_os = "linux"))]
fn init_backend(window: &Window<'_>, _parent_xid: u32) -> (RenderBackend, Option<usize>) {
    let Some(gl_ctx) = window.gl_context() else {
        return (
            RenderBackend {
                glow_context: None,
                painter: None,
            },
            None,
        );
    };
    unsafe {
        gl_ctx.make_current();
    }
    #[allow(clippy::arc_with_non_send_sync)]
    let glow_context = Arc::new(unsafe {
        glow::Context::from_loader_function(|symbol| gl_ctx.get_proc_address(symbol))
    });
    let painter = Painter::new(Arc::clone(&glow_context), "", None, true).ok();
    let max_tex = painter.as_ref().map(Painter::max_texture_side);
    unsafe {
        gl_ctx.make_not_current();
    }
    (
        RenderBackend {
            glow_context: Some(glow_context),
            painter,
        },
        max_tex,
    )
}

fn calculate_screen_rect(physical_size: PhySize, points_per_pixel: f32) -> Rect {
    let logical_w = physical_size.width as f32 * points_per_pixel;
    let logical_h = physical_size.height as f32 * points_per_pixel;
    Rect::from_min_size(Pos2::ZERO, vec2(logical_w, logical_h))
}

fn translate_mouse_button(button: MouseButton) -> Option<egui::PointerButton> {
    match button {
        MouseButton::Left => Some(egui::PointerButton::Primary),
        MouseButton::Right => Some(egui::PointerButton::Secondary),
        MouseButton::Middle => Some(egui::PointerButton::Middle),
        _ => None,
    }
}

fn translate_virtual_key(key: &Key) -> Option<egui::Key> {
    use egui::Key as EKey;

    Some(match key {
        Key::ArrowDown => EKey::ArrowDown,
        Key::ArrowLeft => EKey::ArrowLeft,
        Key::ArrowRight => EKey::ArrowRight,
        Key::ArrowUp => EKey::ArrowUp,
        Key::Escape => EKey::Escape,
        Key::Tab => EKey::Tab,
        Key::Backspace => EKey::Backspace,
        Key::Enter => EKey::Enter,
        Key::Insert => EKey::Insert,
        Key::Delete => EKey::Delete,
        Key::Home => EKey::Home,
        Key::End => EKey::End,
        Key::PageUp => EKey::PageUp,
        Key::PageDown => EKey::PageDown,
        Key::Character(s) => match s.chars().next()? {
            ' ' => EKey::Space,
            '0' => EKey::Num0,
            '1' => EKey::Num1,
            '2' => EKey::Num2,
            '3' => EKey::Num3,
            '4' => EKey::Num4,
            '5' => EKey::Num5,
            '6' => EKey::Num6,
            '7' => EKey::Num7,
            '8' => EKey::Num8,
            '9' => EKey::Num9,
            'a' | 'A' => EKey::A,
            'b' | 'B' => EKey::B,
            'c' | 'C' => EKey::C,
            'd' | 'D' => EKey::D,
            'e' | 'E' => EKey::E,
            'f' | 'F' => EKey::F,
            'g' | 'G' => EKey::G,
            'h' | 'H' => EKey::H,
            'i' | 'I' => EKey::I,
            'j' | 'J' => EKey::J,
            'k' | 'K' => EKey::K,
            'l' | 'L' => EKey::L,
            'm' | 'M' => EKey::M,
            'n' | 'N' => EKey::N,
            'o' | 'O' => EKey::O,
            'p' | 'P' => EKey::P,
            'q' | 'Q' => EKey::Q,
            'r' | 'R' => EKey::R,
            's' | 'S' => EKey::S,
            't' | 'T' => EKey::T,
            'u' | 'U' => EKey::U,
            'v' | 'V' => EKey::V,
            'w' | 'W' => EKey::W,
            'x' | 'X' => EKey::X,
            'y' | 'Y' => EKey::Y,
            'z' | 'Z' => EKey::Z,
            _ => return None,
        },
        _ => return None,
    })
}

fn translate_cursor_icon(cursor: egui::CursorIcon) -> baseview::MouseCursor {
    use baseview::MouseCursor as MC;
    use egui::CursorIcon as CI;

    match cursor {
        CI::Default => MC::Default,
        CI::None => MC::Hidden,
        CI::ContextMenu | CI::PointingHand | CI::Grab => MC::Hand,
        CI::Help => MC::Help,
        CI::Progress => MC::PtrWorking,
        CI::Wait => MC::Working,
        CI::Cell => MC::Cell,
        CI::Crosshair => MC::Crosshair,
        CI::Text => MC::Text,
        CI::VerticalText => MC::VerticalText,
        CI::Alias => MC::Alias,
        CI::Copy => MC::Copy,
        CI::Move => MC::Move,
        CI::NoDrop | CI::NotAllowed => MC::NotAllowed,
        CI::Grabbing => MC::HandGrabbing,
        CI::AllScroll => MC::AllScroll,
        CI::ResizeHorizontal => MC::EwResize,
        CI::ResizeNeSw => MC::NeswResize,
        CI::ResizeNwSe => MC::NwseResize,
        CI::ResizeVertical => MC::NsResize,
        CI::ResizeEast => MC::EResize,
        CI::ResizeSouthEast => MC::SeResize,
        CI::ResizeSouth => MC::SResize,
        CI::ResizeSouthWest => MC::SwResize,
        CI::ResizeWest => MC::WResize,
        CI::ResizeNorthWest => MC::NwResize,
        CI::ResizeNorth => MC::NResize,
        CI::ResizeNorthEast => MC::NeResize,
        CI::ResizeColumn => MC::ColResize,
        CI::ResizeRow => MC::RowResize,
        CI::ZoomIn => MC::ZoomIn,
        CI::ZoomOut => MC::ZoomOut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_gate_blocks_all_swaps_while_unmapped_and_forces_redraw_on_remap() {
        let mut gate = VisibilityRenderGate::new();

        // Hidden before first expose -> never renders even when repaint requested.
        assert!(!gate.should_render(false, true));
        assert!(!gate.should_render(false, false));

        // First expose forces an immediate frame even if repaint_due was false.
        assert!(gate.should_render(true, false));
        // Steady viewable state follows repaint_due.
        assert!(!gate.should_render(true, false));
        assert!(gate.should_render(true, true));

        // Closing in Carla unmaps parent -> gate immediately blocks all presents.
        assert!(!gate.should_render(false, true));
        assert!(!gate.should_render(false, true));

        // Reopening in Carla remaps parent -> forces immediate redraw even with repaint_due=false.
        assert!(gate.should_render(true, false));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_disables_glx_to_avoid_nvidia_xwayland_syncobj_deadlock() {
        assert!(open_options_gl_config().is_none());
    }

    #[test]
    fn resolve_target_host_size_prefers_container_and_clamps_bounds() {
        assert_eq!(resolve_target_host_size((1, 1), None), None);
        assert_eq!(resolve_target_host_size((1, 1), Some((1, 1))), None);
        assert_eq!(
            resolve_target_host_size((860, 635), Some((1280, 800))),
            Some((1280, 800))
        );
        assert_eq!(
            resolve_target_host_size((120, 120), Some((100, 100))),
            Some((MIN_HOST_DIM, MIN_HOST_DIM))
        );
        assert_eq!(
            resolve_target_host_size((5000, 3000), None),
            Some((MAX_HOST_DIM, 3000))
        );
    }

    #[test]
    fn single_monitor_clamp_keeps_straddling_popup_on_one_monitor() {
        let monitors = [
            MonitorRect {
                x: 0,
                y: 1440,
                width: 3440,
                height: 1440,
                primary: true,
            },
            MonitorRect {
                x: 484,
                y: 0,
                width: 2560,
                height: 1440,
                primary: false,
            },
        ];

        // Single monitor -> no change.
        assert_eq!(
            compute_single_monitor_clamp(
                RectI32 {
                    x: 1290,
                    y: 1122,
                    width: 860,
                    height: 635,
                },
                &monitors[..1],
            ),
            None
        );

        // Already completely inside primary monitor -> no change.
        assert_eq!(
            compute_single_monitor_clamp(
                RectI32 {
                    x: 200,
                    y: 1600,
                    width: 860,
                    height: 635,
                },
                &monitors,
            ),
            None
        );

        // Centered across stacked monitor seam at y=1440 -> clamped cleanly onto DP-2.
        let clamped = compute_single_monitor_clamp(
            RectI32 {
                x: 1290,
                y: 1122,
                width: 860,
                height: 635,
            },
            &monitors,
        )
        .expect("straddling popup should clamp onto a single monitor");
        assert!(clamped.1 >= 0);
        assert!(clamped.1 + 635 <= 1440);
    }
}
