//! Visibility-gated OpenGL `egui` editor backed by `baseview` + `egui_glow`.
//!
//! Workaround for Carla / XWayland + NVIDIA explicit-sync hangs:
//! - Sets `vsync: false` on `baseview::gl::GlConfig` because `baseview`'s X11 event loop
//!   already paces frames with a 15 ms timer.
//! - Queries X11 `MapState::VIEWABLE` via pure-Rust `x11rb` before rendering or calling
//!   `glXSwapBuffers`, skipping all OpenGL calls while the host has unmapped/hidden the window
//!   via `XUnmapWindow` without tearing down `IPlugView`.
//! - Forces a redraw on hidden -> viewable transitions and destroys the GL painter cleanly
//!   while the context is current on `WindowEvent::WillClose`.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use baseview::gl::GlConfig;
use baseview::{
    Event, EventStatus, MouseButton, MouseEvent, PhySize, ScrollDelta, Size, Window, WindowEvent,
    WindowHandle, WindowHandler, WindowOpenOptions, WindowScalePolicy,
};
use crossbeam::atomic::AtomicCell;
use egui_glow::Painter;
use egui_glow::glow::{self, HasContext as _};
use keyboard_types::{Code, Key, KeyState, Modifiers};
use nih_plug::prelude::{Editor, GuiContext, ParamSetter, ParentWindowHandle};
use nih_plug_egui::EguiState;
use nih_plug_egui::egui::{self, Color32, Context, FullOutput, Pos2, Rect, Rgba, pos2, vec2};
use parking_lot::RwLock;
use raw_window_handle::{HasRawWindowHandle, RawWindowHandle};

/// Tracks X11 visibility transitions so hidden windows skip all GL swaps and
/// hidden -> viewable transitions always force at least one immediate frame.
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

/// Returns the OpenGL context config used by the plugin editor (`vsync: false`
/// so `baseview`'s 15 ms timer never blocks `glXSwapBuffers` on DRI3/XWayland).
#[must_use]
pub fn editor_gl_config() -> GlConfig {
    GlConfig {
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
    }
}

/// Creates a visibility-gated OpenGL `egui` editor for `nih-plug`.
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

/// Variant exposing the rendered frame counter for live X11 hide/reopen tests.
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
        let scaling_factor = self.scaling_factor.load();
        let scale_policy = scaling_factor.map_or(WindowScalePolicy::SystemScaleFactor, |factor| {
            WindowScalePolicy::ScaleFactor(f64::from(factor))
        });

        let open_options = WindowOpenOptions {
            title: String::from("NAM-RS"),
            size: Size::new(f64::from(unscaled_width), f64::from(unscaled_height)),
            scale: scale_policy,
            gl_config: Some(editor_gl_config()),
        };

        let window = Window::open_parented(
            &ParentWindowHandleAdapter(parent),
            open_options,
            move |window| {
                GlEguiWindow::new(
                    window,
                    scale_policy,
                    f64::from(unscaled_width),
                    f64::from(unscaled_height),
                    state,
                    build,
                    update,
                    context,
                    rendered_frames,
                )
            },
        );

        self.is_open.store(true, Ordering::Release);
        Box::new(GlEditorHandle {
            is_open: Arc::clone(&self.is_open),
            window,
        })
    }

    fn size(&self) -> (u32, u32) {
        self.egui_state.size()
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
    window: WindowHandle,
}

unsafe impl Send for GlEditorHandle {}

impl Drop for GlEditorHandle {
    fn drop(&mut self) {
        self.is_open.store(false, Ordering::Release);
        self.window.close();
    }
}

#[cfg(target_os = "linux")]
struct X11VisibilityProbe {
    conn: Option<x11rb::rust_connection::RustConnection>,
    child_xid: u32,
}

#[cfg(target_os = "linux")]
impl X11VisibilityProbe {
    fn new(window: &Window<'_>) -> Self {
        let child_xid = match window.raw_window_handle() {
            RawWindowHandle::Xlib(handle) => u32::try_from(handle.window).unwrap_or(0),
            RawWindowHandle::Xcb(handle) => handle.window,
            _ => 0,
        };
        let conn = x11rb::rust_connection::RustConnection::connect(None)
            .ok()
            .map(|(conn, _screen)| conn);
        Self { conn, child_xid }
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
        true
    }

    fn drawable_exists(&self) -> bool {
        use x11rb::protocol::xproto::ConnectionExt as _;

        if let Some(conn) = &self.conn
            && self.child_xid != 0
        {
            return match conn.get_window_attributes(self.child_xid) {
                Ok(cookie) => cookie.reply().is_ok(),
                Err(_) => false,
            };
        }
        true
    }
}

#[cfg(not(target_os = "linux"))]
struct X11VisibilityProbe;

#[cfg(not(target_os = "linux"))]
impl X11VisibilityProbe {
    fn new(_window: &Window<'_>) -> Self {
        Self
    }

    const fn is_viewable(&self) -> bool {
        true
    }

    const fn drawable_exists(&self) -> bool {
        true
    }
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

    glow_context: Option<Arc<glow::Context>>,
    painter: Option<Painter>,
    visibility: X11VisibilityProbe,
    render_gate: VisibilityRenderGate,
    rendered_frames: Arc<AtomicU64>,

    physical_size: PhySize,
    scale_policy: WindowScalePolicy,
    pixels_per_point: f32,
    points_per_pixel: f32,
    bg_color: Rgba,
}

impl<T> GlEguiWindow<T>
where
    T: 'static + Send + Sync,
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        window: &mut Window<'_>,
        scale_policy: WindowScalePolicy,
        logical_width: f64,
        logical_height: f64,
        user_state: Arc<RwLock<T>>,
        build: BuildFn<T>,
        update: UpdateFn<T>,
        gui_context: Arc<dyn GuiContext>,
        rendered_frames: Arc<AtomicU64>,
    ) -> Self {
        let visibility = X11VisibilityProbe::new(window);
        let (glow_context, painter) = init_gl_painter(window);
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
            max_texture_side: painter.as_ref().map(Painter::max_texture_side),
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
            glow_context,
            painter,
            visibility,
            render_gate: VisibilityRenderGate::new(),
            rendered_frames,
            physical_size,
            scale_policy,
            pixels_per_point,
            points_per_pixel,
            bg_color: Rgba::from(Color32::from_rgb(17, 20, 26)),
        }
    }

    fn update_modifiers(&mut self, modifiers: &Modifiers) {
        self.egui_input.modifiers.alt = !(*modifiers & Modifiers::ALT).is_empty();
        self.egui_input.modifiers.shift = !(*modifiers & Modifiers::SHIFT).is_empty();
        self.egui_input.modifiers.command = !(*modifiers & Modifiers::CONTROL).is_empty();
    }

    fn render_frame(&mut self, window: &Window<'_>, full_output: &mut FullOutput) {
        let (Some(glow), Some(painter), Some(gl_ctx)) = (
            self.glow_context.as_ref(),
            self.painter.as_mut(),
            window.gl_context(),
        ) else {
            return;
        };

        let shapes = std::mem::take(&mut full_output.shapes);
        let textures_delta = &mut full_output.textures_delta;

        unsafe {
            gl_ctx.make_current();
            glow.clear_color(
                self.bg_color.r(),
                self.bg_color.g(),
                self.bg_color.b(),
                self.bg_color.a(),
            );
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
}

impl<T> WindowHandler for GlEguiWindow<T>
where
    T: 'static + Send + Sync,
{
    fn on_frame(&mut self, window: &mut Window) {
        let viewable = self.visibility.is_viewable()
            && self.physical_size.width > 0
            && self.physical_size.height > 0;
        let was_viewable = self.render_gate.was_viewable;

        if !self.render_gate.should_render(viewable, true) {
            return;
        }
        if !was_viewable {
            self.egui_ctx.request_repaint();
        }

        self.egui_input.time = Some(self.start_time.elapsed().as_secs_f64());
        self.egui_input.screen_rect = Some(calculate_screen_rect(
            self.physical_size,
            self.points_per_pixel,
        ));

        self.egui_ctx.begin_pass(self.egui_input.take());
        self.egui_ctx.request_repaint();
        let setter = ParamSetter::new(self.gui_context.as_ref());
        (self.update)(&self.egui_ctx, &setter, &mut self.user_state.write());

        let mut full_output = self.egui_ctx.end_pass();
        self.render_frame(window, &mut full_output);

        let cursor_icon = translate_cursor_icon(full_output.platform_output.cursor_icon);
        if self.current_cursor_icon != cursor_icon {
            self.current_cursor_icon = cursor_icon;
            #[cfg(not(target_os = "macos"))]
            window.set_mouse_cursor(cursor_icon);
        }
    }

    fn on_event(&mut self, window: &mut Window, event: Event) -> EventStatus {
        match &event {
            Event::Mouse(mouse) => match mouse {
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
                        ScrollDelta::Lines { x, y } => (egui::MouseWheelUnit::Line, vec2(*x, *y)),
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
            },
            Event::Keyboard(key_event) => {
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
                }
                WindowEvent::Focused => {
                    self.egui_input
                        .events
                        .push(egui::Event::WindowFocused(true));
                    if let Some(vp) = self.egui_input.viewports.get_mut(&self.viewport_id) {
                        vp.focused = Some(true);
                    }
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
                    if let (Some(mut painter), Some(gl_ctx)) =
                        (self.painter.take(), window.gl_context())
                        && self.visibility.drawable_exists()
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
            },
        }
        EventStatus::Captured
    }
}

fn init_gl_painter(window: &Window<'_>) -> (Option<Arc<glow::Context>>, Option<Painter>) {
    let Some(gl_ctx) = window.gl_context() else {
        return (None, None);
    };
    unsafe {
        gl_ctx.make_current();
    }
    #[allow(clippy::arc_with_non_send_sync)]
    let glow_context = Arc::new(unsafe {
        glow::Context::from_loader_function(|symbol| gl_ctx.get_proc_address(symbol))
    });
    let painter = Painter::new(Arc::clone(&glow_context), "", None, true).ok();
    unsafe {
        gl_ctx.make_not_current();
    }
    (Some(glow_context), painter)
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

        // Closing in Carla unmaps parent -> gate immediately blocks all GL swaps.
        assert!(!gate.should_render(false, true));
        assert!(!gate.should_render(false, true));

        // Reopening in Carla remaps parent -> forces immediate redraw even with repaint_due=false.
        assert!(gate.should_render(true, false));
    }

    #[test]
    fn gl_config_disables_vsync_for_timer_paced_baseview() {
        let cfg = editor_gl_config();
        assert!(!cfg.vsync);
        assert!(cfg.double_buffer);
        assert_eq!(cfg.version, (3, 2));
    }
}
