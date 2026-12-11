#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nam_plugin::gl_editor::create_visibility_gated_editor_with_counter;
use nih_plug::prelude::{GuiContext, ParamPtr, ParentWindowHandle, PluginApi};
use nih_plug::wrapper::state::PluginState;
use nih_plug_egui::EguiState;
use nih_plug_egui::egui::{self, Color32, RichText};
use x11rb::connection::Connection as _;
use x11rb::protocol::xproto::{
    ConfigureWindowAux, ConnectionExt as _, CreateWindowAux, ImageFormat, WindowClass,
};

struct DummyGuiContext;

impl GuiContext for DummyGuiContext {
    fn plugin_api(&self) -> PluginApi {
        PluginApi::Vst3
    }

    fn request_resize(&self) -> bool {
        false
    }

    unsafe fn raw_begin_set_parameter(&self, _param: ParamPtr) {}

    unsafe fn raw_set_parameter_normalized(&self, _param: ParamPtr, _normalized: f32) {}

    unsafe fn raw_end_set_parameter(&self, _param: ParamPtr) {}

    fn get_state(&self) -> PluginState {
        PluginState {
            version: String::new(),
            params: BTreeMap::new(),
            fields: BTreeMap::new(),
        }
    }

    fn set_state(&self, _state: PluginState) {}
}

#[test]
#[ignore = "requires live X11/XWayland display"]
fn unmapping_and_remapping_parent_resumes_rendering_across_three_cycles() {
    let (conn, screen_num) = x11rb::rust_connection::RustConnection::connect(None)
        .expect("connect to live X11/XWayland display");
    let screen = &conn.setup().roots[screen_num];
    let parent_xid = conn.generate_id().expect("allocate X11 window id");

    conn.create_window(
        screen.root_depth,
        parent_xid,
        screen.root,
        0,
        0,
        200,
        120,
        0,
        WindowClass::INPUT_OUTPUT,
        screen.root_visual,
        &CreateWindowAux::new().background_pixel(screen.black_pixel),
    )
    .expect("create parent X11 window");
    conn.map_window(parent_xid).expect("map parent window");
    conn.flush().expect("flush map");
    let _ = conn.get_input_focus().expect("sync x11").reply();

    let rendered_frames = Arc::new(AtomicU64::new(0));
    let editor = create_visibility_gated_editor_with_counter(
        EguiState::from_size(200, 120),
        (),
        |_, _| {},
        |ctx, _, _| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.label(RichText::new("X11 Reopen Check"));
            });
        },
        Arc::clone(&rendered_frames),
    );

    let handle = editor.spawn(
        ParentWindowHandle::X11Window(parent_xid),
        Arc::new(DummyGuiContext),
    );

    let mut baseline = 0_u64;
    for cycle in 0..3 {
        let map_deadline = Instant::now() + Duration::from_secs(3);
        while rendered_frames.load(Ordering::Acquire) < baseline + 3 {
            assert!(
                Instant::now() < map_deadline,
                "cycle {cycle}: timed out waiting for visible rendering (frames={})",
                rendered_frames.load(Ordering::Acquire)
            );
            std::thread::sleep(Duration::from_millis(15));
        }

        // Simulate Carla closing/hiding the VST3 window via XUnmapWindow without removing IPlugView.
        conn.unmap_window(parent_xid).expect("unmap parent window");
        conn.flush().expect("flush unmap");
        let _ = conn.get_input_focus().expect("sync unmap").reply();

        // Allow any already-in-flight frame to finish, then confirm zero swaps occur while hidden.
        std::thread::sleep(Duration::from_millis(150));
        let frozen_a = rendered_frames.load(Ordering::Acquire);
        std::thread::sleep(Duration::from_millis(250));
        let frozen_b = rendered_frames.load(Ordering::Acquire);
        assert_eq!(
            frozen_a, frozen_b,
            "cycle {cycle}: GL swaps continued while parent window was unmapped ({frozen_a} -> {frozen_b})"
        );

        // Simulate Carla reopening the VST3 window via XMapRaised.
        conn.map_window(parent_xid).expect("remap parent window");
        conn.flush().expect("flush remap");
        let _ = conn.get_input_focus().expect("sync remap").reply();

        baseline = frozen_b;
    }

    // Verify rendering resumes cleanly after the 3rd reopen too.
    let final_deadline = Instant::now() + Duration::from_secs(3);
    while rendered_frames.load(Ordering::Acquire) < baseline + 3 {
        assert!(
            Instant::now() < final_deadline,
            "final reopen timed out (frames={})",
            rendered_frames.load(Ordering::Acquire)
        );
        std::thread::sleep(Duration::from_millis(15));
    }

    drop(handle);
    std::thread::sleep(Duration::from_millis(50));
    conn.destroy_window(parent_xid)
        .expect("destroy parent window");
    conn.flush().expect("flush destroy");
}

#[test]
#[ignore = "requires live X11/XWayland display"]
fn destroy_and_respawn_editor_renders_non_black_across_three_sessions() {
    let (conn, screen_num) = x11rb::rust_connection::RustConnection::connect(None)
        .expect("connect to live X11/XWayland display");
    let screen = &conn.setup().roots[screen_num];
    let root_xid = screen.root;
    let root_depth = screen.root_depth;
    let root_visual = screen.root_visual;
    let black_pixel = screen.black_pixel;

    let rendered_frames = Arc::new(AtomicU64::new(0));
    let editor = create_visibility_gated_editor_with_counter(
        EguiState::from_size(860, 635),
        (),
        |_, _| {},
        |ctx, _, _| {
            egui::CentralPanel::default()
                .frame(egui::Frame::default().fill(Color32::from_rgb(40, 120, 200)))
                .show(ctx, |ui| {
                    ui.label(RichText::new("XEmbed Respawn Check").color(Color32::WHITE));
                });
        },
        Arc::clone(&rendered_frames),
    );

    let mut non_black_sessions = 0_u32;
    let mut black_sessions = Vec::new();
    let mut bad_states = Vec::new();

    for session in 0..5 {
        let top_window = conn.generate_id().expect("allocate top window id");
        conn.create_window(
            root_depth,
            top_window,
            root_xid,
            0,
            0,
            860,
            635,
            0,
            WindowClass::INPUT_OUTPUT,
            root_visual,
            &CreateWindowAux::new().background_pixel(black_pixel),
        )
        .expect("create top X11 window");
        conn.map_window(top_window).expect("map top window");

        let host_xid = conn.generate_id().expect("allocate host window id");
        conn.create_window(
            root_depth,
            host_xid,
            root_xid,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            root_visual,
            &CreateWindowAux::new()
                .background_pixel(black_pixel)
                .override_redirect(1),
        )
        .expect("create override_redirect host X11 window");
        conn.reparent_window(host_xid, top_window, 0, 0)
            .expect("reparent host into top");
        conn.configure_window(host_xid, &ConfigureWindowAux::new().width(860).height(635))
            .expect("resize host window");
        conn.map_window(host_xid).expect("map host window");
        conn.flush().expect("flush setup");
        let _ = conn.get_input_focus().expect("sync setup").reply();

        let baseline = rendered_frames.load(Ordering::Acquire);
        let t0 = Instant::now();
        let handle = editor.spawn(
            ParentWindowHandle::X11Window(host_xid),
            Arc::new(DummyGuiContext),
        );

        let deadline = Instant::now() + Duration::from_secs(3);
        while rendered_frames.load(Ordering::Acquire) < baseline + 5 {
            assert!(
                Instant::now() < deadline,
                "session {session}: timed out waiting for rendered_frames >= {} (got {})",
                baseline + 5,
                rendered_frames.load(Ordering::Acquire)
            );
            std::thread::sleep(Duration::from_millis(15));
        }
        let elapsed_ms = t0.elapsed().as_millis();
        let frames_now = rendered_frames.load(Ordering::Acquire);

        let tree = conn
            .query_tree(host_xid)
            .expect("query_tree host")
            .reply()
            .expect("query_tree reply");
        eprintln!(
            "[session {session}] frames={frames_now} (+{} in {elapsed_ms} ms), host_xid=0x{host_xid:x}, children={:?}",
            frames_now - baseline,
            tree.children
        );

        let Some(&child_xid) = tree.children.first() else {
            bad_states.push(format!("session {session}: host has 0 children"));
            drop(handle);
            let _ = conn.destroy_window(host_xid);
            let _ = conn.destroy_window(top_window);
            let _ = conn.flush();
            let _ = conn.get_input_focus().map(|c| c.reply());
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };

        let attrs = conn
            .get_window_attributes(child_xid)
            .ok()
            .and_then(|c| c.reply().ok());
        let geom = conn
            .get_geometry(child_xid)
            .ok()
            .and_then(|c| c.reply().ok());
        eprintln!(
            "[session {session}] child_xid=0x{child_xid:x}, map_state={:?}, geom={:?}",
            attrs.as_ref().map(|a| a.map_state),
            geom.as_ref().map(|g| (g.width, g.height, g.depth))
        );
        if let Some(a) = &attrs
            && format!("{:?}", a.map_state) != "VIEWABLE"
        {
            bad_states.push(format!("session {session}: map_state={:?}", a.map_state));
        }
        if let Some(g) = &geom
            && (g.width <= 1 || g.height <= 1)
        {
            bad_states.push(format!("session {session}: geom={}x{}", g.width, g.height));
        }

        match conn
            .get_image(ImageFormat::Z_PIXMAP, child_xid, 100, 100, 16, 16, !0)
            .map(|c| c.reply())
        {
            Ok(Ok(img)) => {
                let matching_bgra = img
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| {
                        px[0].abs_diff(200) <= 2
                            && px[1].abs_diff(120) <= 2
                            && px[2].abs_diff(40) <= 2
                    })
                    .count();
                let first_px = img.data.get(0..12).unwrap_or(&[]);
                eprintln!(
                    "[session {session}] get_image len={}, matching_bgra_pixels={matching_bgra}/256, first_bytes={first_px:02x?}",
                    img.data.len()
                );
                if matching_bgra == 256 {
                    non_black_sessions += 1;
                } else {
                    black_sessions.push((session, matching_bgra, first_px.to_vec()));
                }
            }
            Ok(Err(err)) => {
                eprintln!("[session {session}] get_image X11 error: {err:?}");
                bad_states.push(format!("session {session}: get_image reply error: {err:?}"));
            }
            Err(err) => {
                eprintln!("[session {session}] get_image connection error: {err:?}");
                bad_states.push(format!("session {session}: get_image conn error: {err:?}"));
            }
        }

        // Exact JUCE ~VST3PluginWindow() -> XEmbedComponent::removeClient() teardown sequence:
        // unmap_window(child) + reparent_window(child, root, 0, 0) + sync, then view->removed(), then synchronous destroy_window(host & top).
        let _ = conn.unmap_window(child_xid);
        let _ = conn.reparent_window(child_xid, root_xid, 0, 0);
        let _ = conn.flush();
        let _ = conn.get_input_focus().map(|c| c.reply());

        drop(handle);

        let _ = conn.destroy_window(host_xid);
        let _ = conn.destroy_window(top_window);
        let _ = conn.flush();
        let _ = conn.get_input_focus().map(|c| c.reply());

        std::thread::sleep(Duration::from_millis(100));
    }

    assert!(bad_states.is_empty(), "bad window state(s): {bad_states:?}");
    assert_eq!(
        non_black_sessions, 5,
        "expected all 5 sessions to render BGRA [200, 120, 40], mismatched={black_sessions:?}"
    );
}
