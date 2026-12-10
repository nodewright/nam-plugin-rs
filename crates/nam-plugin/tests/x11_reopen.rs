#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nam_plugin::gl_editor::create_visibility_gated_editor_with_counter;
use nih_plug::prelude::{GuiContext, ParamPtr, ParentWindowHandle, PluginApi};
use nih_plug::wrapper::state::PluginState;
use nih_plug_egui::EguiState;
use nih_plug_egui::egui::{self, RichText};
use x11rb::connection::Connection as _;
use x11rb::protocol::xproto::{ConnectionExt as _, CreateWindowAux, WindowClass};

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
