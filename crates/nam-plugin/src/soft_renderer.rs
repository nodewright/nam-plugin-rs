//! Pure-Rust 2D software rasterizer for `egui` primitives.
//!
//! Used on Linux X11/XWayland so `NAM-RS` renders without any OpenGL/GLX
//! context, avoiding NVIDIA DRI3 explicit-sync deadlocks when hosts destroy and
//! respawn embedded editor windows.

use std::collections::HashMap;

use nih_plug_egui::egui::{
    self, ClippedPrimitive, Color32, ImageData, TextureId,
    epaint::{ImageDelta, Mesh, Primitive},
};

#[derive(Debug, Clone)]
struct SoftTexture {
    width: usize,
    height: usize,
    /// Premultiplied sRGBA pixels (`[r, g, b, a]`).
    pixels: Vec<Color32>,
}

impl SoftTexture {
    fn from_image_data(image: &ImageData) -> Self {
        let [width, height] = image.size();
        let expected = width.saturating_mul(height);
        let mut pixels = match image {
            ImageData::Color(color_img) => color_img.pixels.clone(),
            ImageData::Font(font_img) => font_img.srgba_pixels(None).collect(),
        };
        if pixels.len() != expected {
            pixels.resize(expected, Color32::TRANSPARENT);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn patch(&mut self, pos: [usize; 2], patch: &Self) {
        if patch.width == 0 || patch.height == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let dst_x0 = pos[0];
        let dst_y0 = pos[1];
        if dst_x0 >= self.width || dst_y0 >= self.height {
            return;
        }
        let copy_w = patch.width.min(self.width.saturating_sub(dst_x0));
        let copy_h = patch.height.min(self.height.saturating_sub(dst_y0));
        for row in 0..copy_h {
            let src_start = row * patch.width;
            let dst_start = (dst_y0 + row) * self.width + dst_x0;
            self.pixels[dst_start..dst_start + copy_w]
                .copy_from_slice(&patch.pixels[src_start..src_start + copy_w]);
        }
    }

    #[inline]
    fn texel(&self, x: usize, y: usize) -> [u8; 4] {
        let cx = x.min(self.width.saturating_sub(1));
        let cy = y.min(self.height.saturating_sub(1));
        self.pixels
            .get(cy * self.width + cx)
            .map_or([255, 255, 255, 255], Color32::to_array)
    }

    #[inline]
    fn sample_bilinear(&self, u: f32, v: f32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 || !u.is_finite() || !v.is_finite() {
            return [255, 255, 255, 255];
        }
        let x = u.clamp(0.0, 1.0) * (self.width as f32) - 0.5;
        let y = v.clamp(0.0, 1.0) * (self.height as f32) - 0.5;

        let x0_f = x.floor();
        let y0_f = y.floor();
        let tx = x - x0_f;
        let ty = y - y0_f;

        let x0_i = x0_f as isize;
        let y0_i = y0_f as isize;
        let max_x = self.width.saturating_sub(1) as isize;
        let max_y = self.height.saturating_sub(1) as isize;
        let x0 = x0_i.clamp(0, max_x) as usize;
        let y0 = y0_i.clamp(0, max_y) as usize;
        let x1 = (x0_i + 1).clamp(0, max_x) as usize;
        let y1 = (y0_i + 1).clamp(0, max_y) as usize;

        let c00 = self.texel(x0, y0);
        let c10 = self.texel(x1, y0);
        let c01 = self.texel(x0, y1);
        let c11 = self.texel(x1, y1);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        [
            (f32::from(c00[0]) * w00
                + f32::from(c10[0]) * w10
                + f32::from(c01[0]) * w01
                + f32::from(c11[0]) * w11)
                .round()
                .clamp(0.0, 255.0) as u8,
            (f32::from(c00[1]) * w00
                + f32::from(c10[1]) * w10
                + f32::from(c01[1]) * w01
                + f32::from(c11[1]) * w11)
                .round()
                .clamp(0.0, 255.0) as u8,
            (f32::from(c00[2]) * w00
                + f32::from(c10[2]) * w10
                + f32::from(c01[2]) * w01
                + f32::from(c11[2]) * w11)
                .round()
                .clamp(0.0, 255.0) as u8,
            (f32::from(c00[3]) * w00
                + f32::from(c10[3]) * w10
                + f32::from(c01[3]) * w01
                + f32::from(c11[3]) * w11)
                .round()
                .clamp(0.0, 255.0) as u8,
        ]
    }
}

/// Computes the maximum number of pixel rows (`1..=32`) per X11 `PutImage`
/// chunk so every request stays strictly below `max_request_bytes`.
#[must_use]
pub fn compute_strip_rows(width: u32, max_request_bytes: usize) -> u32 {
    let row_bytes = (width as usize).saturating_mul(4).max(4);
    let budget = max_request_bytes.saturating_sub(64).max(row_bytes);
    (budget / row_bytes).clamp(1, 32) as u32
}

/// CPU `egui` mesh rasterizer producing packed opaque `BGRA` pixels (`width * height * 4`).
#[derive(Debug, Default)]
pub struct SoftRenderer {
    width: u32,
    height: u32,
    bgra: Vec<u8>,
    textures: HashMap<TextureId, SoftTexture>,
}

impl SoftRenderer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_texture(&mut self, id: TextureId, delta: &ImageDelta) {
        let patch = SoftTexture::from_image_data(&delta.image);
        match delta.pos {
            Some(pos) => {
                if let Some(existing) = self.textures.get_mut(&id) {
                    existing.patch(pos, &patch);
                } else {
                    let _ = self.textures.insert(id, patch);
                }
            }
            None => {
                let _ = self.textures.insert(id, patch);
            }
        }
    }

    pub fn free_texture(&mut self, id: TextureId) {
        let _ = self.textures.remove(&id);
    }

    /// Rasterizes `primitives` into an internal `BGRA` framebuffer and returns the slice.
    pub fn render(
        &mut self,
        width: u32,
        height: u32,
        bg: Color32,
        pixels_per_point: f32,
        primitives: &[ClippedPrimitive],
    ) -> &[u8] {
        let w = width as usize;
        let h = height as usize;
        let byte_len = w.saturating_mul(h).saturating_mul(4);
        if self.width != width || self.height != height || self.bgra.len() != byte_len {
            self.width = width;
            self.height = height;
            self.bgra.resize(byte_len, 0);
        }

        let clear_px = [bg.b(), bg.g(), bg.r(), 255];
        for px in self.bgra.as_chunks_mut::<4>().0 {
            *px = clear_px;
        }

        if w == 0 || h == 0 || !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return &self.bgra;
        }

        for clipped in primitives {
            if let Primitive::Mesh(mesh) = &clipped.primitive {
                self.rasterize_mesh(clipped.clip_rect, mesh, pixels_per_point);
            }
        }

        &self.bgra
    }

    fn rasterize_mesh(&mut self, clip_rect: egui::Rect, mesh: &Mesh, pixels_per_point: f32) {
        let w = self.width as usize;
        let h = self.height as usize;

        let clip_x0 = (clip_rect.min.x * pixels_per_point).floor().max(0.0) as isize;
        let clip_y0 = (clip_rect.min.y * pixels_per_point).floor().max(0.0) as isize;
        let clip_x1 = (clip_rect.max.x * pixels_per_point).ceil().min(w as f32) as isize;
        let clip_y1 = (clip_rect.max.y * pixels_per_point).ceil().min(h as f32) as isize;

        if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
            return;
        }

        let texture = self.textures.get(&mesh.texture_id);

        let mut idx = 0_usize;
        while idx + 2 < mesh.indices.len() {
            if idx + 5 < mesh.indices.len()
                && let Some(rect) = try_extract_solid_aa_rect(
                    &mesh.vertices,
                    &mesh.indices[idx..idx + 6],
                    pixels_per_point,
                )
            {
                let tc = texture.map_or([255, 255, 255, 255], |t| {
                    t.sample_bilinear(rect.uv.x, rect.uv.y)
                });
                let sr = mul_gamma_u8(rect.color[0], tc[0]);
                let sg = mul_gamma_u8(rect.color[1], tc[1]);
                let sb = mul_gamma_u8(rect.color[2], tc[2]);
                let sa = mul_gamma_u8(rect.color[3], tc[3]);

                if sa > 0 {
                    let px0 = ((rect.min_x - 0.5).ceil() as isize).max(clip_x0);
                    let px1 = ((rect.max_x - 0.5).ceil() as isize).min(clip_x1);
                    let py0 = ((rect.min_y - 0.5).ceil() as isize).max(clip_y0);
                    let py1 = ((rect.max_y - 0.5).ceil() as isize).min(clip_y1);

                    if px1 > px0 && py1 > py0 {
                        let ux0 = px0 as usize;
                        let ux1 = px1 as usize;
                        if sa == 255 {
                            let fill_px = [sb, sg, sr, 255];
                            for py in py0..py1 {
                                let row_start = ((py as usize) * w + ux0) * 4;
                                let row_end = ((py as usize) * w + ux1) * 4;
                                for px in self.bgra[row_start..row_end].as_chunks_mut::<4>().0 {
                                    *px = fill_px;
                                }
                            }
                        } else {
                            for py in py0..py1 {
                                let row_off = (py as usize) * w;
                                for px in ux0..ux1 {
                                    let off = (row_off + px) * 4;
                                    blend_premul_bgra(&mut self.bgra[off..off + 4], sr, sg, sb, sa);
                                }
                            }
                        }
                    }
                }

                idx += 6;
                continue;
            }

            let i0 = mesh.indices[idx] as usize;
            let i1 = mesh.indices[idx + 1] as usize;
            let i2 = mesh.indices[idx + 2] as usize;
            idx += 3;

            let (Some(v0), Some(mut v1), Some(mut v2)) = (
                mesh.vertices.get(i0),
                mesh.vertices.get(i1),
                mesh.vertices.get(i2),
            ) else {
                continue;
            };

            let x0 = v0.pos.x * pixels_per_point;
            let y0 = v0.pos.y * pixels_per_point;
            let mut x1 = v1.pos.x * pixels_per_point;
            let mut y1 = v1.pos.y * pixels_per_point;
            let mut x2 = v2.pos.x * pixels_per_point;
            let mut y2 = v2.pos.y * pixels_per_point;

            if !(x0.is_finite()
                && y0.is_finite()
                && x1.is_finite()
                && y1.is_finite()
                && x2.is_finite()
                && y2.is_finite())
            {
                continue;
            }

            let mut area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if area.abs() < 1.0e-5 {
                continue;
            }
            if area < 0.0 {
                std::mem::swap(&mut v1, &mut v2);
                std::mem::swap(&mut x1, &mut x2);
                std::mem::swap(&mut y1, &mut y2);
                area = -area;
            }
            let inv_area = 1.0 / area;

            let min_x = (x0.min(x1).min(x2).floor() as isize).max(clip_x0);
            let min_y = (y0.min(y1).min(y2).floor() as isize).max(clip_y0);
            let max_x = (x0.max(x1).max(x2).ceil() as isize).min(clip_x1);
            let max_y = (y0.max(y1).max(y2).ceil() as isize).min(clip_y1);

            if max_x <= min_x || max_y <= min_y {
                continue;
            }

            let tl0 = is_top_left_edge(x1, y1, x2, y2);
            let tl1 = is_top_left_edge(x2, y2, x0, y0);
            let tl2 = is_top_left_edge(x0, y0, x1, y1);

            let same_color = v0.color == v1.color && v1.color == v2.color;
            let same_uv = v0.uv == v1.uv && v1.uv == v2.uv;

            if same_color && same_uv {
                let vc = v0.color.to_array();
                let tc = texture.map_or([255, 255, 255, 255], |t| {
                    t.sample_bilinear(v0.uv.x, v0.uv.y)
                });
                let sr = mul_gamma_u8(vc[0], tc[0]);
                let sg = mul_gamma_u8(vc[1], tc[1]);
                let sb = mul_gamma_u8(vc[2], tc[2]);
                let sa = mul_gamma_u8(vc[3], tc[3]);
                if sa == 0 {
                    continue;
                }

                for py in min_y..max_y {
                    let cy = py as f32 + 0.5;
                    let row_off = (py as usize) * w;
                    for px in min_x..max_x {
                        let cx = px as f32 + 0.5;
                        let e0 = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1);
                        let e1 = (x0 - x2) * (cy - y2) - (y0 - y2) * (cx - x2);
                        let e2 = (x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0);
                        if edge_inside(e0, tl0) && edge_inside(e1, tl1) && edge_inside(e2, tl2) {
                            let off = (row_off + px as usize) * 4;
                            blend_premul_bgra(&mut self.bgra[off..off + 4], sr, sg, sb, sa);
                        }
                    }
                }
                continue;
            }

            let c0 = v0.color.to_array();
            let c1 = v1.color.to_array();
            let c2 = v2.color.to_array();

            for py in min_y..max_y {
                let cy = py as f32 + 0.5;
                let row_off = (py as usize) * w;
                for px in min_x..max_x {
                    let cx = px as f32 + 0.5;
                    let e0 = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1);
                    let e1 = (x0 - x2) * (cy - y2) - (y0 - y2) * (cx - x2);
                    let e2 = (x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0);
                    if !(edge_inside(e0, tl0) && edge_inside(e1, tl1) && edge_inside(e2, tl2)) {
                        continue;
                    }

                    let b0 = (e0 * inv_area).max(0.0);
                    let b1 = (e1 * inv_area).max(0.0);
                    let b2 = (e2 * inv_area).max(0.0);
                    let bsum = (b0 + b1 + b2).max(1.0e-6);
                    let ib0 = b0 / bsum;
                    let ib1 = b1 / bsum;
                    let ib2 = b2 / bsum;

                    let vr = interp_u8(c0[0], c1[0], c2[0], ib0, ib1, ib2);
                    let vg = interp_u8(c0[1], c1[1], c2[1], ib0, ib1, ib2);
                    let vb = interp_u8(c0[2], c1[2], c2[2], ib0, ib1, ib2);
                    let va = interp_u8(c0[3], c1[3], c2[3], ib0, ib1, ib2);

                    let (sr, sg, sb, sa) = if let Some(tex) = texture {
                        let u = v0.uv.x * ib0 + v1.uv.x * ib1 + v2.uv.x * ib2;
                        let v = v0.uv.y * ib0 + v1.uv.y * ib1 + v2.uv.y * ib2;
                        let tc = tex.sample_bilinear(u, v);
                        (
                            mul_gamma_u8(vr, tc[0]),
                            mul_gamma_u8(vg, tc[1]),
                            mul_gamma_u8(vb, tc[2]),
                            mul_gamma_u8(va, tc[3]),
                        )
                    } else {
                        (vr, vg, vb, va)
                    };

                    if sa > 0 {
                        let off = (row_off + px as usize) * 4;
                        blend_premul_bgra(&mut self.bgra[off..off + 4], sr, sg, sb, sa);
                    }
                }
            }
        }
    }
}

struct SolidAaRect {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    color: [u8; 4],
    uv: egui::Pos2,
}

fn try_extract_solid_aa_rect(
    vertices: &[egui::epaint::Vertex],
    indices: &[u32],
    pixels_per_point: f32,
) -> Option<SolidAaRect> {
    if indices.len() < 6 {
        return None;
    }

    let first = vertices.get(indices[0] as usize)?;
    let color = first.color;
    let uv = first.uv;
    if !uv.x.is_finite() || !uv.y.is_finite() {
        return None;
    }

    let mut pts = [(0.0_f32, 0.0_f32); 6];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for (slot, &vi) in pts.iter_mut().zip(&indices[..6]) {
        let v = vertices.get(vi as usize)?;
        if v.color != color || v.uv != uv {
            return None;
        }
        let sx = v.pos.x * pixels_per_point;
        let sy = v.pos.y * pixels_per_point;
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        *slot = (sx, sy);
        min_x = min_x.min(sx);
        min_y = min_y.min(sy);
        max_x = max_x.max(sx);
        max_y = max_y.max(sy);
    }

    let bbox_w = max_x - min_x;
    let bbox_h = max_y - min_y;
    let bbox_area = bbox_w * bbox_h;
    if !bbox_area.is_finite() || bbox_area <= 1.0e-3 || bbox_w <= 1.0e-3 || bbox_h <= 1.0e-3 {
        return None;
    }

    let mut masks = [0_u8; 2];
    for (tri_idx, chunk) in pts.as_chunks::<3>().0.iter().enumerate() {
        let mut mask = 0_u8;
        for &(x, y) in chunk {
            let near_left = (x - min_x).abs() <= 1.0e-3;
            let near_right = (x - max_x).abs() <= 1.0e-3;
            let near_top = (y - min_y).abs() <= 1.0e-3;
            let near_bottom = (y - max_y).abs() <= 1.0e-3;
            let bit = match (near_left, near_right, near_top, near_bottom) {
                (true, false, true, false) => 0b0001,
                (false, true, true, false) => 0b0010,
                (false, true, false, true) => 0b0100,
                (true, false, false, true) => 0b1000,
                _ => return None,
            };
            mask |= bit;
        }
        if mask.count_ones() != 3 {
            return None;
        }
        masks[tri_idx] = mask;
    }

    if (masks[0] | masks[1]) != 0b1111 {
        return None;
    }
    let shared = masks[0] & masks[1];
    if shared != 0b0101 && shared != 0b1010 {
        return None;
    }

    let area0 = ((pts[1].0 - pts[0].0) * (pts[2].1 - pts[0].1)
        - (pts[1].1 - pts[0].1) * (pts[2].0 - pts[0].0))
        .abs();
    let area1 = ((pts[4].0 - pts[3].0) * (pts[5].1 - pts[3].1)
        - (pts[4].1 - pts[3].1) * (pts[5].0 - pts[3].0))
        .abs();
    if ((area0 + area1) - bbox_area).abs() > bbox_area * 0.01 {
        return None;
    }

    Some(SolidAaRect {
        min_x,
        min_y,
        max_x,
        max_y,
        color: color.to_array(),
        uv,
    })
}

#[inline]
fn is_top_left_edge(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    by < ay || ((ay - by).abs() < 1.0e-5 && bx > ax)
}

#[inline]
fn edge_inside(e: f32, top_left: bool) -> bool {
    if top_left { e >= 0.0 } else { e > 0.0 }
}

#[inline]
fn mul_gamma_u8(a: u8, b: u8) -> u8 {
    ((u16::from(a) * u16::from(b) + 127) / 255) as u8
}

#[inline]
fn interp_u8(c0: u8, c1: u8, c2: u8, w0: f32, w1: f32, w2: f32) -> u8 {
    (f32::from(c0) * w0 + f32::from(c1) * w1 + f32::from(c2) * w2)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
fn blend_premul_bgra(dst: &mut [u8], sr: u8, sg: u8, sb: u8, sa: u8) {
    if sa == 255 {
        dst[0] = sb;
        dst[1] = sg;
        dst[2] = sr;
        dst[3] = 255;
    } else if sa > 0 {
        let inv_a = 255_u16 - u16::from(sa);
        dst[0] = (u16::from(sb) + (u16::from(dst[0]) * inv_a + 127) / 255).min(255) as u8;
        dst[1] = (u16::from(sg) + (u16::from(dst[1]) * inv_a + 127) / 255).min(255) as u8;
        dst[2] = (u16::from(sr) + (u16::from(dst[2]) * inv_a + 127) / 255).min(255) as u8;
        dst[3] = 255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nih_plug_egui::egui::{FontImage, Pos2, Rect, TextureOptions};

    #[test]
    fn solid_quad_renders_exact_bgra_color_within_clip_rect() {
        let mut renderer = SoftRenderer::new();
        let mut mesh = Mesh::default();
        mesh.colored_vertex(Pos2::new(2.0, 2.0), Color32::from_rgb(40, 120, 200));
        mesh.colored_vertex(Pos2::new(14.0, 2.0), Color32::from_rgb(40, 120, 200));
        mesh.colored_vertex(Pos2::new(14.0, 14.0), Color32::from_rgb(40, 120, 200));
        mesh.colored_vertex(Pos2::new(2.0, 14.0), Color32::from_rgb(40, 120, 200));
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);

        let primitives = [ClippedPrimitive {
            clip_rect: Rect::from_min_max(Pos2::new(4.0, 4.0), Pos2::new(10.0, 10.0)),
            primitive: Primitive::Mesh(mesh),
        }];

        let bgra = renderer.render(16, 16, Color32::from_rgb(17, 20, 26), 1.0, &primitives);
        // Inside clip & quad (5, 5): BGRA == [200, 120, 40, 255]
        let inside = (5 * 16 + 5) * 4;
        assert_eq!(&bgra[inside..inside + 4], &[200, 120, 40, 255]);

        // Inside quad geometry but outside clip_rect (3, 5): still background [26, 20, 17, 255]
        let clipped_out = (5 * 16 + 3) * 4;
        assert_eq!(&bgra[clipped_out..clipped_out + 4], &[26, 20, 17, 255]);
    }

    #[test]
    fn font_texture_partial_delta_and_bilinear_blend_renders_crisp_text() {
        let mut renderer = SoftRenderer::new();
        let tex_id = TextureId::Managed(0);

        let full = FontImage::new([4, 4]);
        renderer.set_texture(tex_id, &ImageDelta::full(full, TextureOptions::LINEAR));

        let mut patch = FontImage::new([2, 2]);
        patch.pixels.fill(1.0_f32);
        renderer.set_texture(
            tex_id,
            &ImageDelta::partial([1, 1], patch, TextureOptions::LINEAR),
        );

        let mut mesh = Mesh::with_texture(tex_id);
        let white = Color32::WHITE;
        mesh.vertices = vec![
            egui::epaint::Vertex {
                pos: Pos2::new(0.0, 0.0),
                uv: Pos2::new(0.375, 0.375),
                color: white,
            },
            egui::epaint::Vertex {
                pos: Pos2::new(8.0, 0.0),
                uv: Pos2::new(0.625, 0.375),
                color: white,
            },
            egui::epaint::Vertex {
                pos: Pos2::new(8.0, 8.0),
                uv: Pos2::new(0.625, 0.625),
                color: white,
            },
            egui::epaint::Vertex {
                pos: Pos2::new(0.0, 8.0),
                uv: Pos2::new(0.375, 0.625),
                color: white,
            },
        ];
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);

        let primitives = [ClippedPrimitive {
            clip_rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(8.0, 8.0)),
            primitive: Primitive::Mesh(mesh),
        }];
        let bgra = renderer.render(8, 8, Color32::BLACK, 1.0, &primitives);
        let center = (4 * 8 + 4) * 4;
        assert_eq!(&bgra[center..center + 4], &[255, 255, 255, 255]);

        // Also verify OpenGL CLAMP_TO_EDGE semantics for WHITE_UV (0,0) when only texel (0,0) is white:
        let mut white_corner = FontImage::new([4, 4]);
        white_corner.pixels[0] = 1.0_f32;
        renderer.set_texture(
            tex_id,
            &ImageDelta::full(white_corner, TextureOptions::LINEAR),
        );
        let mut white_uv_mesh = Mesh::with_texture(tex_id);
        white_uv_mesh.add_colored_rect(
            Rect::from_min_max(Pos2::ZERO, Pos2::new(8.0, 8.0)),
            Color32::from_rgb(40, 120, 200),
        );
        let white_prims = [ClippedPrimitive {
            clip_rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(8.0, 8.0)),
            primitive: Primitive::Mesh(white_uv_mesh),
        }];
        let bgra2 = renderer.render(8, 8, Color32::BLACK, 1.0, &white_prims);
        assert_eq!(&bgra2[center..center + 4], &[200, 120, 40, 255]);

        renderer.free_texture(tex_id);
    }

    #[test]
    fn semi_transparent_quad_has_no_diagonal_double_blend_seam() {
        let mut renderer = SoftRenderer::new();
        let bg = Color32::from_rgb(20, 20, 20);
        let fill = Color32::from_rgba_premultiplied(100, 60, 40, 128);

        // 1. Axis-aligned solid semi-transparent quad (fast path).
        let mut rect_mesh = Mesh::default();
        rect_mesh.colored_vertex(Pos2::new(2.0, 2.0), fill);
        rect_mesh.colored_vertex(Pos2::new(14.0, 2.0), fill);
        rect_mesh.colored_vertex(Pos2::new(14.0, 14.0), fill);
        rect_mesh.colored_vertex(Pos2::new(2.0, 14.0), fill);
        rect_mesh.add_triangle(0, 1, 2);
        rect_mesh.add_triangle(0, 2, 3);

        let rect_prims = [ClippedPrimitive {
            clip_rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(16.0, 16.0)),
            primitive: Primitive::Mesh(rect_mesh),
        }];
        let bgra_rect = renderer.render(16, 16, bg, 1.0, &rect_prims);
        let expected_px = bgra_rect[(2 * 16 + 2) * 4..(2 * 16 + 2) * 4 + 4].to_vec();
        assert_ne!(expected_px, [20, 20, 20, 255]);
        for y in 2..14 {
            for x in 2..14 {
                let off = (y * 16 + x) * 4;
                assert_eq!(
                    &bgra_rect[off..off + 4],
                    expected_px.as_slice(),
                    "rect fast path pixel mismatch at ({x}, {y})"
                );
            }
        }

        // 2. General 2-triangle quad with distinct UVs (forces top-left triangle rule)
        // whose shared diagonal (2,2)->(14,14) hits pixel centers (2.5,2.5)..(13.5,13.5).
        let mut tri_mesh = Mesh {
            vertices: vec![
                egui::epaint::Vertex {
                    pos: Pos2::new(2.0, 2.0),
                    uv: Pos2::new(0.0, 0.0),
                    color: fill,
                },
                egui::epaint::Vertex {
                    pos: Pos2::new(14.0, 2.0),
                    uv: Pos2::new(1.0, 0.0),
                    color: fill,
                },
                egui::epaint::Vertex {
                    pos: Pos2::new(14.0, 14.0),
                    uv: Pos2::new(1.0, 1.0),
                    color: fill,
                },
                egui::epaint::Vertex {
                    pos: Pos2::new(2.0, 14.0),
                    uv: Pos2::new(0.0, 1.0),
                    color: fill,
                },
            ],
            ..Default::default()
        };
        tri_mesh.add_triangle(0, 1, 2);
        tri_mesh.add_triangle(0, 2, 3);

        let tri_prims = [ClippedPrimitive {
            clip_rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(16.0, 16.0)),
            primitive: Primitive::Mesh(tri_mesh),
        }];
        let bgra_tri = renderer.render(16, 16, bg, 1.0, &tri_prims);
        for y in 2..14 {
            for x in 2..14 {
                let off = (y * 16 + x) * 4;
                assert_eq!(
                    &bgra_tri[off..off + 4],
                    expected_px.as_slice(),
                    "triangle top-left fill seam/gap at ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn strip_rows_stay_under_x11_max_request_bytes() {
        for (width, max_req) in [(860_u32, 262_140_usize), (3840, 65_536), (1, 1024)] {
            let rows = compute_strip_rows(width, max_req);
            assert!((1..=32).contains(&rows));
            let chunk_bytes = (width as usize) * (rows as usize) * 4 + 64;
            assert!(chunk_bytes <= max_req);
        }
    }
}
