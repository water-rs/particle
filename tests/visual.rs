//! Headless visual showcase tests for `waterui-particle`.
//!
//! Renders deterministic particle scenes offscreen via [`ParticleSystem::render_offscreen`],
//! composites them onto dark opaque backdrops for inspection, verifies that particles
//! actually drew non-background pixels, and writes canonical
//! `<suite>/<case>/<stage>.png` artifacts under `WATERUI_TEST_ARTIFACTS_DIR`
//! (or under `CARGO_TARGET_TMPDIR/visual-gallery` when unset).

use core::{f32::consts::PI, num::NonZeroU32, time::Duration};
use std::{env, fs, path::PathBuf};

use waterui_core::Environment;
use waterui_graphics::{
    color::Color,
    gpu::{GpuRuntime, wgpu},
    offscreen::{OffscreenImage, OffscreenSize},
};
use waterui_particle::{
    BlendMode, ParticleShape, ParticleSystem, TextureParticleEmitter, TextureSeedParams,
    TextureSimState,
};

const FRAME_STEP: Duration = Duration::from_nanos(16_666_667);

struct ShowcaseSpec {
    case: &'static str,
    stage: &'static str,
    width: u32,
    height: u32,
    frames: NonZeroU32,
    background: [u8; 3],
    system: fn() -> ParticleSystem,
}

fn rain_scene() -> ParticleSystem {
    ParticleSystem::new(8_000)
        .emit_from_rect(1.4, 0.08)
        .at(0.5, -0.04)
        .rate(480_000.0)
        .life(0.6, 0.8)
        .speed(2.4, 4.2)
        .angle(PI * 0.49, PI * 0.51)
        .particle_size(0.0012, 0.0022)
        .color(
            Color::srgb_hex("#D5E8FF").with_opacity(0.65),
            Color::srgb_hex("#E8F5FF").with_opacity(0.0),
        )
        .gravity(0.0, 5.0)
        .wind(0.05, 0.0)
        .stretch_with_velocity()
        .softness(0.35)
}

fn flame_scene() -> ParticleSystem {
    ParticleSystem::new(3_000)
        .emit_from_rect(0.05, 0.0)
        .at(0.5, 0.82)
        .rate(180_000.0)
        .life(0.4, 0.8)
        .speed(0.5, 1.2)
        .angle(PI * 1.4, PI * 1.6)
        .particle_size(0.03, 0.06)
        .color(
            Color::srgb_hex("#FFB433").with_opacity(0.6),
            Color::srgb_hex("#FF2A0D").with_opacity(0.0),
        )
        .gravity(0.0, -1.0)
        .additive()
        .softness(0.6)
}

fn fog_scene() -> ParticleSystem {
    ParticleSystem::new(2_000)
        .emit_from_rect(1.5, 0.2)
        .at(0.5, 1.1)
        .rate(40_000.0)
        .life(8.0, 12.0)
        .speed(0.02, 0.08)
        .angle(PI * 1.4, PI * 1.6)
        .particle_size(0.1, 0.25)
        .color(
            Color::srgb_hex("#C8D7CC").with_opacity(0.18),
            Color::srgb_hex("#C8D7CC").with_opacity(0.0),
        )
        .gravity(0.0, -0.01)
        .wind(0.02, 0.0)
        .softness(1.0)
}

fn explosion_scene() -> ParticleSystem {
    ParticleSystem::new(20_000)
        .emit_from_circle(0.05)
        .at(0.5, 0.5)
        .rate(1_200_000.0)
        .life(0.8, 1.5)
        .speed(0.5, 3.0)
        .angle(0.0, PI * 2.0)
        .particle_size(0.004, 0.01)
        .color(
            Color::srgb_hex("#FF7A00").with_opacity(1.0),
            Color::srgb_hex("#333333").with_opacity(1.0),
        )
        .gravity(0.0, 3.0)
        .shape(ParticleShape::Rect)
        .softness(0.0)
}

fn bounce_box_scene() -> ParticleSystem {
    ParticleSystem::new(6_000)
        .emit_from_circle(0.02)
        .at(0.5, 0.18)
        .rate(90_000.0)
        .life(4.0, 6.0)
        .speed(0.5, 1.4)
        .angle(0.0, PI * 2.0)
        .particle_size(0.006, 0.014)
        .color(
            Color::srgb_hex("#85DBFF").with_opacity(0.95),
            Color::srgb_hex("#2EA4FF").with_opacity(0.2),
        )
        .gravity(0.0, 1.4)
        .turbulence(0.2)
        .collide_with_particles(0.01, 16.0)
        .collide_with_rect(0.08, 0.08, 0.84, 0.84)
        .collide_with_circle_obstacle(0.38, 0.34, 0.06)
        .collide_with_circle_obstacle(0.5, 0.36, 0.08)
        .collide_with_circle_obstacle(0.62, 0.34, 0.06)
        .bounce(0.82)
        .surface_friction(0.9)
        .softness(0.25)
}

fn artifacts_root() -> PathBuf {
    env::var_os("WATERUI_TEST_ARTIFACTS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("visual-gallery"),
        PathBuf::from,
    )
}

fn composite_over_background(output: &OffscreenImage, background: [u8; 3]) -> Vec<u8> {
    output
        .premultiplied_rgba8()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| {
            let alpha = u16::from(pixel[3]);
            let inv_alpha = 255_u16 - alpha;
            let red = u16::from(pixel[0]) + (u16::from(background[0]) * inv_alpha + 127) / 255;
            let green = u16::from(pixel[1]) + (u16::from(background[1]) * inv_alpha + 127) / 255;
            let blue = u16::from(pixel[2]) + (u16::from(background[2]) * inv_alpha + 127) / 255;
            [
                u8::try_from(red.min(255)).expect("clamped channel fits in u8"),
                u8::try_from(green.min(255)).expect("clamped channel fits in u8"),
                u8::try_from(blue.min(255)).expect("clamped channel fits in u8"),
                255,
            ]
        })
        .collect()
}

fn count_visible_particle_pixels(rgba8: &[u8], background: [u8; 3]) -> usize {
    rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| {
            pixel[0].abs_diff(background[0]) > 2
                || pixel[1].abs_diff(background[1]) > 2
                || pixel[2].abs_diff(background[2]) > 2
        })
        .count()
}

const fn showcase_specs() -> [ShowcaseSpec; 8] {
    [
        ShowcaseSpec {
            case: "rain",
            stage: "settled",
            width: 320,
            height: 480,
            frames: NonZeroU32::new(8).expect("non-zero frame count"),
            background: [0x0F, 0x17, 0x2A],
            system: rain_scene,
        },
        ShowcaseSpec {
            case: "flame",
            stage: "frame_02",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(2).expect("non-zero frame count"),
            background: [0x00, 0x00, 0x00],
            system: flame_scene,
        },
        ShowcaseSpec {
            case: "flame",
            stage: "frame_08",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(8).expect("non-zero frame count"),
            background: [0x00, 0x00, 0x00],
            system: flame_scene,
        },
        ShowcaseSpec {
            case: "flame",
            stage: "frame_24",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(24).expect("non-zero frame count"),
            background: [0x00, 0x00, 0x00],
            system: flame_scene,
        },
        ShowcaseSpec {
            case: "fog",
            stage: "frame_08",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(8).expect("non-zero frame count"),
            background: [0x08, 0x10, 0x12],
            system: fog_scene,
        },
        ShowcaseSpec {
            case: "fog",
            stage: "frame_24",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(24).expect("non-zero frame count"),
            background: [0x08, 0x10, 0x12],
            system: fog_scene,
        },
        ShowcaseSpec {
            case: "explosion",
            stage: "burst",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(8).expect("non-zero frame count"),
            background: [0x00, 0x00, 0x00],
            system: explosion_scene,
        },
        ShowcaseSpec {
            case: "bounce_box",
            stage: "collision",
            width: 360,
            height: 360,
            frames: NonZeroU32::new(12).expect("non-zero frame count"),
            background: [0x06, 0x14, 0x1F],
            system: bounce_box_scene,
        },
    ]
}

#[test]
fn particle_visual_gallery_renders_non_blank_frames() {
    let root = artifacts_root();
    let runtime = pollster::block_on(GpuRuntime::new())
        .expect("particle visual gallery requires a working GPU runtime");
    let env = Environment::new();

    for spec in showcase_specs() {
        let size = OffscreenSize::try_from_pixels(spec.width, spec.height)
            .expect("showcase frame size must be valid");
        let readback = (spec.system)()
            .render_offscreen(&runtime, size, &env, spec.frames, FRAME_STEP)
            .unwrap_or_else(|error| {
                panic!(
                    "particle scene {}/{} render failed: {error}",
                    spec.case, spec.stage
                )
            });
        let image = OffscreenImage::from_readback(&readback);
        let rgba8 = composite_over_background(&image, spec.background);
        let visible = count_visible_particle_pixels(&rgba8, spec.background);
        assert!(
            visible > 0,
            "particle scene {}/{} produced no visible particles over background",
            spec.case,
            spec.stage
        );

        let output_dir = root.join("particle").join(spec.case);
        fs::create_dir_all(&output_dir).expect("visual gallery output directory must be creatable");
        let output_path = output_dir.join(format!("{}.png", spec.stage));
        OffscreenImage::new(image.width(), image.height(), rgba8)
            .save_png(&output_path)
            .unwrap_or_else(|error| panic!("failed to write {}: {error}", output_path.display()));
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "small synthetic test texture dimensions and clamped 0..=255 color channels"
)]
fn synthetic_chat_bubble_rgba8(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    let radius = 24.0_f32;
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let cx = fx.clamp(radius, width as f32 - radius);
            let cy = fy.clamp(radius, height as f32 - radius);
            let dist = (fx - cx).hypot(fy - cy);
            if dist > radius {
                continue;
            }
            let norm_x = fx / width as f32;
            let norm_y = fy / height as f32;
            // Vibrant blue-to-teal gradient bubble with two bright white "text" stripes inside.
            let is_text_stripe = (0.28..0.42).contains(&norm_y) && (0.08..0.82).contains(&norm_x)
                || (0.56..0.70).contains(&norm_y) && (0.08..0.60).contains(&norm_x);
            let (red, green, blue) = if is_text_stripe {
                (250u8, 252u8, 255u8)
            } else {
                let red = 96.0_f32.mul_add(norm_x, 28.0).round() as u8;
                let green = 92.0_f32.mul_add(1.0 - norm_y, 118.0).round() as u8;
                let blue = 48.0_f32.mul_add(-norm_x, 242.0).round() as u8;
                (red, green, blue)
            };
            let idx = ((y * width + x) * 4) as usize;
            pixels[idx..idx + 4].copy_from_slice(&[red, green, blue, 255]);
        }
    }
    pixels
}

fn readback_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    use std::sync::mpsc;

    let bytes_per_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Texture Emitter Visual Readback"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let (tx, rx) = mpsc::channel();
    buffer.map_async(wgpu::MapMode::Read, .., move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("texture emitter readback poll must complete");
    rx.recv()
        .expect("readback callback dropped")
        .expect("readback mapping failed");

    let mapped = buffer.get_mapped_range(..).expect("mapped range");
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * bytes_per_row as usize;
        out.extend_from_slice(&mapped[start..start + (width * 4) as usize]);
    }
    drop(mapped);
    buffer.unmap();
    out
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "visual test fixture with small integer texture dimensions"
)]
#[test]
fn texture_seeded_emitter_renders_mid_emission_frames() {
    let root = artifacts_root();
    let runtime = pollster::block_on(GpuRuntime::new())
        .expect("texture emitter visual test requires a working GPU runtime");
    let ctx = runtime.context();
    let device = ctx.device();
    let queue = ctx.queue();

    let (src_w, src_h) = (320u32, 96u32);
    let (out_w, out_h) = (480u32, 260u32);
    let source_pixels = synthetic_chat_bubble_rgba8(src_w, src_h);
    let source = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Texture Emitter Visual Source"),
        size: wgpu::Extent3d {
            width: src_w,
            height: src_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &source,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &source_pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(src_w * 4),
            rows_per_image: Some(src_h),
        },
        wgpu::Extent3d {
            width: src_w,
            height: src_h,
            depth_or_array_layers: 1,
        },
    );

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Texture Emitter Visual Target"),
        size: wgpu::Extent3d {
            width: out_w,
            height: out_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut emitter = TextureParticleEmitter::new(
        device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        BlendMode::Alpha,
    );
    let mut seed_encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    emitter.encode_seed(
        device,
        queue,
        &mut seed_encoder,
        &source,
        &TextureSeedParams {
            block_size_px: 4,
            ..TextureSeedParams::default()
        },
    );
    queue.submit([seed_encoder.finish()]);

    let background = [0x0F, 0x17, 0x2A];
    let source_rect = [
        80.0 / out_w as f32,
        120.0 / out_h as f32,
        src_w as f32 / out_w as f32,
        src_h as f32 / out_h as f32,
    ];
    for (stage, progress) in [("progress_035", 0.35_f32), ("progress_060", 0.60_f32)] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        emitter.encode_simulate(
            queue,
            &mut encoder,
            &TextureSimState {
                progress,
                source_rect,
                viewport_size: [out_w, out_h],
                ..TextureSimState::default()
            },
        );
        emitter.encode_render(
            &mut encoder,
            &target_view,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        );
        queue.submit([encoder.finish()]);

        let premul = readback_rgba8_texture(device, queue, &target, out_w, out_h);
        let image = OffscreenImage::new(out_w, out_h, premul);
        let rgba8 = composite_over_background(&image, background);
        let visible = count_visible_particle_pixels(&rgba8, background);
        assert!(
            visible > 500,
            "texture_seeded/{stage} should render a dense visible dust cloud, got {visible} pixels"
        );

        let output_dir = root.join("particle").join("texture_seeded");
        fs::create_dir_all(&output_dir).expect("visual output dir");
        let output_path = output_dir.join(format!("{stage}.png"));
        OffscreenImage::new(out_w, out_h, rgba8)
            .save_png(&output_path)
            .unwrap_or_else(|error| panic!("failed to write {}: {error}", output_path.display()));
    }
}
