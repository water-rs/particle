//! Texture-seeded GPU particle emitter for pixel view transitions.
//!
//! Seeds one particle per non-transparent `k×k` block of a source `wgpu::Texture`
//! with its colour sampled directly on the GPU, caller-controlled per-particle
//! start delays (directional sweep + noise jitter or an explicit per-block
//! array), and a divergence-free 2D curl-noise velocity field with upward drift,
//! light gravity, shrinking size, and fading alpha over randomised lifetimes.
//!
//! Reuses `particle_compute.wgsl` (`seed_from_texture`, `simulate_texture_particles`)
//! and `particle_render.wgsl` (`vs_main`, `fs_main`) directly.

use encase::{ShaderSize, StorageBuffer, UniformBuffer};
use glam::{Vec2, Vec4};
use shaderloom::ShaderStage;
use waterui_graphics::gpu::wgpu;

use crate::{
    BlendMode, ParticleShape,
    gpu::{GpuParticle, GpuSeedParticle, TextureSeedUniforms, Uniforms},
    renderer::{blend_state, particle_shape_code, particle_vertex_layout},
    shaders::{COMPUTE_SHADER, RENDER_SHADER, bind_group_layout, compute_bind_group_layouts},
};

#[expect(
    clippy::cast_possible_truncation,
    reason = "statically defined uniform structs are well within usize on all supported targets"
)]
const PARTICLE_UNIFORM_SIZE: usize = <Uniforms as ShaderSize>::SHADER_SIZE.get() as usize;

#[expect(
    clippy::cast_possible_truncation,
    reason = "statically defined uniform structs are well within usize on all supported targets"
)]
const TEX_SEED_UNIFORM_SIZE: usize =
    <TextureSeedUniforms as ShaderSize>::SHADER_SIZE.get() as usize;

/// Parameters controlling how blocks are sampled from a source texture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextureSeedParams<'a> {
    /// Block width and height in physical source pixels (clamped to `>= 1`).
    pub block_size_px: u32,
    /// Unit sweep direction in source-local UV space (ignored when `custom_delays` is `Some`).
    pub sweep_direction: [f32; 2],
    /// Fraction of progress spanned by the sweep front across the source view.
    pub sweep_spread: f32,
    /// Random jitter amplitude added to each block's sweep start delay.
    pub delay_jitter: f32,
    /// Minimum averaged block alpha required to emit a particle.
    pub alpha_threshold: f32,
    /// Randomized particle lifetime range `(min, max)` in progress units.
    pub lifetime_range: [f32; 2],
    /// Deterministic PRNG seed shared by jitter, lifetimes, and curl phase.
    pub seed: u32,
    /// Optional explicit per-block start delays in row-major order (`cols * rows`).
    ///
    /// When `Some`, its length must equal
    /// `grid_width * grid_height` returned by [`TextureParticleEmitter::grid_dimensions`].
    pub custom_delays: Option<&'a [f32]>,
}

impl Default for TextureSeedParams<'_> {
    fn default() -> Self {
        Self {
            block_size_px: 4,
            sweep_direction: [1.0, 0.0],
            sweep_spread: 0.48,
            delay_jitter: 0.14,
            alpha_threshold: 0.01,
            lifetime_range: [0.22, 0.37],
            seed: 0x5741_5445,
            custom_delays: None,
        }
    }
}

/// Frame parameters driving the curl-noise particle simulation and render pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextureSimState {
    /// Current transition/simulation progress (`0.0` = intact, `1.0` = absent).
    pub progress: f32,
    /// Source view rectangle `[x0, y0, width, height]` in normalized output coordinates `[0, 1]`.
    pub source_rect: [f32; 4],
    /// Output render target dimensions `[width, height]` in physical pixels.
    pub viewport_size: [u32; 2],
    /// Directional drift velocity in aspect-normalized viewport units (negative Y drifts upward).
    pub drift: [f32; 2],
    /// Light gravity acceleration in aspect-normalized viewport units (positive Y pulls downward).
    pub gravity: [f32; 2],
    /// Divergence-free 2D curl-noise velocity amplitude.
    pub curl_strength: f32,
    /// Spatial frequency of the curl-noise potential field.
    pub curl_frequency: f32,
    /// Small initial random velocity burst when a block detaches.
    pub burst_speed: f32,
    /// Particle size multiplier at the end of its lifetime.
    pub size_end_scale: f32,
    /// Alpha fade curve exponent (`> 1.0` lingers slightly before vanishing).
    pub fade_power: f32,
    /// Multiplier converting block footprint into particle radius.
    pub particle_scale: f32,
    /// Particle SDF edge softness (`0.0` hard, `1.0` soft).
    pub softness: f32,
    /// Particle sprite shape.
    pub shape: ParticleShape,
}

impl Default for TextureSimState {
    fn default() -> Self {
        Self {
            progress: 0.0,
            source_rect: [0.0, 0.0, 1.0, 1.0],
            viewport_size: [1, 1],
            drift: [0.16, -0.58],
            gravity: [0.0, 0.14],
            curl_strength: 0.72,
            curl_frequency: 5.0,
            burst_speed: 0.16,
            size_end_scale: 0.15,
            fade_power: 1.15,
            particle_scale: 0.90,
            softness: 0.30,
            shape: ParticleShape::Circle,
        }
    }
}

/// Dynamic GPU storage buffers resized when a larger block grid is seeded.
struct EmitterBuffers {
    capacity: u32,
    particle_buffer: wgpu::Buffer,
    seed_buffer: wgpu::Buffer,
    custom_delays_buffer: wgpu::Buffer,
    group0_bind_group: wgpu::BindGroup,
    sim_group1_bind_group: wgpu::BindGroup,
}

/// GPU texture-seeded particle emitter sharing `particle_compute.wgsl` and
/// `particle_render.wgsl` with [`crate::ParticleSystem`].
pub struct TextureParticleEmitter {
    seed_pipeline: wgpu::ComputePipeline,
    simulate_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,
    group0_layout: wgpu::BindGroupLayout,
    group1_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    tex_uniform_buffer: wgpu::Buffer,
    dummy_source_buffer: wgpu::Buffer,
    dummy_collision_buffer: wgpu::Buffer,
    dummy_grid_heads_buffer: wgpu::Buffer,
    dummy_links_buffer: wgpu::Buffer,
    dummy_texture_view: wgpu::TextureView,
    render_bind_group: wgpu::BindGroup,
    buffers: Option<EmitterBuffers>,
    grid_width: u32,
    grid_height: u32,
    particle_count: u32,
    last_seed_uniforms: TextureSeedUniforms,
}

impl core::fmt::Debug for TextureParticleEmitter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TextureParticleEmitter")
            .field("grid_width", &self.grid_width)
            .field("grid_height", &self.grid_height)
            .field("particle_count", &self.particle_count)
            .field("retained_bytes", &self.retained_bytes())
            .finish_non_exhaustive()
    }
}

impl TextureParticleEmitter {
    /// Creates the compute and render pipelines for a texture-seeded emitter
    /// targeting `output_format`.
    #[expect(
        clippy::too_many_lines,
        reason = "GPU pipeline and placeholder resource construction encodes explicit dependency order"
    )]
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        blend_mode: BlendMode,
    ) -> Self {
        let [group0_layout, group1_layout] = compute_bind_group_layouts(device);
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Texture Particle Compute PL"),
                bind_group_layouts: &[Some(&group0_layout), Some(&group1_layout)],
                immediate_size: 0,
            });

        let seed_shader =
            COMPUTE_SHADER.create_entry_point(device, ShaderStage::Compute, "seed_from_texture");
        let simulate_shader = COMPUTE_SHADER.create_entry_point(
            device,
            ShaderStage::Compute,
            "simulate_texture_particles",
        );

        let seed_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Texture Particle Seed Pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: seed_shader.module(),
            entry_point: Some(seed_shader.entry_point()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let simulate_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Texture Particle Simulate Pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: simulate_shader.module(),
            entry_point: Some(simulate_shader.entry_point()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let (vertex_shader, fragment_shader) =
            RENDER_SHADER.create_render_stages(device, "vs_main", "fs_main");
        let render_bind_group_layout = bind_group_layout(&RENDER_SHADER, device);
        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Texture Particle Render PL"),
                bind_group_layouts: &[Some(&render_bind_group_layout)],
                immediate_size: 0,
            });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Texture Particle Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: vertex_shader.module(),
                entry_point: Some(vertex_shader.entry_point()),
                buffers: &[Some(particle_vertex_layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: fragment_shader.module(),
                entry_point: Some(fragment_shader.entry_point()),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: Some(blend_state(blend_mode)),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Particle Uniforms"),
            size: <Uniforms as ShaderSize>::SHADER_SIZE.get(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tex_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Seed Uniforms"),
            size: <TextureSeedUniforms as ShaderSize>::SHADER_SIZE.get(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Minimal placeholder buffers for group 0 bindings unused by texture simulation.
        let dummy_source_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Particle Dummy Source"),
            size: <GpuParticle as ShaderSize>::SHADER_SIZE.get(),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_collision_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Particle Dummy Obstacles"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_grid_heads_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Particle Dummy Grid Heads"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_links_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Particle Dummy Links"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let dummy_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Texture Particle Dummy Texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dummy_texture_view = dummy_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Texture Particle Render BG"),
            layout: &render_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        Self {
            seed_pipeline,
            simulate_pipeline,
            render_pipeline,
            group0_layout,
            group1_layout,
            uniform_buffer,
            tex_uniform_buffer,
            dummy_source_buffer,
            dummy_collision_buffer,
            dummy_grid_heads_buffer,
            dummy_links_buffer,
            dummy_texture_view,
            render_bind_group,
            buffers: None,
            grid_width: 0,
            grid_height: 0,
            particle_count: 0,
            last_seed_uniforms: TextureSeedUniforms::default(),
        }
    }

    /// Computes the `(columns, rows)` block grid dimensions for a source texture
    /// and physical block size.
    #[must_use]
    pub const fn grid_dimensions(
        texture_width: u32,
        texture_height: u32,
        block_size_px: u32,
    ) -> (u32, u32) {
        let block = if block_size_px == 0 { 1 } else { block_size_px };
        let cols = if texture_width == 0 {
            0
        } else {
            texture_width.div_ceil(block)
        };
        let rows = if texture_height == 0 {
            0
        } else {
            texture_height.div_ceil(block)
        };
        (cols, rows)
    }

    /// Number of seeded block slots currently held.
    #[must_use]
    pub const fn particle_count(&self) -> u32 {
        self.particle_count
    }

    /// Seeded block grid dimensions `(columns, rows)`.
    #[must_use]
    pub const fn grid_size(&self) -> (u32, u32) {
        (self.grid_width, self.grid_height)
    }

    /// Device-resident buffer bytes retained by this emitter's dynamic storage buffers.
    #[must_use]
    pub const fn retained_bytes(&self) -> u64 {
        let Some(buffers) = &self.buffers else {
            return 0;
        };
        let cap = buffers.capacity as u64;
        let particle_stride = <GpuParticle as ShaderSize>::SHADER_SIZE.get();
        let seed_stride = <GpuSeedParticle as ShaderSize>::SHADER_SIZE.get();
        cap * (particle_stride + seed_stride + 4)
    }

    /// Releases dynamic per-texture particle and seed buffers while keeping
    /// compiled pipelines ready for the next [`Self::encode_seed`].
    pub fn reset(&mut self) {
        self.buffers = None;
        self.grid_width = 0;
        self.grid_height = 0;
        self.particle_count = 0;
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, required: u32) {
        let required = required.max(1);
        if self
            .buffers
            .as_ref()
            .is_some_and(|existing| existing.capacity >= required)
        {
            return;
        }
        let particle_stride = <GpuParticle as ShaderSize>::SHADER_SIZE.get();
        let seed_stride = <GpuSeedParticle as ShaderSize>::SHADER_SIZE.get();
        let particle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Seeded Particle Buffer"),
            size: particle_stride * u64::from(required),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let seed_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Seed Metadata Buffer"),
            size: seed_stride * u64::from(required),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let custom_delays_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Custom Start Delays Buffer"),
            size: 4 * u64::from(required),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let group0_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Texture Particle Group 0 BG"),
            layout: &self.group0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dummy_source_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dummy_collision_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.dummy_grid_heads_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.dummy_links_buffer.as_entire_binding(),
                },
            ],
        });
        let sim_group1_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Texture Particle Sim Group 1 BG"),
            layout: &self.group1_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.tex_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: seed_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: custom_delays_buffer.as_entire_binding(),
                },
            ],
        });

        self.buffers = Some(EmitterBuffers {
            capacity: required,
            particle_buffer,
            seed_buffer,
            custom_delays_buffer,
            group0_bind_group,
            sim_group1_bind_group,
        });
    }

    /// Encodes the GPU texture-seeding compute pass over `source`.
    ///
    /// Samples one `block_size_px × block_size_px` block per grid cell on the GPU
    /// (zero CPU readback), skips transparent blocks below `alpha_threshold`, and
    /// stores colour + per-block start delay + randomized lifetime metadata.
    ///
    /// Returns the total block grid slot count (`grid_width * grid_height`).
    ///
    /// # Panics
    /// Panics if `params.custom_delays` is `Some` and its length does not match
    /// `grid_width * grid_height`.
    pub fn encode_seed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        params: &TextureSeedParams<'_>,
    ) -> u32 {
        let tex_width = source.width();
        let tex_height = source.height();
        let block_size_px = params.block_size_px.max(1);
        let (grid_width, grid_height) = Self::grid_dimensions(tex_width, tex_height, block_size_px);
        let total = grid_width.saturating_mul(grid_height);
        self.grid_width = grid_width;
        self.grid_height = grid_height;
        self.particle_count = total;

        if total == 0 {
            return 0;
        }

        self.ensure_capacity(device, total);
        let buffers = self
            .buffers
            .as_ref()
            .expect("ensure_capacity allocates dynamic emitter buffers");

        let has_custom_delays = params.custom_delays.map_or(0, |delays| {
            let expected = usize::try_from(total).expect("particle grid count must fit into usize");
            assert_eq!(
                delays.len(),
                expected,
                "custom_delays length ({}) must match block grid cell count ({grid_width}x{grid_height} = {expected})",
                delays.len()
            );
            queue.write_buffer(
                &buffers.custom_delays_buffer,
                0,
                bytemuck::cast_slice(delays),
            );
            1
        });

        let seed_uniforms = TextureSeedUniforms {
            grid_width,
            grid_height,
            block_size_px,
            seed: params.seed,
            has_custom_delays,
            alpha_threshold: params.alpha_threshold,
            sweep_spread: params.sweep_spread,
            delay_jitter: params.delay_jitter,
            sweep_direction: Vec2::from_array(params.sweep_direction),
            lifetime_range: Vec2::from_array(params.lifetime_range),
            tex_width,
            tex_height,
            ..self.last_seed_uniforms
        };
        self.last_seed_uniforms = seed_uniforms;
        write_tex_uniforms(queue, &self.tex_uniform_buffer, &seed_uniforms);

        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let seed_group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Texture Particle Seed Group 1 BG"),
            layout: &self.group1_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.tex_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffers.seed_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buffers.custom_delays_buffer.as_entire_binding(),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Texture Particle Seed Pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.seed_pipeline);
        cpass.set_bind_group(0, &buffers.group0_bind_group, &[]);
        cpass.set_bind_group(1, &seed_group1, &[]);
        cpass.dispatch_workgroups(total.div_ceil(64), 1, 1);

        total
    }

    /// Encodes the curl-noise simulation compute pass for the current `state`.
    pub fn encode_simulate(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        state: &TextureSimState,
    ) {
        if self.particle_count == 0 {
            return;
        }
        let Some(buffers) = &self.buffers else {
            return;
        };

        let uniforms = Uniforms {
            time: state.progress,
            dt: 0.0,
            seed: self.last_seed_uniforms.seed,
            max_particles: self.particle_count,
            softness: state.softness,
            color_start: Vec4::ONE,
            color_end: Vec4::ONE,
            shape: particle_shape_code(state.shape),
            viewport_width: state.viewport_size[0].max(1),
            viewport_height: state.viewport_size[1].max(1),
            ..Uniforms::default()
        };
        write_particle_uniforms(queue, &self.uniform_buffer, &uniforms);

        self.last_seed_uniforms.source_rect = Vec4::from_array(state.source_rect);
        self.last_seed_uniforms.progress = state.progress;
        self.last_seed_uniforms.curl_strength = state.curl_strength;
        self.last_seed_uniforms.curl_frequency = state.curl_frequency;
        self.last_seed_uniforms.size_end_scale = state.size_end_scale;
        self.last_seed_uniforms.drift = Vec2::from_array(state.drift);
        self.last_seed_uniforms.gravity = Vec2::from_array(state.gravity);
        self.last_seed_uniforms.burst_speed = state.burst_speed;
        self.last_seed_uniforms.fade_power = state.fade_power;
        self.last_seed_uniforms.particle_scale = state.particle_scale;
        write_tex_uniforms(queue, &self.tex_uniform_buffer, &self.last_seed_uniforms);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Texture Particle Simulate Pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.simulate_pipeline);
        cpass.set_bind_group(0, &buffers.group0_bind_group, &[]);
        cpass.set_bind_group(1, &buffers.sim_group1_bind_group, &[]);
        cpass.dispatch_workgroups(self.particle_count.div_ceil(64), 1, 1);
    }

    /// Encodes the instanced particle render pass into `target` using
    /// `particle_render.wgsl`.
    pub fn encode_render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        load_op: wgpu::LoadOp<wgpu::Color>,
    ) {
        let Some(buffers) = &self.buffers else {
            return;
        };
        if self.particle_count == 0 {
            return;
        }

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Texture Particle Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&self.render_pipeline);
        rpass.set_bind_group(0, &self.render_bind_group, &[]);
        rpass.set_vertex_buffer(0, buffers.particle_buffer.slice(..));
        rpass.draw(0..6, 0..self.particle_count);
    }

    #[cfg(test)]
    const fn particle_buffer(&self) -> &wgpu::Buffer {
        &self
            .buffers
            .as_ref()
            .expect("emitter must be seeded before reading particle buffer")
            .particle_buffer
    }

    #[cfg(test)]
    const fn seed_buffer(&self) -> &wgpu::Buffer {
        &self
            .buffers
            .as_ref()
            .expect("emitter must be seeded before reading seed buffer")
            .seed_buffer
    }
}

fn write_particle_uniforms(queue: &wgpu::Queue, buffer: &wgpu::Buffer, uniforms: &Uniforms) {
    let mut uniform_data = StorageBuffer::new([0; PARTICLE_UNIFORM_SIZE]);
    uniform_data
        .write(uniforms)
        .expect("failed to encode particle uniforms");
    queue.write_buffer(buffer, 0, uniform_data.as_ref());
}

fn write_tex_uniforms(queue: &wgpu::Queue, buffer: &wgpu::Buffer, uniforms: &TextureSeedUniforms) {
    let mut data = UniformBuffer::new([0; TEX_SEED_UNIFORM_SIZE]);
    data.write(uniforms)
        .expect("failed to encode texture seed uniforms");
    queue.write_buffer(buffer, 0, data.as_ref());
}

#[cfg(test)]
mod tests {
    use super::{TextureParticleEmitter, TextureSeedParams, TextureSimState};
    use crate::{
        BlendMode,
        gpu::{GpuParticle, GpuSeedParticle},
    };
    use encase::ShaderSize;
    use std::sync::mpsc;
    use waterui_graphics::gpu::{GpuRuntime, wgpu};

    fn test_runtime() -> GpuRuntime {
        pollster::block_on(GpuRuntime::new())
            .expect("texture emitter tests require a working GPU runtime")
    }

    fn upload_rgba8_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> wgpu::Texture {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Texture Emitter Test Source"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        texture
    }

    fn read_buffer<T: bytemuck::Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        count: u32,
    ) -> Vec<T> {
        let stride = u64::try_from(core::mem::size_of::<T>()).expect("stride fits u64");
        let size = stride * u64::from(count);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Texture Emitter Test Readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Texture Emitter Readback Encoder"),
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);

        let (tx, rx) = mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU readback poll succeeds");
        rx.recv()
            .expect("readback callback fires")
            .expect("readback maps cleanly");

        let mapped = readback.get_mapped_range(..).expect("mapped range exists");
        let values = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        values
    }

    #[test]
    fn seed_struct_matches_wgsl_shader_stride() {
        assert_eq!(
            u64::try_from(core::mem::size_of::<GpuSeedParticle>()).expect("size fits u64"),
            <GpuSeedParticle as ShaderSize>::SHADER_SIZE.get(),
            "GpuSeedParticle Rust layout must match WGSL storage stride"
        );
    }

    #[test]
    fn grid_dimensions_ceil_divide_blocks() {
        assert_eq!(
            TextureParticleEmitter::grid_dimensions(600, 120, 6),
            (100, 20)
        );
        assert_eq!(
            TextureParticleEmitter::grid_dimensions(601, 121, 6),
            (101, 21)
        );
        assert_eq!(TextureParticleEmitter::grid_dimensions(0, 64, 4), (0, 16));
    }

    #[test]
    fn seeds_only_non_transparent_blocks_with_sampled_colors_and_custom_delays() {
        let runtime = test_runtime();
        let ctx = runtime.context();
        let device = ctx.device();
        let queue = ctx.queue();

        // 8x4 texture with block_size = 4 -> 2x1 grid:
        // left block: opaque red (255, 0, 0, 255)
        // right block: fully transparent (0, 0, 0, 0)
        let mut pixels = vec![0u8; 8 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let offset = (y * 8 + x) * 4;
                pixels[offset..offset + 4].copy_from_slice(&[255, 0, 0, 255]);
            }
        }
        let source = upload_rgba8_texture(device, queue, 8, 4, &pixels);
        let mut emitter =
            TextureParticleEmitter::new(device, wgpu::TextureFormat::Rgba8Unorm, BlendMode::Alpha);

        let custom_delays = [0.25_f32, 0.75_f32];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let count = emitter.encode_seed(
            device,
            queue,
            &mut encoder,
            &source,
            &TextureSeedParams {
                block_size_px: 4,
                custom_delays: Some(&custom_delays),
                ..TextureSeedParams::default()
            },
        );
        queue.submit([encoder.finish()]);

        assert_eq!(count, 2);
        let seeded: Vec<GpuSeedParticle> = read_buffer(device, queue, emitter.seed_buffer(), 2);
        assert!(
            seeded[0].lifetime > 0.0,
            "opaque block must emit a particle"
        );
        assert!(
            seeded[0].color.x > 0.95 && seeded[0].color.y < 0.05 && seeded[0].color.w > 0.95,
            "left block color should match sampled red, got {:?}",
            seeded[0].color
        );
        assert!(
            (seeded[0].start_delay - 0.25).abs() < 1e-5,
            "custom start delay must be preserved, got {}",
            seeded[0].start_delay
        );
        assert_eq!(
            seeded[1].lifetime, 0.0,
            "fully transparent block must emit nothing"
        );
    }

    #[test]
    fn curl_noise_simulation_drifts_shrinks_and_fades_deterministically() {
        let runtime = test_runtime();
        let ctx = runtime.context();
        let device = ctx.device();
        let queue = ctx.queue();

        // 16x16 opaque cyan square, block_size = 4 -> 4x4 = 16 particles.
        let pixels = [0u8, 220, 255, 255].repeat(16 * 16);
        let source = upload_rgba8_texture(device, queue, 16, 16, &pixels);
        let mut emitter =
            TextureParticleEmitter::new(device, wgpu::TextureFormat::Rgba8Unorm, BlendMode::Alpha);

        let delays = vec![0.10_f32; 16];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        emitter.encode_seed(
            device,
            queue,
            &mut encoder,
            &source,
            &TextureSeedParams {
                block_size_px: 4,
                lifetime_range: [0.5, 0.5],
                custom_delays: Some(&delays),
                ..TextureSeedParams::default()
            },
        );
        queue.submit([encoder.finish()]);

        // Before start delay: no particles active.
        let mut enc0 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        emitter.encode_simulate(
            queue,
            &mut enc0,
            &TextureSimState {
                progress: 0.05,
                viewport_size: [256, 256],
                ..TextureSimState::default()
            },
        );
        queue.submit([enc0.finish()]);
        let early: Vec<GpuParticle> = read_buffer(device, queue, emitter.particle_buffer(), 16);
        assert!(early.iter().all(|p| p.life <= 0.0));

        // Early active frame (u = 0.2) vs late active frame (u = 0.8).
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        emitter.encode_simulate(
            queue,
            &mut enc1,
            &TextureSimState {
                progress: 0.20,
                viewport_size: [256, 256],
                drift: [0.0, -0.35],
                gravity: [0.0, 0.05],
                curl_strength: 0.20,
                ..TextureSimState::default()
            },
        );
        queue.submit([enc1.finish()]);
        let mid_early: Vec<GpuParticle> = read_buffer(device, queue, emitter.particle_buffer(), 16);

        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        emitter.encode_simulate(
            queue,
            &mut enc2,
            &TextureSimState {
                progress: 0.50,
                viewport_size: [256, 256],
                drift: [0.0, -0.35],
                gravity: [0.0, 0.05],
                curl_strength: 0.20,
                ..TextureSimState::default()
            },
        );
        queue.submit([enc2.finish()]);
        let mid_late: Vec<GpuParticle> = read_buffer(device, queue, emitter.particle_buffer(), 16);

        for (p_early, p_late) in mid_early.iter().zip(mid_late.iter()) {
            assert!(p_early.life > 0.0 && p_late.life > 0.0);
            assert!(
                p_late.size < p_early.size,
                "particles should shrink over lifetime: {} vs {}",
                p_late.size,
                p_early.size
            );
            assert!(
                p_late.color.w < p_early.color.w,
                "particles should fade over lifetime: {} vs {}",
                p_late.color.w,
                p_early.color.w
            );
        }
        let avg_y_early: f32 = mid_early.iter().map(|p| p.pos.y).sum::<f32>() / 16.0;
        let avg_y_late: f32 = mid_late.iter().map(|p| p.pos.y).sum::<f32>() / 16.0;
        assert!(
            avg_y_late < avg_y_early,
            "upward drift should move particle cloud upward: {avg_y_late} vs {avg_y_early}"
        );

        // After lifetime completes (0.10 + 0.50 = 0.60): all particles expired.
        let mut enc3 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        emitter.encode_simulate(
            queue,
            &mut enc3,
            &TextureSimState {
                progress: 0.70,
                viewport_size: [256, 256],
                ..TextureSimState::default()
            },
        );
        queue.submit([enc3.finish()]);
        let done: Vec<GpuParticle> = read_buffer(device, queue, emitter.particle_buffer(), 16);
        assert!(done.iter().all(|p| p.life <= 0.0));
    }

    #[test]
    fn compute_pipeline_fits_within_default_webgpu_limits() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            ..wgpu::RequestAdapterOptions::default()
        }))
        .expect("WebGPU limits test requires a working GPU adapter");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("Texture Emitter Default Limits Device"),
                required_features: shaderloom::required_features(adapter.features()),
                required_limits: wgpu::Limits::default().or_worse_values_from(&adapter.limits()),
                ..wgpu::DeviceDescriptor::default()
            }))
            .expect("device with WebGPU default limits must open");
        let _emitter = TextureParticleEmitter::new(
            &device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            BlendMode::Alpha,
        );
    }
}
