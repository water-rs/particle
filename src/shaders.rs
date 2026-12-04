//! Build-time compiled shaders for the particle system.

use shaderloom::CompiledShader;
use waterui_graphics::gpu::wgpu;

pub const COMPUTE_SHADER: CompiledShader =
    include!(concat!(env!("OUT_DIR"), "/particle_compute.rs"));
pub const RENDER_SHADER: CompiledShader = include!(concat!(env!("OUT_DIR"), "/particle_render.rs"));

/// The render shader declares one bind group.
pub fn bind_group_layout(shader: &CompiledShader, device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let [layout]: [_; 1] = shader
        .create_bind_group_layouts(device)
        .try_into()
        .expect("particle render shader must declare one bind group");
    layout
}

/// The compute shader declares group 0 for particle buffers/uniforms and group 1
/// for texture-seeded emission inputs and seed metadata.
pub fn compute_bind_group_layouts(device: &wgpu::Device) -> [wgpu::BindGroupLayout; 2] {
    COMPUTE_SHADER
        .create_bind_group_layouts(device)
        .try_into()
        .expect("particle compute shader must declare two bind groups")
}
