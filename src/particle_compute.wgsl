struct Particle {
    pos: vec2<f32>,
    vel: vec2<f32>,
    life: f32,
    max_life: f32,
    size: f32,
    rotation: f32,
    rot_speed: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    color: vec4<f32>,
}

struct InteractionUniforms {
    enabled: u32,
    grid_width: u32,
    grid_height: u32,
    radius: f32,
    strength: f32,
}

struct CollisionUniforms {
    enabled: u32,
    restitution: f32,
    surface_friction: f32,
    circle_obstacle_count: u32,
    bounds: vec4<f32>,
}

struct CircleObstacle {
    center: vec2<f32>,
    radius: f32,
}

struct Uniforms {
    time: f32,
    dt: f32,
    seed: u32,
    max_particles: u32,
    gravity: vec2<f32>,
    wind: vec2<f32>,
    emitter_pos: vec2<f32>,
    emitter_size: vec2<f32>,
    emit_rate: f32,
    turbulence: f32,
    drag: f32,
    stretch_factor: f32,
    softness: f32,
    interaction: InteractionUniforms,
    collision: CollisionUniforms,
    life_range: vec2<f32>,
    speed_range: vec2<f32>,
    angle_range: vec2<f32>,
    size_range: vec2<f32>,
    spin_range: vec2<f32>,
    color_start: vec4<f32>,
    color_end: vec4<f32>,
    shape: u32,
    viewport_width: u32,
    viewport_height: u32,
}

@group(0) @binding(0) var<storage, read> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> particle_source: array<Particle>;
@group(0) @binding(2) var<storage, read_write> particle_target: array<Particle>;
@group(0) @binding(3) var<storage, read> circle_obstacles: array<CircleObstacle>;
@group(0) @binding(4) var<storage, read_write> cell_heads: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> particle_links: array<u32>;

struct SeedParticle {
    origin_uv: vec2<f32>,
    start_delay: f32,
    lifetime: f32,
    size_jitter: f32,
    initial_rotation: f32,
    rot_speed: f32,
    seed_hash: u32,
    color: vec4<f32>,
}

struct TextureSeedUniforms {
    grid_width: u32,
    grid_height: u32,
    block_size_px: u32,
    seed: u32,
    has_custom_delays: u32,
    alpha_threshold: f32,
    sweep_spread: f32,
    delay_jitter: f32,
    sweep_direction: vec2<f32>,
    lifetime_range: vec2<f32>,
    source_rect: vec4<f32>,
    progress: f32,
    curl_strength: f32,
    curl_frequency: f32,
    size_end_scale: f32,
    drift: vec2<f32>,
    gravity: vec2<f32>,
    burst_speed: f32,
    fade_power: f32,
    particle_scale: f32,
    tex_width: u32,
    tex_height: u32,
}

@group(1) @binding(0) var<storage, read> tex_uniforms: TextureSeedUniforms;
@group(1) @binding(1) var source_texture: texture_2d<f32>;
@group(1) @binding(2) var<storage, read_write> seed_particles: array<SeedParticle>;
@group(1) @binding(3) var<storage, read> custom_delays: array<f32>;

const INVALID_INDEX: u32 = 0xffffffffu;
const TAU: f32 = 6.283185307179586;

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) / 4294967295.0;
}

fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

fn sample_emitter_offset(seed: ptr<function, u32>) -> vec2<f32> {
    if (uniforms.emitter_size.x == 0.0 && uniforms.emitter_size.y == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }

    if (uniforms.emitter_size.y >= 0.0) {
        return vec2<f32>(
            (rand(seed) - 0.5) * uniforms.emitter_size.x,
            (rand(seed) - 0.5) * uniforms.emitter_size.y,
        );
    }

    let angle = rand(seed) * TAU;
    let radius = sqrt(rand(seed)) * uniforms.emitter_size.x;
    return vec2<f32>(cos(angle), sin(angle)) * radius;
}

fn grid_cell_index(position: vec2<f32>) -> u32 {
    let clamped = clamp(position, vec2<f32>(0.0, 0.0), vec2<f32>(0.99999994, 0.99999994));
    let cell = vec2<u32>(
        u32(clamped.x * f32(uniforms.interaction.grid_width)),
        u32(clamped.y * f32(uniforms.interaction.grid_height)),
    );
    return cell.y * uniforms.interaction.grid_width + cell.x;
}

fn interaction_radius(a: Particle, b: Particle) -> f32 {
    return uniforms.interaction.radius + a.size + b.size;
}

fn apply_particle_neighbor_interaction(index: u32, particle: ptr<function, Particle>) {
    if (uniforms.interaction.enabled == 0u) {
        return;
    }

    let cell = vec2<i32>(
        i32(grid_cell_index((*particle).pos) % uniforms.interaction.grid_width),
        i32(grid_cell_index((*particle).pos) / uniforms.interaction.grid_width),
    );

    for (var oy = -1; oy <= 1; oy += 1) {
        let neighbor_y = cell.y + oy;
        if (neighbor_y < 0 || neighbor_y >= i32(uniforms.interaction.grid_height)) {
            continue;
        }

        for (var ox = -1; ox <= 1; ox += 1) {
            let neighbor_x = cell.x + ox;
            if (neighbor_x < 0 || neighbor_x >= i32(uniforms.interaction.grid_width)) {
                continue;
            }

            let neighbor_cell_index = u32(neighbor_y) * uniforms.interaction.grid_width + u32(neighbor_x);
            var neighbor_index = atomicLoad(&cell_heads[neighbor_cell_index]);
            loop {
                if (neighbor_index == INVALID_INDEX) {
                    break;
                }

                if (neighbor_index != index) {
                    let neighbor = particle_source[neighbor_index];
                    if (neighbor.life > 0.0 && neighbor.max_life > 0.0) {
                        let delta = (*particle).pos - neighbor.pos;
                        let radius = interaction_radius((*particle), neighbor);
                        let distance_sq = dot(delta, delta);
                        if (distance_sq < radius * radius) {
                            let distance = sqrt(distance_sq);
                            var normal = vec2<f32>(0.0, -1.0);
                            if (distance > 0.000001) {
                                normal = delta / distance;
                            } else {
                                let hashed = pcg_hash(index ^ neighbor_index);
                                let angle = f32(hashed & 1023u) / 1023.0 * TAU;
                                normal = vec2<f32>(cos(angle), sin(angle));
                            }

                            let overlap = radius - distance;
                            let relative_speed = dot((*particle).vel - neighbor.vel, normal);
                            let impulse = overlap * uniforms.interaction.strength;
                            (*particle).vel += normal * impulse * uniforms.dt;
                            if (relative_speed < 0.0) {
                                (*particle).vel -= normal * relative_speed * 0.5;
                            }
                        }
                    }
                }

                neighbor_index = particle_links[neighbor_index];
            }
        }
    }
}

fn apply_bounds_collision(particle: ptr<function, Particle>) {
    if (uniforms.collision.enabled == 0u) {
        return;
    }

    let extent = (*particle).size;
    let min_bound = uniforms.collision.bounds.xy + vec2<f32>(extent, extent);
    let max_bound = uniforms.collision.bounds.zw - vec2<f32>(extent, extent);

    if ((*particle).pos.x < min_bound.x) {
        (*particle).pos.x = min_bound.x;
        (*particle).vel.x = abs((*particle).vel.x) * uniforms.collision.restitution;
        (*particle).vel.y *= uniforms.collision.surface_friction;
    } else if ((*particle).pos.x > max_bound.x) {
        (*particle).pos.x = max_bound.x;
        (*particle).vel.x = -abs((*particle).vel.x) * uniforms.collision.restitution;
        (*particle).vel.y *= uniforms.collision.surface_friction;
    }

    if ((*particle).pos.y < min_bound.y) {
        (*particle).pos.y = min_bound.y;
        (*particle).vel.y = abs((*particle).vel.y) * uniforms.collision.restitution;
        (*particle).vel.x *= uniforms.collision.surface_friction;
    } else if ((*particle).pos.y > max_bound.y) {
        (*particle).pos.y = max_bound.y;
        (*particle).vel.y = -abs((*particle).vel.y) * uniforms.collision.restitution;
        (*particle).vel.x *= uniforms.collision.surface_friction;
    }
}

fn apply_circle_obstacle_collision(
    particle: ptr<function, Particle>,
    obstacle: CircleObstacle,
) {
    let combined_radius = obstacle.radius + (*particle).size;
    let to_particle = (*particle).pos - obstacle.center;
    let distance_sq = dot(to_particle, to_particle);
    if (distance_sq >= combined_radius * combined_radius) {
        return;
    }

    let speed = length((*particle).vel);
    var normal = vec2<f32>(0.0, -1.0);
    if (distance_sq > 0.000001) {
        normal = normalize(to_particle);
    } else if (speed > 0.0001) {
        normal = normalize(-(*particle).vel);
    }

    (*particle).pos = obstacle.center + normal * combined_radius;

    let normal_velocity = dot((*particle).vel, normal);
    if (normal_velocity >= 0.0) {
        return;
    }

    let tangent_velocity = (*particle).vel - normal * normal_velocity;
    (*particle).vel = tangent_velocity * uniforms.collision.surface_friction
        - normal * normal_velocity * uniforms.collision.restitution;
}

fn apply_circle_obstacle_collisions(particle: ptr<function, Particle>) {
    for (var i = 0u; i < uniforms.collision.circle_obstacle_count; i += 1u) {
        apply_circle_obstacle_collision(particle, circle_obstacles[i]);
    }
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    let cell_count = uniforms.interaction.grid_width * uniforms.interaction.grid_height;
    if (index >= cell_count) {
        return;
    }
    atomicStore(&cell_heads[index], INVALID_INDEX);
}

@compute @workgroup_size(64)
fn build_grid(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= uniforms.max_particles) {
        return;
    }

    let particle = particle_source[index];
    particle_links[index] = INVALID_INDEX;
    if (particle.life <= 0.0 || particle.max_life <= 0.0) {
        return;
    }

    let cell_index = grid_cell_index(particle.pos);
    let previous = atomicExchange(&cell_heads[cell_index], index);
    particle_links[index] = previous;
}

@compute @workgroup_size(64)
fn simulate_particles(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= uniforms.max_particles) {
        return;
    }

    var p = particle_source[index];
    var seed = uniforms.seed + index;

    if (p.life > 0.0) {
        let drag_factor = pow(uniforms.drag, uniforms.dt * 60.0);
        p.vel = p.vel * drag_factor;
        p.vel += (uniforms.gravity + uniforms.wind) * uniforms.dt;

        if (uniforms.turbulence > 0.0) {
            let jitter = (rand(&seed) - 0.5) * uniforms.turbulence * uniforms.dt;
            p.vel.x += jitter;
        }

        apply_particle_neighbor_interaction(index, &p);
        p.pos += p.vel * uniforms.dt;
        apply_bounds_collision(&p);
        apply_circle_obstacle_collisions(&p);
        p.rotation += p.rot_speed * uniforms.dt;
        p.life -= uniforms.dt;
    } else {
        let spawn_chance = uniforms.emit_rate * uniforms.dt / f32(uniforms.max_particles);

        if (rand(&seed) < spawn_chance) {
            p.pos = uniforms.emitter_pos + sample_emitter_offset(&seed);

            let speed = mix_f32(uniforms.speed_range.x, uniforms.speed_range.y, rand(&seed));
            let angle = mix_f32(uniforms.angle_range.x, uniforms.angle_range.y, rand(&seed));
            p.vel = vec2<f32>(cos(angle), sin(angle)) * speed;

            p.life = mix_f32(uniforms.life_range.x, uniforms.life_range.y, rand(&seed));
            p.max_life = p.life;
            p.size = mix_f32(uniforms.size_range.x, uniforms.size_range.y, rand(&seed));
            p.rotation = rand(&seed) * TAU;
            p.rot_speed = mix_f32(uniforms.spin_range.x, uniforms.spin_range.y, rand(&seed));
            p.color = vec4<f32>(1.0);
        }
    }

    particle_target[index] = p;
}

fn hash21_noise(p: vec2<f32>, seed: f32) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21) + vec2<f32>(seed * 0.137, seed * 0.293));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn value_noise_2d(p: vec2<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let a = hash21_noise(i + vec2<f32>(0.0, 0.0), seed);
    let b = hash21_noise(i + vec2<f32>(1.0, 0.0), seed);
    let c = hash21_noise(i + vec2<f32>(0.0, 1.0), seed);
    let d = hash21_noise(i + vec2<f32>(1.0, 1.0), seed);

    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn curl_potential(p: vec2<f32>, seed: f32) -> f32 {
    return value_noise_2d(p, seed) * 0.65
        + value_noise_2d(p * 2.13 + vec2<f32>(7.4, -3.1), seed + 13.7) * 0.35;
}

fn curl_noise_2d(p: vec2<f32>, seed: f32) -> vec2<f32> {
    let eps = 0.025;
    let dy = curl_potential(p + vec2<f32>(0.0, eps), seed)
        - curl_potential(p - vec2<f32>(0.0, eps), seed);
    let dx = curl_potential(p + vec2<f32>(eps, 0.0), seed)
        - curl_potential(p - vec2<f32>(eps, 0.0), seed);
    return vec2<f32>(dy, -dx) / (2.0 * eps);
}

fn block_hash_unit(x: u32, y: u32, seed: u32) -> f32 {
    let h = pcg_hash(x * 374761393u ^ y * 668265263u ^ seed * 1442695041u);
    return f32(h) / 4294967295.0;
}

fn sweep_projection(uv: vec2<f32>, dir: vec2<f32>) -> f32 {
    let denom = max(abs(dir.x) + abs(dir.y), 0.00001);
    return clamp(dot(uv - vec2<f32>(0.5, 0.5), dir) / denom + 0.5, 0.0, 1.0);
}

@compute @workgroup_size(64)
fn seed_from_texture(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    let total = tex_uniforms.grid_width * tex_uniforms.grid_height;
    if (index >= total) {
        return;
    }

    let bx = index % tex_uniforms.grid_width;
    let by = index / tex_uniforms.grid_width;
    let k = max(tex_uniforms.block_size_px, 1u);
    let max_x = i32(max(tex_uniforms.tex_width, 1u) - 1u);
    let max_y = i32(max(tex_uniforms.tex_height, 1u) - 1u);

    // Average premultiplied RGBA over up to a 3x3 sample sub-grid inside the k*k block
    // so thin strokes and text glyphs are captured reliably without requiring filterability.
    let taps = min(k, 3u);
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    for (var sy = 0u; sy < taps; sy += 1u) {
        let oy = (sy * k + k / (taps * 2u)) % k;
        let py = min(i32(by * k + oy), max_y);
        for (var sx = 0u; sx < taps; sx += 1u) {
            let ox = (sx * k + k / (taps * 2u)) % k;
            let px = min(i32(bx * k + ox), max_x);
            sum += textureLoad(source_texture, vec2<i32>(px, py), 0);
            count += 1.0;
        }
    }
    let avg = sum / max(count, 1.0);

    var seeded: SeedParticle;
    seeded.origin_uv = vec2<f32>(
        (f32(bx) + 0.5) / f32(tex_uniforms.grid_width),
        (f32(by) + 0.5) / f32(tex_uniforms.grid_height),
    );

    if (avg.a <= tex_uniforms.alpha_threshold) {
        seeded.start_delay = 10.0;
        seeded.lifetime = 0.0;
        seeded.size_jitter = 0.0;
        seeded.initial_rotation = 0.0;
        seeded.rot_speed = 0.0;
        seeded.seed_hash = 0u;
        seeded.color = vec4<f32>(0.0);
        seed_particles[index] = seeded;
        return;
    }

    let straight_rgb = avg.rgb / max(avg.a, 0.0001);
    seeded.color = vec4<f32>(straight_rgb, avg.a);

    var rng = pcg_hash(index ^ (tex_uniforms.seed * 2654435761u) ^ 0x9e3779b9u);
    if (tex_uniforms.has_custom_delays != 0u) {
        seeded.start_delay = custom_delays[index];
    } else {
        let proj = sweep_projection(seeded.origin_uv, tex_uniforms.sweep_direction);
        let jitter = block_hash_unit(bx, by, tex_uniforms.seed);
        seeded.start_delay = 0.001 + proj * tex_uniforms.sweep_spread + jitter * tex_uniforms.delay_jitter;
    }

    seeded.lifetime = max(
        mix_f32(tex_uniforms.lifetime_range.x, tex_uniforms.lifetime_range.y, rand(&rng)),
        0.001,
    );
    seeded.size_jitter = mix_f32(0.85, 1.25, rand(&rng));
    seeded.initial_rotation = rand(&rng) * TAU;
    seeded.rot_speed = mix_f32(-4.5, 4.5, rand(&rng));
    seeded.seed_hash = rng;
    seed_particles[index] = seeded;
}

@compute @workgroup_size(64)
fn simulate_texture_particles(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= uniforms.max_particles) {
        return;
    }

    let s = seed_particles[index];
    let elapsed = tex_uniforms.progress - s.start_delay;

    var p: Particle;
    if (s.lifetime <= 0.0 || elapsed <= 0.0 || elapsed >= s.lifetime) {
        p.pos = vec2<f32>(-10.0, -10.0);
        p.vel = vec2<f32>(0.0, 0.0);
        p.life = 0.0;
        p.max_life = 0.0;
        p.size = 0.0;
        p.rotation = 0.0;
        p.rot_speed = 0.0;
        p._pad0 = 0.0;
        p._pad1 = 0.0;
        p._pad2 = 0.0;
        p.color = vec4<f32>(0.0);
        particle_target[index] = p;
        return;
    }

    let u = clamp(elapsed / s.lifetime, 0.0, 1.0);
    let src_origin = tex_uniforms.source_rect.xy;
    let src_size = max(tex_uniforms.source_rect.zw, vec2<f32>(0.00001, 0.00001));
    var pos = src_origin + s.origin_uv * src_size;

    let vp = vec2<f32>(
        max(f32(uniforms.viewport_width), 1.0),
        max(f32(uniforms.viewport_height), 1.0),
    );
    let min_dim = min(vp.x, vp.y);
    let aspect_inv = vec2<f32>(min_dim / vp.x, min_dim / vp.y);

    // Match particle diameter in pixels to the source block footprint in the viewport.
    let block_out_px = max(
        src_size.x * vp.x / f32(max(tex_uniforms.grid_width, 1u)),
        src_size.y * vp.y / f32(max(tex_uniforms.grid_height, 1u)),
    );
    let base_size = (0.5 * block_out_px * tex_uniforms.particle_scale) / min_dim * s.size_jitter;

    // Deterministic curl-noise + upward drift + light gravity integration from t = 0 to elapsed.
    var rng = s.seed_hash;
    let burst_angle = rand(&rng) * TAU;
    let burst_mag = tex_uniforms.burst_speed * (0.4 + 0.6 * rand(&rng));
    var vel = tex_uniforms.drift * 0.45
        + vec2<f32>(cos(burst_angle), sin(burst_angle)) * burst_mag;

    let substeps = 12u;
    let step_dt = elapsed / f32(substeps);
    let field_seed = f32(tex_uniforms.seed & 1023u) * 0.17;
    for (var step = 0u; step < substeps; step += 1u) {
        let sample_p = (pos / max(aspect_inv, vec2<f32>(0.0001))) * tex_uniforms.curl_frequency;
        let curl = curl_noise_2d(sample_p, field_seed) * tex_uniforms.curl_strength;
        let target_vel = tex_uniforms.drift + curl;
        vel = mix(vel, target_vel, clamp(step_dt * 5.0, 0.0, 1.0)) + tex_uniforms.gravity * step_dt;
        pos += vel * aspect_inv * step_dt;
    }

    let fade = pow(max(1.0 - u, 0.0), tex_uniforms.fade_power);
    p.pos = pos;
    p.vel = vel;
    p.life = (1.0 - u) * s.lifetime;
    p.max_life = s.lifetime;
    p.size = base_size * mix_f32(1.0, tex_uniforms.size_end_scale, u);
    p.rotation = s.initial_rotation + s.rot_speed * elapsed;
    p.rot_speed = s.rot_speed;
    p._pad0 = 0.0;
    p._pad1 = 0.0;
    p._pad2 = 0.0;
    p.color = vec4<f32>(s.color.rgb, s.color.a * fade);
    particle_target[index] = p;
}
