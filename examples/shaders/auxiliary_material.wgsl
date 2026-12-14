struct Params {
    color_primary: vec4<f32>,
    color_secondary: vec4<f32>,
    seed: u32,
    scale: f32,
    roughness: f32,
    octaves: f32,
    persistence: f32,
    lacunarity: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(1) @binding(0)
var output_color: texture_storage_2d<rgba8unorm, write>;

@group(1) @binding(1)
var output_mask: texture_storage_2d<rgba8unorm, write>;

@group(2) @binding(0)
var<uniform> params: Params;

const PI: f32 = 3.14159265359;

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7)) + f32(params.seed) * 0.31) * 43758.5453);
}

fn noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    let blend = local * local * (3.0 - 2.0 * local);
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var position = p;
    var amplitude = 0.5;
    var total = 0.0;
    var weight = 0.0;

    for (var octave = 0u; octave < 5u; octave++) {
        if f32(octave) >= params.octaves {
            break;
        }
        total += noise(position) * amplitude;
        weight += amplitude;
        position *= params.lacunarity;
        amplitude *= params.persistence;
    }

    return total / max(weight, 0.0001);
}

fn knot_at(uv: vec2<f32>, center: vec2<f32>) -> vec2<f32> {
    let delta = (uv - center) * vec2<f32>(3.6, 21.0);
    let radius = length(delta);
    let influence = exp(-radius * 2.15);
    let rings = 0.5 + 0.5 * cos(radius * 47.0 + fbm(uv * 28.0) * 1.4);
    return vec2<f32>(influence, rings);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dimensions = textureDimensions(output_color);
    if gid.x >= dimensions.x || gid.y >= dimensions.y {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dimensions);
    let warped = fbm(vec2<f32>(uv.x * 7.0, uv.y * 13.0) + vec2<f32>(5.3, 1.7));
    let secondary_warp = fbm(vec2<f32>(uv.x * 13.0, uv.y * 5.0) + vec2<f32>(2.1, 8.4));

    let broad_phase = uv.y * 43.0
        + (warped - 0.5) * 5.5
        + sin(uv.x * 17.0 + secondary_warp * 3.0) * 0.48;
    let fine_phase = uv.y * 137.0
        + warped * 8.0
        + sin(uv.x * 31.0) * 0.28;

    let broad_lines = pow(abs(sin(broad_phase * 2.0 * PI)), 12.0);
    let fine_lines = pow(abs(sin(fine_phase * 2.0 * PI)), 20.0);

    let knot_a = knot_at(uv, vec2<f32>(0.24, 0.28));
    let knot_b = knot_at(uv, vec2<f32>(0.73, 0.68));
    let knot_c = knot_at(uv, vec2<f32>(0.49, 0.91));
    let knot_strength = max(knot_a.x, max(knot_b.x, knot_c.x));
    let knot_rings = max(
        knot_a.x * knot_a.y,
        max(knot_b.x * knot_b.y, knot_c.x * knot_c.y)
    );

    let cloudy_tone = clamp(
        0.34 + warped * 0.35 + secondary_warp * 0.12,
        0.0,
        1.0
    );
    var color = mix(params.color_primary.rgb, params.color_secondary.rgb, cloudy_tone);
    color = mix(color, params.color_primary.rgb * 0.56, broad_lines * 0.55 + fine_lines * 0.22);

    let knot_dark = params.color_primary.rgb * 0.34;
    let knot_ring_color = mix(knot_dark, params.color_secondary.rgb * 0.72, knot_rings);
    color = mix(color, knot_ring_color, knot_strength * 0.82);

    let pore = clamp(broad_lines * 0.55 + fine_lines * 0.35 + knot_strength * 0.25, 0.0, 1.0);
    let roughness = clamp(0.43 + pore * 0.27 + params.roughness * 0.08, 0.25, 0.88);

    textureStore(output_color, vec2<i32>(gid.xy), vec4<f32>(color, 1.0));
    textureStore(output_mask, vec2<i32>(gid.xy), vec4<f32>(roughness, roughness, roughness, 1.0));
}
