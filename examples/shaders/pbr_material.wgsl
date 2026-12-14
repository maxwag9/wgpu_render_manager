
const PI: f32 = 3.14159265359;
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
var output_base_color: texture_storage_2d<rgba8unorm, write>;

@group(1) @binding(1)
var output_normal: texture_storage_2d<rgba8unorm, write>;

@group(1) @binding(2)
var output_surface: texture_storage_2d<rgba8unorm, write>;

@group(1) @binding(3)
var output_anisotropy_coat: texture_storage_2d<rgba8unorm, write>;

@group(2) @binding(0)
var<uniform> params: Params;

fn hash21(p: vec2<f32>) -> f32 {
    return fract(
        sin(dot(p, vec2<f32>(127.1, 311.7)) + f32(params.seed) * 0.173)
        * 43758.5453
    );
}

fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));

    return mix(
        mix(a, b, u.x),
        mix(c, d, u.x),
        u.y
    );
}

fn fbm(p0: vec2<f32>) -> f32 {
    var p = p0;
    var amplitude = 0.5;
    var total = 0.0;
    var normalization = 0.0;

    let octave_count = u32(clamp(params.octaves, 1.0, 6.0));

    for (var octave = 0u; octave < 6u; octave += 1u) {
        if octave >= octave_count {
            break;
        }

        total += noise(p) * amplitude;
        normalization += amplitude;
        p = p * params.lacunarity + vec2<f32>(17.17, 9.23);
        amplitude *= params.persistence;
    }

    return total / max(normalization, 0.001);
}

fn circle_radius(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let min_dimension = f32(min(dimensions.x, dimensions.y));
    let aspect = vec2<f32>(dimensions) / min_dimension;
    let p = (uv - vec2<f32>(0.75, 0.3))
        * vec2<f32>(2.0, 1.0)
        * aspect;

    return length(p);
}

fn groove_width(dimensions: vec2<u32>) -> vec2<f32> {
    let min_dimension = f32(min(dimensions.x, dimensions.y));
    let half_width = max(2.0 / min_dimension, 0.0025);
    let antialias = max(0.75 / min_dimension, 0.0008);

    return vec2<f32>(half_width, antialias);
}

fn ring_mask(
    radius: f32,
    target_radius: f32,
    half_width: f32,
    antialias: f32
) -> f32 {
    return 1.0 - smoothstep(
        half_width - antialias,
        half_width + antialias,
        abs(radius - target_radius)
    );
}

fn groove_mask(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let widths = groove_width(dimensions);
    let radius = circle_radius(uv, dimensions);

    return ring_mask(radius, 0.30, widths.x, widths.y);
}

fn scratch_mask(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let min_dimension = f32(min(dimensions.x, dimensions.y));
    let seed_offset = f32(params.seed) * 0.071;

    let warp = (
        noise(vec2<f32>(
            uv.x * 7.0 + seed_offset,
            uv.y * 3.0 + seed_offset * 0.31
        )) - 0.5
    ) * 1.8;

    let phase = uv.y * min_dimension * 0.035 + warp;
    let line_distance = abs(fract(phase) - 0.5);
    let line = 1.0 - smoothstep(0.012, 0.052, line_distance);

    let segment = hash21(vec2<f32>(
        floor(uv.x * 64.0),
        floor(phase)
    ));

    return line * smoothstep(0.48, 0.76, segment);
}

fn brush_color(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let min_dimension = f32(min(dimensions.x, dimensions.y));
    let seed_offset = f32(params.seed) * 0.071;

    let coarse = noise(vec2<f32>(
        uv.x * 5.0 + seed_offset,
        uv.y * min_dimension * 0.075
    ));

    let fine = noise(vec2<f32>(
        uv.x * 21.0 + seed_offset * 0.37,
        uv.y * min_dimension * 0.48
    ));

    let micro = noise(vec2<f32>(
        uv.x * 57.0 + seed_offset * 0.19,
        uv.y * min_dimension * 1.15
    ));

    let scratches = scratch_mask(uv, dimensions);

    return (coarse - 0.5) * 0.018
        + (fine - 0.5) * 0.009
        + (micro - 0.5) * 0.004
        - scratches * 0.018;
}

fn brush_height(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let min_dimension = f32(min(dimensions.x, dimensions.y));
    let seed_offset = f32(params.seed) * 0.071;

    let coarse = noise(vec2<f32>(
        uv.x * 4.0 + seed_offset,
        uv.y * min_dimension * 0.085
    ));

    let fine = noise(vec2<f32>(
        uv.x * 17.0 + seed_offset * 0.37,
        uv.y * min_dimension * 0.51
    ));

    let micro = noise(vec2<f32>(
        uv.x * 43.0 + seed_offset * 0.19,
        uv.y * min_dimension * 1.1
    ));

    let scratches = scratch_mask(uv, dimensions);

    return (coarse - 0.5) * 0.00075
        + (fine - 0.5) * 0.00022
        + (micro - 0.5) * 0.00006
        - scratches * 0.00055;
}

fn engraving_height(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let radius = circle_radius(uv, dimensions);
    let widths = groove_width(dimensions);
    let distance = radius - 0.30;

    let groove = ring_mask(
        radius,
        0.30,
        widths.x,
        widths.y
    );

    let secondary_groove = ring_mask(
        radius,
        0.276,
        widths.x * 0.42,
        widths.y
    );

    let inner_bevel = exp(
        -pow((distance + widths.x) / (widths.y * 1.6), 2.0)
    );

    let outer_bevel = exp(
        -pow((distance - widths.x) / (widths.y * 1.6), 2.0)
    );

    return -groove * 0.018
        - secondary_groove * 0.006
        + inner_bevel * 0.0018
        + outer_bevel * 0.0012;
}

fn height_at(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    return 0.5
        + brush_height(uv, dimensions)
        + engraving_height(uv, dimensions);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dimensions = textureDimensions(output_base_color);

    if gid.x >= dimensions.x || gid.y >= dimensions.y {
        return;
    }

    let coords = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5))
        / vec2<f32>(dimensions);

    let texel = 1.0 / vec2<f32>(dimensions);
    let seed_offset = f32(params.seed) * 0.071;

    let radius = circle_radius(uv, dimensions);
    let widths = groove_width(dimensions);

    let groove = groove_mask(uv, dimensions);
    let secondary_groove = ring_mask(
        radius,
        0.276,
        widths.x * 0.42,
        widths.y
    );

    let scratches = scratch_mask(uv, dimensions);

    let macro_pattern = fbm(
        uv * vec2<f32>(
            params.scale * 1.7,
            params.scale * 1.35
        ) + vec2<f32>(seed_offset, seed_offset * 0.43)
    );

    let patina_field = fbm(
        uv * vec2<f32>(
            params.scale * 3.2,
            params.scale * 2.3
        ) + vec2<f32>(seed_offset + 29.0, seed_offset + 11.0)
    );

    let fine_pattern = fbm(
        uv * vec2<f32>(
            params.scale * 21.0,
            params.scale * 21.0
        ) + vec2<f32>(seed_offset + 43.0, seed_offset + 17.0)
    );

    let patina = smoothstep(0.68, 0.84, patina_field)
        * (1.0 - groove * 0.7);

    let polished = clamp(
        groove * 0.90
        + secondary_groove * 0.65
        + scratches * 0.15,
        0.0,
        1.0
    );

    let copper_patch = clamp(
        smoothstep(0.60, 0.80, macro_pattern) * 0.52
        + groove * 0.60,
        0.0,
        0.90
    );

    let grain = brush_color(uv, dimensions);

    let palette = mix(
        params.color_primary.rgb,
        params.color_secondary.rgb,
        copper_patch
    );

    let patinated_color = palette
        * mix(
            vec3<f32>(1.0),
            vec3<f32>(0.62, 0.83, 0.79),
            patina * 0.45
        );

    let base_color = patinated_color
        * (1.0 + grain * 1.6 + polished * 0.08);

    let height = height_at(uv, dimensions);
    let left = height_at(uv - vec2<f32>(texel.x, 0.0), dimensions);
    let right = height_at(uv + vec2<f32>(texel.x, 0.0), dimensions);
    let down = height_at(uv - vec2<f32>(0.0, texel.y), dimensions);
    let up = height_at(uv + vec2<f32>(0.0, texel.y), dimensions);

    let tangent_normal = normalize(vec3<f32>(
        -(right - left) * 110.0,
        -(up - down) * 110.0,
        1.0
    ));

    let encoded_normal = tangent_normal * 0.5 + 0.5;

    let metallic = clamp(
        0.98 - patina * 0.25,
        0.68,
        1.0
    );

    let roughness = clamp(
        0.18
        + params.roughness * 0.22
        + (fine_pattern - 0.5) * 0.05
        + scratches * 0.14
        + patina * 0.18
        - polished * 0.055,
        0.09,
        0.52
    );

    let ao = clamp(
        1.0
        - groove * 0.28
        - secondary_groove * 0.10
        - patina * 0.14,
        0.55,
        1.0
    );

    let surface = vec4<f32>(
        metallic,
        roughness,
        ao,
        height
    );

    let flow_noise = noise(vec2<f32>(
        uv.x * 8.0 + seed_offset,
        uv.y * 12.0 + seed_offset * 0.31
    ));

    let flow_angle = (flow_noise - 0.5) * 0.25;

    let anisotropy_strength = clamp(
        0.85
        - patina * 0.18
        - scratches * 0.12
        + (fine_pattern - 0.5) * 0.06,
        0.55,
        0.95
    );

    let coat_weight = clamp(
        0.24 + polished * 0.16 - patina * 0.18,
        0.04,
        0.42
    );

    let coat_roughness = clamp(
        0.09
        + scratches * 0.055
        + patina * 0.13
        + (fine_pattern - 0.5) * 0.025,
        0.055,
        0.32
    );

    let anisotropy_coat = vec4<f32>(
        flow_angle / (2.0 * PI) + 0.5,
        anisotropy_strength,
        coat_weight,
        coat_roughness
    );

    let detail = vec4<f32>(
        scratches,
        polished,
        patina,
        fine_pattern
    );

    textureStore(
        output_base_color,
        coords,
        vec4<f32>(base_color, 1.0)
    );

    textureStore(
        output_normal,
        coords,
        vec4<f32>(encoded_normal, scratches)
    );

    textureStore(
        output_surface,
        coords,
        surface
    );

    textureStore(
        output_anisotropy_coat,
        coords,
        anisotropy_coat
    );

}