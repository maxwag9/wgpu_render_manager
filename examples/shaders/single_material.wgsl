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
var output_pattern: texture_storage_2d<rgba8unorm, write>;

@group(2) @binding(0)
var<uniform> params: Params;

const PI: f32 = 3.14159265359;

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7)) + f32(params.seed) * 0.19) * 43758.5453);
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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dimensions = textureDimensions(output_pattern);
    if gid.x >= dimensions.x || gid.y >= dimensions.y {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dimensions);
    let broad = fbm(uv * vec2<f32>(5.0, 4.0) + vec2<f32>(3.2, 8.1));
    let warp = fbm(uv * vec2<f32>(8.0, 6.0) + vec2<f32>(11.3, 2.4));
    let vein_coordinate = uv.x * 4.2 + uv.y * 1.65 + (warp - 0.5) * 0.34;
    let vein_wave = abs(sin(vein_coordinate * 2.0 * PI));
    let vein = exp(-vein_wave * 30.0);
    let fine_vein_wave = abs(sin((vein_coordinate * 2.35 + broad * 0.18) * 2.0 * PI));
    let fine_vein = exp(-fine_vein_wave * 52.0) * 0.24;

    let cloud = smoothstep(0.24, 0.78, broad * 0.72 + warp * 0.28);
    var color = mix(params.color_primary.rgb, params.color_secondary.rgb, cloud);
    color = mix(color, vec3<f32>(0.20, 0.17, 0.13), vein * 0.58);
    color = mix(color, vec3<f32>(0.58, 0.39, 0.20), fine_vein * 0.62);

    let subtle_grain = (noise(uv * 360.0 + vec2<f32>(1.7, 9.1)) - 0.5) * 0.018;
    color += vec3<f32>(subtle_grain);

    textureStore(output_pattern, vec2<i32>(gid.xy), vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
