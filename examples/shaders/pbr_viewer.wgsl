const PI: f32 = 3.14159265359;

struct ViewerUniforms {
    resolution: vec2<f32>,
    pan: vec2<f32>,
    zoom: f32,
    light_angle: f32,
    light_elevation: f32,
    texture_base: u32,
    texture_count: u32,
    padding: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@group(0) @binding(0)
var material_sampler: sampler;

@group(0) @binding(1)
var textures: binding_array<texture_2d<f32>, 16384>;

@group(1) @binding(0)
var<uniform> viewer: ViewerUniforms;

fn texture_lod(index: u32) -> f32 {
    let dimensions = vec2<f32>(textureDimensions(textures[index]));
    let panel_pixels = max(
        min(viewer.resolution.x / 4.0, viewer.resolution.y / 3.0)
            * viewer.zoom
            * 0.96,
        1.0
    );

    return max(
        log2(max(dimensions.x, dimensions.y) / panel_pixels),
        0.0
    );
}

fn sphere_texture_lod(index: u32) -> f32 {
    let dimensions = vec2<f32>(textureDimensions(textures[index]));
    let sphere_diameter = max(
        min(viewer.resolution.x / 4.0, viewer.resolution.y / 3.0)
            * viewer.zoom
            * 0.83,
        1.0
    );

    let texels_per_pixel = max(
        dimensions.x / (PI * sphere_diameter),
        dimensions.y * 2.0 / (PI * sphere_diameter)
    );

    return max(log2(texels_per_pixel), 0.0);
}

fn sample_texture(index: u32, coordinates: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(
        textures[index],
        material_sampler,
        coordinates,
        texture_lod(index)
    );
}

fn sample_sphere_texture(index: u32, coordinates: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(
        textures[index],
        material_sampler,
        coordinates,
        sphere_texture_lod(index)
    );
}

fn smith_g1_anisotropic(
    n_dot_v: f32,
    tangent_dot: f32,
    bitangent_dot: f32,
    alpha_t: f32,
    alpha_b: f32
) -> f32 {
    let projected = alpha_t * alpha_t * tangent_dot * tangent_dot
        + alpha_b * alpha_b * bitangent_dot * bitangent_dot;

    return 2.0 * n_dot_v / max(
        n_dot_v + sqrt(n_dot_v * n_dot_v + projected),
        0.001
    );
}

fn environment_color(
    direction: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    anisotropy_axis: vec3<f32>,
    anisotropy: f32
) -> vec3<f32> {
    let horizon = clamp(direction.y * 0.5 + 0.5, 0.0, 1.0);

    let sky = mix(
        vec3<f32>(0.012, 0.018, 0.034),
        vec3<f32>(0.22, 0.29, 0.42),
        smoothstep(0.0, 1.0, horizon)
    );

    let key_direction = normalize(vec3<f32>(
        cos(viewer.light_angle) * 0.55,
        sin(viewer.light_elevation) * 0.42 + 0.35,
        0.76
    ));

    let key_delta = direction - key_direction;
    let key_along = dot(key_delta, anisotropy_axis);
    let key_across = length(
        key_delta - anisotropy_axis * key_along
    );

    let key_width_along = mix(0.012, 0.12, roughness)
        * (1.0 + anisotropy * 1.8);

    let key_width_across = mix(0.005, 0.045, roughness)
        * (1.0 - anisotropy * 0.25);

    let key_shape = exp(
        -pow(key_along / key_width_along, 2.0)
        -pow(key_across / key_width_across, 2.0)
    );

    let fill_direction = normalize(vec3<f32>(
        -cos(viewer.light_angle + 1.4) * 0.55,
        0.35,
        -0.75
    ));

    let fill_shape = pow(
        max(dot(direction, fill_direction), 0.0),
        mix(110.0, 7.0, roughness)
    );

    let key_light = vec3<f32>(4.5, 2.7, 1.35) * key_shape;
    let fill_light = vec3<f32>(0.65, 0.82, 1.15) * fill_shape;

    return sky * f0 * 0.42
        + (key_light + fill_light) * f0 * (1.0 - roughness * 0.55);
}

fn tone_map(hdr: vec3<f32>) -> vec3<f32> {
    let numerator = hdr * (2.51 * hdr + vec3<f32>(0.03));
    let denominator = hdr * (2.43 * hdr + vec3<f32>(0.59))
        + vec3<f32>(0.14);

    return clamp(numerator / denominator, vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );

    var output: VertexOutput;
    output.position = vec4<f32>(positions[index], 0.0, 1.0);
    return output;
}

fn shade_sphere(screen_position: vec2<f32>) -> vec3<f32> {
    let radius = 0.83;
    let ray_origin = vec3<f32>(0.0, 0.0, 3.1);
    let ray_direction = normalize(vec3<f32>(
        screen_position.x,
        screen_position.y,
        -2.65
    ));

    let b = dot(ray_origin, ray_direction);
    let c = dot(ray_origin, ray_origin) - radius * radius;
    let discriminant = b * b - c;

    if discriminant <= 0.0 {
        let sky = mix(
            vec3<f32>(0.018, 0.023, 0.036),
            vec3<f32>(0.095, 0.12, 0.17),
            clamp(screen_position.y * 0.5 + 0.5, 0.0, 1.0)
        );

        let lamp_position = vec2<f32>(
            cos(viewer.light_angle) * 0.97,
            -sin(viewer.light_elevation) * 0.65 - 0.24
        );

        let lamp_distance = length(screen_position - lamp_position);
        let glow = exp(-lamp_distance * 13.0);
        let bulb = 1.0 - smoothstep(0.035, 0.065, lamp_distance);

        return sky + vec3<f32>(1.0, 0.68, 0.38)
            * (glow * 0.22 + bulb * 5.0);
    }

    let hit_distance = -b - sqrt(discriminant);
    let hit_position = ray_origin + ray_direction * hit_distance;
    let geometric_normal = normalize(hit_position);

    let longitude = atan2(geometric_normal.z, geometric_normal.x);
    let latitude = asin(clamp(geometric_normal.y, -1.0, 1.0));

    let uv = vec2<f32>(
        longitude / (2.0 * PI) + 0.5,
        latitude / PI + 0.5
    );

    let base_sample = sample_sphere_texture(
        viewer.texture_base,
        uv
    );

    let normal_sample = sample_sphere_texture(
        viewer.texture_base + 1u,
        uv
    ).xyz * 2.0 - 1.0;

    let surface = sample_sphere_texture(
        viewer.texture_base + 2u,
        uv
    );

    let anisotropy_coat = sample_sphere_texture(
        viewer.texture_base + 3u,
        uv
    );

    let metallic = clamp(surface.r, 0.0, 1.0);
    let roughness = clamp(surface.g, 0.045, 1.0);
    let ao = clamp(surface.b, 0.0, 1.0);

    let base_color = base_sample.rgb;

    let tangent = normalize(vec3<f32>(
        -sin(longitude),
        0.0,
        cos(longitude)
    ));

    let bitangent = normalize(cross(tangent, geometric_normal));

    let texture_normal = normalize(normal_sample);

    let normal = normalize(
        tangent * texture_normal.x
        + bitangent * texture_normal.y
        + geometric_normal * texture_normal.z
    );

    let anisotropy_angle = (
        anisotropy_coat.r - 0.5
    ) * (2.0 * PI);

    let anisotropy_direction = vec2<f32>(
        cos(anisotropy_angle),
        sin(anisotropy_angle)
    );

    let anisotropy_strength = clamp(
        anisotropy_coat.g,
        0.0,
        0.95
    );
    let anisotropy_world_direction = normalize(
        tangent * anisotropy_direction.x
        + bitangent * anisotropy_direction.y
    );

    let anisotropy_tangent = normalize(
        anisotropy_world_direction
        - normal * dot(anisotropy_world_direction, normal)
    );

    let anisotropy_bitangent = normalize(
        cross(normal, anisotropy_tangent)
    );

    let view_direction = normalize(ray_origin - hit_position);

    let light_position = vec3<f32>(
        cos(viewer.light_angle) * 3.0,
        sin(viewer.light_elevation) * 1.9 + 0.45,
        sin(viewer.light_angle) * 3.0
    );

    let to_light = light_position - hit_position;
    let distance_squared = max(dot(to_light, to_light), 0.25);

    let light_direction = normalize(to_light);
    let half_vector = normalize(view_direction + light_direction);

    let n_dot_v = max(dot(normal, view_direction), 0.001);
    let n_dot_l = max(dot(normal, light_direction), 0.0);
    let n_dot_h = max(dot(normal, half_vector), 0.0);
    let v_dot_h = max(dot(view_direction, half_vector), 0.0);

    let alpha = max(roughness * roughness, 0.002);
    let anisotropy_aspect = sqrt(
        max(1.0 - anisotropy_strength * 0.90, 0.10)
    );

    let alpha_t = max(alpha / anisotropy_aspect, 0.001);
    let alpha_b = max(alpha * anisotropy_aspect, 0.001);

    let h_t = dot(half_vector, anisotropy_tangent);
    let h_b = dot(half_vector, anisotropy_bitangent);

    let distribution_denominator = pow(h_t / alpha_t, 2.0)
        + pow(h_b / alpha_b, 2.0)
        + n_dot_h * n_dot_h;

    let distribution = 1.0 / max(
        PI * alpha_t * alpha_b
            * distribution_denominator * distribution_denominator,
        0.001
    );

    let v_t = dot(view_direction, anisotropy_tangent);
    let v_b = dot(view_direction, anisotropy_bitangent);
    let l_t = dot(light_direction, anisotropy_tangent);
    let l_b = dot(light_direction, anisotropy_bitangent);

    let geometry_v = smith_g1_anisotropic(
        n_dot_v,
        v_t,
        v_b,
        alpha_t,
        alpha_b
    );

    let geometry_l = smith_g1_anisotropic(
        n_dot_l,
        l_t,
        l_b,
        alpha_t,
        alpha_b
    );

    let geometry = geometry_v * geometry_l;

    let f0 = mix(
        vec3<f32>(0.04),
        base_color,
        metallic
    );

    let fresnel = f0
        + (vec3<f32>(1.0) - f0)
        * pow(1.0 - v_dot_h, 5.0);

    let specular = distribution
        * geometry
        * fresnel
        / max(4.0 * n_dot_v * n_dot_l, 0.001);

    let diffuse_weight = (vec3<f32>(1.0) - fresnel)
        * (1.0 - metallic);

    let diffuse = diffuse_weight * base_color / PI;

    let coat_weight = clamp(
        anisotropy_coat.b,
        0.0,
        1.0
    );

    let coat_roughness = clamp(
        anisotropy_coat.a,
        0.045,
        0.45
    );
    let coat_alpha = max(coat_roughness * coat_roughness, 0.002);
    let coat_alpha_squared = coat_alpha * coat_alpha;

    let coat_distribution_denominator = n_dot_h * n_dot_h
        * (coat_alpha_squared - 1.0) + 1.0;

    let coat_distribution = coat_alpha_squared / max(
        PI
        * coat_distribution_denominator
        * coat_distribution_denominator,
        0.001
    );

    let coat_k = (coat_roughness + 1.0)
        * (coat_roughness + 1.0) / 8.0;

    let coat_geometry_v = n_dot_v
        / (n_dot_v * (1.0 - coat_k) + coat_k);

    let coat_geometry_l = n_dot_l
        / (n_dot_l * (1.0 - coat_k) + coat_k);

    let coat_geometry = coat_geometry_v * coat_geometry_l;

    let coat_fresnel = 0.04
        + 0.96 * pow(1.0 - v_dot_h, 5.0);

    let coat_specular = coat_distribution
        * coat_geometry
        * coat_fresnel
        / max(4.0 * n_dot_v * n_dot_l, 0.001);

    let coat_fresnel_view = 0.04
        + 0.96 * pow(1.0 - n_dot_v, 5.0);

    let coat_fresnel_light = 0.04
        + 0.96 * pow(1.0 - n_dot_l, 5.0);

    let coat_attenuation = (
        1.0 - coat_weight * coat_fresnel_view
    ) * (
        1.0 - coat_weight * coat_fresnel_light
    );

    let light_color = vec3<f32>(1.0, 0.78, 0.55);
    let radiance = light_color * (18.0 / distance_squared);

    let direct = (
        (diffuse + specular) * coat_attenuation
        + coat_specular * coat_weight
    ) * radiance * n_dot_l;

    let reflected_direction = reflect(-view_direction, normal);

    let environment = environment_color(
        reflected_direction,
        roughness,
        f0,
        anisotropy_tangent,
        anisotropy_strength
    );

    let coat_environment = environment_color(
        reflected_direction,
        coat_roughness,
        vec3<f32>(0.04),
        anisotropy_tangent,
        0.0
    );

    let ambient = (
        base_color * (0.028 * ao)
        + environment * 0.78 * ao
            * (1.0 - coat_weight * coat_fresnel_view)
        + coat_environment * coat_weight * 0.65
    );

    let rim = pow(1.0 - n_dot_v, 3.0) * 0.035;

    let hdr = direct
        + ambient
        + vec3<f32>(0.12, 0.18, 0.28) * rim;

    return tone_map(hdr);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let screen_uv = input.position.xy / viewer.resolution;

    let canvas_uv = (screen_uv - vec2<f32>(0.5)) / viewer.zoom
        + vec2<f32>(0.5) - viewer.pan;

    if canvas_uv.x < 0.0 || canvas_uv.x >= 1.0
        || canvas_uv.y < 0.0 || canvas_uv.y >= 1.0 {
        return vec4<f32>(0.009, 0.012, 0.02, 1.0);
    }

    let grid = canvas_uv * vec2<f32>(4.0, 3.0);
    let cell = vec2<u32>(floor(grid));
    let panel = cell.y * 4u + cell.x;
    let local = fract(grid);

    let panel_aspect = viewer.resolution.x * 3.0
        / (viewer.resolution.y * 4.0);

    let square_scale = min(panel_aspect, 1.0);

    let square_position = (local - vec2<f32>(0.5))
        * vec2<f32>(panel_aspect, 1.0) / square_scale;

    let texture_uv = square_position + vec2<f32>(0.5);
    let in_square = all(abs(square_position) < vec2<f32>(0.48));

    var accent = vec3<f32>(0.32, 0.62, 0.82);

    switch panel {
        case 0u: { accent = vec3<f32>(0.35, 0.72, 0.63); }
        case 1u: { accent = vec3<f32>(0.35, 0.57, 0.95); }
        case 2u: { accent = vec3<f32>(0.83, 0.34, 0.22); }
        case 3u: { accent = vec3<f32>(0.88, 0.72, 0.30); }
        case 4u: { accent = vec3<f32>(0.38, 0.72, 0.48); }
        case 5u: { accent = vec3<f32>(0.66, 0.55, 0.86); }
        case 6u: { accent = vec3<f32>(0.34, 0.82, 0.83); }
        case 7u: { accent = vec3<f32>(0.90, 0.63, 0.32); }
        case 8u: { accent = vec3<f32>(0.72, 0.49, 0.34); }
        case 9u: { accent = vec3<f32>(0.96, 0.76, 0.38); }
        case 10u: { accent = vec3<f32>(0.75, 0.62, 0.34); }
        default: { accent = vec3<f32>(0.35, 0.52, 0.88); }
    }

    var color = vec3<f32>(0.025, 0.032, 0.047);

    if local.y < 0.075 {
        color = mix(
            vec3<f32>(0.035, 0.044, 0.06),
            accent * 0.52,
            0.25
        );

        if local.x < 0.045 {
            color = accent;
        }
    } else if in_square {
        switch panel {
            case 0u: {
                color = sample_texture(
                    viewer.texture_base,
                    texture_uv
                ).rgb;
            }
            case 1u: {
                color = sample_texture(
                    viewer.texture_base + 1u,
                    texture_uv
                ).rgb;
            }
            case 2u: {
                let surface = sample_texture(
                    viewer.texture_base + 2u,
                    texture_uv
                );
                color = vec3<f32>(surface.r);
            }
            case 3u: {
                let surface = sample_texture(
                    viewer.texture_base + 2u,
                    texture_uv
                );
                color = vec3<f32>(surface.g);
            }
            case 4u: {
                let surface = sample_texture(
                    viewer.texture_base + 2u,
                    texture_uv
                );
                color = vec3<f32>(surface.b);
            }
            case 5u: {
                let surface = sample_texture(
                    viewer.texture_base + 2u,
                    texture_uv
                );
                color = vec3<f32>(surface.a);
            }
            case 6u: {
                let map = sample_texture(
                    viewer.texture_base + 3u,
                    texture_uv
                );

                let angle = (map.r - 0.5) * (2.0 * PI);

                let direction = vec2<f32>(
                    cos(angle),
                    sin(angle)
                );

                color = vec3<f32>(
                    direction * 0.5 + 0.5,
                    map.g
                );
            }
            case 7u: {
                let map = sample_texture(
                    viewer.texture_base + 3u,
                    texture_uv
                );

                color = vec3<f32>(
                    map.b,
                    1.0 - map.a,
                    map.a
                );
            }
            case 8u: {
                let normal = sample_texture(
                    viewer.texture_base + 1u,
                    texture_uv
                );

                color = vec3<f32>(normal.a);
            }
            case 9u: {
                color = shade_sphere(square_position * 2.0);
            }
            case 10u: {
                if texture_uv.x < 0.5 {
                    color = sample_texture(
                        viewer.texture_base + viewer.texture_count,
                        vec2<f32>(texture_uv.x * 2.0, texture_uv.y)
                    ).rgb;
                } else {
                    color = sample_texture(
                        viewer.texture_base + viewer.texture_count + 1u,
                        vec2<f32>(
                            (texture_uv.x - 0.5) * 2.0,
                            texture_uv.y
                        )
                    ).rgb;
                }
            }
            default: {
                color = sample_texture(
                    viewer.texture_base + viewer.texture_count + 2u,
                    texture_uv
                ).rgb;
            }
        }
    }

    let edge = min(
        min(local.x, 1.0 - local.x),
        min(local.y, 1.0 - local.y)
    );

    if edge < 0.006 {
        color = mix(
            color,
            vec3<f32>(0.24, 0.29, 0.37),
            0.7
        );
    }

    return vec4<f32>(color, 1.0);
}