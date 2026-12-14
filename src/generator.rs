#![allow(dead_code)]
//! ## Procedural texture shader contract
//!
//! Procedural textures are generated using WGSL compute shaders.
//! Each shader must follow this binding layout exactly:
//!
//! ### Bind group layout
//! - `@group(0) @binding(0)`
//!   - `texture_storage_2d<rgba8unorm, write>`
//!   - Destination texture for the current mip level
//!
//! - `@group(0) @binding(1)`
//!   - Uniform buffer containing [`TextureParams`]
//!
//! ### Entry point
//! ```wgsl
//! @compute
//! @workgroup_size(8, 8, 1)
//! fn main(@builtin(global_invocation_id) id: vec3<u32>) { ... }
//! ```
//!
//! ### Mip generation
//! The compute shader is dispatched once per mip level.
//! The destination texture view always refers to the current mip only.
//!
//! ### Resolution
//! The shader must infer pixel coordinates from
//! `global_invocation_id.xy` and must not write out of bounds.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use block_compression_skylines::{BC7Settings, CompressionVariant, GpuBlockCompressor};
use revision::revisioned;
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;
use wgpu::{Device, Queue, TextureView};
use crate::compute_system::{BufferSet, ComputePipelineOptions, ComputeSystem};

pub const NOTEX_SHADER: &str = r#"
// notex.wgsl - "No Texture" placeholder texture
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
var output: texture_storage_2d<rgba8unorm, write>;

@group(2) @binding(0)
var<uniform> params: Params;

fn get_pixel(char_id: i32, x: i32, y: i32) -> f32 {
    if (x < 0 || x > 4 || y < 0 || y > 6) {
        return 0.0;
    }

    var rows: array<u32, 7>;

    switch char_id {
        case 0: {
            rows = array<u32, 7>(17u, 17u, 17u, 19u, 21u, 25u, 17u);
        }
        case 1: {
            rows = array<u32, 7>(14u, 17u, 17u, 17u, 17u, 17u, 14u);
        }
        case 2: {
            rows = array<u32, 7>(4u, 4u, 4u, 4u, 4u, 4u, 31u);
        }
        case 3: {
            rows = array<u32, 7>(31u, 16u, 16u, 30u, 16u, 16u, 31u);
        }
        case 4: {
            rows = array<u32, 7>(17u, 10u, 4u, 4u, 4u, 10u, 17u);
        }
        default: {
            return 0.0;
        }
    }

    return f32((rows[y] >> u32(4 - x)) & 1u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(output);

    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }

    let uv = vec2<f32>(f32(gid.x), f32(gid.y))
        / vec2<f32>(f32(size.x), f32(size.y));

    let checker_size = 8.0;
    let cx = i32(floor(uv.x * checker_size));
    let cy = i32(floor(uv.y * checker_size));
    let checker = ((cx + cy) % 2) == 0;

    var bg_color = params.color_primary.rgb;

    if (checker) {
        bg_color *= 0.7;
    }

    let text_width = 33.0;
    let text_height = 7.0;
    let char_width = 5.0;
    let char_spacing = 2.0;
    let char_pitch = char_width + char_spacing;

    let text_scale = f32(min(size.x, size.y)) * 0.6 / text_width;

    let center = vec2<f32>(0.5, 0.5);
    let text_uv = (uv - center)
        * vec2<f32>(f32(size.x), f32(size.y))
        / text_scale;

    let tx = text_uv.x + text_width * 0.5;
    let ty = -text_uv.y + text_height * 0.5;

    let char_idx = i32(floor(tx / char_pitch));
    let local_x = i32(tx - f32(char_idx) * char_pitch);
    let local_y = i32(ty);

    var text = 0.0;

    if (local_x < i32(char_width) && char_idx >= 0 && char_idx < 5) {
        text = get_pixel(char_idx, local_x, local_y);
    }

    let color = mix(bg_color, params.color_secondary.rgb, text);

    textureStore(output, vec2<i32>(gid.xy), vec4(color, 1.0));
}
"#;

















const ALPHA_TEST_THRESHOLD: f32 = 0.5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DownsampleParams {
    alpha_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CoverageParams {
    threshold: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

const DOWNSAMPLE_SHADER_TEMPLATE: &str = r#"
struct DownsampleParams {
    alpha_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(1) @binding(0)
var destination_texture: texture_storage_2d<$FORMAT$, write>;

@group(2) @binding(0)
var<uniform> params: DownsampleParams;

fn load_source(position: vec2<i32>, size: vec2<u32>) -> vec4<f32> {
    let max_position = vec2<i32>(size) - vec2<i32>(1);
    return textureLoad(
        source_texture,
        clamp(position, vec2<i32>(0), max_position),
        0
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let destination_size = textureDimensions(destination_texture);

    if (gid.x >= destination_size.x || gid.y >= destination_size.y) {
        return;
    }

    let source_size = textureDimensions(source_texture);
    let source_position = vec2<i32>(gid.xy * 2u);

    let a = load_source(source_position, source_size);
    let b = load_source(source_position + vec2<i32>(1, 0), source_size);
    let c = load_source(source_position + vec2<i32>(0, 1), source_size);
    let d = load_source(source_position + vec2<i32>(1, 1), source_size);

    let alpha_sum = a.a + b.a + c.a + d.a;

    var rgb: vec3<f32>;

    if (alpha_sum > 0.000001) {
        rgb = (
            a.rgb * a.a +
            b.rgb * b.a +
            c.rgb * c.a +
            d.rgb * d.a
        ) / alpha_sum;
    } else {
        rgb = (a.rgb + b.rgb + c.rgb + d.rgb) * 0.25;
    }

    let alpha = clamp(alpha_sum * 0.25 * params.alpha_scale, 0.0, 1.0);

    textureStore(
        destination_texture,
        vec2<i32>(gid.xy),
        vec4<f32>(rgb, alpha)
    );
}
"#;

const COVERAGE_SHADER: &str = r#"
struct CoverageParams {
    threshold: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(2) @binding(0)
var<storage, read_write> coverage_counter: atomic<u32>;

@group(2) @binding(1)
var<uniform> params: CoverageParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(source_texture);

    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }

    let value = textureLoad(source_texture, vec2<i32>(gid.xy), 0);

    if (value.a > params.threshold) {
        atomicAdd(&coverage_counter, 1u);
    }
}
"#;

















const DOWNSAMPLE_PIPELINE_KEY: &str = "__downsample__";
const COVERAGE_PIPELINE_KEY: &str = "__coverage__";
const ALPHA_PRESERVING_DOWNSAMPLE_PIPELINE_KEY: &str = "__alpha_preserving_downsample__";

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AlphaPreservingParams {
    base_pixel_count: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

const DOWNSAMPLE_SHADER: &str = include_str!("shaders/downsample.wgsl");
const ALPHA_PRESERVING_DOWNSAMPLE_SHADER: &str =
    include_str!("shaders/downsample_alpha_preserving.wgsl");

fn storage_format_wgsl(format: wgpu::TextureFormat) -> Option<&'static str> {
    use wgpu::TextureFormat::*;

    match format {
        R8Unorm => Some("r8unorm"),
        Rg8Unorm => Some("rg8unorm"),
        Rgba8Unorm => Some("rgba8unorm"),
        Rgba8Snorm => Some("rgba8snorm"),
        R16Float => Some("r16float"),
        Rg16Float => Some("rg16float"),
        Rgba16Float => Some("rgba16float"),
        R32Float => Some("r32float"),
        Rg32Float => Some("rg32float"),
        Rgba32Float => Some("rgba32float"),
        _ => None,
    }
}

fn format_has_alpha(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Rgba8Snorm
            | wgpu::TextureFormat::Rgba16Float
            | wgpu::TextureFormat::Rgba32Float
    )
}

fn texture_mip_view(texture: &wgpu::Texture, mip: u32) -> TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: mip,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

/// Parameters passed to procedural texture generation shaders.
///
/// This struct is uploaded to the GPU as a uniform buffer and must
/// match the expected WGSL layout exactly.
///
/// ## GPU layout
/// - Bound at `@group(0) @binding(1)`
/// - `#[repr(C)]` and `bytemuck::Pod` for safe GPU transfer
///
/// ## Usage
/// These parameters are typically used for noise-based or procedural
/// texture generation (colors, scale, octaves, etc.).
///
/// Padding fields are included to satisfy GPU alignment requirements. AI slop docs, but good enough.
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[revisioned(revision = 1)]
pub struct TextureParams {
    pub color_primary: [f32; 4],
    pub color_secondary: [f32; 4],
    pub seed: u32,
    pub scale: f32,
    pub roughness: f32,
    pub octaves: f32,
    pub persistence: f32,
    pub lacunarity: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

impl Default for TextureParams {
    fn default() -> Self {
        Self {
            color_primary: [0.0, 0.0, 0.0, 1.0],   // Black
            color_secondary: [1.0, 0.0, 1.0, 1.0], // Magenta
            seed: 0,
            scale: 1.0,
            roughness: 0.5,
            octaves: 4.0,
            persistence: 0.5,
            lacunarity: 2.0,
            _pad0: 0.0,
            _pad1: 0.0,
        }
    }
}

impl TextureParams {
    /// Set the random seed used by the shader.
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }
    /// Set the texture scale or frequency.
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }
    /// Set the roughness parameter.
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }
    /// Set the primary color.
    pub fn with_primary_color(mut self, color: [f32; 4]) -> Self {
        self.color_primary = color;
        self
    }
    /// Set the secondary color.
    pub fn with_secondary_color(mut self, color: [f32; 4]) -> Self {
        self.color_secondary = color;
        self
    }
    /// Set the number of noise octaves.
    pub fn with_octaves(mut self, octaves: f32) -> Self {
        self.octaves = octaves;
        self
    }
    /// Set the persistence factor between octaves.
    pub fn with_persistence(mut self, persistence: f32) -> Self {
        self.persistence = persistence;
        self
    }
    /// Set the lacunarity factor between octaves.
    pub fn with_lacunarity(mut self, lacunarity: f32) -> Self {
        self.lacunarity = lacunarity;
        self
    }
}

impl PartialEq for TextureParams {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed
            && self.scale.to_bits() == other.scale.to_bits()
            && self.roughness.to_bits() == other.roughness.to_bits()
            && self.octaves.to_bits() == other.octaves.to_bits()
            && self.persistence.to_bits() == other.persistence.to_bits()
            && self.lacunarity.to_bits() == other.lacunarity.to_bits()
            && self.color_primary.iter().zip(&other.color_primary).all(|(a, b)| a.to_bits() == b.to_bits())
            && self.color_secondary.iter().zip(&other.color_secondary).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for TextureParams {}

impl Hash for TextureParams {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.seed.hash(state);
        self.scale.to_bits().hash(state);
        self.roughness.to_bits().hash(state);
        self.octaves.to_bits().hash(state);
        self.persistence.to_bits().hash(state);
        self.lacunarity.to_bits().hash(state);
        for c in &self.color_primary {
            c.to_bits().hash(state);
        }
        for c in &self.color_secondary {
            c.to_bits().hash(state);
        }
    }
}
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[revisioned(revision = 1)]
pub enum MipmapMode {
    /// No mipmapping, single mip texture.
    None,
    #[default]
    /// Every mip level is procedurally generated at the mips' resolution
    Generate,
    /// Texture is procedurally generated once at mip 0, then each subsequent mip is a straight box-filter downsample (alpha-weighted color, plain-averaged alpha) of the mip above it.
    GenerateDownsample,
    /// Same as GenerateDownsample, but after each mip is produced its alpha coverage (fraction of texels above ALPHA_TEST_THRESHOLD (0.5)) is measured via a GPU atomic counter and compared against mip 0's coverage.
    ///
    /// The alpha channel is then rescaled (never reduced) and the mip regenerated, iterating up to 3 times to converge coverage toward the base mips' ratio, this is what keeps leaf silhouettes from thinning out at distance.
    ///
    /// Useful for leaves of trees.
    AlphaPreserving
}
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[revisioned(revision = 1)]
pub enum TextureCompressionMode {
    #[default]
    None,
    Bc7,
    Bc7Opaque,
}

impl TextureCompressionMode {
    fn variant(self) -> Option<CompressionVariant> {
        match self {
            Self::None => None,
            Self::Bc7 => Some(CompressionVariant::BC7(BC7Settings::alpha_fast())),
            Self::Bc7Opaque => Some(CompressionVariant::BC7(BC7Settings::opaque_fast())),
        }
    }
}
/// Key used for procedural texture caching.
///
/// Textures are uniquely identified by:
/// - Shader ID
/// - Texture parameters
/// - Output resolution
///
/// Identical keys will always reuse the same cached texture.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Hash)]
#[revisioned(revision = 3)]
pub struct TextureKey {
    pub shader_id: PathBuf,
    pub params: TextureParams,
    pub resolution: u32,
    #[revision(start = 2)]
    pub mipmap_mode: MipmapMode,
    #[revision(start = 3)]
    pub compression: TextureCompressionMode,
}
impl Default for TextureKey {
    fn default() -> Self {
        Self::notex()
    }
}
impl TextureKey {
    pub fn new(shader_id: impl Into<PathBuf>, params: TextureParams, resolution: u32, mipmap_mode: MipmapMode, compression: TextureCompressionMode) -> Self {
        Self {
            shader_id: shader_id.into(),
            params,
            resolution,
            mipmap_mode,
            compression
        }
    }
    pub fn notex() -> Self {
        Self {
            shader_id: PathBuf::from_str("notex").unwrap_or_default(),
            params: TextureParams::default(),
            resolution: 256,
            mipmap_mode: MipmapMode::Generate,
            compression: TextureCompressionMode::Bc7,
        }
    }
    pub fn with_compression(mut self, compression: TextureCompressionMode) -> Self {
        self.compression = compression;
        self
    }

}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureOutputDescriptor {
    pub name: String,
    pub format: wgpu::TextureFormat,
}

impl TextureOutputDescriptor {
    pub fn new(name: impl Into<String>, format: wgpu::TextureFormat) -> Self {
        Self {
            name: name.into(),
            format,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProceduralTextureShader {
    pub shader_id: PathBuf,
    pub outputs: Vec<TextureOutputDescriptor>,
    pub workgroup_size: [u32; 3],
    source: Option<String>,
}

impl ProceduralTextureShader {
    pub fn new(shader_id: impl Into<PathBuf>) -> Self {
        Self {
            shader_id: shader_id.into(),
            outputs: Vec::new(),
            workgroup_size: [8, 8, 1],
            source: None,
        }
    }

    pub fn from_wgsl(
        shader_id: impl Into<PathBuf>,
        source: impl Into<String>,
    ) -> Self {
        Self {
            shader_id: shader_id.into(),
            outputs: Vec::new(),
            workgroup_size: [8, 8, 1],
            source: Some(source.into()),
        }
    }

    pub fn output(
        mut self,
        name: impl Into<String>,
        format: wgpu::TextureFormat,
    ) -> Self {
        self.outputs.push(TextureOutputDescriptor::new(name, format));
        self
    }

    pub fn with_workgroup_size(mut self, size: [u32; 3]) -> Self {
        self.workgroup_size = size;
        self
    }

    pub fn output_index(&self, name: &str) -> Option<u32> {
        self.outputs
            .iter()
            .position(|output| output.name == name)
            .and_then(|index| u32::try_from(index).ok())
    }

    pub fn outputs(&self) -> &[TextureOutputDescriptor] {
        &self.outputs
    }
}

pub struct GeneratedTextureOutput {
    name: String,
    texture: wgpu::Texture,
    view: TextureView,
}

impl GeneratedTextureOutput {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn view(&self) -> &TextureView {
        &self.view
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
}

pub struct ProceduralTextureSet {
    outputs: Vec<GeneratedTextureOutput>,
}

impl ProceduralTextureSet {
    pub fn outputs(&self) -> &[GeneratedTextureOutput] {
        &self.outputs
    }

    pub fn output(&self, name: &str) -> Option<&TextureView> {
        self.outputs
            .iter()
            .find(|output| output.name == name)
            .map(|output| &output.view)
    }

    pub fn output_index(&self, name: &str) -> Option<u32> {
        self.outputs
            .iter()
            .position(|output| output.name == name)
            .and_then(|index| u32::try_from(index).ok())
    }
}


struct ComputePipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// GPU-based procedural texture generator.
///
/// Textures are generated using WGSL compute shaders and cached
/// to avoid redundant computation.
///
/// ## Caching behavior
/// - Pipelines are cached per shader ID
/// - Generated textures are cached per [`TextureKey`]
/// - Identical keys always return the same texture view
///
/// ## Mip generation
/// All mip levels are generated on the GPU in a single compute pass,
/// with one dispatch per mip level.
pub struct TextureGenerator {
    device: Device,
    queue: Queue,
    shader_definitions: HashMap<PathBuf, ProceduralTextureShader>,
    cache: HashMap<TextureKey, ProceduralTextureSet>,
    bc7_compressor: Option<GpuBlockCompressor>,
}

impl TextureGenerator {
    /// Create a new `TextureGenerator`.
    ///
    /// Procedural texture shaders will be loaded from `{shader_dir}/{material_name.to_lowercase()}.wgsl`.
    pub fn new(device: Device, queue: Queue) -> Self {
        let mut shader_definitions = HashMap::new();

        shader_definitions.insert(
            PathBuf::from("notex"),
            ProceduralTextureShader::from_wgsl("notex", NOTEX_SHADER)
                .output("color", wgpu::TextureFormat::Rgba8Unorm),
        );

        Self {
            device,
            queue,
            shader_definitions,
            cache: HashMap::new(),
            bc7_compressor: None,
        }
    }
    pub fn required_device_features() -> wgpu::Features {
        wgpu::Features::TEXTURE_COMPRESSION_BC
    }

    /// Clear all cached textures.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Reload all procedural texture shaders and invalidate caches.
    pub fn reload_shaders(&mut self) {
        self.cache.clear();
    }

    /// Check if a texture is cached.
    pub fn is_cached(&self, key: &TextureKey) -> bool {
        self.cache.contains_key(key)
    }

    fn compress_bc7(
        &mut self,
        key: &TextureKey,
        source: &wgpu::Texture,
        mip_count: u32,
    ) -> Option<(wgpu::Texture, TextureView)> {
        let Some(variant) = key.compression.variant() else {
            tracing::warn!(
            "[Texture Generator] No BC7 compression variant available for {:?}. Falling back to no compression.",
            key.shader_id
        );
            return None;
        };

        if !self.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
            tracing::warn!(
            "[Texture Generator] BC7 compression requested for {:?}, but TEXTURE_COMPRESSION_BC is unavailable. Falling back to no compression.",
            key.shader_id
        );
            return None;
        }

        if mip_count == 0 {
            tracing::warn!(
            "[Texture Generator] BC7 compression requested for {:?}, but the mip count is zero. Falling back to no compression.",
            key.shader_id
        );
            return None;
        }

        let device = &self.device;
        let max_storage_binding_size = device.limits().max_storage_buffer_binding_size as u64;
        let max_buffer_size = device.limits().max_buffer_size;

        let mut mip_sizes = Vec::with_capacity(mip_count as usize);

        for mip in 0..mip_count {
            let mip_width = (key.resolution >> mip).max(1);
            let mip_height = mip_width;

            if mip_width < 4 || mip_width % 4 != 0 {
                tracing::warn!(
                "[Texture Generator] BC7 compression requested for {:?}, but mip {} has incompatible dimensions {}x{}. Falling back to no compression.",
                key.shader_id,
                mip,
                mip_width,
                mip_height
            );
                return None;
            }

            let buffer_size = variant.blocks_byte_size(mip_width, mip_height) as u64;

            if buffer_size == 0
                || buffer_size > max_storage_binding_size
                || buffer_size > max_buffer_size
            {
                tracing::warn!(
                "[Texture Generator] BC7 compression requested for {:?}, but mip {} requires a {} byte buffer, exceeding device limits (storage binding: {}, buffer: {}). Falling back to no compression.",
                key.shader_id,
                mip,
                buffer_size,
                max_storage_binding_size,
                max_buffer_size
            );
                return None;
            }

            mip_sizes.push((mip_width, mip_height, buffer_size));
        }

        let compressed_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("BC7 procedural texture {:?}", key.shader_id)),
            size: wgpu::Extent3d {
                width: key.resolution,
                height: key.resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bc7RgbaUnorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let compressor = self.bc7_compressor.get_or_insert_with(|| {
            GpuBlockCompressor::new(device.clone(), self.queue.clone())
        });

        let mut mip_buffers = Vec::with_capacity(mip_count as usize);

        for (mip, &(mip_width, mip_height, buffer_size)) in mip_sizes.iter().enumerate() {
            let source_view = source.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: mip as u32,
                mip_level_count: Some(1),
                ..Default::default()
            });

            let compressed_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("BC7 compressed mip blocks"),
                size: buffer_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            compressor.add_compression_task(
                variant,
                &source_view,
                mip_width,
                mip_height,
                &compressed_buffer,
                None,
                None,
            );

            mip_buffers.push(compressed_buffer);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("BC7 texture compression and upload"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BC7 compression pass"),
                timestamp_writes: None,
            });
            compressor.compress(&mut pass);
        }

        for (mip, compressed_buffer) in mip_buffers.iter().enumerate() {
            let mip = mip as u32;
            let (mip_width, mip_height, _) = mip_sizes[mip as usize];
            let bytes_per_row = variant.bytes_per_row(mip_width);
            let block_rows = mip_height / 4;

            if bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 0 || block_rows == 1 {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: compressed_buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: (block_rows > 1).then_some(bytes_per_row),
                            rows_per_image: (block_rows > 1).then_some(block_rows),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &compressed_texture,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: mip_width,
                        height: mip_height,
                        depth_or_array_layers: 1,
                    },
                );
            } else {
                for block_row in 0..block_rows {
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: compressed_buffer,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: (block_row * bytes_per_row) as u64,
                                bytes_per_row: None,
                                rows_per_image: None,
                            },
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &compressed_texture,
                            mip_level: mip,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: block_row * 4,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: mip_width,
                            height: 4,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        let view = compressed_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Some((compressed_texture, view))
    }

    pub fn gpu_memory_usage_bytes(&self) -> u64 {
        self.cache
            .values()
            .flat_map(|set| set.outputs.iter())
            .map(|output| {
                (0..output.texture.mip_level_count())
                    .map(|mip| texture_mip_size_bytes(&output.texture, mip))
                    .sum::<u64>()
            })
            .sum()
    }

    pub fn gpu_memory_usage_uncompressed_bytes(&self) -> u64 {
        self.cache
            .values()
            .flat_map(|set| set.outputs.iter())
            .map(|output| {
                (0..output.texture.mip_level_count())
                    .map(|mip| {
                        let texture = &output.texture;
                        let width = (texture.width() >> mip).max(1) as u64;
                        let height = (texture.height() >> mip).max(1) as u64;

                        match texture.format() {
                            wgpu::TextureFormat::Bc7RgbaUnorm
                            | wgpu::TextureFormat::Bc7RgbaUnormSrgb => {
                                width * height * 4
                            }
                            _ => texture_mip_size_bytes(texture, mip),
                        }
                    })
                    .sum::<u64>()
            })
            .sum()
    }

    pub fn uncompressed_texture_keys(&self) -> Vec<&TextureKey> {
        self.cache
            .iter()
            .filter_map(|(key, set)| {
                set.outputs
                    .iter()
                    .any(|output| {
                        !matches!(
                        output.texture.format(),
                        wgpu::TextureFormat::Bc7RgbaUnorm
                            | wgpu::TextureFormat::Bc7RgbaUnormSrgb
                    )
                    })
                    .then_some(key)
            })
            .collect()
    }

    pub(crate) fn register_procedural_texture_shader(
        &mut self,
        shader: ProceduralTextureShader,
    ) -> Result<(), String> {
        if shader.outputs.is_empty() {
            return Err(
                "A procedural texture shader must have at least one output.".into(),
            );
        }

        if shader.outputs.len()
            > self.device.limits().max_storage_textures_per_shader_stage as usize
        {
            return Err(format!(
                "Shader requests {} storage texture outputs, but the device supports at most {} per shader stage.",
                shader.outputs.len(),
                self.device.limits().max_storage_textures_per_shader_stage
            ));
        }

        if shader.workgroup_size[0] == 0
            || shader.workgroup_size[1] == 0
            || shader.workgroup_size[2] != 1
        {
            return Err(
                "2D procedural shaders require nonzero X/Y workgroup dimensions and a Z dimension of 1."
                    .into(),
            );
        }

        let mut names = HashSet::new();

        for output in &shader.outputs {
            if output.name.trim().is_empty() {
                return Err("Texture output names cannot be empty.".into());
            }

            if !names.insert(output.name.as_str()) {
                return Err(format!(
                    "Duplicate texture output name: {}",
                    output.name
                ));
            }
            if !crate::compute_system::is_storage_compatible(output.format) {
                return Err(format!(
                    "Output '{}' uses {:?}, which is not supported as a storage texture.",
                    output.name,
                    output.format
                ));
            }
            let format_features = output.format.guaranteed_format_features(self.device.features());

            if !format_features.allowed_usages.contains(wgpu::TextureUsages::STORAGE_BINDING) {
                return Err(format!(
                    "Output '{}' uses {:?}, which cannot be used as a storage texture with the enabled device features.",
                    output.name,
                    output.format
                ));
            }
            let sample_type = output.format.sample_type(
                Some(wgpu::TextureAspect::All),
                Some(self.device.features()),
            );

            if !matches!(
                sample_type,
                Some(wgpu::TextureSampleType::Float { filterable: true })
            ) {
                return Err(format!(
                    "Output '{}' uses {:?}, which is incompatible with the filterable floating-point texture binding array.",
                    output.name,
                    output.format
                ));
            }
        }

        match self.shader_definitions.get(&shader.shader_id) {
            Some(existing) if existing == &shader => Ok(()),
            Some(_) => Err(format!(
                "A different output layout or shader source is already registered for {:?}.",
                shader.shader_id
            )),
            None => {
                self.shader_definitions
                    .insert(shader.shader_id.clone(), shader);

                Ok(())
            }
        }
    }

    pub(crate) fn output_count(&self, shader_id: &Path) -> Option<usize> {
        self.shader_definitions
            .get(shader_id)
            .map(|shader| shader.outputs.len())
    }

    pub fn output_index(
        &self,
        shader_id: &Path,
        output_name: &str,
    ) -> Option<u32> {
        self.shader_definitions
            .get(shader_id)?
            .output_index(output_name)
    }

    pub(crate) fn get_or_create_set(
        &mut self,
        key: &TextureKey,
        compute_system: &mut ComputeSystem,
        defines: &HashMap<String, bool>,
    ) -> Result<&ProceduralTextureSet, String> {
        if !self.cache.contains_key(key) {
            self.generate_set(key, compute_system, defines)?;
        }

        Ok(self.cache.get(key).unwrap())
    }

    fn generate_set(
        &mut self,
        key: &TextureKey,
        compute_system: &mut ComputeSystem,
        defines: &HashMap<String, bool>,
    ) -> Result<(), String> {
        let shader = self
            .shader_definitions
            .get(&key.shader_id)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "No procedural texture shader registered for {:?}.",
                    key.shader_id
                )
            })?;

        if key.resolution == 0 {
            return Err("Texture resolution cannot be zero.".into());
        }

        if key.compression != TextureCompressionMode::None
            && shader
            .outputs
            .iter()
            .any(|output| output.format != wgpu::TextureFormat::Rgba8Unorm)
        {
            return Err(
                "BC7 compression requires every output in the set to use Rgba8Unorm."
                    .into(),
            );
        }

        if !matches!(key.mipmap_mode, MipmapMode::None | MipmapMode::Generate) {
            for output in &shader.outputs {
                if storage_format_wgsl(output.format).is_none() {
                    return Err(format!(
                        "Mipmap mode {:?} does not support output '{}' with format {:?}.",
                        key.mipmap_mode,
                        output.name,
                        output.format
                    ));
                }
            }
        }

        let size = wgpu::Extent3d {
            width: key.resolution,
            height: key.resolution,
            depth_or_array_layers: 1,
        };

        let full_mip_count = match key.mipmap_mode {
            MipmapMode::None => 1,
            MipmapMode::Generate
            | MipmapMode::GenerateDownsample
            | MipmapMode::AlphaPreserving => {
                size.max_mips(wgpu::TextureDimension::D2)
            }
        };

        let compression_requested = key.compression != TextureCompressionMode::None;
        let compression_resolution_valid =
            key.resolution >= 4 && key.resolution % 4 == 0;

        let compression_enabled = compression_requested
            && compression_resolution_valid
            && self
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);

        let mip_count = if compression_enabled {
            (0..full_mip_count)
                .take_while(|mip| {
                    let dimension = (key.resolution >> mip).max(1);
                    dimension >= 4 && dimension % 4 == 0
                })
                .count() as u32
        } else {
            full_mip_count
        };

        if compression_requested && !compression_enabled {
            tracing::warn!(
            "[Texture Generator] BC7 compression cannot be used for {:?} at resolution {} with the available device features. Generating uncompressed outputs with the full mip chain.",
            key.shader_id,
            key.resolution
        );
        }

        let mut outputs = Vec::with_capacity(shader.outputs.len());

        for descriptor in &shader.outputs {
            let texture = self.device.create_texture(
                &wgpu::TextureDescriptor {
                    label: Some(&format!(
                        "procedural output {} {:?}",
                        descriptor.name,
                        key.shader_id
                    )),
                    size,
                    mip_level_count: mip_count,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: descriptor.format,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
            );

            let view = texture.create_view(
                &wgpu::TextureViewDescriptor::default(),
            );

            outputs.push(GeneratedTextureOutput {
                name: descriptor.name.clone(),
                texture,
                view,
            });
        }

        let uniform_buffer = self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("procedural texture set parameters"),
                contents: bytemuck::bytes_of(&key.params),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );

        let buffer_sets = [BufferSet::from_uniform(&uniform_buffer)];

        let procedural_mip_count = match key.mipmap_mode {
            MipmapMode::Generate => mip_count,
            MipmapMode::None
            | MipmapMode::GenerateDownsample
            | MipmapMode::AlphaPreserving => 1,
        };

        let mut encoder = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("procedural texture set generation"),
            },
        );

        for mip in 0..procedural_mip_count {
            let mip_width = (key.resolution >> mip).max(1);
            let mip_height = mip_width;

            let mip_views: Vec<TextureView> = outputs
                .iter()
                .map(|output| texture_mip_view(&output.texture, mip))
                .collect();

            let mip_view_refs: Vec<&TextureView> =
                mip_views.iter().collect();

            let options = ComputePipelineOptions {
                dispatch_size: [
                    mip_width.div_ceil(shader.workgroup_size[0]),
                    mip_height.div_ceil(shader.workgroup_size[1]),
                    1,
                ],
            };

            if let Some(source) = shader.source.as_deref() {
                compute_system.compute_wgsl(
                    Some(&mut encoder),
                    "procedural texture set generation",
                    Vec::new(),
                    mip_view_refs,
                    &key.shader_id,
                    source,
                    options,
                    &buffer_sets,
                    defines,
                );
            } else {
                compute_system.compute(
                    Some(&mut encoder),
                    "procedural texture set generation",
                    Vec::new(),
                    mip_view_refs,
                    &key.shader_id,
                    options,
                    &buffer_sets,
                    defines,
                );
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        match key.mipmap_mode {
            MipmapMode::None | MipmapMode::Generate => {}
            MipmapMode::GenerateDownsample => {
                for output in &outputs {
                    for mip in 1..mip_count {
                        let source_view =
                            texture_mip_view(&output.texture, mip - 1);
                        let destination_view =
                            texture_mip_view(&output.texture, mip);

                        let dimension = (key.resolution >> mip).max(1);

                        self.downsample_mip(
                            compute_system,
                            &source_view,
                            &destination_view,
                            dimension,
                            dimension,
                            output.texture.format(),
                            1.0,
                            defines,
                        )?;
                    }
                }
            }
            MipmapMode::AlphaPreserving => {
                for output in &outputs {
                    let format = output.texture.format();

                    let base_view = texture_mip_view(&output.texture, 0);

                    let base_coverage = if format_has_alpha(format) {
                        self.measure_alpha_coverage(
                            compute_system,
                            &base_view,
                            key.resolution,
                            key.resolution,
                            defines,
                        )?
                    } else {
                        0
                    };

                    let base_pixel_count =
                        u64::from(key.resolution) * u64::from(key.resolution);

                    for mip in 1..mip_count {
                        let source_view =
                            texture_mip_view(&output.texture, mip - 1);
                        let destination_view =
                            texture_mip_view(&output.texture, mip);

                        let dimension = (key.resolution >> mip).max(1);
                        let destination_pixel_count =
                            u64::from(dimension) * u64::from(dimension);

                        let target_coverage = if format_has_alpha(format) {
                            ((base_coverage as f64
                                / base_pixel_count as f64)
                                * destination_pixel_count as f64)
                                .round() as u32
                        } else {
                            0
                        };

                        self.downsample_mip(
                            compute_system,
                            &source_view,
                            &destination_view,
                            dimension,
                            dimension,
                            format,
                            1.0,
                            defines,
                        )?;

                        if !format_has_alpha(format) || target_coverage == 0 {
                            continue;
                        }

                        let mut current_coverage =
                            self.measure_alpha_coverage(
                                compute_system,
                                &destination_view,
                                dimension,
                                dimension,
                                defines,
                            )?;

                        if current_coverage >= target_coverage {
                            continue;
                        }

                        let mut lower_scale = 1.0f32;
                        let mut upper_scale = 64.0f32;

                        for _ in 0..7 {
                            let scale = (lower_scale + upper_scale) * 0.5;

                            self.downsample_mip(
                                compute_system,
                                &source_view,
                                &destination_view,
                                dimension,
                                dimension,
                                format,
                                scale,
                                defines,
                            )?;

                            current_coverage = self.measure_alpha_coverage(
                                compute_system,
                                &destination_view,
                                dimension,
                                dimension,
                                defines,
                            )?;

                            if current_coverage < target_coverage {
                                lower_scale = scale;
                            } else {
                                upper_scale = scale;
                            }
                        }

                        self.downsample_mip(
                            compute_system,
                            &source_view,
                            &destination_view,
                            dimension,
                            dimension,
                            format,
                            upper_scale,
                            defines,
                        )?;
                    }
                }
            }
        }

        if compression_enabled {
            for output in &mut outputs {
                if let Some((texture, view)) =
                    self.compress_bc7(key, &output.texture, mip_count)
                {
                    output.texture = texture;
                    output.view = view;
                }
            }
        }

        self.cache.insert(
            key.clone(),
            ProceduralTextureSet {
                outputs,
            },
        );

        Ok(())
    }
    fn downsample_mip(
        &self,
        compute_system: &mut ComputeSystem,
        source_view: &TextureView,
        destination_view: &TextureView,
        destination_width: u32,
        destination_height: u32,
        format: wgpu::TextureFormat,
        alpha_scale: f32,
        defines: &HashMap<String, bool>,
    ) -> Result<(), String> {
        let storage_format = storage_format_wgsl(format).ok_or_else(|| {
            format!(
                "No mipmap downsample shader is available for {:?}.",
                format
            )
        })?;

        let shader_source =
            DOWNSAMPLE_SHADER_TEMPLATE.replace("$FORMAT$", storage_format);

        let params = DownsampleParams {
            alpha_scale,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let uniform_buffer = self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("texture mipmap downsample parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );

        let buffer_sets = [BufferSet::from_uniform(&uniform_buffer)];

        compute_system.compute_wgsl(
            None,
            "texture mipmap downsample",
            vec![source_view],
            vec![destination_view],
            format!("__texture_downsample_{storage_format}"),
            &shader_source,
            ComputePipelineOptions {
                dispatch_size: [
                    destination_width.div_ceil(8),
                    destination_height.div_ceil(8),
                    1,
                ],
            },
            &buffer_sets,
            defines,
        );

        Ok(())
    }

    fn read_counter(&self, counter: &wgpu::Buffer) -> Result<u32, String> {
        let readback = self.device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("texture coverage counter readback"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );

        let mut encoder = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("texture coverage counter readback"),
            },
        );

        encoder.copy_buffer_to_buffer(counter, 0, &readback, 0, 4);

        let submission = self.queue.submit(
            std::iter::once(encoder.finish()),
        );

        let slice = readback.slice(..4);
        let (sender, receiver) = std::sync::mpsc::channel();

        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(|error| {
                format!("Failed waiting for texture coverage readback: {error}")
            })?;

        receiver
            .recv()
            .map_err(|error| {
                format!("Texture coverage readback callback failed: {error}")
            })?
            .map_err(|error| {
                format!("Failed mapping texture coverage readback: {error}")
            })?;

        if let Ok(mapped) = slice.get_mapped_range() {
            let value = u32::from_ne_bytes(
                mapped[0..4]
                    .try_into()
                    .map_err(|_| "Invalid texture coverage readback.".to_string())?,
            );
            drop(mapped);
            readback.unmap();
            return Ok(value);
        }
        readback.unmap();
        Err("Could not map buffer.".to_string())
    }

    fn measure_alpha_coverage(
        &self,
        compute_system: &mut ComputeSystem,
        source_view: &TextureView,
        width: u32,
        height: u32,
        defines: &HashMap<String, bool>,
    ) -> Result<u32, String> {
        let counter_buffer = self.device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("texture alpha coverage counter"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );

        self.queue.write_buffer(
            &counter_buffer,
            0,
            bytemuck::bytes_of(&0u32),
        );

        let params = CoverageParams {
            threshold: ALPHA_TEST_THRESHOLD,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let uniform_buffer = self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("texture alpha coverage parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );

        let buffer_sets = [
            BufferSet::from_storage(&counter_buffer, false),
            BufferSet::from_uniform(&uniform_buffer),
        ];

        compute_system.compute_wgsl(
            None,
            "measure texture alpha coverage",
            vec![source_view],
            Vec::new(),
            "__texture_alpha_coverage__",
            COVERAGE_SHADER,
            ComputePipelineOptions {
                dispatch_size: [
                    width.div_ceil(8),
                    height.div_ceil(8),
                    1,
                ],
            },
            &buffer_sets,
            defines,
        );

        self.read_counter(&counter_buffer)
    }
}
fn texture_mip_size_bytes(texture: &wgpu::Texture, mip: u32) -> u64 {
    let width = (texture.width() >> mip).max(1);
    let height = (texture.height() >> mip).max(1);

    let format = texture.format();
    let (block_width, block_height) = format.block_dimensions();
    let block_size = format
        .block_copy_size(Some(wgpu::TextureAspect::All))
        .unwrap_or(0) as u64;

    u64::from(width.div_ceil(block_width))
        * u64::from(height.div_ceil(block_height))
        * block_size
}
