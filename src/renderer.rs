use crate::bind_groups::{LayoutKey, MaterialBindGroups};
use crate::compute_system::{BufferSet, ComputePipelineOptions, ComputeSystem};
use crate::fullscreen::{DebugVisualization, DepthDebugParams, FullscreenRenderer};
use crate::generator::{ProceduralTextureShader, TextureGenerator, TextureKey};
use crate::pipelines::{BufferBindingKind, PipelineCache, PipelineOptions, RendererBufferBinding};
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use wgpu::{BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, Buffer, CommandEncoder, Device, Queue, RenderPass, TextureView};

#[derive(Clone, Hash, PartialEq, Eq)]
struct BufferBindGroupKey(u64);

impl BufferBindGroupKey {
    fn from_bindings(bindings: &[RendererBufferBinding<'_>]) -> Self {
        let mut hasher = DefaultHasher::default();

        for binding in bindings {
            binding.buffer.hash(&mut hasher);
            binding.kind.hash(&mut hasher);
        }

        Self(hasher.finish())
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct UniformBindGroupKey(u64);

impl UniformBindGroupKey {
    fn from_buffers(buffers: &[&Buffer]) -> Self {
        let mut hasher = DefaultHasher::default();
        for buffer in buffers {
            buffer.hash(&mut hasher);
        }

        Self(hasher.finish())
    }
}
pub const TEXTURE_BINDING_ARRAY_CAPACITY: u32 = 16384;

struct TextureBindingPool {
    binding_views: Vec<TextureView>,
    fallback_view: TextureView,
    texture_count: u32,
    generation: u64,
}

impl TextureBindingPool {
    fn new(fallback_view: TextureView) -> Self {
        Self {
            binding_views: vec![
                fallback_view.clone();
                TEXTURE_BINDING_ARRAY_CAPACITY as usize
            ],
            fallback_view,
            texture_count: 0,
            generation: 0,
        }
    }

    fn insert_many(
        &mut self,
        views: Vec<TextureView>,
    ) -> Result<u32, String> {
        let count = u32::try_from(views.len())
            .map_err(|_| "Too many texture views.".to_string())?;

        let remaining = TEXTURE_BINDING_ARRAY_CAPACITY
            .saturating_sub(self.texture_count);

        if count > remaining {
            return Err(format!(
                "Texture binding array capacity exceeded. Requested {}, remaining {}.",
                count,
                remaining
            ));
        }

        let base_index = self.texture_count;

        for (offset, view) in views.into_iter().enumerate() {
            self.binding_views[base_index as usize + offset] = view;
        }

        self.texture_count += count;

        if count > 0 {
            self.generation = self.generation.wrapping_add(1);
        }

        Ok(base_index)
    }

    fn reset(&mut self) {
        self.binding_views.fill(self.fallback_view.clone());
        self.texture_count = 0;
        self.generation = self.generation.wrapping_add(1);
    }
}
/// High-level render manager combining texture generation, pipeline caching,
/// material bind groups, and fullscreen debug rendering.
///
/// `RenderManager` is designed to remove most of the boilerplate involved in
/// setting up render pipelines and bind groups when working with `wgpu`,
/// while still keeping behavior explicit and predictable.
///
/// ## Responsibilities
/// - Procedural texture generation via compute shaders
/// - Render pipeline creation and caching
/// - Automatic material bind group creation
/// - Optional uniform bind group management
/// - Fullscreen debug visualization of textures
///
/// ## What this does *not* do
/// - It does not manage render passes or frame submission
/// - It does not hide `wgpu` concepts like bind groups or pipelines
/// - It does not perform draw calls for you (except fullscreen debug)
///
/// ## Design goals
/// - Minimal boilerplate for common rendering paths
/// - Explicit control over layouts and bindings
/// - Safe reuse of pipelines and bind groups
///
/// Most users will interact with this type as their primary entry point
/// into the crate.
pub struct RenderManager {
    device: Device,
    queue: Queue,
    generator: TextureGenerator,
    pipeline_cache: PipelineCache,
    fullscreen: FullscreenRenderer,
    materials: MaterialBindGroups,
    compute_system: ComputeSystem,
    uniform_bind_groups: HashMap<UniformBindGroupKey, BindGroup>,
    buffer_bind_groups: HashMap<BufferBindGroupKey, BindGroup>,
    defines: HashMap<String, bool>,
    texture_pool: TextureBindingPool,
    texture_set_array_map: HashMap<TextureKey, TextureSetHandle>,
}

impl RenderManager {
    /// Create a new `RenderManager`.
    ///
    /// Procedural texture compute shaders will be loaded from
    /// `texture_shader_dir`. The directory is watched logically, meaning
    /// shaders can later be reloaded without recreating the manager.
    ///
    /// The provided `device` and `queue` are cloned internally and reused
    /// by all sub-systems.
    /// Cloning `device` and `queue` is very cheap, as they are just handles in wgpu.
    pub fn new(device: &Device, queue: &Queue) -> Self {
        let mut generator = TextureGenerator::new(
            device.clone(),
            queue.clone(),
        );

        let mut compute_system = ComputeSystem::new(device, queue);
        let defines = HashMap::new();

        let fallback_view = {
            let set = generator
                .get_or_create_set(
                    &TextureKey::notex(),
                    &mut compute_system,
                    &defines,
                )
                .expect("Failed to generate the built-in notex texture set");

            set.output("color")
                .expect("The built-in notex set must have a color output")
                .clone()
        };

        let texture_pool = TextureBindingPool::new(fallback_view);

        let pipeline_cache = PipelineCache::new(device.clone());
        let fullscreen = FullscreenRenderer::new(
            device.clone(),
            queue.clone(),
        );
        let materials = MaterialBindGroups::new(device.clone());

        Self {
            device: device.clone(),
            queue: queue.clone(),
            generator,
            pipeline_cache,
            fullscreen,
            materials,
            compute_system,
            uniform_bind_groups: HashMap::new(),
            buffer_bind_groups: HashMap::new(),
            defines,
            texture_pool,
            texture_set_array_map: HashMap::new(),
        }
    }

    /// Returns a reference to the underlying `wgpu::Device`.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Returns a reference to the underlying `wgpu::Queue`.
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Access the procedural texture generator.
    ///
    /// This allows manual creation, inspection, or reuse of generated
    /// texture views outside the high-level render APIs.
    pub fn generator(&mut self) -> &mut TextureGenerator {
        &mut self.generator
    }

    /// Access the internal render pipeline cache.
    ///
    /// Useful for advanced use cases such as manual pipeline preloading
    /// or shader hot-reloading.
    pub fn pipeline_cache(&mut self) -> &mut PipelineCache {
        &mut self.pipeline_cache
    }

    /// Access the fullscreen debug renderer.
    ///
    /// This renderer is used internally by
    /// [`render_fullscreen_debug`](Self::render_fullscreen_debug),
    /// but can also be used directly for custom debug workflows.
    pub fn fullscreen(&mut self) -> &mut FullscreenRenderer {
        &mut self.fullscreen
    }

    /// Access the compute system.
    ///
    /// This renderer is used internally.
    pub fn compute_system(&mut self) -> &mut ComputeSystem {
        &mut self.compute_system
    }

    /// Render using procedurally generated textures.
    ///
    /// This method resolves textures using the internal
    /// [`TextureGenerator`] and sets up the render pipeline
    /// and bind groups automatically.
    ///
    /// Only pipeline and bind groups are set.
    /// You must call `pass.draw()` yourself.
    ///
    /// Uses [`render_with_textures()`](Self::render_with_textures) underneath.
    /// ## Texture loading
    /// Each [`TextureKey`] resolves to a compute shader where:
    /// - `shader_id` is lowercased
    /// - `.wgsl` is appended
    ///
    /// ## Parameters
    /// - `texture_keys`: Keys describing which textures to generate or reuse
    /// - `shader_path`: Path to the render shader
    /// - `options`: Pipeline configuration options
    /// - `uniforms`: Uniform buffers bound after material bindings
    /// - `pass`: Active render pass
    ///
    /// ## Shader Binding layout
    /// - `@group(0) @binding(0)`: trilinear sampler
    /// - `@group(0) @binding(1)`: textures as binding_array<texture_2d<f32>, 16384>, used with [`ensure_textures()`](Self::ensure_textures)
    /// - `@group(0) @binding(2..n)`: textures as texture_2d<f32> or texture_multisampled_2d<f32> (Rgba8Unorm)
    /// - `@group(0) @binding(n+1)`: (optional) shadow_sampler
    /// - `@group(0) @binding(n+2)`: (optional) shadow textures as texture_depth_2d_array
    /// - `@group(1) @binding(0..n)`: uniforms, in the same order as input
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl), which adds a small
    /// compile-time preprocessing layer (`#ifdef`, `#include`) on top of
    /// standard WGSL before passing it to wgpu.
    /// ## Example
    /// ```no_run
    /// // Inside a render pass
    /// render_manager.render_with_textures(
    ///     &texture_keys.as_slice(),  // Texture Keys
    ///     shader_path.as_path(),     // Shader Path
    ///     options,                   // Pipeline Options
    ///     &[&uniforms_buffer],       // Buffers
    ///     &mut render_pass,          // Render Pass
    /// );
    /// ```
    pub fn render(
        &mut self,
        texture_keys: &[TextureKey],
        shader_path: impl AsRef<Path>,
        options: &PipelineOptions,
        uniforms: &[&Buffer],
        pass: &mut RenderPass,
    ) {
        // Cloning TextureView is cheap — it's just a handle to the underlying GPU object.
        let owned_views = self
            .collect_texture_set_views(texture_keys)
            .unwrap_or_else(|error| panic!("{error}"));

        let view_refs: Vec<&TextureView> =
            owned_views.iter().collect();

        self.render_with_textures(
            &view_refs,
            shader_path,
            options,
            uniforms,
            pass,
        );
    }
    /// Render using pre-existing texture views.
    ///
    /// Use this when textures originate from sources other than the
    /// procedural texture generator, such as render targets or external
    /// textures.
    ///
    /// This method automatically:
    /// - Creates or reuses a material bind group
    /// - Sets up optional shadow bindings
    /// - Handles uniform bind groups if provided
    ///
    /// Like [`render`](Self::render), this does not issue a draw call.
    ///
    /// ## Shader Binding layout
    /// - `@group(0) @binding(0)`: trilinear sampler
    /// - `@group(0) @binding(1)`: textures as binding_array<texture_2d<f32>, 16384>, used with [`ensure_textures()`](Self::ensure_textures)
    /// - `@group(0) @binding(2..n)`: textures as texture_2d<f32> or texture_multisampled_2d<f32>
    /// - `@group(0) @binding(n+1)`: (optional) shadow_sampler
    /// - `@group(0) @binding(n+2)`: (optional) shadow textures as texture_depth_2d_array
    /// - `@group(1) @binding(0..n)`: uniforms, in the same order as input
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl), which adds a small
    /// compile-time preprocessing layer (`#ifdef`, `#include`) on top of
    /// standard WGSL before passing it to wgpu.
    /// ## Example
    /// ```no_run
    /// // Inside a render pass
    /// render_manager.render_with_textures(
    ///     &texture_views.as_slice(), // Texture Views
    ///     shader_path.as_path(),     // Shader Path
    ///     options,                   // Pipeline Options
    ///     &[&uniforms_buffer],       // Buffers
    ///     &mut render_pass,          // Render Pass
    /// );
    /// ```
    pub fn render_with_textures(
        &mut self,
        texture_views: &[&TextureView],
        shader_path: impl AsRef<Path>,
        options: &PipelineOptions,
        uniforms: &[&Buffer],
        pass: &mut RenderPass
    ) {
        // Shadow pulled explicitly from pipeline options
        let shadow = options.shadow.as_ref().map(|s| (&s.sampler, &s.view));
        let has_shadow = shadow.is_some();

        // Ensure material layout exists and clone handle
        let _ = self.materials.layout(texture_views, has_shadow);
        let material_layout_handle = self.materials.layouts.get(&LayoutKey::from_views(texture_views, has_shadow)).expect("material layout must exist").clone();

        // Uniform layout
        let uniform_count = uniforms.len();
        let mut owned_bgls: Vec<BindGroupLayout> = Vec::with_capacity(if uniform_count > 0 { 2 } else { 1 });

        owned_bgls.push(material_layout_handle);

        if uniform_count > 0 {
            let _ = self.pipeline_cache.uniform_layout(uniform_count);
            let uniform_layout_handle = self.pipeline_cache.uniform_layouts
                .get(&uniform_count).expect("uniform layout must exist").clone();
            owned_bgls.push(uniform_layout_handle);
        }

        // Local references only
        let bind_group_layout_refs: Vec<Option<&BindGroupLayout>> = owned_bgls.iter().map(|bgl| Some(bgl)).collect::<Vec<_>>();
        let shader_path = shader_path.as_ref();
        // Pipeline
        let pipeline_ref = self.pipeline_cache.get_or_create(shader_path, &bind_group_layout_refs, options, &self.defines);
        let pipeline = pipeline_ref.clone();
        pass.set_pipeline(&pipeline);

        // Material bind group
        let material_bg = self.materials.get_or_create(texture_views, shadow, &options.sampler, &self.texture_pool.binding_views, self.texture_pool.generation);
        pass.set_bind_group(0, material_bg, &[]);

        // Uniform bind group
        if uniform_count > 0 {
            let uniform_bg = self.get_or_create_uniform_bind_group(uniforms);
            pass.set_bind_group(1, uniform_bg, &[]);
        }
    }


    /// Render using fully custom bind group layouts and bind groups.
    ///
    /// This is an advanced API intended for cases where automatic
    /// material or uniform handling is insufficient.
    ///
    /// No assumptions are made about binding order or layout structure.
    /// Bind groups are bound sequentially starting at index 0.
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl), which adds a small
    /// compile-time preprocessing layer (`#ifdef`, `#include`) on top of
    /// standard WGSL before passing it to wgpu.
    pub fn render_with_layouts(
        &mut self,
        shader_path: impl AsRef<Path>,
        bind_group_layouts: &[&BindGroupLayout],
        bind_groups: &[&BindGroup],
        options: &PipelineOptions,
        pass: &mut RenderPass
    ) {
        let shader_path = shader_path.as_ref();
        let pipeline = self.pipeline_cache.get_or_create(shader_path, bind_group_layouts.iter().map(|bgl| Some(*bgl)).collect::<Vec<_>>().as_slice(), options, &self.defines);
        pass.set_pipeline(pipeline);

        for (i, bg) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32, *bg, &[]);
        }
    }

    /// Render using pre-existing texture views and manual bind groups.
    ///
    /// Use this when textures originate from sources other than the
    /// procedural texture generator, such as render targets or external
    /// textures.
    ///
    /// Render using custom bind group layouts and bind groups.
    ///
    /// This method automatically:
    /// - Creates or reuses a material bind group
    /// - Sets up optional shadow bindings
    /// - Handles uniform bind groups if provided
    ///
    /// Like [`render`](Self::render), this does not issue a draw call.
    ///
    /// ## Shader Binding layout
    /// - `@group(0) @binding(0)`: trilinear sampler
    /// - `@group(0) @binding(1)`: textures as binding_array<texture_2d<f32>, 16384>, used with [`ensure_textures()`](Self::ensure_textures)
    /// - `@group(0) @binding(2..n)`: textures as texture_2d<f32> or texture_multisampled_2d<f32> (Rgba8Unorm)
    /// - `@group(0) @binding(n+1)`: (optional) shadow_sampler
    /// - `@group(0) @binding(n+2)`: (optional) shadow textures as texture_depth_2d_array
    /// - `@group(1) @binding(0..n)`: uniforms, in the same order as input
    /// - `@group(2..n) @binding(0..n)`: Manual Bind groups
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl), which adds a small
    /// compile-time preprocessing layer (`#ifdef`, `#include`) on top of
    /// standard WGSL before passing it to wgpu.
    ///
    /// ## Example
    /// ```no_run
    /// // Inside a render pass
    /// render_manager.render_with_layouts_and_textures(
    ///     &texture_views.as_slice(), // Texture Views
    ///     shader_path.as_path(),     // Shader Path
    ///     bind_group_layouts,        // BGLs
    ///     bind_groups,               // BGs
    ///     options,                   // Pipeline Options
    ///     &[&uniforms_buffer],       // Buffers
    ///     &mut render_pass,          // Render Pass
    /// );
    /// ```
    pub fn render_with_layouts_and_textures(
        &mut self,
        texture_views: &[&TextureView],
        shader_path: impl AsRef<Path>,
        bind_group_layouts: &[&BindGroupLayout],
        bind_groups: &[&BindGroup],
        options: &PipelineOptions,
        uniforms: &[&Buffer],
        pass: &mut RenderPass
    ) {
        // Shadow pulled explicitly from pipeline options
        let shadow = options.shadow.as_ref().map(|s| (&s.sampler, &s.view));
        let has_shadow = shadow.is_some();

        // Ensure material layout exists and clone handle
        let _ = self.materials.layout(texture_views, has_shadow);
        let material_layout_handle = self.materials.layouts
            .get(&LayoutKey::from_views(texture_views, has_shadow))
            .expect("material layout must exist")
            .clone();

        // Uniform layout
        let uniform_count = uniforms.len();
        let mut owned_bgls: Vec<BindGroupLayout> =
            Vec::with_capacity(if uniform_count > 0 { 2 } else { 1 } + bind_group_layouts.len());

        owned_bgls.push(material_layout_handle);

        if uniform_count > 0 {
            let _ = self.pipeline_cache.uniform_layout(uniform_count);
            let uniform_layout_handle = self
                .pipeline_cache
                .uniform_layouts
                .get(&uniform_count)
                .expect("uniform layout must exist")
                .clone();
            owned_bgls.push(uniform_layout_handle);
        }

        // Combine auto-managed layouts with manual layouts
        let mut all_layout_refs: Vec<Option<&BindGroupLayout>> =
            owned_bgls.iter().map(|bgl| Some(bgl)).collect();
        for bgl in bind_group_layouts.iter() {
            all_layout_refs.push(Some(*bgl));
        }
        let shader_path = shader_path.as_ref();
        // Pipeline
        let pipeline = self.pipeline_cache.get_or_create(shader_path, &all_layout_refs, options, &self.defines).clone();
        pass.set_pipeline(&pipeline);

        // Material bind group at group 0
        let material_bg = self.materials.get_or_create(texture_views, shadow, &options.sampler, &self.texture_pool.binding_views, self.texture_pool.generation);
        pass.set_bind_group(0, material_bg, &[]);

        // Uniform bind group at group 1
        if uniform_count > 0 {
            let uniform_bg = self.get_or_create_uniform_bind_group(uniforms);
            pass.set_bind_group(1, uniform_bg, &[]);
        }

        // Manual bind groups starting at group 2
        for (i, bg) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32 + 2, *bg, &[]);
        }
    }
    /// Render using fully custom bind group layouts and bind groups with holes.
    ///
    /// Same as [`render_with_layouts()`](crate::renderer::RenderManager::render_with_layouts), but allows holes in the bind group layouts since wgpu 29.0.0 allows this.
    pub fn render_with_layouts_holed(
        &mut self,
        shader_path: impl AsRef<Path>,
        bind_group_layouts: &[Option<&BindGroupLayout>],
        bind_groups: &[&BindGroup],
        options: &PipelineOptions,
        pass: &mut RenderPass
    ) {
        let shader_path = shader_path.as_ref();
        let pipeline = self.pipeline_cache.get_or_create(shader_path, bind_group_layouts, options, &self.defines);
        pass.set_pipeline(pipeline);

        for (i, bg) in bind_groups.iter().enumerate() {
            pass.set_bind_group(i as u32, *bg, &[]);
        }
    }

    /// Render using generated textures and explicitly typed buffer bindings.
    ///
    /// Use this when textures should be obtained from the procedural texture
    /// generator and the shader requires a mixture of uniform and storage
    /// buffers.
    ///
    /// This method automatically:
    /// - Creates or reuses the material bind group
    /// - Sets up optional shadow bindings
    /// - Creates or reuses the typed buffer bind group
    /// - Creates or reuses the render pipeline for the specified layouts
    ///
    /// Like [`render`](Self::render), this does not issue a draw call.
    ///
    /// ## Shader Binding Layout
    /// - `@group(0)`: Material bindings, including the sampler, texture array,
    ///   input textures, and optional shadow bindings
    /// - `@group(1) @binding(0..n)`: Explicitly typed buffers, in the same order
    ///   as the input `bindings` slice
    ///
    /// Each buffer's [`BufferBindingKind`] determines its WGSL binding type:
    /// - `Uniform`: `var<uniform>`
    /// - `StorageReadOnly`: `var<storage, read>`
    /// - `StorageReadWrite`: `var<storage, read_write>`
    ///
    /// Buffer binding indices start at zero and increase sequentially. The
    /// shader's binding declarations must match the supplied buffer order and
    /// types.
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl),
    /// which adds a compile-time preprocessing layer (`#ifdef`, `#include`)
    /// before passing the resulting WGSL to wgpu.
    ///
    /// ## Example
    /// ```no_run
    /// render_manager.render_with_buffer_bindings(
    ///     &texture_keys,
    ///     shader_path,
    ///     &options,
    ///     &[
    ///         BufferBinding::uniform(&camera_buffer),
    ///         BufferBinding::storage_read_only(&exposure_buffer),
    ///     ],
    ///     &mut render_pass,
    /// );
    /// ```
    pub fn render_with_buffer_bindings(
        &mut self,
        texture_keys: &[TextureKey],
        shader_path: impl AsRef<Path>,
        options: &PipelineOptions,
        bindings: &[RendererBufferBinding<'_>],
        pass: &mut RenderPass,
    ) {
        let owned_views = self
            .collect_texture_set_views(texture_keys)
            .unwrap_or_else(|error| panic!("{error}"));

        let view_refs: Vec<&TextureView> =
            owned_views.iter().collect();

        self.render_with_textures_and_buffer_bindings(
            &view_refs,
            shader_path,
            options,
            bindings,
            pass,
        );
    }

    /// Render using pre-existing texture views and explicitly typed buffer bindings.
    ///
    /// Use this when textures originate from sources other than the procedural
    /// texture generator, such as render targets, externally created textures,
    /// or intermediate render-pass outputs.
    ///
    /// This method automatically:
    /// - Creates or reuses the material bind group
    /// - Sets up optional shadow bindings
    /// - Creates or reuses the typed buffer bind group
    /// - Creates or reuses the render pipeline for the specified layouts
    ///
    /// Like [`render`](Self::render), this does not issue a draw call.
    ///
    /// ## Shader Binding Layout
    /// - `@group(0)`: Material bindings, including the sampler, texture array,
    ///   input textures, and optional shadow bindings
    /// - `@group(1) @binding(0..n)`: Explicitly typed buffers, in the same order
    ///   as the input `bindings` slice
    ///
    /// Each buffer's [`BufferBindingKind`] determines its WGSL binding type:
    /// - `Uniform`: `var<uniform>`
    /// - `StorageReadOnly`: `var<storage, read>`
    /// - `StorageReadWrite`: `var<storage, read_write>`
    ///
    /// Buffer binding indices start at zero and increase sequentially. The
    /// shader's binding declarations must match the supplied buffer order and
    /// types.
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl),
    /// which adds a compile-time preprocessing layer (`#ifdef`, `#include`)
    /// before passing the resulting WGSL to wgpu.
    ///
    /// ## Example
    /// ```no_run
    /// render_manager.render_with_textures_and_buffer_bindings(
    ///     &texture_views,
    ///     shader_path,
    ///     &options,
    ///     &[
    ///         BufferBinding::uniform(&post_processing_buffer),
    ///         BufferBinding::storage_read_only(&exposure_buffer),
    ///     ],
    ///     &mut render_pass,
    /// );
    /// ```
    pub fn render_with_textures_and_buffer_bindings(
        &mut self,
        texture_views: &[&TextureView],
        shader_path: impl AsRef<Path>,
        options: &PipelineOptions,
        bindings: &[RendererBufferBinding<'_>],
        pass: &mut RenderPass,
    ) {
        let shadow = options.shadow.as_ref().map(|s| (&s.sampler, &s.view));
        let has_shadow = shadow.is_some();

        let _ = self.materials.layout(texture_views, has_shadow);

        let material_layout_handle = self
            .materials
            .layouts
            .get(&LayoutKey::from_views(texture_views, has_shadow))
            .expect("material layout must exist")
            .clone();

        let mut owned_bgls: Vec<BindGroupLayout> = Vec::with_capacity(2);
        owned_bgls.push(material_layout_handle);

        if !bindings.is_empty() {
            let kinds: Vec<BufferBindingKind> =
                bindings.iter().map(|binding| binding.kind).collect();

            let buffer_layout = self.pipeline_cache.buffer_layout(&kinds).clone();
            owned_bgls.push(buffer_layout);
        }

        let bind_group_layout_refs: Vec<Option<&BindGroupLayout>> =
            owned_bgls.iter().map(|bgl| Some(bgl)).collect();

        let shader_path = shader_path.as_ref();

        let pipeline = self
            .pipeline_cache
            .get_or_create(
                shader_path,
                &bind_group_layout_refs,
                options,
                &self.defines,
            )
            .clone();

        pass.set_pipeline(&pipeline);

        let material_bg = self.materials.get_or_create(
            texture_views,
            shadow,
            &options.sampler,
            &self.texture_pool.binding_views,
            self.texture_pool.generation
        );

        pass.set_bind_group(0, material_bg, &[]);

        if !bindings.is_empty() {
            let key = BufferBindGroupKey::from_bindings(bindings);

            if !self.buffer_bind_groups.contains_key(&key) {
                let entries: Vec<BindGroupEntry> = bindings
                    .iter()
                    .enumerate()
                    .map(|(i, binding)| BindGroupEntry {
                        binding: i as u32,
                        resource: binding.buffer.as_entire_binding(),
                    })
                    .collect();

                let bind_group = self.device.create_bind_group(
                    &BindGroupDescriptor {
                        label: Some("typed buffer bind group"),
                        layout: &owned_bgls[1],
                        entries: &entries,
                    },
                );

                self.buffer_bind_groups.insert(key.clone(), bind_group);
            }

            pass.set_bind_group(
                1,
                self.buffer_bind_groups.get(&key).unwrap(),
                &[],
            );
        }
    }

    /// Render a fullscreen debug visualization of a texture.
    ///
    /// This is primarily intended for inspecting intermediate render
    /// targets, depth buffers, or compute outputs.
    ///
    /// ## Depth
    /// For depth texture visualizations, it is highly recommended to update the depth params using [`update_depth_params()`](Self::update_depth_params).
    ///
    pub fn render_fullscreen_debug(
        &mut self,
        texture: &TextureView,
        visualization_type: DebugVisualization,
        target_view: &TextureView,
        pass: &mut RenderPass
    ) {
        self.fullscreen.render(texture, visualization_type, target_view, pass);
    }
    
    pub fn render_fullscreen_debug_texture(
        &mut self,
        texture_key: &TextureKey,
        output_name: &str,
        visualization_type: DebugVisualization,
        target_view: &TextureView,
        pass: &mut RenderPass,
    ) {
        // Cloning TextureView is cheap — it's just a handle to the underlying GPU object.
        let texture_view = {
            let set = self.generator.get_or_create_set(
                    texture_key,
                    &mut self.compute_system,
                    &self.defines,
                ).unwrap_or_else(|error| panic!("{error}"));

            set.output(output_name).unwrap_or_else(|| {
                    panic!(
                        "Texture set {:?} has no output named {:?}",
                        texture_key.shader_id,
                        output_name
                    )
                }).clone()
        };

        self.fullscreen.render(
            &texture_view,
            visualization_type,
            target_view,
            pass,
        );
    }
    /// Execute a compute shader, optionally using an existing command encoder.
    ///
    /// This method creates (or reuses) a cached compute pipeline, sets up bind groups,
    /// and dispatches workgroups.
    ///
    /// If `encoder` is `Some(&mut encoder)`, the compute pass is recorded into the provided
    /// encoder (no finish/submit is performed).
    ///
    /// If `encoder` is `None`, a new command encoder is created, used for the pass,
    /// finished, and immediately submitted to the queue.
    ///
    /// ### SYNCHRONIZATION WARNING
    /// Creating a new encoder (i.e. passing `None`) while other command encoders are still
    /// open is **extremely dangerous**. It can cause GPU timeline desynchronization,
    /// resource hazards, validation layer errors, crashes, or silent corruption if the
    /// operations touch overlapping resources without explicit barriers.
    ///
    /// **ALWAYS prefer passing an existing encoder** when you're doing multiple
    /// compute/render operations in the same frame. Only use `None` for isolated,
    /// one-off dispatches.
    ///
    /// In debug builds, a loud runtime warning will be printed if you create a new
    /// encoder while others are active.
    ///
    /// ## Bind group layout
    /// - `@group(0)`: input textures + sampler
    ///   - `binding 0..n`: input texture views
    ///   - `binding n`: shared sampler
    /// - `@group(1)`: output storage textures
    ///   - `binding 0..m`: output texture views
    /// - `@group(2)`: uniform/storage(read/read_write) buffers
    ///   - `binding 0..k`: uniform/storage(read/read_write) buffers
    ///
    /// Empty input/output/uniform/storage(read/read_write) lists create empty bind groups for those slots.
    ///
    /// ## Texture handling
    /// - MSAA input textures are auto-detected via `sample_count`
    /// - Depth textures use depth sampling where applicable
    ///
    /// ## Parameters
    /// - `encoder`: Optional existing encoder to record into
    /// - `label`: Debug label for the encoder (if created) and compute pass
    /// - `input_views`: Read-only input texture views
    /// - `output_views`: Write-only storage texture views
    /// - `shader_path`: Path to the WGSL compute shader
    /// - `options`: Compute pipeline and dispatch configuration
    /// - `buffer_sets`: Optional uniform/storage(read/read_write) buffers
    ///
    /// ## Notes
    /// - Shader entry point must be `main`
    /// - Dispatch size comes from `options.dispatch_size`
    ///
    /// ## WGSL expectations
    /// - Entry point: `@compute @workgroup_size(...) fn main()`
    /// - Input textures must match the order given
    /// - Input texture view dimensions are inferred from their backing textures.
    /// - Output storage texture dimensions are inferred from their backing textures.
    /// - Supports 1D, 2D, 2D-array, and 3D storage textures.
    /// - Uniforms/Storage(read_write) must match binding indices exactly
    ///
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl), which adds a small
    /// compile-time preprocessing layer (`#ifdef`, `#include`) on top of
    /// standard WGSL before passing it to wgpu.
    pub fn compute(
        &mut self,
        encoder: Option<&mut CommandEncoder>,
        label: &str,
        input_views: Vec<&TextureView>,
        output_views: Vec<&TextureView>,
        shader_path: impl AsRef<Path>,
        options: ComputePipelineOptions,
        buffer_sets: &[BufferSet],
    ) {
        self.compute_system.compute(encoder, label, input_views, output_views, shader_path, options, buffer_sets, &self.defines);
    }

    /// Enables or disables a compile-time shader define.
    ///
    /// This updates the internal set of shader `defines` used during WGSL
    /// compilation. Defines control `#ifdef` / `#ifndef` blocks in shaders
    /// and are evaluated **at shader compile time**, not at runtime.
    ///
    /// When a define is enabled:
    /// - Shaders compiled afterward may select different code paths
    /// - Binding layouts may change
    /// - A new pipeline variant may be created
    ///
    /// When a define is disabled:
    /// - The corresponding `#ifdef` blocks are excluded
    ///
    /// ### Important
    ///
    /// - Changing a define does **not** retroactively affect already-created
    ///   pipelines or shader modules.
    /// - Call this **before** compiling or requesting a pipeline that depends
    ///   on the define.
    /// - This is typically used for feature toggles such as MSAA, shadows,
    ///   fog variants, or debug paths.
    ///
    /// ### Example
    ///
    /// ```text
    /// update_define("MSAA".into(), true);
    /// update_define("SSAO".into(), false);
    /// ```
    /// ## Used for:
    /// WGSL shaders are compiled via [`compile_wgsl()`](crate::shader_preprocessing::compile_wgsl), which adds a small
    /// compile-time preprocessing layer (`#ifdef`, `#include`) on top of
    /// standard WGSL before passing it to wgpu.
    pub fn update_define(&mut self, define: String, enabled: bool) { self.defines.insert(define, enabled); }
    /// Update parameters used for depth texture visualization.
    ///
    /// These parameters affect subsequent calls to
    /// [`render_fullscreen_debug`](Self::render_fullscreen_debug).
    pub fn update_depth_params(&mut self, params: DepthDebugParams) {
        self.fullscreen.update_depth_params(params);
    }

    /// Clear cached material and uniform bind groups.
    ///
    /// Call this after window resize, swapchain recreation,
    /// or when underlying textures are replaced.
    pub fn invalidate_bind_groups(&mut self) {
        self.materials.clear();
        self.fullscreen.invalidate_bind_groups();
        self.uniform_bind_groups.clear();
        self.buffer_bind_groups.clear();
    }

    /// Reload render shaders from disk.
    ///
    /// Existing pipelines using these shaders will be recreated
    /// on next use.
    ///
    /// Useful for shader hot-reloading
    pub fn reload_render_shaders(&mut self, paths: &[PathBuf]) {
        self.pipeline_cache.reload_shaders(paths, &self.defines);
    }
    /// Reload procedural texture shaders and clear the texture cache.
    pub fn reload_texture_shaders(&mut self) {
        self.generator.reload_shaders();
        self.compute_system.invalidate_cache();
        self.texture_set_array_map.clear();
        self.texture_pool.reset();
        self.materials.clear();
    }
    /// Clear all internal caches.
    ///
    /// This includes pipelines, generated textures, and bind groups.
    pub fn clear_all(&mut self) {
        self.pipeline_cache.clear();
        self.generator.clear_cache();
        self.compute_system.invalidate_cache();
        self.invalidate_bind_groups();
        self.texture_set_array_map.clear();
        self.texture_pool.reset();
    }

    fn get_or_create_uniform_bind_group(&mut self, uniforms: &[&Buffer]) -> &BindGroup {
        let key = UniformBindGroupKey::from_buffers(uniforms);

        if !self.uniform_bind_groups.contains_key(&key) {
            let bg = self.pipeline_cache.create_uniform_bind_group(uniforms, "uniform bind group");
            self.uniform_bind_groups.insert(key.clone(), bg);
        }

        self.uniform_bind_groups.get(&key).unwrap()
    }

    pub fn ensure_texture_sets(
        &mut self,
        keys: &[TextureKey],
        shader_definitions: &[ProceduralTextureShader],
    ) -> Result<Vec<TextureSetHandle>, String> {
        for shader in shader_definitions {
            self.generator
                .register_procedural_texture_shader(shader.clone())?;
        }

        let mut unique_missing = HashSet::new();
        let mut missing_keys = Vec::new();
        let mut required = 0usize;

        for key in keys {
            if self.texture_set_array_map.contains_key(key)
                || !unique_missing.insert(key.clone())
            {
                continue;
            }

            let output_count = self
                .generator
                .output_count(&key.shader_id)
                .ok_or_else(|| {
                    format!(
                        "No shader definition supplied for {:?}.",
                        key.shader_id
                    )
                })?;

            required = required
                .checked_add(output_count)
                .ok_or_else(|| "Texture allocation size overflow.".to_string())?;

            missing_keys.push(key.clone());
        }

        let remaining = TEXTURE_BINDING_ARRAY_CAPACITY
            .saturating_sub(self.texture_pool.texture_count) as usize;

        if required > remaining {
            return Err(format!(
                "Texture binding array capacity exceeded. Requested {}, remaining {}.",
                required, remaining
            ));
        }

        let mut generated_sets = Vec::with_capacity(missing_keys.len());

        for key in missing_keys {
            let views = {
                let set = self.generator.get_or_create_set(
                    &key,
                    &mut self.compute_system,
                    &self.defines,
                )?;

                set.outputs()
                    .iter()
                    .map(|output| output.view().clone())
                    .collect::<Vec<_>>()
            };

            generated_sets.push((key, views));
        }

        let all_views: Vec<TextureView> = generated_sets
            .iter()
            .flat_map(|(_, views)| views.iter().cloned())
            .collect();

        if !all_views.is_empty() {
            let base_index = self.texture_pool.insert_many(all_views)?;
            let mut offset = 0u32;

            for (key, views) in &generated_sets {
                let output_count = u32::try_from(views.len())
                    .map_err(|_| "Too many texture outputs.".to_string())?;

                let handle = TextureSetHandle {
                    base_index: base_index + offset,
                    output_count,
                };

                self.texture_set_array_map.insert(key.clone(), handle);
                offset += output_count;
            }

            self.materials.clear();
        }

        keys.iter()
            .map(|key| {
                self.texture_set_array_map
                    .get(key)
                    .copied()
                    .ok_or_else(|| {
                        format!("Texture set {:?} was not allocated.", key.shader_id)
                    })
            })
            .collect()
    }
    
    fn collect_texture_set_views(
        &mut self,
        keys: &[TextureKey],
    ) -> Result<Vec<TextureView>, String> {
        let mut views = Vec::new();

        for key in keys {
            let set = self.generator.get_or_create_set(
                key,
                &mut self.compute_system,
                &self.defines,
            )?;

            views.extend(
                set.outputs()
                    .iter()
                    .map(|output| output.view().clone()),
            );
        }

        Ok(views)
    }
    pub fn texture_set_output_index(
        &self,
        key: &TextureKey,
        output_name: &str,
    ) -> Option<u32> {
        let handle = self.texture_set_array_map.get(key)?;
        let output_slot = self
            .generator
            .output_index(&key.shader_id, output_name)?;

        handle.output_index(output_slot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSetHandle {
    pub base_index: u32,
    pub output_count: u32,
}

impl TextureSetHandle {
    pub fn output_index(&self, output_slot: u32) -> Option<u32> {
        let index = self.base_index.checked_add(output_slot)?;

        (index < TEXTURE_BINDING_ARRAY_CAPACITY).then_some(index)
    }
}