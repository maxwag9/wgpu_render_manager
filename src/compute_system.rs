// compute_system.rs
#![allow(dead_code)]
use crate::pipelines::hash_defines;
use crate::shader_preprocessing::compile_wgsl;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use wgpu::*;

/// Options for compute dispatch
pub struct ComputePipelineOptions {
    pub dispatch_size: [u32; 3],
}

impl Default for ComputePipelineOptions {
    fn default() -> Self {
        Self {
            dispatch_size: [1, 1, 1],
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    shader_path: String,
    shader_source_hash: Option<u64>,
    input_specs: Vec<(TextureFormat, u32, bool, TextureViewDimension)>, // (format, sample_count, is_filterable)
    output_specs: Vec<(TextureFormat, TextureViewDimension)>,
    buffer_bindings: Vec<BufferBindingType>,
    defines_hash: u64
}

struct CachedPipeline {
    pipeline: ComputePipeline,
    bind_group_layouts: [BindGroupLayout; 3]
}

#[derive(Debug)]
pub struct BufferSet {
    pub buffer: Buffer,
    pub read_only: bool,
}
impl BufferSet {
    pub fn from_uniform(uniform_buffer: &Buffer) -> Self {
        if uniform_buffer.usage().contains(BufferUsages::UNIFORM) {
            Self {
                buffer: uniform_buffer.clone(),
                read_only: false,
            }
        } else {
            panic!("Buffer is not a uniform buffer in BufferSet::from_uniform()");
        }
    }
    pub fn from_storage(storage_buffer: &Buffer, read_only: bool) -> Self {
        if storage_buffer.usage().contains(BufferUsages::STORAGE) {
            Self {
                buffer: storage_buffer.clone(),
                read_only,
            }
        } else {
            panic!("Buffer is not a storage buffer in BufferSet::from_storage()");
        }
    }
}

/// High-level compute shader runner with automatic pipeline caching.
///
/// `ComputeSystem` provides a structured way to execute compute shaders
/// with multiple input textures, output storage textures, and optional
/// uniform buffers, while reusing pipelines whenever possible.
///
/// ## Features
/// - Automatic compute pipeline caching
/// - Flexible input and output texture bindings
/// - Optional uniform buffer bindings
/// - Built-in sampler for input textures
///
/// ## Design notes
/// - Pipelines are cached based on shader path, texture formats,
///   MSAA sample counts, and uniform count
/// - Bind group layouts are generated dynamically per pipeline
/// - This type owns its own command encoder per dispatch
///
/// This is intended for procedural texture generation, post-processing,
/// and general GPU compute workloads.
pub struct ComputeSystem {
    device: Device,
    queue: Queue,
    pipeline_cache: HashMap<PipelineKey, CachedPipeline>,
    filtering_sampler: Sampler,
    non_filtering_sampler: Sampler,
}

impl ComputeSystem {
    /// Create a new `ComputeSystem`.
    ///
    /// The provided `device` and `queue` are cloned internally (cheap, just handles).
    /// A default linear sampler is created and reused for all input textures.
    pub fn new(device: &Device, queue: &Queue) -> Self {
        let device = device.clone();
        let queue = queue.clone();

        let filtering_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("compute_filtering_sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            ..Default::default()
        });

        let non_filtering_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("compute_non_filtering_sampler"),
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            ..Default::default()
        });

        Self {
            device,
            queue,
            pipeline_cache: HashMap::new(),
            filtering_sampler,
            non_filtering_sampler,
        }
    }
    
    pub(crate) fn compute(
        &mut self,
        encoder: Option<&mut CommandEncoder>,
        label: &str,
        input_views: Vec<&TextureView>,
        output_views: Vec<&TextureView>,
        shader_path: impl AsRef<Path>,
        options: ComputePipelineOptions,
        buffer_sets: &[BufferSet],
        defines: &HashMap<String, bool>,
    ) {
        self.compute_internal(
            encoder,
            label,
            input_views,
            output_views,
            shader_path,
            None,
            options,
            buffer_sets,
            defines,
        );
    }

    pub(crate) fn compute_wgsl(
        &mut self,
        encoder: Option<&mut CommandEncoder>,
        label: &str,
        input_views: Vec<&TextureView>,
        output_views: Vec<&TextureView>,
        shader_id: impl AsRef<Path>,
        shader_source: &str,
        options: ComputePipelineOptions,
        buffer_sets: &[BufferSet],
        defines: &HashMap<String, bool>,
    ) {
        self.compute_internal(
            encoder,
            label,
            input_views,
            output_views,
            shader_id,
            Some(shader_source),
            options,
            buffer_sets,
            defines,
        );
    }

    fn compute_internal(
        &mut self,
        encoder: Option<&mut CommandEncoder>,
        label: &str,
        input_views: Vec<&TextureView>,
        output_views: Vec<&TextureView>,
        shader_path: impl AsRef<Path>,
        shader_source: Option<&str>,
        options: ComputePipelineOptions,
        buffer_sets: &[BufferSet],
        defines: &HashMap<String, bool>,
    ) {
        let encoder_is_none = encoder.is_none();

        #[cfg(debug_assertions)]
        {
            if encoder_is_none {
                let internal_counters = self.device.get_internal_counters();
                let command_encoder_count = internal_counters.hal.command_encoders.read();

                if command_encoder_count > 0 {
                    eprintln!(
                        "\n
                     You're creating a NEW CommandEncoder for this compute dispatch while {} encoder(s) are already open!\n\
                     This is a classic recipe for desynchronization disasters, resource hazards, validation errors, or straight-up crashes.\n\
                     The GPU might execute the submitted commands out of order relative to your other in-flight encoders.\n\
                     FIX: Pass an existing encoder with Some(&mut your_encoder) instead of None.\n\
                     Do NOT ignore this unless you really know what you're doing.\n",
                        command_encoder_count
                    );
                }
            }
        }

        let input_specs: Vec<_> = input_views
            .iter()
            .map(|view| {
                let texture = view.texture();
                let format = texture.format();
                let sample_count = texture.sample_count();
                let is_filterable = self.is_format_filterable(format, sample_count);
                let view_dimension = infer_texture_view_dimension(view);

                (format, sample_count, is_filterable, view_dimension)
            })
            .collect();

        let output_specs: Vec<_> = output_views
            .iter()
            .map(|view| {
                let texture = view.texture();
                (texture.format(), infer_texture_view_dimension(view))
            })
            .collect();

        let buffer_bindings: Vec<_> = buffer_sets
            .iter()
            .map(buffer_binding_type)
            .collect();

        let shader_path = shader_path.as_ref();

        let shader_source_hash = shader_source.map(|source| {
            let mut hasher = DefaultHasher::new();
            source.hash(&mut hasher);
            hasher.finish()
        });

        let key = PipelineKey {
            shader_path: shader_path.to_str().unwrap_or("").to_string(),
            shader_source_hash,
            input_specs: input_specs.clone(),
            output_specs: output_specs.clone(),
            buffer_bindings: buffer_bindings.clone(),
            defines_hash: hash_defines(defines),
        };

        if !self.pipeline_cache.contains_key(&key) {
            let cached = self.create_pipeline(
                shader_path,
                shader_source,
                &input_specs,
                &output_specs,
                &buffer_bindings,
                defines,
            );

            self.pipeline_cache.insert(key.clone(), cached);
        }

        let cached = self.pipeline_cache.get(&key).unwrap();

        let use_filtering = input_specs
            .iter()
            .all(|(format, sample_count, is_filterable, _)| {
                format.has_depth_aspect() || *sample_count > 1 || *is_filterable
            });

        let input_bg = self.create_input_bind_group(
            &cached.bind_group_layouts[0],
            &input_views,
            use_filtering,
        );

        let output_bg = self.create_output_bind_group(
            &cached.bind_group_layouts[1],
            &output_views,
        );

        let buffer_bg = self.create_buffer_bind_group(
            &cached.bind_group_layouts[2],
            buffer_sets,
            Some("Compute Buffers Bind Group"),
        );

        let mut owned_encoder = None;

        let enc = match encoder {
            Some(encoder) => encoder,
            None => {
                owned_encoder = Some(
                    self.device.create_command_encoder(
                        &CommandEncoderDescriptor {
                            label: Some(label),
                        },
                    ),
                );

                owned_encoder.as_mut().unwrap()
            }
        };

        {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });

            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &input_bg, &[]);
            pass.set_bind_group(1, &output_bg, &[]);
            pass.set_bind_group(2, &buffer_bg, &[]);

            pass.dispatch_workgroups(
                options.dispatch_size[0],
                options.dispatch_size[1],
                options.dispatch_size[2],
            );
        }

        if encoder_is_none {
            self.queue.submit(std::iter::once(
                owned_encoder.unwrap().finish(),
            ));
        }
    }
    // let mut compute = ComputeSystem::new(&device, &queue); // Caches device and queue so you don't have to pass it in again
    // compute.compute(
    //     "Resolve Depth",             // Label
    //     vec![&msaa_depth_view],      // Input Views
    //     vec![&resolved_depth_view],  // Input Views
    //     shader_path,                 // Shader Path
    //     options,                     // ComputePipelineOptions
    //     &[&camera_buffer]            // Optional Buffers
    // );
    // let mut render_manager = RenderManager::new(&device, &queue, texture_shaders_path);
    // render_manager.render(
    //     &[TextureKey],               // TextureKeys for included procedural textures
    //     shader_path,                 // Shader Path
    //     options,                     // PipelineOptions
    //     &[&camera_buffer],           // Optional Buffers
    //     pass                         // Your own pass!
    // );

    fn create_pipeline(
        &self,
        shader_path: impl AsRef<Path>,
        shader_source: Option<&str>,
        input_specs: &[(TextureFormat, u32, bool, TextureViewDimension)], // (format, sample_count, is_filterable)
        output_specs: &[(TextureFormat, TextureViewDimension)],
        buffer_bindings: &[BufferBindingType],
        defines: &HashMap<String, bool>,
    ) -> CachedPipeline {
        let shader = match shader_source {
            Some(source) => self.device.create_shader_module(
                ShaderModuleDescriptor {
                    label: Some(shader_path.as_ref().to_str().unwrap_or("embedded compute shader")),
                    source: ShaderSource::Wgsl(source.to_owned().into()),
                },
            ),
            None => compile_wgsl(&self.device, shader_path.as_ref(), defines),
        };

        // Identify textures that can actually use a sampler (non-integer, non-multisampled)
        let samplable_textures: Vec<_> = input_specs
            .iter()
            .filter(|(format, sample_count, _, _)| {
                !is_integer_format(*format) && *sample_count == 1
            })
            .collect();

        // Can only use filtering if ALL samplable textures support it
        let use_filtering = samplable_textures.is_empty()
            || samplable_textures
            .iter()
            .all(|(format, _, is_filterable, _)| {
                format.has_depth_aspect() || *is_filterable
            });

        // Group 0: input textures + sampler
        let mut input_entries: Vec<BindGroupLayoutEntry> = input_specs
            .iter()
            .enumerate()
            .map(|(i, (format, sample_count, is_filterable, view_dimension))| {
                let multisampled = *sample_count > 1;
                let sample_type =
                    get_texture_sample_type(*format, *is_filterable, multisampled);

                BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type,
                        view_dimension: *view_dimension,
                        multisampled,
                    },
                    count: None,
                }
            })
            .collect();

        // Add sampler if there are any inputs (even if not used, shader might expect it)
        if !input_specs.is_empty() {
            let sampler_type = if use_filtering {
                SamplerBindingType::Filtering
            } else {
                SamplerBindingType::NonFiltering
            };

            input_entries.push(BindGroupLayoutEntry {
                binding: input_specs.len() as u32,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Sampler(sampler_type),
                count: None,
            });
        }

        let input_layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("compute_input_layout"),
                entries: &input_entries,
            });

        // Group 1: output storage textures
        let output_entries: Vec<BindGroupLayoutEntry> = output_specs
            .iter()
            .enumerate()
            .map(|(i, (format, view_dimension))| {
                #[cfg(debug_assertions)]
                if !is_storage_compatible(*format) {
                    eprintln!(
                        "Warning: Format {:?} may not be supported as a storage texture",
                        format
                    );
                }

                BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: *format,
                        view_dimension: *view_dimension,
                    },
                    count: None,
                }
            })
            .collect();

        let output_layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("compute_output_layout"),
                entries: &output_entries,
            });

        // Group 2: buffers
        let buffer_entries: Vec<BindGroupLayoutEntry> = buffer_bindings
            .iter()
            .enumerate()
            .map(|(i, ty)| BindGroupLayoutEntry {
                binding: i as u32,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: *ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();

        let buffer_layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("compute_buffer_layout"),
                entries: &buffer_entries,
            });

        let bind_group_layouts = [input_layout, output_layout, buffer_layout];

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("compute_pipeline_layout"),
                bind_group_layouts: &bind_group_layouts.iter().map(|bgl| Some(bgl)).collect::<Vec<_>>(),
                immediate_size: 0,
            });

        let pipeline = self
            .device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(shader_path.as_ref().to_str().unwrap_or("")),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        CachedPipeline {
            pipeline,
            bind_group_layouts,
        }
    }

    fn create_input_bind_group(
        &self,
        layout: &BindGroupLayout,
        views: &[&TextureView],
        use_filtering: bool,
    ) -> BindGroup {
        let mut entries: Vec<BindGroupEntry> = views
            .iter()
            .enumerate()
            .map(|(i, view)| BindGroupEntry {
                binding: i as u32,
                resource: BindingResource::TextureView(view),
            })
            .collect();

        if !views.is_empty() {
            let sampler = if use_filtering {
                &self.filtering_sampler
            } else {
                &self.non_filtering_sampler
            };

            entries.push(BindGroupEntry {
                binding: views.len() as u32,
                resource: BindingResource::Sampler(sampler),
            });
        }

        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("compute_input_bg"),
            layout,
            entries: &entries,
        })
    }

    fn create_output_bind_group(
        &self,
        layout: &BindGroupLayout,
        views: &[&TextureView],
    ) -> BindGroup {
        let entries: Vec<BindGroupEntry> = views
            .iter()
            .enumerate()
            .map(|(i, view)| BindGroupEntry {
                binding: i as u32,
                resource: BindingResource::TextureView(view),
            })
            .collect();

        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("compute_output_bg"),
            layout,
            entries: &entries,
        })
    }

    fn create_buffer_bind_group(
        &self,
        layout: &BindGroupLayout,
        buffer_sets: &[BufferSet],
        label: Option<&str>,
    ) -> BindGroup {
        let entries: Vec<BindGroupEntry> = buffer_sets
            .iter()
            .enumerate()
            .map(|(i, buffer_set)| BindGroupEntry {
                binding: i as u32,
                resource: buffer_set.buffer.as_entire_binding(),
            })
            .collect();

        self.device.create_bind_group(&BindGroupDescriptor {
            label,
            layout,
            entries: &entries,
        })
    }

    /// Clear the internal compute pipeline cache.
    ///
    /// Call this if compute shaders on disk have changed and pipelines
    /// need to be recreated.
    pub fn invalidate_cache(&mut self) {
        self.pipeline_cache.clear();
    }
    fn is_format_filterable(&self, format: TextureFormat, sample_count: u32) -> bool {
        if sample_count > 1 {
            // MSAA textures use textureLoad, filterability doesn't apply
            return false;
        }

        // Determine the appropriate aspect for the format
        let aspect = figure_out_aspect(format);

        // Depth/stencil textures have their own sample type, not filterable float
        if format.has_depth_aspect() || format.has_stencil_aspect() {
            return false;
        }

        // Check if the format supports filtering with current device features
        match format.sample_type(aspect, Some(self.device.features())) {
            Some(TextureSampleType::Float { filterable }) => filterable,
            _ => false,
        }
    }
}
pub(crate) fn figure_out_aspect(format: TextureFormat) -> Option<TextureAspect> {
    if format.has_depth_aspect() && format.has_stencil_aspect() {
        Some(TextureAspect::DepthOnly) // Only use depth somehow I guess, needs investigating wtf...
        // panic!("Fullscreen Debug Render received a Depth texture with both Depth aspect and Stencil aspect, which wgpu doesn't allow to be used in shaders together. \n \n \
        // Solution: Make another view of the same texture with TextureAspect::DepthOnly and pass that in instead. \n")
    } else if format.has_depth_aspect() {
        Some(TextureAspect::DepthOnly)
    } else if format.has_stencil_aspect() {
        Some(TextureAspect::StencilOnly)
    } else {
        None
    }
}
fn buffer_binding_type(buffer_set: &BufferSet) -> BufferBindingType {
    let usage = buffer_set.buffer.usage();

    if usage.contains(BufferUsages::UNIFORM) {
        BufferBindingType::Uniform
    } else if usage.contains(BufferUsages::STORAGE) {
        BufferBindingType::Storage { read_only: buffer_set.read_only }
    } else {
        panic!(
            "Buffer {:?} has unsupported usage {:?} for compute binding",
            buffer_set,
            usage
        );
    }
}
/// Determines the correct TextureSampleType for any format
fn get_texture_sample_type(
    format: TextureFormat,
    is_filterable: bool,
    multisampled: bool,
) -> TextureSampleType {
    use wgpu::TextureFormat::*;

    // Handle depth formats first
    if format.has_depth_aspect() {
        return TextureSampleType::Depth;
    }

    match format {
        // Stencil-only format
        Stencil8 => TextureSampleType::Uint,

        // Unsigned integer formats
        R8Uint | R16Uint | R32Uint
        | Rg8Uint | Rg16Uint | Rg32Uint
        | Rgba8Uint | Rgba16Uint | Rgba32Uint
        | Rgb10a2Uint => TextureSampleType::Uint,

        // Signed integer formats
        R8Sint | R16Sint | R32Sint
        | Rg8Sint | Rg16Sint | Rg32Sint
        | Rgba8Sint | Rgba16Sint | Rgba32Sint => TextureSampleType::Sint,

        // All other formats are float-compatible (Unorm, Snorm, Float, Srgb, etc.)
        _ => TextureSampleType::Float {
            filterable: is_filterable && !multisampled,
        },
    }
}

/// Check if format is an integer format (cannot use texture sampling, only textureLoad)
fn is_integer_format(format: TextureFormat) -> bool {
    use wgpu::TextureFormat::*;
    matches!(
            format,
            R8Uint | R16Uint | R32Uint
            | Rg8Uint | Rg16Uint | Rg32Uint
            | Rgba8Uint | Rgba16Uint | Rgba32Uint
            | Rgb10a2Uint
            | R8Sint | R16Sint | R32Sint
            | Rg8Sint | Rg16Sint | Rg32Sint
            | Rgba8Sint | Rgba16Sint | Rgba32Sint
            | Stencil8
        )
}

/// Check if format can be used as a storage texture (output)
pub fn is_storage_compatible(format: TextureFormat) -> bool {
    use wgpu::TextureFormat::*;
    matches!(
            format,
            // Core storage formats (always supported)
            R32Float | R32Uint | R32Sint
            | Rg32Float | Rg32Uint | Rg32Sint
            | Rgba8Unorm | Rgba8Snorm | Rgba8Uint | Rgba8Sint
            | Rgba16Float | Rgba16Uint | Rgba16Sint
            | Rgba32Float | Rgba32Uint | Rgba32Sint
            // Extended formats (may require features, but let wgpu validate)
            | R16Float | Rg16Float
            | R8Unorm | Rg8Unorm
            | R8Uint | R8Sint | Rg8Uint | Rg8Sint
            | R16Uint | R16Sint | Rg16Uint | Rg16Sint
            | Bgra8Unorm
        )
}

fn infer_texture_view_dimension(view: &TextureView) -> TextureViewDimension {
    let texture = view.texture();

    match texture.dimension() {
        TextureDimension::D1 => TextureViewDimension::D1,
        TextureDimension::D2 => {
            if texture.depth_or_array_layers() > 1 {
                TextureViewDimension::D2Array
            } else {
                TextureViewDimension::D2
            }
        }
        TextureDimension::D3 => TextureViewDimension::D3,
    }
}