use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::QueueDescriptor;
use wgpu::util::DeviceExt;
use wgpu_render_manager::generator::{
    MipmapMode, ProceduralTextureShader, TextureCompressionMode, TextureKey, TextureParams,
};
use wgpu_render_manager::pipelines::PipelineOptions;
use wgpu_render_manager::renderer::{RenderManager, TEXTURE_BINDING_ARRAY_CAPACITY};
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, OwnedDisplayHandle};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};
use winit::application::ApplicationHandler;

const MATERIAL_SHADER_PATH: &str = "examples/shaders/pbr_material.wgsl";
const AUXILIARY_SHADER_PATH: &str = "examples/shaders/auxiliary_material.wgsl";
const SINGLE_SHADER_PATH: &str = "examples/shaders/single_material.wgsl";
const VIEWER_SHADER_PATH: &str = "examples/shaders/pbr_viewer.wgsl";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewerUniforms {
    resolution: [f32; 2],
    pan: [f32; 2],
    zoom: f32,
    light_angle: f32,
    light_elevation: f32,
    texture_base: u32,
    texture_count: u32,
    padding: u32,
}

struct State {
    instance: wgpu::Instance,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    render_manager: RenderManager,
    pipeline_options: PipelineOptions<'static>,
    viewer_uniforms: ViewerUniforms,
    viewer_buffer: wgpu::Buffer,
    drag_button: Option<MouseButton>,
    last_cursor: Option<PhysicalPosition<f64>>,
}

impl State {
    async fn new(
        display: OwnedDisplayHandle,
        window: Arc<Window>,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_with_display_handle(Box::new(display)),
        );

        let surface = instance
            .create_surface(window.clone())
            .map_err(|error| error.to_string())?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| format!("No suitable GPU adapter: {error}"))?;

        let required_features = wgpu::Features::TEXTURE_BINDING_ARRAY | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        let supported_features = adapter.features();

        if !supported_features.contains(required_features) {
            return Err(
                "This GPU does not support wgpu::Features::TEXTURE_BINDING_ARRAY.".into(),
            );
        }

        let adapter_limits = adapter.limits();

        if adapter_limits.max_binding_array_elements_per_shader_stage
            < TEXTURE_BINDING_ARRAY_CAPACITY
        {
            return Err(format!(
                "The GPU supports only {} binding-array elements per shader stage; this example requires {}.",
                adapter_limits.max_binding_array_elements_per_shader_stage,
                TEXTURE_BINDING_ARRAY_CAPACITY
            ));
        }

        let mut required_limits = wgpu::Limits::default().using_resolution(adapter_limits);
        required_limits.max_storage_textures_per_shader_stage = 12;
        required_limits.max_binding_array_elements_per_shader_stage = TEXTURE_BINDING_ARRAY_CAPACITY;
        let limits = adapter.limits();

        println!("GPU storage texture limits:");
        println!(
            "  Storage textures per shader stage: {}",
            limits.max_storage_textures_per_shader_stage
        );
        println!(
            "  Storage buffers per shader stage: {}",
            limits.max_storage_buffers_per_shader_stage
        );
        println!(
            "  Sampled textures per shader stage: {}",
            limits.max_sampled_textures_per_shader_stage
        );
        println!(
            "  Binding array elements per shader stage: {}",
            limits.max_binding_array_elements_per_shader_stage
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("procedural PBR viewer device"),
                required_features,
                required_limits,
                default_queue: QueueDescriptor::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|error| format!("Failed to create wgpu device: {error}"))?;

        let capabilities = surface.get_capabilities(&adapter);
        let surface_format = capabilities
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::has_srgb_suffix)
            .unwrap_or(capabilities.formats[0]);

        let size = window.inner_size();
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: capabilities.alpha_modes[0],
            view_formats: Vec::new(),
        };
        surface.configure(&device, &surface_config);

        let mut render_manager = RenderManager::new(&device, &queue);

        let procedural_shader = ProceduralTextureShader::new(MATERIAL_SHADER_PATH)
            .output("base_color", wgpu::TextureFormat::Rgba8Unorm)
            .output("normal", wgpu::TextureFormat::Rgba8Unorm)
            .output("surface", wgpu::TextureFormat::Rgba8Unorm)
            .output("anisotropy_coat", wgpu::TextureFormat::Rgba8Unorm);

        let auxiliary_shader = ProceduralTextureShader::new(AUXILIARY_SHADER_PATH)
            .output("auxiliary_color", wgpu::TextureFormat::Rgba8Unorm)
            .output("auxiliary_mask", wgpu::TextureFormat::Rgba8Unorm);

        let single_shader = ProceduralTextureShader::new(SINGLE_SHADER_PATH)
            .output("single_pattern", wgpu::TextureFormat::Rgba8Unorm);

        let params = TextureParams::default()
            .with_seed(71)
            .with_scale(5.5)
            .with_roughness(0.32)
            .with_octaves(5.0)
            .with_persistence(0.52)
            .with_lacunarity(2.1)
            .with_primary_color([0.055, 0.34, 0.29, 1.0])
            .with_secondary_color([0.78, 0.22, 0.075, 1.0]);

        let auxiliary_params = TextureParams::default()
            .with_seed(19)
            .with_scale(7.0)
            .with_octaves(4.0)
            .with_primary_color([0.18, 0.07, 0.025, 1.0])
            .with_secondary_color([0.72, 0.39, 0.13, 1.0]);

        let single_params = TextureParams::default()
            .with_seed(113)
            .with_scale(9.0)
            .with_octaves(3.0)
            .with_primary_color([0.12, 0.28, 0.68, 1.0])
            .with_secondary_color([0.92, 0.72, 0.17, 1.0]);
        let res: u32 = 8192;
        let texture_keys = [
            TextureKey::new(
                MATERIAL_SHADER_PATH,
                params,
                res,
                MipmapMode::Generate,
                TextureCompressionMode::None,
            ),
            TextureKey::new(
                AUXILIARY_SHADER_PATH,
                auxiliary_params,
                res,
                MipmapMode::Generate,
                TextureCompressionMode::None,
            ),
            TextureKey::new(
                SINGLE_SHADER_PATH,
                single_params,
                res,
                MipmapMode::Generate,
                TextureCompressionMode::None,
            ),
        ];

        let handles = render_manager.ensure_texture_sets(&texture_keys, &[procedural_shader, auxiliary_shader, single_shader])?;
        let texture_set = handles[0];
        let auxiliary_set = handles[1];
        let single_set = handles[2];

        if texture_set.output_count != 4
            || auxiliary_set.output_count != 2
            || single_set.output_count != 1
        {
            return Err(format!(
                "Unexpected output counts: PBR {}, auxiliary {}, single {}.",
                texture_set.output_count,
                auxiliary_set.output_count,
                single_set.output_count
            ));
        }

        if auxiliary_set.base_index != texture_set.base_index + texture_set.output_count
            || single_set.base_index != auxiliary_set.base_index + auxiliary_set.output_count
        {
            return Err("Texture sets were not allocated contiguously.".into());
        }

        println!(
            "Dense texture allocation verified: PBR [{}..{}), auxiliary [{}..{}), single [{}..{}).",
            texture_set.base_index,
            texture_set.base_index + texture_set.output_count,
            auxiliary_set.base_index,
            auxiliary_set.base_index + auxiliary_set.output_count,
            single_set.base_index,
            single_set.base_index + single_set.output_count,
        );

        let viewer_uniforms = ViewerUniforms {
            resolution: [size.width.max(1) as f32, size.height.max(1) as f32],
            pan: [0.0, 0.0],
            zoom: 1.0,
            light_angle: 0.72,
            light_elevation: 0.65,
            texture_base: texture_set.base_index,
            texture_count: texture_set.output_count,
            padding: 0,
        };

        let viewer_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("PBR viewer uniforms"),
            contents: bytemuck::bytes_of(&viewer_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let pipeline_options = PipelineOptions::default().with_target(
            wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            },
        );

        Ok(Self {
            instance,
            window,
            surface,
            surface_config,
            device,
            queue,
            render_manager,
            pipeline_options,
            viewer_uniforms,
            viewer_buffer,
            drag_button: None,
            last_cursor: None,
        })
    }

    fn configure_surface(&self) {
        if self.surface_config.width > 0 && self.surface_config.height > 0 {
            self.surface.configure(&self.device, &self.surface_config);
        }
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }

        self.surface_config.width = size.width;
        self.surface_config.height = size.height;
        self.viewer_uniforms.resolution = [size.width as f32, size.height as f32];
        self.configure_surface();
    }

    fn upload_uniforms(&self) {
        self.queue.write_buffer(
            &self.viewer_buffer,
            0,
            bytemuck::bytes_of(&self.viewer_uniforms),
        );
    }

    fn handle_cursor_moved(&mut self, position: PhysicalPosition<f64>) {
        if let (Some(button), Some(previous)) = (self.drag_button, self.last_cursor) {
            let delta_x = position.x - previous.x;
            let delta_y = position.y - previous.y;

            match button {
                MouseButton::Left => {
                    let width = self.surface_config.width.max(1) as f64;
                    let height = self.surface_config.height.max(1) as f64;
                    let zoom = self.viewer_uniforms.zoom as f64;
                    self.viewer_uniforms.pan[0] += (delta_x / width / zoom) as f32;
                    self.viewer_uniforms.pan[1] += (delta_y / height / zoom) as f32;
                }
                MouseButton::Right => {
                    self.viewer_uniforms.light_angle -= delta_x as f32 * 0.009;
                    self.viewer_uniforms.light_elevation =
                        (self.viewer_uniforms.light_elevation + delta_y as f32 * 0.009)
                            .clamp(-1.25, 1.25);
                }
                _ => {}
            }
        }

        self.last_cursor = Some(position);
    }

    fn handle_scroll(&mut self, delta: MouseScrollDelta) {
        let amount = match delta {
            MouseScrollDelta::LineDelta(_, y) => y as f64,
            MouseScrollDelta::PixelDelta(position) => position.y / 40.0,
        };

        self.viewer_uniforms.zoom =
            (self.viewer_uniforms.zoom * (amount as f32 * 0.12).exp()).clamp(0.3, 8.0);
    }

    fn render(&mut self) {
        self.upload_uniforms();

        let surface_texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => texture,
            wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Timeout => return,
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                drop(texture);
                self.configure_surface();
                return;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.configure_surface();
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                unreachable!("Surface validation error without an error scope")
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.surface = self
                    .instance
                    .create_surface(self.window.clone())
                    .expect("Failed to recreate the surface");
                self.configure_surface();
                return;
            }
        };

        let target_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("PBR viewer frame"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("PBR texture and material viewer"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.016,
                            b: 0.025,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            self.render_manager.render_with_textures(
                &[],
                VIEWER_SHADER_PATH,
                &self.pipeline_options,
                &[&self.viewer_buffer],
                &mut pass,
            );

            pass.draw(0..3, 0..1);
        }

        self.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        self.queue.present(surface_texture);
    }
}

#[derive(Default)]
struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(
                            "PBR Lab | 1 Base | 2 Normal | 3 Metal | 4 Rough | 5 AO | 6 Height | 7 Anisotropy | 8 Clearcoat | 9 Detail | 10 PBR | 11 Auxiliary | 12 Single | LMB pan | Wheel zoom | RMB light",
                        )
                        .with_inner_size(PhysicalSize::new(1600, 900)),
                )
                .expect("Failed to create window"),
        );

        match pollster::block_on(State::new(
            event_loop.owned_display_handle(),
            window.clone(),
        )) {
            Ok(state) => {
                self.state = Some(state);
                window.request_redraw();
            }
            Err(error) => {
                eprintln!("{error}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                state.resize(size);
                state.window.request_redraw();
            }
            WindowEvent::RedrawRequested => state.render(),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } => {
                if matches!(button, MouseButton::Left | MouseButton::Right) {
                    state.drag_button = Some(button);
                }
                state.window.request_redraw();
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button,
                ..
            } => {
                if state.drag_button == Some(button) {
                    state.drag_button = None;
                }
                state.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                state.handle_cursor_moved(position);
                state.window.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                state.handle_scroll(delta);
                state.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Escape) =>
            {
                event_loop.exit();
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Home) =>
            {
                state.viewer_uniforms.pan = [0.0, 0.0];
                state.viewer_uniforms.zoom = 1.0;
                state.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("Failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("Event loop failed");
}
