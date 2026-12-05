//! Vendor-neutral GPU context (wgpu → Vulkan/DX12 on the 9070 XT).
//! Requests the adapter's real hardware limits so synapse buffers aren't
//! capped at wgpu's conservative 128 MB default.

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
}

impl Gpu {
    pub fn new() -> Gpu {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("no suitable GPU adapter found");

        let info = adapter.get_info();
        // Use the hardware's real limits (raises the 128 MB storage-buffer default).
        let limits = adapter.limits();

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("caine-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            default_queue: wgpu::QueueDescriptor::default(),
        }))
        .expect("failed to create device");

        Gpu { device, queue, info, limits }
    }

    pub fn report(&self) {
        println!("GPU adapter : {}", self.info.name);
        println!("backend     : {:?}", self.info.backend);
        println!("device type : {:?}", self.info.device_type);
        println!("driver      : {} {}", self.info.driver, self.info.driver_info);
        println!(
            "max storage buffer binding : {} MB",
            self.limits.max_storage_buffer_binding_size / (1024 * 1024)
        );
        println!(
            "max buffer size            : {} MB",
            self.limits.max_buffer_size / (1024 * 1024)
        );
    }
}
