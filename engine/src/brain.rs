//! GPU brain core (Phase 1): Izhikevich neurons, OU background drive, sparse
//! distance-based connectivity, atomic-free current gather. Owns all buffers
//! and compute pipelines.

use crate::config::Config;
use crate::rng::Rng;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    dt: f32,
    syn_scale: f32,
    tau_syn: f32,
    tau_ou: f32,
    bg_mu: f32,
    bg_sigma: f32,
    _pad: f32,
}

#[derive(Clone, Copy)]
pub struct BrainScalars {
    pub dt: f32,
    pub syn_scale: f32,
    pub tau_syn: f32,
    pub tau_ou: f32,
    pub bg_mu: f32,
    pub bg_sigma: f32,
}

impl BrainScalars {
    pub fn from_config(cfg: &Config) -> Self {
        BrainScalars {
            dt: cfg.dt_ms,
            syn_scale: cfg.syn_scale,
            tau_syn: cfg.tau_syn_ms,
            tau_ou: cfg.tau_ou_ms,
            bg_mu: cfg.bg_mu,
            bg_sigma: cfg.bg_sigma,
        }
    }
    pub fn quiet(dt: f32) -> Self {
        BrainScalars { dt, syn_scale: 1.0, tau_syn: 5.0, tau_ou: 5.0, bg_mu: 0.0, bg_sigma: 0.0 }
    }
}

fn default_param_table() -> Vec<[f32; 4]> {
    vec![
        [0.02, 0.2, -65.0, 8.0], // 0: RS excitatory
        [0.10, 0.2, -65.0, 2.0], // 1: FS inhibitory
    ]
}

/// Incoming-synapse lists grouped by postsynaptic neuron (CSC-by-post).
pub struct Connectivity {
    pub offsets: Vec<u32>,   // length n+1
    pub pre_index: Vec<u32>, // length E
    pub weight: Vec<f32>,    // length E
}

impl Connectivity {
    pub fn empty(n: usize) -> Self {
        Connectivity { offsets: vec![0u32; n + 1], pre_index: vec![0u32], weight: vec![0.0f32] }
    }
    pub fn synapses(&self) -> usize {
        *self.offsets.last().unwrap() as usize
    }
}

/// Build sparse, distance-biased connectivity. Dale's principle: a neuron's
/// outgoing weights share its sign (excitatory +, inhibitory −).
pub fn build_connectivity(
    n: usize,
    pos: &[[f32; 3]],
    type_id: &[u32],
    cfg: &Config,
    seed: u64,
) -> Connectivity {
    let mut rng = Rng::new(seed ^ 0xC0FFEE_1234);
    let k = cfg.k_out as usize;
    let lambda = cfg.lambda;
    let p0 = cfg.p0;
    let lr = cfg.long_range;
    let max_attempts = (k * 16).max(2000);

    let mut incoming: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];

    for pre in 0..n {
        let w = if type_id[pre] == 0 { cfg.w_exc } else { -cfg.w_inh };
        let mut added = 0usize;
        let mut attempts = 0usize;
        while added < k && attempts < max_attempts {
            attempts += 1;
            let j = (rng.next_u64() % n as u64) as usize;
            if j == pre {
                continue;
            }
            let dx = pos[pre][0] - pos[j][0];
            let dy = pos[pre][1] - pos[j][1];
            let dz = pos[pre][2] - pos[j][2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let prob = p0 * (-dist / lambda).exp() + lr;
            if rng.f32() < prob {
                incoming[j].push((pre as u32, w));
                added += 1;
            }
        }
    }

    let mut offsets = vec![0u32; n + 1];
    for j in 0..n {
        offsets[j + 1] = offsets[j] + incoming[j].len() as u32;
    }
    let e = offsets[n] as usize;
    let mut pre_index = Vec::with_capacity(e.max(1));
    let mut weight = Vec::with_capacity(e.max(1));
    for j in 0..n {
        for &(p, w) in &incoming[j] {
            pre_index.push(p);
            weight.push(w);
        }
    }
    if pre_index.is_empty() {
        pre_index.push(0);
        weight.push(0.0);
    }

    Connectivity { offsets, pre_index, weight }
}

pub struct Brain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub n: u32,

    params_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    type_buf: wgpu::Buffer,
    i_syn_buf: wgpu::Buffer,
    spike_buf: wgpu::Buffer,
    ptable_buf: wgpu::Buffer,
    i_ext_buf: wgpu::Buffer,
    spike_count_buf: wgpu::Buffer,
    i_bg_buf: wgpu::Buffer,
    rng_buf: wgpu::Buffer,
    offsets_buf: wgpu::Buffer,
    pre_buf: wgpu::Buffer,
    weight_buf: wgpu::Buffer,

    bind_group: wgpu::BindGroup,
    integrate: wgpu::ComputePipeline,
    noise: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
}

impl Brain {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n: u32,
        type_id: &[u32],
        conn: &Connectivity,
        sc: BrainScalars,
        seed: u64,
    ) -> Brain {
        let nn = n as usize;
        assert_eq!(type_id.len(), nn);
        let ptable = default_param_table();

        let mut v0 = vec![-65.0f32; nn];
        let mut u0 = vec![0.0f32; nn];
        for i in 0..nn {
            let b = ptable[type_id[i] as usize][1];
            u0[i] = b * v0[i];
        }
        let _ = &mut v0;

        // per-neuron PRNG seeds (nonzero)
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
        let rng_state: Vec<u32> = (0..nn)
            .map(|_| {
                let r = (rng.next_u64() as u32) | 1;
                r
            })
            .collect();

        let params = Params {
            n,
            dt: sc.dt,
            syn_scale: sc.syn_scale,
            tau_syn: sc.tau_syn,
            tau_ou: sc.tau_ou,
            bg_mu: sc.bg_mu,
            bg_sigma: sc.bg_sigma,
            _pad: 0.0,
        };

        let mk = |label: &str, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
        };

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let v_buf = mk("v", bytemuck::cast_slice(&v0));
        let u_buf = mk("u", bytemuck::cast_slice(&u0));
        let type_buf = mk("type_id", bytemuck::cast_slice(type_id));
        let i_syn_buf = mk("i_syn", bytemuck::cast_slice(&vec![0.0f32; nn]));
        let spike_buf = mk("spike", bytemuck::cast_slice(&vec![0u32; nn]));
        let ptable_buf = mk("param_table", bytemuck::cast_slice(&ptable));
        let i_ext_buf = mk("i_ext", bytemuck::cast_slice(&vec![0.0f32; nn]));
        let spike_count_buf = mk("spike_count", bytemuck::cast_slice(&vec![0u32; nn]));
        let i_bg_buf = mk("i_bg", bytemuck::cast_slice(&vec![sc.bg_mu; nn]));
        let rng_buf = mk("rng_state", bytemuck::cast_slice(&rng_state));
        let offsets_buf = mk("post_offsets", bytemuck::cast_slice(&conn.offsets));
        let pre_buf = mk("pre_index", bytemuck::cast_slice(&conn.pre_index));
        let weight_buf = mk("weight", bytemuck::cast_slice(&conn.weight));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brain.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/brain.wgsl").into()),
        });

        let read_only = |i: u32| matches!(i, 3 | 6 | 7 | 11 | 12 | 13);
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..14u32)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: if i == 0 {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }
                } else {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: read_only(i) },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }
                },
                count: None,
            })
            .collect();

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("brain-bgl"),
            entries: &entries,
        });

        let buffers = [
            &params_buf,
            &v_buf,
            &u_buf,
            &type_buf,
            &i_syn_buf,
            &spike_buf,
            &ptable_buf,
            &i_ext_buf,
            &spike_count_buf,
            &i_bg_buf,
            &rng_buf,
            &offsets_buf,
            &pre_buf,
            &weight_buf,
        ];
        let bg_entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("brain-bg"),
            layout: &bgl,
            entries: &bg_entries,
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("brain-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mk_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let integrate = mk_pipe("integrate");
        let noise = mk_pipe("noise");
        let gather = mk_pipe("gather");

        Brain {
            device: device.clone(),
            queue: queue.clone(),
            n,
            params_buf,
            v_buf,
            u_buf,
            type_buf,
            i_syn_buf,
            spike_buf,
            ptable_buf,
            i_ext_buf,
            spike_count_buf,
            i_bg_buf,
            rng_buf,
            offsets_buf,
            pre_buf,
            weight_buf,
            bind_group,
            integrate,
            noise,
            gather,
        }
    }

    pub fn set_i_ext(&self, i_ext: &[f32]) {
        self.queue.write_buffer(&self.i_ext_buf, 0, bytemuck::cast_slice(i_ext));
    }

    pub fn reset_counts(&self) {
        self.queue
            .write_buffer(&self.spike_count_buf, 0, bytemuck::cast_slice(&vec![0u32; self.n as usize]));
    }

    fn wg(&self) -> u32 {
        (self.n + 255) / 256
    }

    /// Integrate-only (for the f–I self-test; no synapses, no noise).
    pub fn step(&self, steps: u32) {
        let wg = self.wg();
        let mut enc =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("step") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.integrate);
            pass.set_bind_group(0, &self.bind_group, &[]);
            for _ in 0..steps {
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Full network step: noise → gather → integrate, `steps` times.
    pub fn step_network(&self, steps: u32) {
        let wg = self.wg();
        let mut enc =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("net") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("net-pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            for _ in 0..steps {
                pass.set_pipeline(&self.noise);
                pass.dispatch_workgroups(wg, 1, 1);
                pass.set_pipeline(&self.gather);
                pass.dispatch_workgroups(wg, 1, 1);
                pass.set_pipeline(&self.integrate);
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }

    fn read_u32(&self, buf: &wgpu::Buffer) -> Vec<u32> {
        let size = (self.n as u64) * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).ok();
        let data = slice.get_mapped_range().expect("map read");
        let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    pub fn read_spike_counts(&self) -> Vec<u32> {
        self.read_u32(&self.spike_count_buf)
    }

    pub fn read_v(&self) -> Vec<f32> {
        self.read_u32(&self.v_buf).iter().map(|&x| f32::from_bits(x)).collect()
    }

    pub fn read_spike(&self) -> Vec<u32> {
        self.read_u32(&self.spike_buf)
    }
}
