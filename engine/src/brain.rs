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
    tau_syn_slow: f32, // synaptic decay for memory cells (types 2/3)
    // Phase 4 plasticity
    tau_pre: f32,
    tau_post: f32,
    tau_elig: f32,
    a_plus: f32,
    a_minus: f32,
    lr: f32,
    reward: f32,
    w_max: f32,
    plastic: u32,
    // short-term synaptic depression (excitatory); std_u = 0 → off, bit-exact
    std_u: f32,
    std_tau_rec: f32,
    tau_syn_mid: f32, // synaptic decay for type 4 (was padding: layout unchanged)
    // receptor-based synapses: 1 = slow NMDA-like only for memory recurrence
    // (pre type 2 → post type 2/3), every other synapse fast; 0 = legacy
    // post-type decay, bit-exact. Padded to keep the struct 16-byte aligned.
    receptor_mode: u32,
    _p4: u32,
    _p5: u32,
    _p6: u32,
}

// byte offset of `reward` within Params (field index 14 → 14*4).
const REWARD_OFFSET: u64 = 14 * 4;

#[derive(Clone, Copy)]
pub struct BrainScalars {
    pub dt: f32,
    pub syn_scale: f32,
    pub tau_syn: f32,
    /// Synaptic decay for memory cells (neuron types 2/3): slow, NMDA-like, so a
    /// recurrent assembly gets a smooth drive and can hold persistent activity.
    pub tau_syn_slow: f32,
    pub tau_ou: f32,
    pub bg_mu: f32,
    pub bg_sigma: f32,
    // plasticity
    pub plastic: bool,
    pub tau_pre: f32,
    pub tau_post: f32,
    pub tau_elig: f32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub lr: f32,
    pub w_max: f32,
    // short-term synaptic depression on memory-cell (type 2) synapses
    // (Tsodyks–Markram): fraction of transmitter used per spike (0 = off) and its
    // recovery time.
    pub std_u: f32,
    pub std_tau_rec: f32,
    /// Receptor-based synaptic currents. Off (the default): one current per
    /// neuron whose decay is chosen by the POSTsynaptic type (`tau_syn` for
    /// types 0/1, `tau_syn_slow` for memory types 2/3) — today's exact
    /// behaviour. On: two currents per neuron, `i_fast` (AMPA/GABA-A, `tau_syn`)
    /// and `i_slow` (NMDA, `tau_syn_slow`). A synapse is slow only when it is
    /// recurrence inside memory: a memory RS cell (type 2) onto a memory cell
    /// (type 2 or 3). Everything else is fast: a memory cell's inhibition and
    /// input, and memory's output onto ordinary cells (types 0/1 and any other
    /// non-memory type) — so a readout downstream of memory can tell an
    /// ignition burst from a hold.
    pub receptor_mode: bool,
}

impl BrainScalars {
    pub fn from_config(cfg: &Config) -> Self {
        BrainScalars {
            dt: cfg.dt_ms,
            syn_scale: cfg.syn_scale,
            tau_syn: cfg.tau_syn_ms,
            tau_syn_slow: 120.0,
            tau_ou: cfg.tau_ou_ms,
            bg_mu: cfg.bg_mu,
            bg_sigma: cfg.bg_sigma,
            plastic: cfg.stdp_enabled,
            tau_pre: cfg.tau_pre_ms,
            tau_post: cfg.tau_post_ms,
            tau_elig: cfg.tau_elig_ms,
            a_plus: cfg.stdp_a_plus,
            a_minus: cfg.stdp_a_minus,
            lr: cfg.stdp_lr,
            w_max: cfg.w_max,
            std_u: 0.0,
            std_tau_rec: 200.0,
            receptor_mode: false,
        }
    }
    pub fn quiet(dt: f32) -> Self {
        BrainScalars {
            dt,
            syn_scale: 1.0,
            tau_syn: 5.0,
            tau_syn_slow: 120.0,
            tau_ou: 5.0,
            bg_mu: 0.0,
            bg_sigma: 0.0,
            plastic: false,
            tau_pre: 20.0,
            tau_post: 20.0,
            tau_elig: 200.0,
            a_plus: 1.0,
            a_minus: 1.0,
            lr: 0.01,
            w_max: 4.0,
            std_u: 0.0,
            std_tau_rec: 200.0,
            receptor_mode: false,
        }
    }
}

/// Neuron type ids. Even = excitatory, odd = inhibitory (plasticity relies on
/// this). Types 2/3 are "memory" variants of RS/FS: same Izhikevich dynamics, but
/// slow (NMDA-like) synapses, and type 2 has short-term depression — the cells a
/// working-memory attractor is built from.
pub const T_RS: u32 = 0;
pub const T_FS: u32 = 1;
pub const T_RS_MEM: u32 = 2;
pub const T_FS_MEM: u32 = 3;
/// Type 4: RS with medium-speed synapses (`TAU_SYN_MID`), no depression. For
/// cells that must report a *state* — "is this memory cell held?" — smoothly
/// enough to ignore single-spike kicks and onset bursts, yet quickly enough to
/// stop reporting it within a few tens of ms once the state is gone.
pub const T_RS_MID: u32 = 4;

/// Synaptic decay (ms) of type-4 cells: a fixed property of the type, like its
/// Izhikevich parameters (so snapshots need no new field).
pub const TAU_SYN_MID: f32 = 100.0;


fn default_param_table() -> Vec<[f32; 4]> {
    vec![
        [0.02, 0.2, -65.0, 8.0], // 0: RS excitatory
        [0.10, 0.2, -65.0, 2.0], // 1: FS inhibitory
        [0.02, 0.2, -65.0, 8.0], // 2: RS excitatory, memory cell (slow synapses + STD)
        [0.10, 0.2, -65.0, 2.0], // 3: FS inhibitory, memory pool (slow synapses)
        [0.02, 0.2, -65.0, 8.0], // 4: RS excitatory, medium synapses (TAU_SYN_MID)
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

    /// Build CSC-by-post connectivity from a flat `(post, pre, weight)` edge
    /// list. Lets sub-circuits (a memory attractor, a sensory map, a motor bank)
    /// be generated independently at their own neuron offsets and then composed
    /// into one brain. Edge order within a post is preserved (stable sort).
    #[allow(dead_code)] // composed brains are built from edge lists; not every mode uses it
    pub fn from_edges(n: usize, mut edges: Vec<(u32, u32, f32)>) -> Self {
        edges.sort_by_key(|e| e.0);
        let mut offsets = vec![0u32; n + 1];
        for &(post, _, _) in &edges {
            assert!((post as usize) < n, "edge post {post} out of range (n={n})");
            offsets[post as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let pre_index: Vec<u32> = edges.iter().map(|e| e.1).collect();
        let weight: Vec<f32> = edges.iter().map(|e| e.2).collect();
        if pre_index.is_empty() {
            // GPU buffers can't be zero-sized; keep the same dummy as `empty`.
            return Connectivity { offsets, pre_index: vec![0u32], weight: vec![0.0f32] };
        }
        Connectivity { offsets, pre_index, weight }
    }
}

/// Build sparse, distance-biased connectivity. Dale's principle: a neuron's
/// outgoing weights share its sign (excitatory +, inhibitory −).
///
/// Parallel over presynaptic neurons: each `pre` seeds its own PRNG, so the
/// result is identical regardless of thread count (deterministic). Edges are
/// bucketed into CSC-by-post order afterward.
pub fn build_connectivity(
    n: usize,
    pos: &[[f32; 3]],
    type_id: &[u32],
    cfg: &Config,
    seed: u64,
) -> Connectivity {
    let k = cfg.k_out as usize;
    let lambda = cfg.lambda;
    let p0 = cfg.p0;
    let lr = cfg.long_range;
    let w_exc = cfg.w_exc;
    let w_inh = cfg.w_inh;
    let max_attempts = (k * 16).max(2000);

    let nthreads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).min(n.max(1));
    let chunk = n.div_ceil(nthreads.max(1));

    // Each thread returns its edges as (post, pre, weight), in ascending `pre`.
    let parts: Vec<Vec<(u32, u32, f32)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..nthreads)
            .map(|ti| {
                let (pos, type_id) = (pos, type_id);
                s.spawn(move || {
                    let start = ti * chunk;
                    let end = ((ti + 1) * chunk).min(n);
                    let mut local: Vec<(u32, u32, f32)> = Vec::new();
                    for pre in start..end {
                        let w = if type_id[pre] & 1 == 0 { w_exc } else { -w_inh }; // even = excitatory
                        let mut rng = Rng::new(
                            seed ^ 0xC0FFEE_1234 ^ (pre as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                        );
                        let (px, py, pz) = (pos[pre][0], pos[pre][1], pos[pre][2]);
                        let mut added = 0usize;
                        let mut attempts = 0usize;
                        while added < k && attempts < max_attempts {
                            attempts += 1;
                            let j = (rng.next_u64() % n as u64) as usize;
                            if j == pre {
                                continue;
                            }
                            let dx = px - pos[j][0];
                            let dy = py - pos[j][1];
                            let dz = pz - pos[j][2];
                            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                            let prob = p0 * (-dist / lambda).exp() + lr;
                            if rng.f32() < prob {
                                local.push((j as u32, pre as u32, w));
                                added += 1;
                            }
                        }
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Count incoming per post, prefix-sum to offsets, then scatter into place.
    let mut offsets = vec![0u32; n + 1];
    for part in &parts {
        for &(post, _, _) in part {
            offsets[post as usize + 1] += 1;
        }
    }
    for j in 0..n {
        offsets[j + 1] += offsets[j];
    }
    let e = offsets[n] as usize;
    let mut pre_index = vec![0u32; e.max(1)];
    let mut weight = vec![0.0f32; e.max(1)];
    let mut cursor = offsets.clone();
    for part in &parts {
        for &(post, pre, w) in part {
            let idx = cursor[post as usize] as usize;
            pre_index[idx] = pre;
            weight[idx] = w;
            cursor[post as usize] += 1;
        }
    }

    Connectivity { offsets, pre_index, weight }
}

// Several buffer handles are only touched at construction (to build the bind
// group) but must stay owned so the GPU buffers outlive the brain.
#[allow(dead_code)]
pub struct Brain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub n: u32,

    params_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    type_buf: wgpu::Buffer,
    i_syn_buf: wgpu::Buffer, // the fast current (i_fast) in receptor mode
    i_slow_buf: wgpu::Buffer, // the slow (NMDA) current; stays 0 unless receptor mode
    spike_buf: wgpu::Buffer,
    ptable_buf: wgpu::Buffer,
    i_ext_buf: wgpu::Buffer,
    spike_count_buf: wgpu::Buffer,
    i_bg_buf: wgpu::Buffer,
    rng_buf: wgpu::Buffer,
    offsets_buf: wgpu::Buffer,
    pre_buf: wgpu::Buffer,
    weight_buf: wgpu::Buffer,
    pre_trace_buf: wgpu::Buffer,
    post_trace_buf: wgpu::Buffer,
    elig_buf: wgpu::Buffer,
    plastic_mask_buf: wgpu::Buffer,
    syn_res_buf: wgpu::Buffer,

    synapses: u32,
    plastic: bool,
    u_rest: Vec<f32>, // boot recovery variable per neuron (b·v0), for clear_activity

    bind_group: wgpu::BindGroup,
    integrate: wgpu::ComputePipeline,
    noise: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    plasticity: wgpu::ComputePipeline,
    traces: wgpu::ComputePipeline,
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
        Brain::new_masked(device, queue, n, type_id, conn, sc, seed, None)
    }

    /// As `new`, but with a per-synapse plasticity mask (length = synapse count,
    /// 1 = learnable, 0 = frozen). `None` means every synapse may learn (the
    /// default). This lets a brain freeze a projection — e.g. a fixed random
    /// retina→hidden expansion — and learn only the hidden→motor readout.
    pub fn new_masked(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n: u32,
        type_id: &[u32],
        conn: &Connectivity,
        sc: BrainScalars,
        seed: u64,
        plastic_mask: Option<&[f32]>,
    ) -> Brain {
        let nn = n as usize;
        assert_eq!(type_id.len(), nn);
        let ptable = default_param_table();
        assert!(
            type_id.iter().all(|&t| (t as usize) < ptable.len()),
            "unknown neuron type id (valid: 0..{})",
            ptable.len()
        );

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
            tau_syn_slow: sc.tau_syn_slow,
            tau_pre: sc.tau_pre,
            tau_post: sc.tau_post,
            tau_elig: sc.tau_elig,
            a_plus: sc.a_plus,
            a_minus: sc.a_minus,
            lr: sc.lr,
            reward: 0.0,
            w_max: sc.w_max,
            plastic: sc.plastic as u32,
            std_u: sc.std_u,
            std_tau_rec: sc.std_tau_rec,
            tau_syn_mid: TAU_SYN_MID,
            receptor_mode: sc.receptor_mode as u32,
            _p4: 0,
            _p5: 0,
            _p6: 0,
        };
        assert!(
            sc.std_u == 0.0 || (sc.std_u > 0.0 && sc.std_u < 1.0 && sc.std_tau_rec >= sc.dt),
            "short-term depression needs 0 < std_u < 1 and std_tau_rec >= dt"
        );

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
        let e = conn.pre_index.len().max(1);
        let pre_trace_buf = mk("pre_trace", bytemuck::cast_slice(&vec![0.0f32; nn]));
        let post_trace_buf = mk("post_trace", bytemuck::cast_slice(&vec![0.0f32; nn]));
        let elig_buf = mk("elig", bytemuck::cast_slice(&vec![0.0f32; e]));
        let mask_vec: Vec<f32> = match plastic_mask {
            Some(m) => {
                assert_eq!(m.len(), e, "plastic_mask length must equal synapse count");
                m.to_vec()
            }
            None => vec![1.0f32; e],
        };
        let plastic_mask_buf = mk("plastic_mask", bytemuck::cast_slice(&mask_vec));
        let syn_res_buf = mk("syn_res", bytemuck::cast_slice(&vec![1.0f32; nn]));
        let i_slow_buf = mk("i_slow", bytemuck::cast_slice(&vec![0.0f32; nn]));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brain.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/brain.wgsl").into()),
        });

        // weight (13) is now read_write (plasticity writes it).
        let read_only = |i: u32| matches!(i, 3 | 6 | 7 | 11 | 12 | 17);
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..20u32)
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
            &pre_trace_buf,
            &post_trace_buf,
            &elig_buf,
            &plastic_mask_buf,
            &syn_res_buf,
            &i_slow_buf,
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
        let plasticity = mk_pipe("plasticity");
        let traces = mk_pipe("traces");

        Brain {
            device: device.clone(),
            queue: queue.clone(),
            n,
            params_buf,
            v_buf,
            u_buf,
            type_buf,
            i_syn_buf,
            i_slow_buf,
            spike_buf,
            ptable_buf,
            i_ext_buf,
            spike_count_buf,
            i_bg_buf,
            rng_buf,
            offsets_buf,
            pre_buf,
            weight_buf,
            pre_trace_buf,
            post_trace_buf,
            elig_buf,
            plastic_mask_buf,
            syn_res_buf,
            synapses: e as u32,
            plastic: sc.plastic,
            u_rest: u0,
            bind_group,
            integrate,
            noise,
            gather,
            plasticity,
            traces,
        }
    }

    /// Return every neuron and synapse to its boot-time *activity* state —
    /// resting voltage, no synaptic current or background drive, no spikes,
    /// empty traces and eligibility, full transmitter resources — while keeping
    /// everything the brain has *learned* (the weights) and its noise stream.
    /// Like waking up with your skills intact and no thought in mind: a clean
    /// way to start a "nothing has been seen" trial without the rebound burst
    /// that strongly hyperpolarizing cells and releasing them would cause.
    pub fn clear_activity(&self) {
        let n = self.n as usize;
        let e = self.synapses as usize;
        let q = &self.queue;
        let zn = vec![0.0f32; n];
        q.write_buffer(&self.v_buf, 0, bytemuck::cast_slice(&vec![-65.0f32; n]));
        q.write_buffer(&self.u_buf, 0, bytemuck::cast_slice(&self.u_rest));
        q.write_buffer(&self.i_syn_buf, 0, bytemuck::cast_slice(&zn));
        q.write_buffer(&self.i_slow_buf, 0, bytemuck::cast_slice(&zn));
        q.write_buffer(&self.i_bg_buf, 0, bytemuck::cast_slice(&zn));
        q.write_buffer(&self.spike_buf, 0, bytemuck::cast_slice(&vec![0u32; n]));
        q.write_buffer(&self.pre_trace_buf, 0, bytemuck::cast_slice(&zn));
        q.write_buffer(&self.post_trace_buf, 0, bytemuck::cast_slice(&zn));
        q.write_buffer(&self.elig_buf, 0, bytemuck::cast_slice(&vec![0.0f32; e]));
        q.write_buffer(&self.syn_res_buf, 0, bytemuck::cast_slice(&vec![1.0f32; n]));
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

    /// Set the global reward (neuromodulator) applied to weight updates.
    pub fn set_reward(&self, reward: f32) {
        self.queue.write_buffer(&self.params_buf, REWARD_OFFSET, &reward.to_le_bytes());
    }

    pub fn reset_elig(&self) {
        self.queue
            .write_buffer(&self.elig_buf, 0, bytemuck::cast_slice(&vec![0.0f32; self.synapses as usize]));
    }

    pub fn reset_traces(&self) {
        let z = vec![0.0f32; self.n as usize];
        self.queue.write_buffer(&self.pre_trace_buf, 0, bytemuck::cast_slice(&z));
        self.queue.write_buffer(&self.post_trace_buf, 0, bytemuck::cast_slice(&z));
    }

    /// Full learning step: noise → gather → integrate → plasticity → traces.
    /// Weight change happens only when reward != 0 (set via set_reward).
    pub fn step_learn(&self, steps: u32) {
        let wg = self.wg();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("learn") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("learn-pass"),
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
                pass.set_pipeline(&self.plasticity);
                pass.dispatch_workgroups(wg, 1, 1);
                pass.set_pipeline(&self.traces);
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }

    pub fn read_weights(&self) -> Vec<f32> {
        self.read_f32_count(&self.weight_buf, self.synapses as usize)
    }

    fn read_f32_count(&self, buf: &wgpu::Buffer, count: usize) -> Vec<f32> {
        let size = (count as u64) * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging-f32"),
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
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    fn read_f32(&self, buf: &wgpu::Buffer, count: usize) -> Vec<f32> {
        self.read_f32_count(buf, count)
    }

    /// Snapshot every mutable GPU buffer (for persistence).
    pub fn read_state(&self) -> BrainState {
        let n = self.n as usize;
        let e = self.synapses as usize;
        BrainState {
            v: self.read_f32(&self.v_buf, n),
            u: self.read_f32(&self.u_buf, n),
            i_syn: self.read_f32(&self.i_syn_buf, n),
            i_slow: self.read_f32(&self.i_slow_buf, n),
            i_bg: self.read_f32(&self.i_bg_buf, n),
            rng_state: self.read_u32(&self.rng_buf),
            spike: self.read_u32(&self.spike_buf),
            weight: self.read_f32(&self.weight_buf, e),
            pre_trace: self.read_f32(&self.pre_trace_buf, n),
            post_trace: self.read_f32(&self.post_trace_buf, n),
            elig: self.read_f32(&self.elig_buf, e),
            syn_res: self.read_f32(&self.syn_res_buf, n),
            plastic_mask: self.read_f32(&self.plastic_mask_buf, e),
        }
    }

    /// Overwrite the mutable GPU buffers from a snapshot (resume).
    pub fn restore(&self, s: &BrainState) {
        let q = &self.queue;
        q.write_buffer(&self.v_buf, 0, bytemuck::cast_slice(&s.v));
        q.write_buffer(&self.u_buf, 0, bytemuck::cast_slice(&s.u));
        q.write_buffer(&self.i_syn_buf, 0, bytemuck::cast_slice(&s.i_syn));
        q.write_buffer(&self.i_slow_buf, 0, bytemuck::cast_slice(&s.i_slow));
        q.write_buffer(&self.i_bg_buf, 0, bytemuck::cast_slice(&s.i_bg));
        q.write_buffer(&self.rng_buf, 0, bytemuck::cast_slice(&s.rng_state));
        q.write_buffer(&self.spike_buf, 0, bytemuck::cast_slice(&s.spike));
        q.write_buffer(&self.weight_buf, 0, bytemuck::cast_slice(&s.weight));
        q.write_buffer(&self.pre_trace_buf, 0, bytemuck::cast_slice(&s.pre_trace));
        q.write_buffer(&self.post_trace_buf, 0, bytemuck::cast_slice(&s.post_trace));
        q.write_buffer(&self.elig_buf, 0, bytemuck::cast_slice(&s.elig));
        q.write_buffer(&self.syn_res_buf, 0, bytemuck::cast_slice(&s.syn_res));
        q.write_buffer(&self.plastic_mask_buf, 0, bytemuck::cast_slice(&s.plastic_mask));
    }
}

/// A full snapshot of a brain's mutable state (dynamics + learned weights).
pub struct BrainState {
    pub v: Vec<f32>,
    pub u: Vec<f32>,
    pub i_syn: Vec<f32>, // the one synaptic current; the FAST one in receptor mode
    pub i_slow: Vec<f32>, // the slow (NMDA) current in receptor mode; zeros otherwise
    pub i_bg: Vec<f32>,
    pub rng_state: Vec<u32>,
    pub spike: Vec<u32>,
    pub weight: Vec<f32>,
    pub pre_trace: Vec<f32>,
    pub post_trace: Vec<f32>,
    pub elig: Vec<f32>,
    pub syn_res: Vec<f32>, // short-term-depression resources (all 1.0 when STD is off)
    // Per-synapse learning-rate gain. Constant while running, but part of what
    // the brain *is*: a resumed brain must keep its innate (frozen) wiring frozen.
    pub plastic_mask: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;

    /// Five cells. Presynaptic: memory RS (0) and memory FS (2). Posts:
    ///  1 plain RS    <- 0 (+2.0)              memory output onto an ordinary cell
    ///  3 memory RS   <- 0 (+1.0), <- 2 (-2.0)  memory recurrence + pool inhibition
    ///  4 memory FS   <- 0 (+2.0)              memory RS driving the pool
    /// Both presynaptic cells fire once at t = 0; nothing else drives the brain
    /// (no noise, no STD, no plasticity). Returns (i_syn, i_slow) one step after
    /// the spike and eleven steps after it.
    fn one_spike(receptor_mode: bool) -> [(Vec<f32>, Vec<f32>); 2] {
        let gpu = Gpu::new();
        let types = [T_RS_MEM, T_RS, T_FS_MEM, T_RS_MEM, T_FS_MEM];
        let conn = Connectivity::from_edges(
            5,
            vec![(1, 0, 2.0), (3, 0, 1.0), (3, 2, -2.0), (4, 0, 2.0)],
        );
        let mut sc = BrainScalars::quiet(1.0);
        sc.receptor_mode = receptor_mode;
        let brain = Brain::new(&gpu.device, &gpu.queue, 5, &types, &conn, sc, 7);
        let mut st = brain.read_state();
        st.spike = vec![1, 0, 1, 0, 0];
        brain.restore(&st);
        brain.step_network(1);
        let s1 = brain.read_state();
        brain.step_network(10);
        let s11 = brain.read_state();
        [(s1.i_syn, s1.i_slow), (s11.i_syn, s11.i_slow)]
    }

    fn close(got: f32, want: f32) -> bool {
        (got - want).abs() <= 1e-4 * want.abs().max(1.0)
    }

    #[test]
    fn receptor_mode_is_slow_only_inside_memory() {
        let [(f1, s1), (f11, s11)] = one_spike(true);
        let (slow, fast) = ((-10.0f32 / 120.0).exp(), (-10.0f32 / 5.0).exp());
        // memory RS -> plain RS: memory's output stays FAST (a burst is a burst)
        assert_eq!((f1[1], s1[1]), (2.0, 0.0));
        assert!(close(f11[1], 2.0 * fast), "type 2 -> type 0 decays fast: {}", f11[1]);
        assert_eq!(s11[1], 0.0);
        // memory RS -> memory RS: NMDA-like recurrence, slow; and memory FS ->
        // memory RS on the same cell: fast GABA-A, though the post is a memory cell
        assert_eq!((f1[3], s1[3]), (-2.0, 1.0));
        assert!(close(s11[3], slow), "type 2 -> type 2 decays slowly: {}", s11[3]);
        assert!(close(f11[3], -2.0 * fast), "type 3 -> type 2 decays fast: {}", f11[3]);
        // memory RS -> memory FS (the pool): slow
        assert_eq!((f1[4], s1[4]), (0.0, 2.0));
        assert!(close(s11[4], 2.0 * slow), "type 2 -> type 3 decays slowly: {}", s11[4]);
        assert_eq!(f11[4], 0.0);
    }

    #[test]
    fn legacy_mode_keeps_post_type_decay() {
        let [(f1, s1), (f11, s11)] = one_spike(false);
        let (slow, fast) = ((-10.0f32 / 120.0).exp(), (-10.0f32 / 5.0).exp());
        // one current per cell, its decay chosen by the post's type
        assert_eq!((f1[1], f1[3], f1[4]), (2.0, -1.0, 2.0));
        assert!(close(f11[1], 2.0 * fast), "plain RS post: fast decay: {}", f11[1]);
        assert!(close(f11[3], -slow), "memory RS post: slow decay: {}", f11[3]);
        assert!(close(f11[4], 2.0 * slow), "memory FS post: slow decay: {}", f11[4]);
        assert!(s1.iter().chain(&s11).all(|&x| x == 0.0), "no slow current when off");
    }
}
