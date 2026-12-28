// Caine brain core — WGSL compute.
// Phase 1: Izhikevich integration + OU background noise + atomic-free current gather.
//
// Neuron types: even = excitatory, odd = inhibitory.
//   0 RS, 1 FS — the default cells, fast synapses (tau_syn).
//   2 RS-memory, 3 FS-memory — persistent-activity cells: slow, NMDA-like
//     synapses (tau_syn_slow); type 2 also has short-term depression (std_u).
//
// Per sub-step the host dispatches, in order: noise → gather → integrate.
//  - gather reads the PREVIOUS step's spike[] (so it sees pre-synaptic spikes),
//  - integrate writes the NEW spike[]. wgpu inserts the barriers between dispatches.

struct Params {
    n: u32,
    dt: f32,
    syn_scale: f32,
    tau_syn: f32,
    tau_ou: f32,
    bg_mu: f32,
    bg_sigma: f32,
    tau_syn_slow: f32, // synaptic decay for memory neurons (types 2/3): NMDA-like
    // ── Phase 4 plasticity (reward-modulated STDP) ──
    tau_pre: f32,   // presynaptic trace decay
    tau_post: f32,  // postsynaptic trace decay
    tau_elig: f32,  // eligibility trace decay
    a_plus: f32,    // LTP magnitude (pre-before-post)
    a_minus: f32,   // LTD magnitude (post-before-pre)
    lr: f32,        // learning rate
    reward: f32,    // global neuromodulator this step (0 = no weight change)
    w_max: f32,     // excitatory weight ceiling
    plastic: u32,   // 1 = plasticity kernels active
    // ── short-term synaptic depression (Tsodyks–Markram), excitatory only ──
    std_u: f32,       // fraction of resources used per spike (0 = STD off)
    std_tau_rec: f32, // resource recovery time constant (ms)
    tau_syn_mid: f32, // synaptic decay for type 4 (RS, medium synapses)
    // ── receptor-based synapses ──
    receptor_mode: u32, // 1 = NMDA only inside memory (2 -> 2/3), all else fast; 0 = legacy post-type decay
    _p4: u32,
    _p5: u32,
    _p6: u32,
};

@group(0) @binding(0)  var<uniform> P: Params;
@group(0) @binding(1)  var<storage, read_write> v: array<f32>;
@group(0) @binding(2)  var<storage, read_write> u: array<f32>;
@group(0) @binding(3)  var<storage, read> type_id: array<u32>;
@group(0) @binding(4)  var<storage, read_write> i_syn: array<f32>;
@group(0) @binding(5)  var<storage, read_write> spike: array<u32>;
@group(0) @binding(6)  var<storage, read> param_table: array<vec4<f32>>;
@group(0) @binding(7)  var<storage, read> i_ext: array<f32>;
@group(0) @binding(8)  var<storage, read_write> spike_count: array<atomic<u32>>;
@group(0) @binding(9)  var<storage, read_write> i_bg: array<f32>;
@group(0) @binding(10) var<storage, read_write> rng_state: array<u32>;
@group(0) @binding(11) var<storage, read> post_offsets: array<u32>;
@group(0) @binding(12) var<storage, read> pre_index: array<u32>;
@group(0) @binding(13) var<storage, read_write> weight: array<f32>;
@group(0) @binding(14) var<storage, read_write> pre_trace: array<f32>;
@group(0) @binding(15) var<storage, read_write> post_trace: array<f32>;
@group(0) @binding(16) var<storage, read_write> elig: array<f32>;
// Per-synapse plasticity gate: 1 = this synapse may learn, 0 = frozen. Lets a
// brain have a fixed projection (e.g. retina→hidden) feeding a learned readout.
@group(0) @binding(17) var<storage, read> plastic_mask: array<f32>;
// Per-neuron available synaptic resources x ∈ (0,1] (short-term depression). A
// spike transmits weight·x, then uses up a fraction std_u of x, which recovers
// with std_tau_rec. Stays exactly 1.0 when std_u = 0, so STD-off is bit-exact.
@group(0) @binding(18) var<storage, read_write> syn_res: array<f32>;
// Receptor mode only: the slow (NMDA-like) synaptic current, fed by memory RS
// cells (type 2) onto memory cells (types 2/3). i_syn then holds the fast
// (AMPA/GABA-A) current. Untouched (all 0) when receptor_mode = 0.
@group(0) @binding(19) var<storage, read_write> i_slow: array<f32>;

// ── PRNG (xorshift32 + Box–Muller) ──────────────────────────────────────────
fn xorshift32(s: u32) -> u32 {
    var x = s;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    return x;
}
fn u01(s: ptr<function, u32>) -> f32 {
    *s = xorshift32(*s);
    return f32(*s) * (1.0 / 4294967296.0);
}
fn gauss(s: ptr<function, u32>) -> f32 {
    let u1 = max(u01(s), 1e-7);
    let u2 = u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

// ── OU background current ────────────────────────────────────────────────────
@compute @workgroup_size(256)
fn noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }
    var st = rng_state[i];
    if (st == 0u) { st = 0x9E3779B9u ^ (i + 1u); }
    let g = gauss(&st);
    var bg = i_bg[i];
    bg = bg + (P.bg_mu - bg) / P.tau_ou * P.dt + P.bg_sigma * sqrt(P.dt) * g;
    i_bg[i] = bg;
    rng_state[i] = st;
}

// ── synaptic current gather (atomic-free, post-centric) ──────────────────────
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }
    let start = post_offsets[i];
    let end = post_offsets[i + 1u];
    if (P.receptor_mode != 0u) {
        // Receptor-based: NMDA-like (slow) current only for recurrence INSIDE
        // memory — memory RS (type 2) onto a memory cell (type 2 or 3). Every
        // other synapse is fast (AMPA/GABA-A): inhibition and input onto memory
        // cells, and memory's output onto ordinary cells (types 0/1, and any
        // other non-memory type), so a readout downstream of memory sees bursts
        // as bursts rather than smoothed into the held drive.
        let mem_post = type_id[i] == 2u || type_id[i] == 3u;
        var acc_f = 0.0;
        var acc_s = 0.0;
        for (var s = start; s < end; s = s + 1u) {
            let pre = pre_index[s];
            if (spike[pre] == 1u) {
                let x = weight[s] * syn_res[pre];
                if (mem_post && type_id[pre] == 2u) { acc_s += x; } else { acc_f += x; }
            }
        }
        i_syn[i] = i_syn[i] * exp(-P.dt / P.tau_syn) + acc_f;
        i_slow[i] = i_slow[i] * exp(-P.dt / P.tau_syn_slow) + acc_s;
        return;
    }
    var acc = 0.0;
    for (var s = start; s < end; s = s + 1u) {
        let pre = pre_index[s];
        if (spike[pre] == 1u) {
            // syn_res[pre] is the presynaptic resource BEFORE this spike's
            // depletion (integrate depletes it at the start of the next phase).
            acc += weight[s] * syn_res[pre];
        }
    }
    // memory cells integrate slowly; everything else keeps the fast default
    let t = type_id[i];
    let tau = select(select(P.tau_syn, P.tau_syn_slow, t >= 2u), P.tau_syn_mid, t == 4u);
    let decay = exp(-P.dt / tau);
    i_syn[i] = i_syn[i] * decay + acc;
}

// ── Izhikevich integration ───────────────────────────────────────────────────
@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }

    // Short-term depression on memory-cell synapses: the spike from the previous
    // step (still in spike[i]; gather has already transmitted it) uses up a
    // fraction of this neuron's transmitter resources, which then recover. This
    // makes recurrent excitation saturate with rate — what lets an attractor
    // hold at a sane rate instead of running away to firing every step.
    if (P.std_u > 0.0 && type_id[i] == 2u) {
        var x = syn_res[i];
        if (spike[i] == 1u) {
            x = x * (1.0 - P.std_u);
        }
        x = x + (1.0 - x) * (P.dt / P.std_tau_rec);
        syn_res[i] = x;
    }

    let p = param_table[type_id[i]];
    let a = p.x; let b = p.y; let c = p.z; let d = p.w;

    var vv = v[i];
    var uu = u[i];
    var isyn = i_syn[i];
    if (P.receptor_mode != 0u) { isyn = isyn + i_slow[i]; } // i_fast + i_slow
    let I = isyn * P.syn_scale + i_bg[i] + i_ext[i];

    vv = vv + 0.5 * P.dt * (0.04 * vv * vv + 5.0 * vv + 140.0 - uu + I);
    vv = vv + 0.5 * P.dt * (0.04 * vv * vv + 5.0 * vv + 140.0 - uu + I);
    uu = uu + P.dt * a * (b * vv - uu);

    var s: u32 = 0u;
    if (vv >= 30.0) {
        s = 1u;
        vv = c;
        uu = uu + d;
        atomicAdd(&spike_count[i], 1u);
    }

    v[i] = vv;
    u[i] = uu;
    spike[i] = s;
}

// ── Reward-modulated STDP (three-factor learning) ────────────────────────────
// Post-centric, like gather. For each post neuron i and each incoming excitatory
// synapse s (pre = pre_index[s]):
//   eligibility decays, gains A+·pre_trace on a post spike (LTP: pre→post),
//   loses A-·post_trace on a pre spike (LTD: post→pre). The weight then moves by
//   lr·reward·eligibility — so a global reward turns recent coincidences into
//   lasting change (dopamine-gated Hebbian learning). Inhibitory synapses fixed.
// Traces read here are from the PREVIOUS step; `traces` updates them afterwards,
// so a spike never potentiates with itself.
@compute @workgroup_size(256)
fn plasticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }
    if (P.plastic == 0u) { return; }
    if ((type_id[i] & 1u) != 0u) { return; } // learn only at excitatory→excitatory synapses

    let post_sp = spike[i];
    let post_tr = post_trace[i];
    let start = post_offsets[i];
    let end = post_offsets[i + 1u];
    let decay_e = exp(-P.dt / P.tau_elig);
    let rstep = P.lr * P.reward;

    for (var s = start; s < end; s = s + 1u) {
        let pre = pre_index[s];
        if ((type_id[pre] & 1u) != 0u) { continue; } // only excitatory synapses learn

        var e = elig[s] * decay_e;
        if (post_sp == 1u) { e += P.a_plus * pre_trace[pre]; }
        if (spike[pre] == 1u) { e -= P.a_minus * post_tr; }
        elig[s] = e;

        // plastic_mask is a per-synapse learning-rate gain: 0 = frozen, 1 = the
        // global rate, in between = a gentler projection (e.g. from neurons that
        // fire persistently and so build eligibility much faster).
        let gain = plastic_mask[s];
        if (rstep != 0.0 && gain != 0.0) {
            weight[s] = clamp(weight[s] + rstep * gain * e, 0.0, P.w_max);
        }
    }
}

// ── pre/post spike traces (exponential, +1 on spike) ─────────────────────────
@compute @workgroup_size(256)
fn traces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }
    var pr = pre_trace[i] * exp(-P.dt / P.tau_pre);
    var po = post_trace[i] * exp(-P.dt / P.tau_post);
    if (spike[i] == 1u) {
        pr += 1.0;
        po += 1.0;
    }
    pre_trace[i] = pr;
    post_trace[i] = po;
}
