// Caine brain core — WGSL compute.
// Phase 1: Izhikevich integration + OU background noise + atomic-free current gather.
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
    _pad: f32,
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
@group(0) @binding(13) var<storage, read> weight: array<f32>;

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
    var acc = 0.0;
    for (var s = start; s < end; s = s + 1u) {
        if (spike[pre_index[s]] == 1u) {
            acc += weight[s];
        }
    }
    let decay = exp(-P.dt / P.tau_syn);
    i_syn[i] = i_syn[i] * decay + acc;
}

// ── Izhikevich integration ───────────────────────────────────────────────────
@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }

    let p = param_table[type_id[i]];
    let a = p.x; let b = p.y; let c = p.z; let d = p.w;

    var vv = v[i];
    var uu = u[i];
    let I = i_syn[i] * P.syn_scale + i_bg[i] + i_ext[i];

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
