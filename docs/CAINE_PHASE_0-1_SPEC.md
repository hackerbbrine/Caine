# Caine Engine — Phase 0–1 Build Spec (v0.1)

> Still planning. This is the concrete, buildable spec for the first two phases:
> **Phase 0** (engine skeleton + the Unity bridge) and **Phase 1** (the GPU brain core).
> When this is signed off, Phase 0 is small enough to implement in a sitting; Phase 1 is the
> first real milestone — a living spiking brain on the 9070 XT.

See the architecture doc for the big picture: [CAINE_ENGINE_DESIGN.md](CAINE_ENGINE_DESIGN.md).

---

## Tech commitments (confirm the first one before Phase 1 code)

| Piece | Choice | Notes |
|---|---|---|
| **Engine language** | **Rust + `wgpu`** *(recommend — confirm)* | Vendor-neutral (Vulkan/DX12 on the 9070 XT), one codebase, safe, great headless binary. Alt: C++/Vulkan. **This is the one call to lock before writing Phase 1.** |
| Compute shaders | **WGSL** | `wgpu`'s shader language; compiles to SPIR-V/DXIL. |
| Front end | **Unity (C#)** | World, rig, viz. Not touched much in Phase 0–1 beyond a placeholder. |
| Bridge | **Shared memory** (memory-mapped file + OS semaphores) | Defined in §0.2. |
| Target GPU | **AMD RX 9070 XT, 16 GB** | Single-GPU. Everything sized to this. |

**Non-goals for Phase 0–1:** no senses, no motor output to a body, no teacher, no learning
*quality*, no fancy viz. Just: a correct, fast, observable spiking substrate and a pipe to Unity.

---

## Repo layout (established in Phase 0)

```
caine/
├─ engine/                  # Rust + wgpu, the Caine Engine (headless-capable)
│  ├─ src/
│  │  ├─ main.rs            # CLI: --headless, --config, --bench
│  │  ├─ gpu/               # wgpu device, buffers, pipelines
│  │  │  ├─ context.rs
│  │  │  ├─ buffers.rs
│  │  │  └─ pipelines.rs
│  │  ├─ brain/             # model, connectivity, config
│  │  │  ├─ model.rs        # Izhikevich params, neuron types
│  │  │  ├─ connectivity.rs # distance-based graph generation
│  │  │  └─ state.rs        # host-side mirror + snapshot/load
│  │  ├─ bridge/            # shared-memory server
│  │  │  └─ shm.rs
│  │  └─ bench/             # benchmark + verification harness
│  ├─ shaders/              # WGSL
│  │  ├─ integrate.wgsl     # Izhikevich step + spike detect
│  │  ├─ synapse.wgsl       # current gather
│  │  ├─ noise.wgsl         # OU background
│  │  └─ stdp.wgsl          # (phase 1, toggleable)
│  └─ Cargo.toml
├─ unity/                   # Unity project (placeholder viz in Phase 0)
│  └─ Assets/Caine/Bridge/  # C# shared-memory client
├─ configs/                 # *.toml brain configs
└─ docs/
```

---

# PHASE 0 — Skeleton & Bridge

**Goal:** an engine process and Unity talk over shared memory, round-tripping dummy data at a
fixed tick, with a placeholder point cloud rendered in Unity. No brain yet.

## 0.1 Engine scaffold
- Rust binary; init `wgpu` device/queue, pick the 9070 XT, log adapter/backend (expect Vulkan
  or DX12), confirm compute + required limits (storage buffer size, workgroup counts).
- Fixed-rate loop (`tick`), configurable Hz; `--headless` runs with no bridge for benchmarking.

## 0.2 Shared-memory bridge protocol

One memory-mapped file, fixed header + three regions, **double-buffered** to avoid tearing.
Little-endian. The engine is the **producer** of activity, **consumer** of control/commands;
Unity is the reverse.

```
Offset  Size      Field
0x00    u32       magic = 0x4341494E  ("CAIN")
0x04    u32       protocol_version
0x08    u32       tick_counter            (engine increments each published frame)
0x0C    u32       flags                   (bit0 engine_alive, bit1 unity_alive, bit2 paused)
0x10    u32       neuron_count
0x14    u32       activity_stride_bytes   (per-neuron activity record size)
0x18    u32       write_buffer_index      (0/1: which activity buffer is fresh)
0x1C    u32       reserved
0x20    f32       sim_time_ms
0x24    f32       wall_dt_ms
0x28 .. 0x7F      reserved header
---- CONTROL region (Unity → engine), small, fixed ----
0x80    u32       command                 (0 none,1 pause,2 resume,3 reset,4 snapshot,5 load)
0x84    f32[8]    params                   (reserved for runtime knobs)
---- ACTIVITY region (engine → Unity), double-buffered ----
A0      activity[neuron_count]  buffer 0   (see record below)
A1      activity[neuron_count]  buffer 1
```

**Per-neuron activity record (Phase 0 dummy; Phase 1 real):**
```
f32 x, f32 y, f32 z      // 3D position (static after init; sent once is enough, but kept for simplicity)
f32 v                    // membrane potential (dummy sine in Phase 0)
u32 spike_flags          // bit0 spiked-this-publish; packed recent-spike bits later
```
= 20 bytes/neuron. At 1M neurons = 20 MB per buffer, 40 MB double-buffered. At 60 Hz that's
~1.2 GB/s of shared-memory writes — fine for host RAM. (Positions are static; a later
optimization sends them once and shrinks the per-tick record to 8 bytes.)

**Handshake / sync:**
- Two named OS semaphores: `caine_frame_ready` (engine posts after publishing), `caine_frame_consumed`
  (Unity posts after reading). Engine writes into the **non-displayed** buffer, flips
  `write_buffer_index`, bumps `tick_counter`, posts `frame_ready`.
- Unity reads the buffer named by `write_buffer_index`, posts `frame_consumed`.
- Liveness: each side clears its `*_alive` bit on clean exit; a stale `tick_counter` or missing
  semaphore post for N ms ⇒ the other side shows "disconnected" (and reconnects when it returns).
- Decoupled rates allowed: engine may tick faster than Unity renders; Unity always reads the
  latest published buffer (no queue, newest-wins).

## 0.3 Unity placeholder
- C# `MemoryMappedFile` client; reads header, allocates a `ComputeBuffer`, uploads the activity
  buffer, renders neurons as **GPU-instanced** points colored by `v`. This is the seed of the
  real visualizer (Phase 5) and proves the pipe end-to-end.
- A status readout: tick counter, neuron count, sim time, connected/disconnected.

## 0.4 Phase 0 acceptance criteria
- [ ] Engine selects the 9070 XT and logs a non-CUDA backend (Vulkan/DX12).
- [ ] Engine publishes a dummy activity buffer (e.g. each neuron's `v` = sine of time+position)
      at a steady, configurable rate.
- [ ] Unity renders the moving point cloud and shows a live, incrementing tick counter.
- [ ] Kill/restart either side; the other recovers to connected without a crash.
- [ ] `--headless` runs the loop with the bridge disabled.

## 0.5 Phase 0 tasks
1. Cargo project, `wgpu` device init + adapter logging.
2. Fixed-rate tick loop + config loader (TOML).
3. Shared-memory region + header + double buffer + semaphores (`shm.rs`).
4. Dummy activity generator.
5. Unity: MMF client, instanced point renderer, status HUD.
6. Liveness/reconnect on both sides.

---

# PHASE 1 — GPU Brain Core

**Goal:** a real, **stable**, benchmarked spiking brain running entirely on the 9070 XT —
correct Izhikevich dynamics, sparse 3D connectivity, E/I balance, background drive, optional
STDP — published live to the Phase 0 bridge. This is the "it's alive and not garbage" milestone,
and it's where we explicitly avoid the old engine's flatline/runaway failures.

## 1.1 Neuron model & numerics (Izhikevich)

State per neuron: `v` (mV), `u` (recovery). Parameters per neuron: `a, b, c, d` (via a small
**type table**, not stored per-neuron — see 1.2).

```
I = I_syn + I_bg + I_ext          // synaptic + background noise + injected (bench)
// v integrated in TWO 0.5 ms half-steps for stability (Izhikevich's recommended scheme):
v += 0.5*dt * (0.04*v*v + 5*v + 140 - u + I)
v += 0.5*dt * (0.04*v*v + 5*v + 140 - u + I)
u += dt * a*(b*v - u)
if v >= 30.0 {  spike=1;  v = c;  u += d  }
```
- `dt = 1.0 ms` (vs HH's 0.025 ms — ~40× cheaper, and the reason Izhikevich was chosen).
- One brain `tick` advances a configurable number of `dt` steps (decoupled from render; the old
  mistake was tying integration to the frame).

**Neuron types (initial table):**
| Type | a | b | c | d | role |
|---|---|---|---|---|---|
| RS (excit.) | 0.02 | 0.2 | −65 | 8 | cortical excitatory |
| FS (inhib.) | 0.10 | 0.2 | −65 | 2 | fast inhibitory |
| CH (excit.) | 0.02 | 0.2 | −50 | 2 | chattering (sprinkle) |
Small per-neuron jitter on `c`/`d` (à la Izhikevich's `re²`) for heterogeneity.

## 1.2 Data layout (structure-of-arrays, GPU storage buffers)

| Buffer | Type | Bytes/elem | Notes |
|---|---|---|---|
| `v` | `f32[N]` | 4 | membrane potential |
| `u` | `f32[N]` | 4 | recovery |
| `type_id` | `u32[N]` | 4 | index into param table (a,b,c,d) |
| `pos` | `f32[3·N]` | 12 | static 3D position |
| `i_syn` | atomic/`i32[N]` | 4 | synaptic current accumulator (fixed-point; see 1.4) |
| `spike_now` | `u32[ceil(N/32)]` | — | bitmask, 1 bit/neuron this step |
| `spike_trace` | `f32[N]` | 4 | decaying trace for STDP (Phase 1 optional) |
| `rng_state` | `u32[N]` | 4 | per-neuron PRNG (xorshift) for OU noise |
| `param_table` | `f32[4·T]` | — | a,b,c,d per type (T≈4) |

Neuron state (excluding synapses) ≈ **~36 B/neuron** → 1M neurons ≈ **36 MB**. Negligible.

## 1.3 Connectivity (sparse, distance-based, generated at init)

- Neurons placed in a 3D volume (regions as sub-volumes later; Phase 1 can be one blob).
- Connection probability falls with distance: `P(connect) = p0 * exp(-dist / λ)`, plus a small
  uniform long-range term. Degree capped at `K` out-synapses (config; default **K≈128**).
- **Dale's principle:** a neuron is excitatory or inhibitory; all its outgoing weights share sign.
- 80/20 excitatory/inhibitory split.
- Generated on the **host** at init (deterministic from seed), uploaded to GPU. (GPU-side
  generation is a later optimization.)

### Synapse storage — **CSC by postsynaptic neuron** (atomic-free gather)
Store **incoming** synapses grouped per post-neuron so each post-thread sums its inputs with no
cross-thread writes:
```
post_offsets : u32[N+1]        // CSR-style offsets into the arrays below
pre_index    : u32[E]          // presynaptic neuron id for each incoming synapse
weight       : f32[E]          // signed weight (sign = pre's E/I)
delay        : u8[E]           // optional (Phase 1b); 0 = next step
```
(E = total synapses.) This lets the current kernel (1.4) avoid atomics entirely.

## 1.4 Synapse model & current gather

**Current-based** synapses (cheaper than conductance at scale; conductance is a later upgrade).
Two viable kernels — spec the atomic-free one as primary:

**Primary — post-centric gather (no atomics):**
```
for each post-neuron p (one thread):
    acc = 0
    for s in post_offsets[p] .. post_offsets[p+1]:
        if spike_now[ pre_index[s] ]:      // read presynaptic spike bit
            acc += weight[s]
    i_syn[p] = acc * syn_scale             // feeds I next step; may decay (tau_syn)
```
- Deterministic, WGSL-friendly (no f32 atomics, which base WGSL lacks).
- Cost = O(E) reads/step, but reads are coalesced and the spike bitmask is tiny/cached.

**Alt — spike-driven scatter (optimization, if gather is bandwidth-bound):** iterate only
firing neurons' *outgoing* lists and `atomicAdd` into a **fixed-point** `i32` accumulator
(scale f32→int, e.g. ×1024), converting back after. Keep as a benchmarked alternative.

Synaptic current optionally decays each step (`i_syn *= exp(-dt/tau_syn)`) to smooth input.

## 1.5 Background drive (keep it alive, don't let it seize)
Per-neuron **Ornstein–Uhlenbeck** noise (correlated; white noise gets filtered out by the
membrane — a lesson from the old build):
```
I_bg += (-I_bg/tau_ou)*dt + sigma*sqrt(dt)*gauss(rng_state[i])
```
`mu` just below rheobase so neurons fire sparsely and irregularly on their own (~1–10 Hz target).

## 1.6 Compute pipeline (per `dt` step)

Kernels dispatched in order, workgroup size **256**, `ceil(N/256)` groups:
1. `noise.wgsl` — update `I_bg` (and advance PRNG).
2. `synapse.wgsl` — compute `i_syn` from last step's `spike_now` (1.4).
3. `integrate.wgsl` — Izhikevich half-steps, compute `I = i_syn + I_bg + I_ext`, detect spikes,
   **write `spike_now` bitmask** (clear previous), reset fired neurons, update `spike_trace`.
4. `stdp.wgsl` *(optional, toggleable)* — adjust weights from pre/post traces (1.7).
5. Once per **publish** (not per step): pack `pos`,`v`,`spike` into the bridge activity buffer.

No CPU round-trip inside the step loop. Host only reads back on snapshot/benchmark.

## 1.7 STDP (toggleable in Phase 1, real learning quality is Phase 4)
Pair-based, trace-driven, **reward-modulated-ready**:
- Each neuron keeps a decaying `spike_trace`.
- On a post spike: potentiate incoming synapses by `A+ * pre_trace`.
- On a pre spike: depress by `A- * post_trace`.
- Weight clamp `[0, w_max]`; a global modulator scalar (future "dopamine") multiplies updates.
- Phase 1 only needs it to **run and stay stable**; we don't judge what it learns yet.

## 1.8 Memory budget (the real constraint = synapses)

Per synapse ≈ `pre_index(4) + weight(4) + delay(1→pad to 4)` ≈ **8–12 B** (+4 B if per-synapse
STDP eligibility is stored → up to 16 B).

| Neurons | Syn/neuron (K) | Synapses | Bytes/syn | Synapse RAM |
|---|---|---|---|---|
| 1,000,000 | 128 | 1.28e8 | 12 | **~1.5 GB** |
| 1,000,000 | 512 | 5.12e8 | 12 | **~6 GB** |
| 1,000,000 | 1024 | 1.02e9 | 12 | **~12 GB (tight)** |
| 250,000 | 1024 | 2.56e8 | 16 | **~4 GB** |

**Takeaway:** on 16 GB, **1M neurons at ~128–512 synapses each is comfortable**; ~1000+ gets
tight once STDP state is added. Neuron count is a dial; **synapse degree is the thing to watch.**

## 1.9 Config & determinism
- TOML config: `neuron_count`, `ei_ratio`, `K`, `lambda`, `p0`, `dt`, `steps_per_tick`,
  `tau_syn`, `tau_ou`, `mu`, `sigma`, STDP on/off + rates, `seed`.
- **Fully seeded**: same seed + config ⇒ identical connectivity and (headless) dynamics. Critical
  for debugging and for the old-bug regression tests.

## 1.10 Headless mode & benchmark harness
- `--headless --bench` runs without the bridge and reports: **steps/sec**, **ms/step**,
  **realtime factor** (bio-ms simulated per wall-ms), mean firing rate, % neurons active,
  VRAM used. Sweeps `neuron_count` × `K` to find the realtime envelope **on the actual 9070 XT**.
- This is how we set the real neuron-count target, not a guess.

## 1.11 Verification (explicitly guard against the old failures)
1. **Single-neuron f–I curve** — inject ramps into one RS neuron; firing rate rises smoothly
   above rheobase. (Catches the HH-style flatline.)
2. **Network raster / rate stats** — mean rate lands in a sane band (~1–20 Hz), **not 0**
   (flatline) and **not >100 Hz everywhere** (seizure). % active per step is sparse.
3. **E/I sanity** — disabling inhibition should visibly push rates up (proves inhibition works).
4. **STDP stability** — with STDP on, weights and rates stay bounded over a long run (no
   explosion, no mass die-off — the old pruning bug analog).
5. **Determinism** — two headless runs, same seed → identical spike counts.
6. **Bridge integrity** — Unity shows live spiking activity matching headless stats.

## 1.12 What crosses the bridge in Phase 1
- **Engine → Unity:** real `v` + `spike` per neuron (positions static). Nothing else yet.
- **Unity → engine:** only `command` (pause/resume/reset/snapshot/load). Senses and motor are
  Phase 2–3.

## 1.13 Phase 1 acceptance criteria
- [ ] Engine builds a seeded sparse 3D network and simulates it entirely on the 9070 XT.
- [ ] All six verification tests (1.11) pass.
- [ ] Benchmark report exists for ≥3 `(neuron_count, K)` points, naming the realtime envelope.
- [ ] A configured network runs **at or above realtime** at its chosen scale with the bridge on.
- [ ] Snapshot → load reproduces the exact brain state.
- [ ] Unity shows the real brain spiking (not dummy data).

## 1.14 Phase 1 tasks
1. Izhikevich integrate kernel + spike bitmask (`integrate.wgsl`) + single-neuron f–I test.
2. OU background kernel (`noise.wgsl`) + per-neuron PRNG.
3. Host connectivity generator (distance-based, Dale, seeded) + CSC-by-post upload.
4. Current-gather kernel (`synapse.wgsl`, atomic-free) + E/I sanity test.
5. Tick loop wiring (kernel order, steps-per-tick) + publish-to-bridge packing.
6. STDP kernel (toggleable) + stability test.
7. Benchmark/verification harness + report.
8. Snapshot/load.

---

## Risks specific to Phase 0–1
- **WGSL f32 atomics** are not in the base spec → the primary design is **atomic-free** (post
  gather); the scatter alt uses fixed-point i32 atomics. Mitigated by design.
- **Gather bandwidth** at high `K` could bound step time → benchmark early; switch to spike-driven
  scatter if needed.
- **9070 XT storage-buffer / workgroup limits** — verify `wgpu` reports limits large enough for
  our biggest buffers; chunk dispatches if a single buffer exceeds a bind limit.
- **Shared-memory on Windows** — named MMF + named semaphores; confirm the Unity (.NET) and Rust
  sides agree on naming/permissions.

## Definition of done (Phase 0–1)
A seeded, benchmarked, demonstrably-correct spiking brain of a chosen scale runs realtime on the
9070 XT, survives snapshot/reload, and is visible live in Unity through the shared-memory bridge —
with none of the old engine's flatline, seizure, or self-pruning failures (proven by the test suite).

---

*End v0.1. The one thing to confirm before any Phase 1 code: engine language = Rust + `wgpu`?*
