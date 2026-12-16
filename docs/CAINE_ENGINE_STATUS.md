# Caine Engine — status

A custom GPU spiking-neural-network engine (Rust + `wgpu`, vendor-neutral Vulkan
so it runs on the AMD RX 9070 XT). Caine is an NPC with a *real* brain: senses in,
spiking network, reward-driven learning, motor out — not a scripted agent.

## What works today (engine, headless)

| Capability | Where | Verified by |
|---|---|---|
| Izhikevich neurons, OU background, sparse E/I connectivity, atomic-free gather | `brain.rs`, `shaders/brain.wgsl` | `--selftest`, `--nettest` |
| Sensory encoders: population coding, cochlea (band-pass filterbank), retina (on-centre) | `sensory.rs` | `--sensetest` |
| Senses routed into dedicated cortical input regions; live synthetic stimuli | `sensory.rs`, `main.rs` | `--regiontest` |
| Motor output: 6 discrete controls decoded from per-control neuron groups | `motor.rs` | `--motortest` |
| Reward-modulated STDP (three-factor learning) + Teacher | `shaders/brain.wgsl`, `brain.rs`, `teacher.rs` | `--learntest` |
| Per-synapse plasticity mask = learning-rate gain (0 frozen, 1 normal, anything between): freeze a projection, or learn one route slower than another | `shaders/brain.wgsl`, `brain.rs` (`Brain::new_masked`) | `--snaptest`/`--teachtest` (mask=all-1 ⇒ unchanged) |
| **Working memory**: a recurrent attractor that holds a thought after its input is gone, and can be rewritten | `memory.rs`, `main.rs` memtest | `--memtest` (39/40 seeded trials) |
| **Memory-guided looking**: a target is flashed, hidden, and Caine looks where it *was* — the memory, not the eyes, drives the gaze (lesion it and he can't) | `recall.rs` | `--recall` |
| Per-neuron-type synaptic speed: fast sensorimotor cells (`tau_syn`) and slow NMDA-like memory cells (`tau_syn_slow`) in one brain | `shaders/brain.wgsl`, `brain.rs` (`T_RS_MEM`, `T_FS_MEM`) | no memory cells ⇒ every other mode bit-exact |
| Clean wake-up: reset all activity, keep every learned weight (`Brain::clear_activity`) | `brain.rs` | `--recall` still-test |
| Short-term synaptic depression (Tsodyks–Markram, excitatory, opt-in via `std_u`) | `shaders/brain.wgsl`, `brain.rs` | `--memtest`; off ⇒ every other mode bit-exact |
| Composable circuits: build sub-circuits as edge lists at any offset, merge into one brain | `brain.rs` (`Connectivity::from_edges`), `memory.rs` | `cargo test` |
| Full sensorimotor loop learns a reflex (see a side → move that way) | `main.rs` reflextest | `--reflextest` |
| Embodied teaching: the deep-RL tutor trains Caine to orient toward (and track) a target anywhere it sees, via two-axis gaze | `world.rs`, `main.rs` embody | `--embody` |
| Persistence: save/resume the whole brain bit-for-bit (snapshot v3; v1/v2 files still load) | `snapshot.rs`, `brain.rs` | `--snaptest`, `cargo test` |
| Unity bridge: double-buffered shared memory, protocol v3 (activity out, senses in, motor out) | `bridge.rs`, `unity/.../CaineBridge.cs` | **verified live** — engine (20k) + built Unity player link over the mmap; tick/sim/alive/motor advance in lockstep |
| Unity body: compiling Unity 6 project, built via CLI (scene-builder + player-builder) | `unity/Assets/Caine/**` | **built & runs** — see `UNITY_INTEGRATION.md` |
| Parallel connectivity builder (deterministic, per-pre seeded) | `brain.rs` | `--bench` build times |
| CPU unit tests for the non-GPU logic | `#[cfg(test)]` in rng/sensory/motor/teacher/critic/snapshot/world/memory/recall | `cargo test` (28 passing) |

Live loop runs the full pipeline (senses → brain → motor, streamed to the bridge)
at ~58–60 Hz on 100k neurons. `engine --help` lists every mode and option.

## Performance (9070 XT, dt=1 ms, `--bench`)

| neurons | synapses | bio-ms / wall-s | ×realtime | build |
|--------:|---------:|----------------:|----------:|------:|
| 100k | 7.9M | 1847 | 1.85× | 0.22 s |
| 200k | 15.8M | 942 | 0.94× | 0.46 s |
| 400k | 31.7M | 449 | 0.45× | 0.98 s |
| 800k | 63.3M | 199 | 0.20× | 2.1 s |

(Re-measured 2026-12-14 after adding short-term depression to the gather
kernel: no regression — equal or slightly faster than before, within run-to-run
variance.)

Realtime crossover ≈180k neurons. The per-step cost is the O(E) synaptic gather;
pushing past ~200k to realtime needs spike-driven scatter, which WGSL blocks today
(no f32 atomics) — a future research item, not a quick win.

## How learning works (three-factor rule)

1. Each synapse keeps an **eligibility trace** that rises when its pre- and
   post-neurons fire together (Hebbian coincidence).
2. The **Teacher** (`teacher.rs`) emits a scalar **reward** for what the student did.
3. Weight change = `lr · reward · eligibility`, clamped to `[0, w_max]`, on
   excitatory→excitatory synapses only. Reward's sign alone decides potentiation
   vs depression. Competition (cross-inhibition WTA) makes credit assignment clean.

`--learntest` and `--reflextest` show the correct pathway saturating to the ceiling
and the wrong one collapsing to ~0, with final policy accuracy ~100%.

## The deep-RL Teacher (actor-critic, done 2026-12-05)

The Teacher is now an **actor-critic tutor** (`critic.rs` + `teacher::ActorCritic`):

- The **student brain is the actor** — it explores actions through its spiking.
- A small **value network (the critic)** — a tanh MLP with Adam, pure Rust,
  CPU-side (`critic.rs`) — learns `Q(state, action)` from the world's reward via
  semi-gradient TD. This is the "deep" half; it later moves to the spare 3080.
- The dopamine that gates the student's three-factor STDP is the **advantage**
  `A(s,a) = Q(s,a) − mean_a Q(s,a)`, not the raw reward. The critic *averaging*
  gives clean credit assignment, and unlike a raw RPE the advantage does not
  anneal to zero once the critic converges, so the student keeps learning to a
  competent policy. The raw RPE `r − Q` is tracked only to show the critic
  converging (mean|RPE| → ~0).

`--teachtest` runs a 4-way sense→act task end-to-end on the GPU brain: greedy
accuracy climbs from ~25% (chance) to **85–97%**, the critic's argmax matches the
cue for all states, and mean|RPE| anneals. Reproducible across seeds (`--seed`).
Unit-tested: the critic learns an arbitrary reward table and its RPE shrinks
(`cargo test`).

## Embodied teaching: Caine learns to look at things (`--embody`, 2026-12-05)

The tutor now drives a real **in-world** task, not an abstract cue table. A bright
target sits off-centre in Caine's visual field; it is rendered into **both
retinas** (with stereo disparity) and flows through the real
retina → cortex → motor pathway. Caine explores with its four gaze controls
(left / right / up / down); the world (`world.rs`) rewards any gaze move that
brings the target toward centre; the actor-critic tutor turns that reward into
the **advantage** signal that gates the student's three-factor STDP — exactly the
mechanism proven in `--teachtest`, now closed around a body and a world.

`--embody` trains on the GPU and self-scores three ways, now on the **hard
full-field task** — targets anywhere off-centre, diagonals included:

- **Open-loop orient accuracy** (does Caine's gaze *move* — single axis or
  diagonal — capture ≥85% of the best one-step centring for what it sees?):
  **~0% → 66–76%** across seeds, on the full-field task.
- **Closed-loop centering** (drop a target off-centre, let Caine drive its own
  gaze with vision alone): mean error **~0.75 → ~0.22** — Caine pulls the target
  most of the way to centre.
- **Tracking a moving target** (the target drifts on a random walk; Caine must
  keep following it): mean gaze error **~0.6–0.8 → ~0.24** — Caine holds its gaze
  on a thing that won't sit still.

The critic reaches **81–96%** best-single-action agreement; PASS across seeds.
The brain is purpose-built and small (two retinas → four gaze groups) so the
whole embodied loop is verifiable headless; with `--embody` (no `--headless`) it
publishes to the bridge so the Unity body visualizes Caine learning to look at
things (`./run_caine.ps1 -Teach`).

**Two-axis gaze (the full-field win, 2026-12-14):** the four gaze groups no
longer fight in one 4-way winner-take-all; they form **two independent 2-way
competitions** — horizontal (left↔right) and vertical (up↔down), each group
inhibited only by its axis partner (`g ^ 1`). Each axis is independently linearly
separable from the retina (is the blob left/right? up/down?), so a **diagonal
target drives a horizontal AND a vertical group at once** and Caine executes a
two-direction gaze move in a single step (see the `RU`/`LD` sample responses).
This is what finally wins the full-field (diagonal) task — and it's an
*architectural* fix (split the output competition to match the task's two axes),
not the hidden layer the earlier attempt reached for. The honest negative result
below still stands: a random fixed hidden layer + Hebbian readout did not help;
the right move was decomposing the action space.

**Clutter robustness (distractor, 2026-12-14):** the world can now render a
second, dimmer **distractor** blob (`OrientWorld::set_distractor(amp)`) that
Caine must look past to the true target. `--embody` reports an honest
generalization probe (training never sees a distractor): Caine still orients to
the true target **~58–66%** of the time with a dim distractor (0.35×) but only
**~55%** with a bright one (0.6×). That degradation is the expected limit of a
*linear* pixel→gaze readout — it tracks roughly a brightness-weighted centroid,
so bright clutter pulls the gaze. True salience ("look at the most important
thing, ignore the rest") needs a nonlinearity in the visual field — lateral
inhibition among retinal regions, or the frozen-hidden-layer groundwork already
in the engine — which is the next competence to build.

**Persistence:** `--embody --save <path>` writes the taught brain (~0.3 MB);
`--embody --load <path>` reloads it and it is immediately competent without
retraining (orient ~85%, tracking ~0.23) — proving the learned weights persist.

**On depth:** the engine now supports a per-synapse plasticity mask, so a brain
can hold a *frozen* retina→hidden projection and learn only the hidden→gaze
readout. A random fixed hidden layer was tried here; its features are cleanly
spatially selective, and the actor-critic *critic* solves the full-field (diagonal)
task at ~94%, but the spiking Hebbian readout does not beat the direct readout
(it even trails it on the lateral task, ~66% vs ~82%) — reward-gated Hebbian
learning doesn't exploit a random basis the way gradient descent does. So the
shipped brain keeps the direct readout; the mask + `new_masked` remain as the
groundwork for a properly-trained hidden layer. The full-field task itself is now
won by the two-axis decomposition above (no hidden layer needed). Next: pre-train
a policy offline and offload the critic to the spare 3080; richer multi-object
worlds (multiple targets, a distractor to ignore); scaling the embodied tutor
loop to the full 100k reservoir brain.

## Working memory: Caine can hold a thought (`--memtest`, 2026-12-14)

Everything above is, behaviorally, a **reflex**: input in, motor out, recomputed
every frame — take the picture away and nothing is left. A mind holds state.
`memory.rs` is Caine's first circuit that does: a bank of 6 *slots* (20
excitatory neurons each, all-to-all within a slot) competing through a shared
inhibitory pool (12 FS neurons).

`--memtest` runs a strict protocol on the GPU and checks it across 10 seeds:

1. **No false memory** — a full second of silence with background noise on: no
   slot may ignite on its own. Measured: **0.0 Hz**.
2. **Persistence** — drive slot 1 for 150 ms, remove *all* input, wait 150 ms
   for any echo to die, then measure 300 ms: slot 1 still fires alone, **100% of
   activity at ~60 Hz**, with zero input.
3. **Rewrite** — drive slot 4: slot 1 is evicted and slot 4 now holds, **100%**.

**PASS 30/30** seeded trials (3 base seeds × 10) when it landed. Since memory
cells got their own neuron types (slow synapses only on them, so a memory bank
can live inside a fast sensorimotor brain), it is **39/40** over four base seeds:
one seed's write doesn't take (the bank stays silent — nothing imagined, but
nothing held either). It took four real problems to
get there, and each fix is a genuine piece of neuroscience, not a fudge:

- **Linear synapses can't hold a memory.** An assembly with unbounded synaptic
  summation is either silent or runs away to firing on every 1 ms step (we saw
  1000 Hz "memories" that could never be overwritten). Fix: **short-term
  synaptic depression** in the engine — each excitatory neuron has a finite
  transmitter pool (U=0.3, 300 ms recovery) — so recurrent drive saturates and
  the held state settles at a sane rate. Opt-in (`std_u`); off is bit-exact.
- **Fast synapses synchronize the slot.** With 5–40 ms synapses and big weights,
  every spike is a sharp kick, the slot locks into synchronized volleys, and a
  volley drains the whole slot at once. Fix: **slow, NMDA-like synapses**
  (120 ms) with small weights — the recurrence becomes a smooth drive, the way
  cortex is thought to hold working memory.
- **Competition must be free for the winner.** The pool is tuned so one held
  slot drives it to just *below* threshold, but two push it over — so a new
  write automatically evicts the old memory (no special "clear" signal needed).
- **Noise imagined things.** Slow synapses integrate stray noise spikes, so a
  slot could ignite unprompted. Fix: a small **resting hyperpolarization** on
  memory neurons (−3); the operating point (`w_rec` 2.0) is the centre of a
  plateau where every neighbouring setting also passes 10/10.

The operating point came from a ~2,300-configuration grid search scored with the
full protocol; see the comment on `wm_default` in `main.rs`.

## The road from reflex to mind

| Stage | What it means for Caine | Status |
|---|---|---|
| Reflex | sees target → turns toward it (orient, track, two-axis gaze) | **done** |
| **Working memory** | holds a thought after the input is gone; can be rewritten | **done** (`--memtest`) |
| **Object permanence** | looks where the target *was* after it's hidden — memory wired into the gaze | **done** (`--recall`) |
| Prediction | anticipates where things will be; surprise when wrong (predictive coding) | planned |
| Intrinsic drive | explores because it wants to (curiosity from its own surprise), not only for the tutor's reward | planned |
| Attention / salience | picks the important thing out of clutter | planned (clutter baseline measured) |

## Unity body (done 2026-12-05)

`unity/` is a real compiling Unity 6 (6000.0.64f1) Built-in-RP project, assembled
and built headless through the Unity CLI. `Caine/Build Scene` builds the demo
scene from code (floating jaw + two eyes, binocular eye cameras, world props,
neuron point cloud); `Caine/Build Player` makes a StandaloneWindows64 player.
Runtime components: CaineBridge (v3 client), CaineMotor (6 controls → forces on a
gravity-free Rigidbody), CaineSenseWriter (eye cams → retinas, raycast fan → sense
vector), CaineStatus, CaineVisualizer (instanced neuron cloud). The built player
links to a running engine over the shared-memory bridge — confirmed via Player.log.

## Not done yet

- **One brain**: every skill (orienting, memory, memory-guided looking) lives in
  its own purpose-built brain. Composing them into one continuously running
  brain wired to Unity is the next phase — see [`ROADMAP.md`](ROADMAP.md) (Phase B).
- A real **windowed** GPU run (needs a display; `-nographics` leaves eye cameras
  black). Everything up to the bridge is verified headless.
- Teaching the *full-scale* config brain (100k, random E/I) an in-world task:
  `--embody` proves the embodied tutor loop on a purpose-built orienting brain;
  scaling the same loop to the big reservoir brain is the next rung.
- Pre-training the critic offline and offloading it to the spare 3080.
- 1M-neuron realtime: needs spike-bitmask / spike-driven scatter + a faster
  connectivity builder.
- Nicer character rig/world; CainePoints.shader billboard assumes 6 verts (cosmetic).

## Run it

```
cd engine
cargo test --release                        # 26 CPU unit tests (no GPU)
cargo run --release -- --help
cargo run --release -- --reflextest         # full-stack learning demo
cargo run --release -- --teachtest          # deep-RL tutor trains the student
cargo run --release -- --embody             # embodied: Caine learns to orient + track
cargo run --release -- --embody --save caine_eye.bin   # keep the taught brain
cargo run --release -- --embody --load caine_eye.bin   # reload it, already competent
cargo run --release -- --memtest            # working memory: hold a thought, rewrite it
cargo run --release -- --recall             # memory-guided looking: Caine looks where a target WAS
cargo run --release -- --bench              # realtime envelope
cargo run --release -- --ticks 300 --save brain.bin
cargo run --release -- --load brain.bin     # resume
```

### One-click: engine + body together

```
./run_caine.ps1                 # 50k neurons; builds anything missing, opens the window
./run_caine.ps1 -Neurons 100000 # bigger brain
./run_caine.ps1 -Load brain.bin # resume a saved brain
./run_caine.ps1 -Teach          # embodied: watch Caine learn to orient
```

Caine is **self-driving**: the live loop injects slow *action babbling* into the
motor groups (`motor_babble` in the config), so an untrained Caine spontaneously
explores — the six controls activate and vary, and the body drifts around the
world. Turn `motor_babble` off once a Teacher is training it for real.

See `UNITY_INTEGRATION.md` for the bridge protocol and the Unity body build.
