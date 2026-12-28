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
| **Memory-guided looking**: a target is flashed, hidden, and Caine looks where it *was* — the memory, not the eyes, drives the gaze (lesion it and he can't) | `recall.rs` | `--recall` — **PASS on seeds 1, 7, 42** (results below) |
| **Fixation cells** (rostral superior colliculus analogue): foveal pixels drive 8 FS cells that inhibit the gaze groups and the memory slots, so in continuous time Caine stops once the target is foveated instead of overshooting | `recall.rs` (`default_params`) | `cargo test` (wiring); `--life` "no fixation" probe |
| **Brain assembler**: a brain = named regions + projections, each projection with a learning-rate gain (→ the plasticity mask); the memory-guided brain is built with it | `circuit.rs` | `cargo test`; verified synapse-for-synapse identical to the hand-wired version before switching |
| **Continuous life**: the composed brain left running — no trials, no resets, learning on-policy from its own moves | `life.rs` | `--life` (built; checks listed below) |
| **Mind in the body**: the composed brain live behind the Unity body, real time, learning when Unity reports the target; autosaves every minute | `mind.rs` | `--mind` **verified with the built player** (batch mode, offscreen eye rendering) |
| Per-neuron-type synaptic speed: fast sensorimotor cells (`tau_syn`) and slow NMDA-like memory cells (`tau_syn_slow`) in one brain; type 4 (`T_RS_MID`) has medium synapses (`tau_syn_mid`, 100 ms) | `shaders/brain.wgsl`, `brain.rs` (`T_RS_MEM`, `T_FS_MEM`, `T_RS_MID`) | no memory cells ⇒ every other mode bit-exact |
| **Receptor-typed synapses** (opt-in `BrainScalars::receptor_mode`): a synapse's speed set by what it carries, not by who receives it. Slow NMDA-like current only for recurrence inside memory (RS-mem → memory cells); everything else fast (AMPA/GABA-A), so inhibition and input reach memory cells fast and a readout downstream of memory sees bursts as bursts | `shaders/brain.wgsl`, `brain.rs`, `wmreceptor.rs` | `cargo test` (routing per pre/post type); `--wmreceptor` (5 seeds: rewrites in 35 ms vs 50 ms, but an old slot can come back after the write); off ⇒ legacy bit-exact |
| Clean wake-up: reset all activity, keep every learned weight (`Brain::clear_activity`) | `brain.rs` | `--recall` still-test |
| Short-term synaptic depression (Tsodyks–Markram, excitatory, opt-in via `std_u`) | `shaders/brain.wgsl`, `brain.rs` | `--memtest`; off ⇒ every other mode bit-exact |
| Composable circuits: build sub-circuits as edge lists at any offset, merge into one brain | `brain.rs` (`Connectivity::from_edges`), `memory.rs` | `cargo test` |
| Full sensorimotor loop learns a reflex (see a side → move that way) | `main.rs` reflextest | `--reflextest` |
| Embodied teaching: the deep-RL tutor trains Caine to orient toward (and track) a target anywhere it sees, via two-axis gaze | `world.rs`, `main.rs` embody | `--embody` |
| Persistence: save/resume the whole brain bit-for-bit (snapshot v5: also saves the per-synapse learning-rate mask and the region table, so a resumed brain keeps its frozen pathways frozen; v1–v4 files still load). Saves are atomic (write `.tmp`, keep the previous file as `.bak`, rename), and a damaged or cut-short file is refused with an error instead of crashing | `snapshot.rs`, `brain.rs` | `--snaptest`, `cargo test` (a real file cut at every byte is rejected) |
| **Brain growth**: a saved brain loads into a newer, bigger brain and keeps what it learned. Every synapse whose two ends sit in regions of the same name and size carries its weight over; new circuits start innate (development adding a stage to a brain that has already lived) | `recall.rs` (`carry_weights`, `RecallBrain::load`) | `cargo test`; a `--recall`-trained brain grew into the live brain keeping 64 448 of 64 448 weights (726 → 774 neurons, +3 840 innate synapses), and the grown brain reloads exactly |
| **The live brain** (`--mind`, `--life`) is the memory-guided brain **plus the A5 salience stage** (`recall::live_params`); `--recall` still trains and measures the A3 brain, which grows into the live one on load | `recall.rs`, `mind.rs`, `life.rs` | as above; in-game effect not yet measured |
| Unity bridge: double-buffered shared memory, **protocol v5** (activity out, senses in, motor out; v4 added the gaze channel, the teacher block and the mind block; v5 appends the **interior block**: energy, pain, last meal, meal/startle counts, hazard). An engine heartbeat lets Unity spot a dead engine; a sense sequence counter stops torn eye frames; a quit command lets `--mind` save before exit | `bridge.rs`, `unity/.../CaineBridge.cs` | **verified live** 2026-12-28 — rebuilt player + `--mind`: protocol v5 opens, ~95 eye frames per 96 cycles, tutor + dopamine flow, the body block reports, zero exceptions; `cargo test` (offsets, heartbeat, a real writer/reader race) |
| **Salience** (A5, opt-in): per direction, 4 fast inhibitory cells driven by that direction's detectors inhibit the detectors of every direction more than one step away (long-range competition, as in the superior colliculus); innate and frozen | `recall.rs` (`SalienceParams`) | `--salience` (3 seeds, below); lesion = cut its synapses ⇒ exactly the A3 brain |
| Unity body: compiling Unity 6 project, built via CLI (scene-builder + player-builder) | `unity/Assets/Caine/**` | **built & runs** — see `UNITY_INTEGRATION.md` |
| Parallel connectivity builder (deterministic, per-pre seeded) | `brain.rs` | `--bench` build times |
| Unit tests (CPU, plus a few tiny GPU ones) | `#[cfg(test)]` in bridge/brain/circuit/critic/life/memory/mind/motor/recall/rng/sensory/snapshot/spatial/teacher/world | `cargo test` (49 passing, 1 ignored, 2026-12-28) |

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

## Memory-guided looking: Caine looks where a target *was* (`--recall`)

The oculomotor delayed-response task from primate working-memory research: a
target is shown for 150 ms and then hidden, and Caine may only move after a
delay, toward a place that is now empty. The brain (`recall.rs`, assembled with
`circuit.rs`, 726 neurons) has two routes from eye to gaze:

- **reflex**: retina (2 × 13×9 pixels) → four gaze groups (left/right/up/down,
  two axis competitions), learned;
- **memory**: retina → 12 innate direction detectors (fast synapses, a
  threshold, so scattered noise spikes don't count) → a 12-direction memory map
  (the `memory.rs` attractor: slow synapses, short-term depression, a shared
  inhibitory pool) → gaze groups, learned.

Plus 8 **fixation cells** (below). The tutor teaches the learned routes with
12,000 trials (half with the target visible, half hidden 0.3–1 s before Caine
may move; dopamine tapers to 20% over the second half). Learning-rate gains:
memory → gaze 0.3, retina → gaze 0.5; the innate wiring is frozen (gain 0).
A move counts as correct when it captures ≥85% of the best one-step centring.
Pass bar: from memory (1 s) ≥ 60% and ≥ 30 points above the untrained brain,
memory lesioned ≤ 15%, target visible ≥ 60%, stays still ≥ 90% when nothing was
shown.

**Verified on seeds 1, 7 and 42 (12,000 training trials each): PASS on all
three.** Scores after training:

| | seed 1 | seed 7 | seed 42 |
|---|--:|--:|--:|
| target visible | 66% | 65% | 68% |
| from memory, 0.5 s delay | 86% | 76% | 79% |
| from memory, 1.0 s delay | 84% | 78% | 86% |
| from memory, 2.0 s delay | 82% | 82% | 80% |
| **memory lesioned** (1 s) | 1% | 0% | 0% |
| memory map holds the target's direction after 1 s | 92% | 88% | 89% |
| nothing shown → stays still | 94% | 98% | 92% |
| ...false memory (a slot ignites on its own) | 1% | 0% | 2% |
| 0.35× distractor: from memory (1 s) | 80% | 76% | 84% |
| ...map kept the true target | 90% | 91% | 88% |
| 0.60× distractor: from memory (1 s) | 53% | 45% | 56% |
| ...map kept the true target | 60% | 56% | 59% |

What this shows: the memory, not the eyes, drives the gaze. Silence the memory
map and memory-guided accuracy falls to 0–1%; the memory holds across 2 s with
no loss; nothing shown means no move and almost no imagined target. Looking from
memory is more accurate than looking at the visible target, i.e. in this brain
the learned memory → gaze route is the stronger of the two.

**Honest weakness — bright clutter.** Training never shows a distractor. A dim
one (0.35× the target's brightness) barely matters: the memory map is
winner-take-all and keeps the true target ~90% of the time. A bright one (0.60×)
breaks it: the map keeps the true target only 56–60% of the time and
memory-guided accuracy drops to 45–56%. Competition alone is not salience;
picking the important thing out of clutter is roadmap milestone A5.

### Fixation cells

The pixels at the very centre of gaze (within 0.12 of it, in [-1,1]
field-of-view units, in both eyes) have no direction; instead they drive 8 fast-spiking **fixation cells** (the
rostral superior colliculus analogue). When the target is foveated these cells
fire, inhibit all four gaze groups, and inhibit every memory slot — the target
is here now, so there is nothing left to look toward. Without them, in
continuous time the memory of where the target *was* keeps pushing Caine past
it (overshoot). Trials never foveate the target, so the trial scores above are
unaffected. All of this wiring is innate; the defaults (`fovea`, `w_pf`,
`fix_bias`, `w_fg`, `w_fm`) are in `recall::default_params`.

## Salience: the right blob wins (`--salience`, A5, 2026-12-25)

A3's weak spot was a second blob: two blobs pushed the memory's own inhibition
over threshold and wiped both, leaving the map empty 32–46% of the time. The
salience stage makes the detectors compete *before* the memory is written.
Same training budget for both arms (4000 trials, no distractor in training),
200 test trials per cell, distractor at 0.60× the target's contrast:

| seeds 1 / 7 / 42 | A3 | A5 | A5, stage lesioned |
|---|---|---|---|
| map kept the target, untrained | 48 / 42 / 55 | 83 / 83 / 85 | 48 / 42 / 55 |
| map kept the target, trained | 44 / 45 / 48 | 80 / 78 / 80 | 58 / 39 / 52 |
| from memory (1 s) | 10 / 13 / 12 | 26 / 18 / 23 | 21 / 8 / 18 |

With no distractor the map is no worse (86–92%). Gaze accuracy is low for
both arms only because 4000 trials undertrain it (A3 reaches ~85% at
12 000). Still open: the reflex route from the pixels bypasses the stage, so
*visible* gaze with a distractor doesn't improve yet, and 8–10% of trials still
end with the distractor captured. Logs: shared notes `a5-logs/`.

## One brain, always on (`--life`, `--mind`)

**`--life`** (`life.rs`) leaves the same composed brain running: no trials,
nothing ever reset. A target drifts, jumps every 2–5 s and is hidden for
0.3–1 s every 1–3 s; Caine's own gaze moves every 52 ms cycle and changes what he
sees next. Learning stays on (on-policy): each cycle the synapses that drove the
move he actually made become eligible, and the world's verdict on that move
(did the target get closer to the centre of gaze?) arrives as dopamine, at 20%
strength; 20% of moves explore. It loads a `--recall` brain (or trains one
first), lives 30 simulated minutes, then runs three no-learning probes
(intact, memory lesioned, fixation lesioned) and the trial battery again. It
prints four checks:

- skills kept after 30 min of life — trial scores no more than 10 points below
  where they started (from memory at 1 s, target visible), lesioned ≤ 15%,
  stays still ≥ 90%;
- tracks in life — on target ≥ 40% of the time the target is visible;
- memory carries him through occlusions — when the target reappears it is
  closer to the centre of gaze than when it vanished ≥ 20 points more often
  than with the memory map lesioned;
- fixation holds him on target — with the fixation cells lesioned, the share
  of on-target cycles where he moves anyway (jitter) is ≥ 20 points higher.

A verdict line says PASS only if all four hold. No `--life` results are
recorded in this document yet.

`--life --save <path>` keeps the brain after its life.

**`--mind`** (`mind.rs`) is that brain live behind the Unity body over the
bridge, in real time: every 52 ms the newest pair of eye images goes in and one
gaze decision (one step left/right/up/down, or none) comes out; the neurons
are laid out by region so the visualizer shows the circuit. When Unity writes
the teacher block (where the ball really is — never shown to the brain), he
learns online exactly as in `--life`, and the engine logs how well he is
tracking every 5 s. Without `--load` he is a newborn (innate wiring only) and
learns to look in his body. With `--save` the whole brain is autosaved every
minute and at the end, so closing the player loses at most a minute of his
life. `./run_caine.ps1 -Mind` resumes `caine_mind.bin` if it exists, else
starts a newborn, and keeps saving to it. Verified with the built player (batch
mode, offscreen eye rendering): eye frames, fixation, memory, gaze and the
teacher block all flow over the bridge, and the mind dashboard showed the
fixation cells cancelling the pending memory-guided move once the ball was
foveated.

## The road from reflex to mind

| Stage | What it means for Caine | Status |
|---|---|---|
| Reflex | sees target → turns toward it (orient, track, two-axis gaze) | **done** |
| **Working memory** | holds a thought after the input is gone; can be rewritten | **done** (`--memtest`) |
| **Object permanence** | looks where the target *was* after it's hidden — memory wired into the gaze | **done** (`--recall`, PASS on 3 seeds) |
| **One brain, always on** | the composed brain runs continuously, learns from its own moves, lives in the Unity body and persists across sessions | **built** (`--life`, `--mind`) |
| Remapping | the memory of where something is moves with his own gaze | **in progress** (A7): writes and single remaps work; fast move sequences fail on both engine modes; next design = sliding bump |
| Prediction | anticipates where things will be; surprise when wrong (predictive coding) | planned |
| Intrinsic drive | explores because it wants to (curiosity from its own surprise), not only for the tutor's reward | planned |
| Attention / salience | picks the important thing out of clutter | **stage built** (A5): against a 0.60× distractor the memory keeps the true target 78–80% vs 44–48% (3 seeds); not yet on in the live brain |
| Body & interior | hunger, food, pain from a hazard, sent to the brain as interoception | **body built** (B4 arena, bridge v5); the drive circuit that uses it is Phase D |

## Unity body (done 2026-12-05)

`unity/` is a real compiling Unity 6 (6000.0.64f1) Built-in-RP project, assembled
and built headless through the Unity CLI. `Caine/Build Scene` builds the demo
scene from code (floating jaw + two eyes, binocular eye cameras, world props,
neuron point cloud); `Caine/Build Player` makes a StandaloneWindows64 player.
Runtime components: CaineBridge (v4 client), CaineSenseWriter (eye cams →
retinas, top row first; raycast fan → sense vector), CaineGaze (turns the head
one step per gaze decision; writes the teacher block), CaineMotor (6 controls →
forces on a gravity-free Rigidbody), CaineTarget (a ball that drifts, jumps and
blinks out), CainePlayer (walk in; grab/drop the ball), CaineVisualizer
(instanced neuron cloud), CaineMindPanel (the mind dashboard, read from the
neurons via the mind block) and CaineStatus (logs bridge + mind state to
Player.log). Added 2026-12-28: CaineGrabber (the player picks up, carries and
throws the ball and four physics props), CaineExpression (his face: jaw, squint
and blinks driven only by dopamine and activity from the mind block), and the
B4 arena: CaineInterior (energy, pain, startle → bridge v5 interior block),
CaineFood/CaineFoodSpawner, CaineEating (eat by holding food in view ~1 s) and
CaineHazard (an electric column that hurts to near or face). The built player links to a running engine over the shared-memory
bridge — confirmed via Player.log, including with `--mind`.

## Not done yet

- **Remapping** (roadmap A7) is in progress: a retinotopic memory map
  (`spatial.rs`, `--remaptest`). Writes land on one cell and single remaps are
  97–100% right, but every corollary-discharge *shifter* design fails on fast
  move sequences, on both engine modes: a destination lit from silence can't
  cleanly evict a source whose slow recurrence outlasts any fast kill. The
  full record is at the top of `spatial.rs` and in
  [`research/REMAPPING.md`](research/REMAPPING.md); the next design is the
  neighbour-coupled sliding bump (design 2).
- Motion & prediction, salience, stereo depth (roadmap A4–A6), then the global
  workspace, drives, long-term memory and self-model (Phases C–F) — see
  [`ROADMAP.md`](ROADMAP.md). The composed brain holds orienting,
  memory-guided looking and fixation; `--embody` and `--memtest` still use
  their own purpose-built brains, and plain `cargo run` is the older 100k
  reservoir brain.
- `--life` results across seeds are not recorded here yet.
- A watched **windowed** session (a person walking in, eye cameras rendered
  on a display): `--mind` is verified with the built player in batch mode with
  offscreen eye rendering.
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
cargo test --release                        # 32 CPU unit tests (no GPU)
cargo run --release -- --help
cargo run --release -- --reflextest         # full-stack learning demo
cargo run --release -- --teachtest          # deep-RL tutor trains the student
cargo run --release -- --embody             # embodied: Caine learns to orient + track
cargo run --release -- --embody --save caine_eye.bin   # keep the taught brain
cargo run --release -- --embody --load caine_eye.bin   # reload it, already competent
cargo run --release -- --memtest            # working memory: hold a thought, rewrite it
cargo run --release -- --recall             # memory-guided looking: Caine looks where a target WAS
cargo run --release -- --recall --seed 7    # ...on another seed (verified: 1, 7, 42)
cargo run --release -- --recall --save caine.bin   # keep the trained brain
cargo run --release -- --life --load caine.bin     # leave it running: continuous life, learning on
cargo run --release -- --mind --load caine.bin --save caine.bin   # live in the Unity body, autosaved
cargo run --release -- --mind               # ...or a newborn (innate wiring only)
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
./run_caine.ps1 -Mind           # his mind in his body: resumes caine_mind.bin, else a newborn; keeps saving to it
./run_caine.ps1 -Mind -Brain other.bin   # a different saved mind
```

Caine is **self-driving**: the live loop injects slow *action babbling* into the
motor groups (`motor_babble` in the config), so an untrained Caine spontaneously
explores — the six controls activate and vary, and the body drifts around the
world. Turn `motor_babble` off once a Teacher is training it for real.

See `UNITY_INTEGRATION.md` for the bridge protocol and the Unity body build.
