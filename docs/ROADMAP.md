# Caine — Roadmap v2: from reflexes to a mind

> This picks up where [`CAINE_ENGINE_DESIGN.md`](CAINE_ENGINE_DESIGN.md) leaves off.
> The architecture there stands (Unity is the body, world and senses; the Caine
> Engine is a separate program that is the brain; they talk over a shared-memory
> bridge). Its build phases 0–6 are done at prototype level — this document is
> the plan for everything after: turning a working brain into a *mind*.
> Current state of every piece: [`CAINE_ENGINE_STATUS.md`](CAINE_ENGINE_STATUS.md).

---

## 1. Where the first roadmap got us

| Design-doc phase | Status |
|---|---|
| 0. Skeleton + shared-memory bridge | **done** — verified live with a built Unity player; now protocol v4 (v3 plus the gaze channel, teacher block and mind block, see B3) |
| 1. Brain core (Izhikevich on the 9070 XT, E/I, STDP, benchmarks) | **done** — 100k neurons at 1.85× realtime |
| 2. Senses (sense vector, cochlea, binocular retina) | **done** (encoders); stereo *depth* not extracted yet |
| 3. Body & world (floating jaw, 6 controls, arena) | **done** as a scene; never run windowed with live eye cameras |
| 4. Teacher & lessons | **done** — deep-RL actor-critic tutor teaches via dopamine-gated STDP |
| 5. Visualizer | basic instanced neuron cloud; LOD / edge bundling not started |
| 6. Persistence | **done** — bit-exact save/resume |

What we have learned since: each skill (orienting, tracking, two-axis gaze,
working memory, memory-guided looking) works, but **each lives in its own small
purpose-built brain, tested in an engine-side practice world.** The Unity body
still runs a separate, untrained brain. The road ahead has to fix that.

---

## 2. The north star

Caine is a **research project disguised as an NPC**. The goal:

> **One brain, always on, that has the ingredients science associates with
> experience — and that feels like *someone* to a player in the room with him.**

Three rules hold for everything below:

1. **No puppetry.** Every visible behavior comes from a real mechanism in the
   brain. No scripted emotions, no animation that pretends. If he looks
   surprised, a prediction of his actually failed.
2. **Memory lives in synapses.** Working memory is held activity; long-term
   memory is changed connection strengths, consolidated the way brains do it.
   No database. The saved brain *is* his memory, so he wakes up as himself.
3. **Nothing counts until it is tested.** Every milestone is an engine mode with
   a pass bar, checked across seeds, with a control showing the mechanism is
   what does it (e.g. lesion the memory → the behavior disappears). Results are
   written down honestly, failures included.

### 2.1 Measuring "experience" — the scorecard

Nobody can measure experience directly. What exists is a serious proxy: the
leading scientific theories of consciousness each say what a system needs.
Butlin, Long et al. (2023, *Consciousness in Artificial Intelligence*) turned
them into checkable *indicator properties*. They are our inner scorecard:

| Indicator (theory) | What it means for Caine | Status |
|---|---|---|
| Recurrent processing (RPT) | activity loops back and sustains itself, not one feed-forward pass | **partial** — working-memory attractor |
| Predictive coding (PP) | perception = prediction + surprise; error signals drive learning | planned — Phase A |
| Specialized parallel modules (GWT-1) | vision, hearing, memory, drives, motor as distinct systems | **partial** |
| Limited-capacity workspace + attention bottleneck (GWT-2) | a small "stage" that only one thing can hold at a time | **seed** — the memory bank is a 1-item stage |
| Global broadcast (GWT-3) | whatever wins the stage is sent to every module | planned — Phase C |
| State-dependent attention, serial querying (GWT-4) | the workspace can steer attention step by step | planned — Phase C |
| Agency (AE-1) | learns from feedback to pursue its own, competing goals | **partial** (tutor-driven) → Phase D |
| Embodiment (AE-2) | models how its actions change what it senses | planned — Phase F |
| Metacognition (HOT-2) | knows how reliable its own perception is | planned — Phase F |
| Attention schema (AST) | a simple model of its own attention | planned — Phase F |

And an outer, behavioral scorecard — what makes a player feel someone is there:
attention you can follow · surprise at the impossible · curiosity about the new ·
boredom with the old · moods that persist and color behavior · preferences ·
recognizing *you* · acting on his own, not only reacting · remembering
yesterday. Each gets a quantitative probe when its phase lands.

---

## 3. The phases

Ordered by dependency. Each item becomes an engine mode (`--name`) with a pass
bar, and lands in the status doc when it passes.

### Phase A — Perception (in progress)
| | Milestone | Test |
|---|---|---|
| A1 | Orient & track a target, two-axis gaze | `--embody` ✓ |
| A2 | Working memory: hold a thought, rewrite it | `--memtest` ✓ |
| A3 | **Memory-guided looking**: look where a hidden target *was* | `--recall` ✓ |
| A4 | **Motion & prediction**: direction-selective cells; lead a moving target instead of lagging it; a *surprise* signal when the world breaks a prediction | predictive vs reactive tracking error; surprise on violations |
| A5 | **Salience & attention**: pick the important thing out of several | accuracy with distractors vs reflex baseline |
| A6 | **Stereo depth**: binocular disparity → near/far | depth discrimination from the two eyes |
| A7 | **Remapping**: the memory of where something is moves with his own gaze (corollary discharge, as in primate LIP/FEF/SC) — found necessary in the body: a direction memory that ignores his own head turns keeps pointing the wrong way once he moves | memory-guided reacquisition after several self-made moves, vs. no remapping |

### Phase B — One brain, always on, in Unity
The integration phase. Everything after it is built *into* the living brain.
| | Milestone | Test |
|---|---|---|
| B1 | **Brain assembler**: compose circuits (retina, detectors, memory, gaze, motor…) into one brain from a manifest | the composed brain passes every A-test — **built** (`circuit.rs`; the A3 brain is assembled with it, plus fixation cells) |
| B2 | **Continuous life**: no trials — senses stream in, learning happens online, nothing is reset | skills survive and improve over continuous running — **built** (`--life`) |
| B3 | **Bridge v4**: reward/neuromodulator channel, eye (gaze) motor channels separate from body motion | **done** — gaze channel + teacher block; Caine's eyes in Unity drive his brain and it turns his head (`--mind`, verified with the built player) |
| B4 | **The arena** (design §7): food, hazards, interactable objects, and a **player** who can walk in (first-person controller) | **built**: the ball (drifts, jumps, hides); four physics props (two crates, a striped circus drum, a pedestal); a walk-in player who can grab, carry, drop and throw the ball and the props (`CaineGrabber`); food he eats by holding it in view (~1 s); an electric hazard that hurts to near or face; and his interior (energy, pain, startle) sent to the brain as interoception (bridge v5). Props, food and hazard are off his eye layer until salience (A5) is wired into the live brain |
| B5 | **A life that persists**: auto-save on exit, resume on start, never retrained from scratch | **done** — `--mind` autosaves every minute; `run_caine.ps1 -Mind` resumes the same brain file; snapshots keep the learning-rate mask and region map |
| B6 | **Mind dashboard**: what he is looking at, holding in memory, how he "feels" — read from the brain | in the Unity UI |

A headless mirror of the arena lives in the engine for faster-than-realtime
training (the reason the engine is separate); Unity is the real thing.

### Phase C — The global workspace
A limited-capacity hub (a larger attractor network) that modules compete to
enter; the winner is broadcast back to all of them. Test: the **ignition**
signature of conscious access seen in human brain recordings — near-threshold
stimuli are either fully broadcast or not at all (bimodal), and only broadcast
content guides behavior and enters memory.

### Phase D — Drives and feelings
Real internal state, not labels:
- **Neuromodulators as brain state**: dopamine (reward/learning), arousal
  (noradrenaline-like gain), and slow levels that act as **moods**.
- **Curiosity** from his own prediction errors / learning progress;
  **boredom** from habituation; **needs** (energy from food); **fear** of hazards.
- **The tutor steps back**: learning shifts from the tutor's reward to his own
  intrinsic reward. Test: free-roaming statistics — he explores the new,
  habituates, goes for food when "hungry", avoids what hurt.

### Phase E — Long-term memory, the biological way
- A **hippocampus-like** module learns episodes in one shot (fast Hebbian
  plasticity), then **replays them while he "sleeps"**, gradually wiring them
  into slow cortical connections (complementary learning systems).
- Place memory (where the food was), object familiarity, **recognizing the
  player**. Tests: after a save/reload, he still knows where things were; he
  reacts differently to a familiar object than a new one.

### Phase F — Self-model and metacognition
- **Forward model**: predicts what his own movements will do to his senses —
  telling self-caused change from the world changing (embodiment, AE-2).
- **Attention schema**: a model of what he is attending to (AST).
- **Confidence**: knows when his perception is unreliable. Test: the classic
  animal-metacognition paradigm — he opts out of hard trials more than easy ones.

### Phase G — Expression and voice
Face, jaw and eyes driven by internal state; vocal sounds learned by babbling.
Words come last; the approach (spiking speech vs a language model as his
"voice", bounded by what his brain actually holds) is decided when we get there.

---

## 4. Running alongside

- **Scale**: realtime ceiling is ~180k neurons on the 9070 XT today; spike-driven
  scatter for 1M; the dormant 3080 for the tutor.
- **Visualizer**: LOD, edge bundling, region coloring — seeing thought move.
- **Honesty**: every number in the status doc comes from a run you can repeat.

## 5. Order of work

1. ~~Finish **A3** (memory-guided looking).~~ done
2. ~~**B1–B2**: one composed, continuously running brain.~~ built
3. ~~**B3, B5**: bridge v4, a life that persists.~~ done; B4 partly (ball + player)
4. **A7** remapping (the body showed it's needed), then **A4–A6** inside the
   living brain, then **C → D → E → F → G**.

*Living document — updated as phases land.*
