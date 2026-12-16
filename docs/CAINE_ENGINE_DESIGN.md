# The Caine Engine — Design Document (v0.1, planning)

> Status: the architecture below is **built**; its build phases (§12) are done at
> prototype level. The plan from here — turning the working brain into a mind — is
> [`ROADMAP.md`](ROADMAP.md). Current state of every piece: [`CAINE_ENGINE_STATUS.md`](CAINE_ENGINE_STATUS.md).

---

## 0. Who/what Caine is

**Caine** is the AI Ringmaster from *The Amazing Digital Circus* — "Creative Artificial
Intelligence Networking Entity." In canon he's a **floating jaw with mismatched eyes**,
theatrical, charismatic, and quietly menacing, and he **runs the digital world** the cast
is trapped in. We are, fittingly, building a *real* brain for a character who is in-universe
an AI.

That identity drives concrete engineering choices:

- **Floating-jaw body** → no limbs, no IK. Movement is a floating entity gliding through
  space: **forward / back / left / right / up / down**. This is exactly the control set
  you asked for, and it's on-model.
- **Mismatched eyes** → our **two cameras** for binocular (stereo) vision. On-brand *and*
  functional.
- **Personality layer** (showman, chaotic, a little unsettling) rides on top of the brain's
  output — it shapes *how* behaviors are expressed, not the core control.

**The goal:** not a developing biological infant (the old approach), and not a scripted NPC.
A genuinely **emergent spiking brain** — a real, visible, scientific 3D neural structure —
that drives a floating character in a 3D world and is **periodically taught competence by a
trained teacher** (your Portal 2 idea; see §6).

---

## 1. The core tension, and how we resolve it

Nobody has a from-scratch spiking brain that learns to competently act in a 3D world by pure
emergence — it's an open research problem. So instead of pretending otherwise, we use your
**teacher–student** design:

- The **Student** is the real Caine: a fully emergent, self-organizing spiking brain. It
  runs free and is genuinely alive and watchable.
- A **Teacher** (a competent, conventionally-trained controller) periodically shows the
  Student what good behavior looks like and **nudges** it there. Between lessons, the
  Student is on its own.

This is **not a hack** — it's how juvenile **songbirds** learn to sing: they store a template
of the tutor's song and a dedicated brain pathway injects guided variability that pushes their
own circuits toward the template. Caine learns the same way.

---

## 2. Hardware target & the stack decision

**Primary (and only, for now): AMD Radeon RX 9070 XT (16 GB, RDNA4).**
Dormant **RTX 3080 (10 GB, CUDA)** to be added later as a dedicated Teacher GPU (no riser /
case space yet).

### The AMD constraint changes everything about tooling

Almost all mature GPU spiking-neuron frameworks — **GeNN, CARLsim, NeuronGPU, Brian2CUDA** —
are **CUDA, i.e. NVIDIA-only**. They do **not** run on the 9070 XT. Since you also want a
**completely custom "Caine Engine,"** this is actually aligned: we write our own neuron
kernels on a **vendor-neutral GPU compute** path that runs natively on AMD.

### Decisions

| Concern | Decision | Why |
|---|---|---|
| Brain compute | **Custom GPU compute, vendor-neutral** (Vulkan / DX12 compute via **Rust + `wgpu`**, or C++/Vulkan) | Runs on the 9070 XT at full speed; no CUDA lock-in; it's custom, as you wanted. `wgpu` targets Vulkan/DX12/Metal from one codebase. |
| Where the brain runs | **Separate engine process** (your pick), able to run **headless** | Lets us train & simulate **faster than realtime** without Unity overhead; brain is testable/reusable on its own; can later move to the 3080. |
| Environment, body, rendering, visualizer | **Unity** (C#, compute shaders for viz) | Mature 3D, rig, human play, and vendor-neutral GPU rendering on AMD. |
| Teacher (RL) | Trained once; **PyTorch-DirectML** (AMD-capable) now, or CUDA on the 3080 later | RL *training* is the only heavy teacher cost; inference during lessons is cheap. DirectML gives PyTorch on AMD/Windows today. |
| Engine ↔ Unity link | **Shared memory** (memory-mapped file + semaphore) | Sense data in, motor out, neuron activity out — all small enough for shared memory at 60 Hz. Simple, low-latency, cross-language. |

> **Note on "separate engine":** your original reason (mature CUDA libraries) is moot on AMD,
> so the *only* remaining reason to keep the brain out of Unity is **headless faster-than-realtime
> training**. That reason is strong, so we keep it separate — but if headless training turns out
> not to matter, folding the brain into Unity compute shaders would give us **zero-copy
> visualization** and delete the IPC entirely. Flagged as a possible simplification.

---

## 3. System architecture

```
                ┌──────────────────────────────────────────────┐
                │                  UNITY (9070 XT)               │
                │                                                │
                │   World + arena   Floating-jaw rig   Human play│
                │   Two eye-cameras   Ear (audio)   Raycast sense│
                │   Million-neuron VISUALIZER (LOD/bundling)     │
                └───────────────▲───────────────┬────────────────┘
                 neuron activity │               │ senses (vision/audio/vector)
                 (for viz)       │               ▼ ; motor controls ▲
                ┌───────────────┴───────────────────────────────┐
                │     shared memory (mmap + semaphore) bridge     │
                └───────────────▲───────────────┬────────────────┘
                                │               │
                ┌───────────────┴───────────────▼────────────────┐
                │         CAINE ENGINE  (separate, 9070 XT)        │
                │                                                  │
                │  Sensory encoders → SPIKES                        │
                │     retina×2 (stereo)   cochlea (audio)   vector  │
                │                 │                                 │
                │          ┌──────▼───────────────────┐            │
                │          │   STUDENT BRAIN (custom    │           │
                │          │   Izhikevich GPU compute)  │           │
                │          │   visual ctx ×2 · auditory │           │
                │          │   ctx · somatosensory ·    │           │
                │          │   association core · motor │           │
                │          └──────┬───────────────────┘            │
                │                 │ motor populations → 6 controls  │
                │   Plasticity: STDP + reward-modulation + TEACHER  │
                │                 nudges (§6)                       │
                │                                                   │
                │   TEACHER (RL policy) ── grades & nudges ─────────┘
                └───────────────────────────────────────────────── ┘
```

---

## 4. The Student brain

### 4.1 Neuron model — **Izhikevich** (your pick)
Each neuron is a point in 3D with two state variables. It reproduces the real firing
*types* (regular-spiking, fast-spiking, bursting, chattering) at a tiny fraction of
Hodgkin-Huxley's cost — the standard choice for large, realtime, still-scientific nets.
Integrated with a small fixed sub-step (decoupled from render frame rate — a lesson already
learned the hard way in the old engine).

### 4.2 It's a real 3D structure
Neurons have **3D positions**. Connectivity is **brain-like**: dense **local** wiring plus
**sparse long-range** links, with connection probability falling off with distance. This is
what makes the visualizer meaningful (you see real pathways, not an abstract blob) **and**
keeps it affordable (sparse > all-to-all by orders of magnitude).

### 4.3 Regions / pathways
- **Visual cortex ×2** — one per eye, then a merge layer for stereo/depth.
- **Auditory cortex** — fed by the cochlea encoder.
- **Somatosensory** — fed by the raycast "sense vector."
- **Association core** — the big recurrent reservoir where senses mix and dynamics live.
- **Motor cortex** — output populations decoded into the 6 controls.

### 4.4 Excitatory / inhibitory balance
~80/20 E/I, with inhibition tuned to prevent the runaway firing that plagued the old build.
Spontaneous life comes from correlated background noise (OU), as before — but now it's one
small piece of a much larger design.

### 4.5 Plasticity
- **STDP** (spike-timing-dependent) for unsupervised self-organization.
- **Reward-modulated STDP** (a global "dopamine" signal gates learning) so the world's
  reward shapes the brain.
- **Teacher nudges** (§6) for the Portal 2 lessons.

### 4.6 Scale — **tunable, benchmark-driven**
Not fixed at 1M. Research reality check: GeNN hits **realtime around ~100k** dense neurons
on older hardware and can *hold* ~3.5M but slower-than-realtime; NeuronGPU ran 1M AdEx at
~70× slower than realtime. So **1M realtime on a single consumer GPU is the frontier.** Plan:
- Use **sparse** connectivity (cheaper per neuron than those dense benchmarks).
- Make neuron count a config value; **benchmark on the actual 9070 XT**.
- Realistic live target: **~250k–1M sparse neurons** at/near realtime, scaling up when
  running **headless/faster-than-realtime** for training.

---

## 5. The senses (both, as you specified: full visual *and* auditory cortex)

### 5.1 Binocular vision
Two eye-cameras on the rig. Each frame → **retina-style spike encoding**: fire on
**brightness changes / contrast / edges** (like retinal ganglion cells / an event camera),
not raw pixels. Two eyes → the visual-cortex merge layer extracts **stereo depth**. This
mirrors real neuromorphic stereo work (cooperative "Marr-Poggio" spiking stereo; StereoSpike;
SpikeStereoNet). Start low-resolution (a small retina) and scale up.

### 5.2 Audio (auditory cortex)
Microphone/engine audio → **cochlea model**: a **filter bank** (frequency channels) →
**inner-hair-cell / auditory-nerve spike encoding** → auditory cortex. This is the standard,
biologically-grounded pipeline (Spiking-LEAF, Spiketrum, BAE, the `cochlea` package). Gives
Caine real hearing, including rough sound-direction if we use two ears.

### 5.3 Sense vector
Raycasts for distances/directions to nearby objects, walls, food, hazards, and the player,
plus self-state (velocity, "energy"). Encoded via **population coding** (a value → a bump of
activity across a group of neurons). Cheapest, most reliable sense; the backbone early on.

---

## 6. The Teacher & learning — the Portal 2 mechanism

### 6.1 The Teacher
A **deep reinforcement-learning policy** (e.g. PPO/SAC) trained in the same world until it's
genuinely competent. It is **not** a spiking net — just the demonstrator, the "master turret."
Trained **once**, headless; afterward it's cheap to run.

### 6.2 The lessons (teacher → student nudge)
Periodically, in a given situation, the Teacher's intended action is **injected as a target
pattern of stimulation into the Student's motor (and relevant sensory-association) populations**
— the "little stimulants." The Student's reward-modulated plasticity then **consolidates** the
pattern, so next time it produces that behavior *itself*, unprompted. Between lessons it runs
free and emergent.

### 6.3 What the research says (so expectations are honest)
- Direct **ANN→SNN conversion for continuous control is immature/brittle** (error amplifies).
- The robust path is a **spiking actor trained to match the teacher** — **population-coded
  spiking actor networks (PopSAN / MDC-SAN)** match or beat deep actors by decoding firing
  rates into actions, and **layer-wise distillation (LaSNN)** transfers an ANN teacher into an
  SNN student. We adapt these: the Student's **motor populations are trained/nudged to match
  the Teacher's actions**, refined by reward.
- This is the **highest-risk, most-research-y part of the project.** We prototype it early on
  a tiny brain before committing to scale.

### 6.4 Movement decoding
The 6 controls come from **population decoding** of motor-cortex firing rates (sum/average of
a neuron group per control axis), which is smooth and noise-tolerant — the PopSAN approach.

---

## 7. The world & task (my call on the "mix")

An embodied arena with overlapping drives, so Caine is both *alive* and has something to be
*good at*:

- **Seek** energy/"food" (positive reward; clean signal for the Teacher).
- **Avoid** hazards (negative reward; stakes).
- **Curiosity** (reward for novelty/exploration; keeps him wandering, not min-maxing).
- **React to the player** when present (approach / flee / watch), flavored by the Ringmaster
  personality.

This gives the Teacher a concrete competence to demonstrate and you something fun to poke at.

---

## 8. Performance plan

- **Sub-step integration** decoupled from render (fixed small dt; correctness first).
- **Sparse, distance-based connectivity** to keep synapse counts affordable.
- **Everything on-GPU**: neuron state, synapse updates, STDP — minimal CPU round-trips.
- **Benchmark-driven neuron count** on the 9070 XT; config-tunable.
- **Headless mode** for faster-than-realtime training (no Unity, no viz).
- Realtime for play; uncapped for learning.

---

## 9. Engine ↔ Unity bridge

- **Shared memory** (memory-mapped file + semaphore/mutex handshake). Proven pattern for
  Unity ↔ external process.
- **Crossing the boundary each tick:** senses in (vision/audio/vector), **motor controls out**
  (6 floats), and a **neuron-activity buffer out** for the visualizer (~4 MB for 1M floats;
  ~240 MB/s at 60 Hz — fine for shared memory).
- GPU-handle sharing (zero-copy D3D12/Vulkan) is a later optimization if the activity buffer
  gets heavy.

---

## 10. The visualizer (Unity)

Render the **actual neurons** in 3D — the thing you actually wanted to see:

- **GPU instancing** — a million cells drawn in one batched draw call, not a million draws.
- **Level of detail / aggregation** — density-field node aggregation (Zinsmaier et al. handle
  ~10⁷ nodes interactively); zoom out → neurons merge into fields.
- **Edge bundling** — **CUBu** (CUDA… but the *technique* ports to any compute) bundles axons
  into the thick glowing "trunks" you described; ~50–100× faster than older bundlers.
- **Octree spatial culling** — only what's on-screen (and close) is drawn in full detail.
- **Activity as color/pulse** — spikes light up; you watch thought move through the structure.

---

## 11. Persistence
Brain state — neuron positions, synapse weights, learned structure — **saves to disk and
reloads**, so Caine keeps whatever he's become across sessions.

---

## 12. Proposed build phases (so it's actionable)

0. **Skeleton** — repo layout, engine ↔ Unity shared-memory bridge echoing dummy data.
1. **Brain core** — custom Izhikevich GPU compute on the 9070 XT; E/I balance; STDP;
   benchmark neuron count; headless.
2. **Senses** — sense vector first, then cochlea audio, then binocular retina.
3. **Body & world** — floating-jaw rig, arena, 6-control motor decoding, reward.
4. **Teacher & lessons** — RL teacher; prototype the nudge/distillation on a *tiny* brain
   (highest risk — prove it small).
5. **Visualizer** — instancing → LOD → edge bundling → culling.
6. **Persistence & polish** — save/load, personality layer, tuning.

---

## 13. Open questions / risks

- **Teacher→Student nudge** is the biggest unknown; prototype early and small.
- **1M realtime** may not hold on one card — scale is tunable, so this is a dial, not a wall.
- **PyTorch on AMD/Windows** (DirectML) is less battle-tested than CUDA; fallback is training
  the Teacher on CPU (small policy) or waiting for the 3080.
- **Vision learning** is hard; the sense vector is the safety net so Caine works even if the
  visual pathway lags.
- **Engine language**: Rust+`wgpu` (recommended) vs C++/Vulkan — final call before Phase 1.

---

## 14. Research sources

**GPU spiking-neuron simulation / scale**
- Fast simulations of highly-connected spiking cortical models using GPUs — https://arxiv.org/pdf/2007.14236
- GeNN (code-gen CUDA SNN) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3240344/
- GeNN & NEST real-time large-scale SNN — https://www.frontiersin.org/articles/10.3389/fninf.2023.941696
- GPUs outperform HPC/neuromorphic for cortical models — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6299048/

**RL → spiking / teacher-student transfer**
- Error Amplification Limits ANN-to-SNN Conversion in Continuous Control — https://arxiv.org/pdf/2601.21778
- Fully Spiking Actor Network (PopSAN family) — https://arxiv.org/pdf/2401.05444
- LaSNN: layer-wise ANN-to-SNN distillation — https://www.sciencedirect.com/science/article/abs/pii/S0925231225020235
- Knowledge distillation in SNN training — https://arxiv.org/pdf/2511.06902

**Vision → spikes / stereo**
- Spiking cooperative stereo network — https://www.nature.com/articles/srep40703
- StereoSpike (event depth) — https://arxiv.org/pdf/2109.13751.pdf
- SpikeStereoNet — https://arxiv.org/pdf/2505.19487
- Neuromorphic stereo survey — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6546825/

**Audio → spikes (cochlea)**
- Spiking-LEAF — https://arxiv.org/html/2309.09469v2
- Spiketrum (realtime neuromorphic cochlea) — https://arxiv.org/pdf/2309.05430
- Biologically plausible Auditory Encoding (BAE) — https://arxiv.org/pdf/1909.01302

**Unity ↔ external process**
- Unity-IPC — https://github.com/smtmRadu/Unity-IPC
- Python↔Unity shared memory — https://github.com/vincentpierre/PythonUnitySharedMemory

**Million-node visualization**
- Interactive LOD for large graphs (Zinsmaier et al., TVCG 2012) — https://graphics.uni-konstanz.de/publikationen/Zinsmaier2012InteractiveLevelDetail/Zinsmaier2012InteractiveLevelDetail.pdf
- CUBu GPU edge bundling — https://www.cs.rug.nl/svcg/Shapes/CUBu

---

*End v0.1. Argue with it.*
