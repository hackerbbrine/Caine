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
| Full sensorimotor loop learns a reflex (see a side → move that way) | `main.rs` reflextest | `--reflextest` |
| Persistence: save/resume the whole brain bit-for-bit | `snapshot.rs`, `brain.rs` | `--snaptest` |
| Unity bridge: double-buffered shared memory, protocol v3 (activity out, senses in, motor out) | `bridge.rs`, `unity/.../CaineBridge.cs` | protocol-matched (Unity not yet run); spec in `UNITY_INTEGRATION.md` |
| Parallel connectivity builder (deterministic, per-pre seeded) | `brain.rs` | `--bench` build times |
| CPU unit tests for the non-GPU logic | `#[cfg(test)]` in rng/sensory/motor/teacher/snapshot | `cargo test` (13 passing) |

Live loop runs the full pipeline (senses → brain → motor, streamed to the bridge)
at ~58–60 Hz on 100k neurons. `engine --help` lists every mode and option.

## Performance (9070 XT, dt=1 ms, `--bench`)

| neurons | synapses | bio-ms / wall-s | ×realtime | build |
|--------:|---------:|----------------:|----------:|------:|
| 100k | 7.9M | 1624 | 1.62× | 0.25 s |
| 200k | 15.8M | 807 | 0.81× | 0.49 s |
| 400k | 31.7M | 408 | 0.41× | 1.0 s |
| 800k | 63.3M | 187 | 0.19× | 2.1 s |

Realtime crossover ≈150k neurons. The per-step cost is the O(E) synaptic gather;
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

## Not done yet (needs Unity)

- Character rig (Ringmaster jaw + mismatched eyes), 3D world, controller that
  writes real sight/sound into the sensory region and reads the 6 motor controls.
- Live, continuous learning driven by a real task/Teacher (the test harness proves
  the mechanism; the live loop currently runs with plasticity off by default).
- The pre-trained deep-RL Teacher policy (plugs into the `Teacher` trait).
- 1M-neuron realtime: needs spike-bitmask / spike-driven scatter + a faster
  connectivity builder.

## Run it

```
cd engine
cargo test --release                        # 13 CPU unit tests (no GPU)
cargo run --release -- --help
cargo run --release -- --reflextest         # full-stack learning demo
cargo run --release -- --bench              # realtime envelope
cargo run --release -- --ticks 300 --save brain.bin
cargo run --release -- --load brain.bin     # resume
```

See `UNITY_INTEGRATION.md` for the bridge protocol and the Unity body build.
