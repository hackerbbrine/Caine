# Caine Engine

A custom, vendor-neutral, GPU spiking-neural-network engine for Caine — the brain
that drives the floating-jaw Ringmaster. Runs on the AMD RX 9070 XT via `wgpu`
(Vulkan/DX12), no CUDA. See [../docs/CAINE_ENGINE_DESIGN.md](../docs/CAINE_ENGINE_DESIGN.md)
and [../docs/CAINE_PHASE_0-1_SPEC.md](../docs/CAINE_PHASE_0-1_SPEC.md).

## Status
- **Phase 0 — skeleton + bridge: done & verified.** GPU init on the 9070 XT (Vulkan),
  config, fixed-rate tick loop, and a double-buffered shared-memory bridge to Unity
  (verified live with an independent reader).
- **Phase 1 — GPU brain core: in progress.** Izhikevich neurons, sparse 3D connectivity,
  current gather, background drive, STDP.

## Run

```bash
cd engine
cargo run -- --config ../configs/default.toml      # with Unity bridge
cargo run -- --headless                              # no bridge (benchmarking)
cargo run -- --config ../configs/default.toml --ticks 600   # bounded run
```

The bridge is a file-backed mmap at `%TEMP%/caine_bridge.shm`. Protocol v1 is defined in
`src/bridge.rs` (header + control + two activity buffers, newest-wins double buffering).

## Unity side
`unity/Assets/Caine/Bridge/` contains the C# client (`CaineBridge.cs`), a placeholder
instanced-points visualizer (`CaineVisualizer.cs`), and its shader (`CainePoints.shader`).
Written against the verified protocol but **not yet run in Unity** (Unity isn't installed in
the dev environment) — verify on first launch.

## Layout
```
engine/src/
  main.rs      tick loop, args, dummy activity (Phase 0)
  config.rs    TOML config (fully defaulted)
  gpu.rs       wgpu device (requests real adapter limits → ~2 GB buffers)
  bridge.rs    shared-memory protocol v1
  rng.rs       deterministic PRNG (seeded, reproducible)
  shaders/     WGSL compute (Phase 1)
```
