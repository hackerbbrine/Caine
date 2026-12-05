# Unity integration guide — Caine Engine bridge (protocol v3)

How Unity talks to the engine. The engine is the brain; Unity is Caine's body,
world, and senses. They share a memory-mapped file — no sockets, no engine code
to rebuild.

## 1. Run the engine

```
cd engine
cargo run --release            # live brain + bridge, senses synthetic until Unity writes
cargo run --release -- --load brain.bin   # resume a trained/saved brain
```

The engine creates/maps `%TEMP%/caine_bridge.shm` (Windows) — i.e.
`std::env::temp_dir()/caine_bridge.shm`. Unity opens the **same** file with a
`MemoryMappedFile` and reads/writes the regions below. The engine is the owner;
Unity should tolerate the file not existing yet (engine not started) and retry.

## 2. Memory layout

All little-endian. Offsets in bytes.

```
0x00  header        (128 bytes)
0x80  control       (64 bytes)
0xC0  activity buffer 0   (neuron_count × 20 bytes)
      activity buffer 1   (neuron_count × 20 bytes)
      sensory region      (Unity → engine)
      motor region        (engine → Unity)
```

### Header (0x00)
| off | type | field |
|-----|------|-------|
| 0x00 | u32 | magic = 0x4341494E ("CAIN") |
| 0x04 | u32 | protocol_version = 3 |
| 0x08 | u32 | tick_counter (engine bumps each publish) |
| 0x0C | u32 | flags (bit0 = engine alive) |
| 0x10 | u32 | neuron_count |
| 0x14 | u32 | activity_stride_bytes = 20 |
| 0x18 | u32 | write_buffer_index (0/1 — the fresh activity buffer) |
| 0x20 | f32 | sim_time_ms |
| 0x24 | f32 | wall_dt_ms |
| 0x28 | u32 | sensory_region_offset |
| 0x2C | u32 | sense_vec_floats |
| 0x30 | u32 | audio_samples |
| 0x34 | u32 | eye_w |
| 0x38 | u32 | eye_h |
| 0x3C | u32 | motor_region_offset |

### Control (0x80) — Unity → engine
| off | type | field |
|-----|------|-------|
| 0x80 | u32 | command: 0 none, 1 pause, 2 resume, 3 reset |

Engine reads and clears the command each tick.

### Activity buffers (0xC0) — engine → Unity
Two buffers, newest-wins. Always read the one named by `write_buffer_index`.
Each record is 20 bytes:
```
f32 x, f32 y, f32 z     // neuron position (static)
f32 v                   // membrane potential (mV; ~-65 rest, spikes toward +30)
u32 spike               // 1 if it fired this tick, else 0
```
Use these to draw the neuron cloud (color/size by `v` or `spike`). See
`unity/Assets/Caine/Bridge/CaineVisualizer.cs` + `CainePoints.shader`.

### Sensory region — Unity → engine
Starts at `sensory_region_offset`. Unity writes Caine's senses here, then sets
the leading `valid` to 1; the engine consumes and clears it each tick. Sizes come
from the header (`sense_vec_floats`, `audio_samples`, `eye_w`, `eye_h`).
```
u32 valid                         // set 1 when a fresh frame is written
f32 sense_vec[sense_vec_floats]   // raycast distances / self-state; [0] used today
f32 audio[audio_samples]          // mono samples for the cochlea (see audio rate)
f32 eye_l[eye_w*eye_h]            // left eye, grayscale [0,1], row-major
f32 eye_r[eye_w*eye_h]            // right eye
```
If `valid` stays 0 the engine falls back to synthetic stimuli, so partial
integration still runs. Audio sample rate and window are engine config
(`audio_fs`, `audio_window`); feed `audio_samples` fresh samples per frame.

### Motor region — engine → Unity
Starts at `motor_region_offset`. The engine writes Caine's decided actions:
```
u32 motor_tick                    // bumped each publish (read-newest)
f32 activation[6]                 // 0..1 per control
u32 pressed[6]                    // 1 when activation >= threshold
```
Control order: **0 forward, 1 back, 2 left, 3 right, 4 up, 5 down**. No limbs —
move the character by these six push-buttons (a floating jaw with two eyes).

## 3. Unity side — what to build

1. **Reader** (exists, verify): `CaineBridge.cs` maps the file, validates magic,
   reads the fresh activity buffer. Extend it to also read the motor region.
2. **Sense writer**: each FixedUpdate, render the two eye cameras to small
   `eye_w×eye_h` grayscale textures, read pixels into `eye_l`/`eye_r`; cast rays
   for `sense_vec`; capture audio into `audio[]`; write them to the sensory
   region and set `valid = 1`.
3. **Motor driver**: read `activation`/`pressed`, apply the 6 controls to Caine's
   Rigidbody (forward/back = local Z, left/right = local X, up/down = local Y).
4. **Visualizer** (exists): instanced point cloud of the neurons, colored by `v`.

### Conventions
- Binocular: two cameras with a small horizontal offset (interocular distance)
  feed `eye_l`/`eye_r`; disparity is extracted in the engine's visual cortex later.
- Keep `eye_w`/`eye_h` small (e.g. 32×32) — they are per-pixel input neurons.
- Match the engine's neuron_count/eye sizes to the header values; never hardcode.

## 4. Training loop (when the body exists)
The engine already has reward-modulated learning (`teacher.rs`, R-STDP). To teach
Caine in-world, a Teacher (hand-coded lesson or the deep-RL policy) scores what he
did and feeds reward into the engine; the same three-factor rule proven in
`--reflextest` then shapes the real sense→motor pathways. Reward delivery over the
bridge is the next protocol addition (v4).
