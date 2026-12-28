# Unity integration guide — Caine Engine bridge (protocol v5)

How Unity talks to the engine. The engine is the brain; Unity is Caine's body,
world, and senses. They share a memory-mapped file — no sockets, no engine code
to rebuild.

## 1. Run the engine

```
cd engine
cargo run --release -- --recall --save caine.bin   # raise Caine's visual brain (trials)
cargo run --release -- --mind --load caine.bin     # his mind, live behind the Unity body
cargo run --release -- --mind                      # ...or a newborn: learns to look in his body
cargo run --release            # the older 100k reservoir brain + bridge (synthetic senses)
```

Then start the Unity player (`unity/Build/Caine.exe`) or press Play in the
editor. In `--mind`, every 52 ms the newest pair of eye images goes into the
brain and one gaze decision comes back; the engine prints how well he is
tracking the ball every 5 s.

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
      interior region     (Unity → engine, v5)
```

### Header (0x00)
| off | type | field |
|-----|------|-------|
| 0x00 | u32 | magic = 0x4341494E ("CAIN") |
| 0x04 | u32 | protocol_version = 5 |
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
| 0x40 | u32 | interior_region_offset (v5; 0 = none) |

### Control (0x80) — Unity → engine
| off | type | field |
|-----|------|-------|
| 0x80 | u32 | command: 0 none, 1 pause, 2 resume, 3 reset |
| 0x84 | u32 | teacher_valid (v4): 1 = the fields below are current |
| 0x88 | f32 | tx: the target's offset from the centre of gaze, [-1,1] across the field of view, + = right |
| 0x8C | f32 | ty: same, + = up |
| 0x90 | f32 | visible: 1 = in view and not occluded |

Engine reads and clears the command each tick. The **teacher block** is the
tutor's privileged view of the world (Unity knows where the ball really is);
the engine uses it for dopamine (the world's verdict on each gaze move) and
for logging. It is never shown to the brain — Caine only gets his eyes.

### Activity buffers (0xC0) — engine → Unity
Two buffers, newest-wins. Always read the one named by `write_buffer_index`.
Each record is 20 bytes:
```
f32 x, f32 y, f32 z     // neuron position (static)
f32 v                   // membrane potential (mV; ~-65 rest, spikes toward +30)
u32 spike               // 1 if it fired this tick, else 0
```
In `--mind` the positions lay the circuit out by region (two retinas at the
front, the ring of direction detectors, the memory map ring with the fixation
cells at its centre, then the four gaze groups).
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
f32 eye_l[eye_w*eye_h]            // left eye, grayscale [0,1], row-major, TOP row first
f32 eye_r[eye_w*eye_h]            // right eye
```
If `valid` stays 0 the engine falls back to synthetic stimuli, so partial
integration still runs. Audio sample rate and window are engine config
(`audio_fs`, `audio_window`); feed `audio_samples` fresh samples per frame.

### Interior region — Unity → engine (v5)
Starts at `interior_region_offset`, appended after the motor region (every v4
offset is unchanged). Interoception: how Caine's body is. Unity
(`CaineInterior`) rewrites it every frame and sets `valid` last; the engine
reads it with `Bridge::read_interior()` and does not clear it.
```
+0  u32 valid            // 1 = the fields below are current
+4  f32 energy           // 0..1: decays with time, rises when he eats
+8  f32 pain             // 0..1: jumps on a hurt, fades (tau ~1 s)
+12 u32 last_eat_tick    // tick_counter when he last ate; 0 = never
+16 u32 eat_count        // bumped once per meal (a change = he just ate)
+20 u32 startle_count    // bumped once per pain/startle event
+24 f32 hazard           // 0..1: hazard exposure right now (near or facing)
+28 u32 reserved
```
Unity writes it only when the engine says protocol >= 5 and the offset fits
the file, so a v5 Unity runs against a v4 engine and vice versa.

### Motor region — engine → Unity
Starts at `motor_region_offset`. The engine writes Caine's decided actions:
```
u32 motor_tick                    // bumped each publish (read-newest)
f32 activation[6]                 // 0..1 per control
u32 pressed[6]                    // 1 when activation >= threshold
f32 gaze[4]                       // v4: 1 = turn one step: left, right, up, down
u32 gaze_tick                     // v4: bumped once per gaze decision
u32 fixating                      // v4 mind block: fixation cells firing
i32 memory_dir                    //   -1 = nothing held; else 0 = right, counter-clockwise
u32 memory_dirs                   //   directions in the memory map (12)
f32 dopamine                      //   the last dopamine, signed
```
Control order: **0 forward, 1 back, 2 left, 3 right, 4 up, 5 down**. No limbs —
move the character by these six push-buttons (a floating jaw with two eyes).
**Gaze** is separate from flight: each new `gaze_tick` turns the head one step
(0.18 of the half field of view per step — the step the brain learned with).

## 3. Unity side — what to build

All of this exists (`unity/Assets/Caine/Bridge/`); the scene is generated by
`Caine/Build Scene` (`CaineSceneBuilder.cs`):

1. **CaineBridge** — maps the file, validates magic, reads activity / motor /
   gaze, writes senses and the teacher block.
2. **CaineSenseWriter** — renders the two eye cameras 4× supersampled,
   box-averages down to `eye_w×eye_h` grayscale, sends **top row first**
   (Unity textures start at the bottom — sending them as-is flips the world
   upside down), plus a raycast fan for `sense_vec`.
3. **CaineGaze** — turns the head one step per gaze decision; measures the
   ball's offset in the left eye's view and writes the teacher block.
4. **CaineMotor** — the six flight controls → forces on the Rigidbody.
5. **CaineTarget** — the ball: drifts, jumps every 2–5 s, blinks out for
   0.3–1 s every 1–3 s.
6. **CainePlayer** — you, walking in: WASD + mouse (right-click captures the
   mouse), Space/Ctrl up/down, Shift runs. **CaineGrabber**, on the same
   camera, gives you hands: **E** (or **F**) picks up and sets down the ball
   and the props (crates, drum, pedestal) you are looking at within ~3 m, and
   the **left mouse** throws what you hold.
7. **CaineVisualizer** — instanced point cloud of the neurons, colored by `v`.
8. **CaineMindPanel** — the mind dashboard, read from his neurons (the mind
   block), never animated: fixation on/off, the direction his memory holds
   (also drawn as a gold line from his head — "where he thinks it is"), his
   last gaze move and dopamine. `CaineStatus` logs the same to Player.log.
9. **CaineExpression** — his face, driven only by the mind block and activity
   (never a canned animation): the jaw opens with recent positive dopamine,
   the eyes squint and tilt with negative dopamine, a slow blink follows overall
   spiking, and with no engine the face is neutral and still.
10. **The arena (B4)**:
   - **CaineInterior** — his body: energy (decays ~1/240 per s, +0.25 per
     meal), pain and startle events; writes the interior block; HUD under
     the mind panel and a `[Caine] body:` line in Player.log every 5 s.
   - **CaineFood / CaineFoodSpawner** — six small glowing candies that bob
     around him (2–7 units out, clear of hazards) and grow back 8–15 s after
     being eaten.
   - **CaineEating** — he eats the food held in the centre of his view (the
     mean of both eyes, radius 0.25 of the half field), within 4 units and
     unoccluded, for ~1 s; a slip of gaze leaks the hold back rather than
     resetting it. The food shrinks and brightens as he eats; the jaw chomps.
   - **CaineHazard** — a crackling electric column at (-5, 0, 3). Exposure is
     the larger of nearness (1 inside, 0 at 2.5 units out) and facing it
     (within 9 units and 20°, weighted 0.5). It drains energy, holds an ache
     and throws zaps (sudden pain + startle).

Gotcha: every component must call `Poll()` (or `ReadFrame`) before checking
`EngineAlive` — it is only read from the header. (Before v4, the sense writer
and motor checked it un-polled, reopened the bridge every frame, and never
actually sent senses.)

### Conventions
- Binocular: two cameras with a small horizontal offset (interocular distance)
  feed `eye_l`/`eye_r`. They **verge** (toe in ~5°) on a point 3.9 units ahead,
  so the ball at 6 units has the small uncrossed disparity the visual brain was
  raised with. Depth from disparity is a later milestone.
- For now the eyes see only the `CaineSees` layer (the ball) on black: his
  visual brain was raised on one bright target; picking a target out of a
  cluttered scene is the salience milestone. So food and the hazard are
  **off** the eye layer by default: he feels and eats, but can't yet see
  them. Toggle with **Caine → Arena: Food/Hazard Visible To Caine**, or pass
  `-caineFoodSeen` / `-caineHazardSeen` to a batch build, then rebuild the scene.
- Keep `eye_w`/`eye_h` small — they are per-pixel input neurons (`--mind`
  publishes 13×9, the retina its brain was raised with).
- Match the engine's neuron_count/eye sizes to the header values; never hardcode.

## 4. Learning in the body
When Unity writes the teacher block, `--mind` learns online exactly as `--life`
does in the engine's practice world: each cycle the synapses that drove the
move Caine actually made become eligible, and the world's verdict on that move
(did the ball get closer to the centre of gaze?) arrives as dopamine; 20% of
moves explore. `--mind --save caine.bin --ticks N` keeps what he learned.
