//! Shared-memory bridge to Unity (file-backed mmap, double-buffered activity).
//!
//! Layout (little-endian):
//!   0x00 u32 magic = "CAIN"      0x14 u32 activity_stride_bytes
//!   0x04 u32 protocol_version    0x18 u32 write_buffer_index (fresh buffer: 0/1)
//!   0x08 u32 tick_counter        0x1C u32 heartbeat (0 = not kept; else
//!                                         bumped every loop, even paused —
//!                                         a frozen one means the engine was
//!                                         killed with the alive flag still set)
//!   0x0C u32 flags               0x20 f32 sim_time_ms
//!   0x10 u32 neuron_count        0x24 f32 wall_dt_ms
//!   0x28 u32 sensory_region_offset  0x2C u32 sense_vec_floats
//!   0x30 u32 audio_samples          0x34 u32 eye_w   0x38 u32 eye_h
//!   0x3C u32 motor_region_offset
//!   0x40 u32 interior_region_offset (protocol v5; 0 = none)
//!   0x80 u32 command (Unity→engine)
//!   0x84 teacher block (Unity→engine, protocol v4): where the target really
//!        is, for the tutor and for logging — never shown to the brain:
//!        0x84 u32 teacher_valid (Unity sets 1 after each write and 0 when it
//!                                stops; the engine reads & clears it, so a
//!                                reading is never used twice)
//!        0x88 f32 tx  0x8C f32 ty  (target offset from the centre of gaze,
//!                                   [-1,1] across the eye's field of view;
//!                                   +x right, +y up)
//!        0x90 f32 visible (1 = in view and unoccluded)
//!   0x94 u32 sense_seq (Unity→engine): Unity makes it odd before writing the
//!        sensory region and even again after; the engine drops a frame whose
//!        sense_seq was odd or changed while it read (a torn frame). Writers
//!        that never touch it (0) are read as before.
//!   activity buffer 0, then activity buffer 1 (neuron_count records each)
//!   sensory region (Unity→engine, protocol v2):
//!     +0  u32 valid (Unity sets 1 when fresh; engine reads & clears)
//!     +4  f32 sense_vec[sense_vec_floats]
//!     ..  f32 audio[audio_samples]
//!     ..  f32 eye_l[eye_w*eye_h]   f32 eye_r[eye_w*eye_h]
//!   motor region (engine→Unity, protocol v3):
//!     +0  u32 motor_tick (engine bumps each publish)
//!     +4  f32 activation[6]   (0..1 per control: fwd,back,left,right,up,down)
//!     +28 u32 pressed[6]      (1 when activation >= threshold)
//!     +52 f32 gaze[4]         (protocol v4: 1 = make this gaze step now;
//!                              left, right, up, down — eye/head turns, not flight)
//!     +68 u32 gaze_tick       (bumped once per gaze decision; Unity applies
//!                              one step per new tick)
//!     +72 mind block (v4): what the brain is doing, read from its neurons —
//!         for a dashboard, never animation:
//!         +72 u32 fixating     (fixation cells firing: the target is foveated)
//!         +76 i32 memory_dir   (-1 = nothing held; else the direction the
//!                               memory map holds, 0 = right, counter-clockwise)
//!         +80 u32 memory_dirs  (how many directions the map has)
//!         +84 f32 dopamine     (the last dopamine, signed)
//!   interior region (Unity→engine, protocol v5), appended after the motor
//!   region at interior_region_offset — interoception, how his body is:
//!     +0  u32 valid          (1 = the fields below are current; stays set)
//!     +4  f32 energy         (0..1: decays with time, rises when he eats)
//!     +8  f32 pain           (0..1: jumps on a hurt, fades over ~1 s)
//!     +12 u32 last_eat_tick  (bridge tick_counter when he last ate; 0 = never)
//!     +16 u32 eat_count      (bumped once per meal)
//!     +20 u32 startle_count  (bumped once per pain/startle event)
//!     +24 f32 hazard         (0..1: how close/exposed to a hazard right now)
//!     +28 u32 reserved
//!
//! Sync is flag-based (newest-wins): engine writes the non-fresh buffer, then
//! atomically flips write_buffer_index and bumps tick_counter. Unity always
//! reads the buffer named by write_buffer_index. No OS semaphores needed.
//! Senses flow the other way: Unity writes the sensory region and sets valid=1;
//! the engine consumes it each tick, falling back to synthetic stimuli if none.

use crate::motor::N_CONTROLS;
use crate::sensory::RawSenses;
use memmap2::MmapMut;
use std::fs::OpenOptions;

pub const MAGIC: u32 = 0x4341_494E; // "CAIN"
pub const PROTO: u32 = 5;

const HEADER_SIZE: usize = 128; // 0x80
const CONTROL_SIZE: usize = 64;
pub const REC_SIZE: usize = 20; // pos(12) + v(4) + spike(4)

// header offsets
const O_MAGIC: usize = 0x00;
const O_PROTO: usize = 0x04;
const O_TICK: usize = 0x08;
const O_FLAGS: usize = 0x0C;
const O_NCOUNT: usize = 0x10;
const O_STRIDE: usize = 0x14;
const O_WBUF: usize = 0x18;
const O_HEARTBEAT: usize = 0x1C;
const O_SIMT: usize = 0x20;
const O_WDT: usize = 0x24;
const O_SENS_OFF: usize = 0x28;
const O_SENS_VEC: usize = 0x2C;
const O_SENS_AUD: usize = 0x30;
const O_SENS_EW: usize = 0x34;
const O_SENS_EH: usize = 0x38;
const O_MOTOR_OFF: usize = 0x3C;
const O_COMMAND: usize = 0x80;
const O_TEACH_VALID: usize = 0x84;
const O_TEACH_TX: usize = 0x88;
const O_TEACH_TY: usize = 0x8C;
const O_TEACH_VIS: usize = 0x90;
const O_SENSE_SEQ: usize = 0x94;
const O_INTERIOR_OFF: usize = 0x40; // protocol v5
/// Interior (interoception) region byte size, protocol v5.
pub const INTERIOR_BYTES: usize = 32;

/// Motor region byte size: tick(u32) + activation[6](f32) + pressed[6](u32)
/// + gaze[4](f32) + gaze_tick(u32).
const MOTOR_BYTES: usize = 4 + 4 * N_CONTROLS + 4 * N_CONTROLS + 4 * GAZE + 4 + MIND_BYTES;
const MIND_BYTES: usize = 16;
const O_MIND: usize = O_GAZE + 4 * GAZE + 4; // within the motor region
const O_GAZE: usize = 4 + 8 * N_CONTROLS; // within the motor region
pub const GAZE: usize = 4;

/// The tutor's view of the world, written by Unity (protocol v4).
#[derive(Clone, Copy, Debug)]
pub struct Teacher {
    pub tx: f32,
    pub ty: f32,
    pub visible: bool,
}

pub const FLAG_ENGINE_ALIVE: u32 = 1 << 0;

// commands (Unity → engine)
pub const CMD_NONE: u32 = 0;
pub const CMD_PAUSE: u32 = 1;
pub const CMD_RESUME: u32 = 2;
pub const CMD_RESET: u32 = 3;
/// Stop cleanly (`--mind` saves the brain first). Sent by run_caine.ps1 when
/// the player closes; modes that do not handle it ignore it.
pub const CMD_QUIT: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ActivityRecord {
    pub pos: [f32; 3],
    pub v: f32,
    pub spike: u32,
}

/// Sizes of the Unity→engine sensory region (floats per field).
#[derive(Clone, Copy)]
pub struct SensorySizes {
    pub sense_vec: usize, // population-coded scalars (we use [0] for now)
    pub audio: usize,     // audio samples per window
    pub eye_w: usize,
    pub eye_h: usize,
}
impl SensorySizes {
    fn eye(&self) -> usize {
        self.eye_w * self.eye_h
    }
    /// bytes: valid(u32) + sense_vec + audio + eye_l + eye_r
    fn bytes(&self) -> usize {
        4 + 4 * (self.sense_vec + self.audio + 2 * self.eye())
    }
}

pub struct Bridge {
    mmap: MmapMut,
    neuron_count: u32,
    act_off: [usize; 2],
    act_bytes: usize,
    next_buf: usize, // which buffer the engine writes next
    sens_off: usize, // byte offset of the sensory region
    sens: SensorySizes,
    motor_off: usize, // byte offset of the motor region
    motor_tick: u32,
}

impl Bridge {
    /// Create the bridge at the path Unity opens (%TEMP%/caine_bridge.shm).
    pub fn create(neuron_count: u32, sens: SensorySizes) -> std::io::Result<Bridge> {
        Self::create_at(&std::env::temp_dir().join("caine_bridge.shm"), neuron_count, sens)
    }

    /// Create the bridge in the file at `path` (tests use their own files, so
    /// they never touch a live bridge).
    pub fn create_at(path: &std::path::Path, neuron_count: u32, sens: SensorySizes) -> std::io::Result<Bridge> {
        let n = neuron_count as usize;
        let act_bytes = n * REC_SIZE;
        let sens_off = HEADER_SIZE + CONTROL_SIZE + 2 * act_bytes;
        let motor_off = sens_off + sens.bytes();
        let interior_off = motor_off + MOTOR_BYTES; // v5: appended last
        let total = interior_off + INTERIOR_BYTES;

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.set_len(total as u64)?;
        let mmap = unsafe { MmapMut::map_mut(&file)? };

        let act0 = HEADER_SIZE + CONTROL_SIZE;
        let act1 = act0 + act_bytes;

        let mut b = Bridge {
            mmap,
            neuron_count,
            act_off: [act0, act1],
            act_bytes,
            next_buf: 0,
            sens_off,
            sens,
            motor_off,
            motor_tick: 0,
        };

        b.put_u32(O_MAGIC, MAGIC);
        b.put_u32(O_PROTO, PROTO);
        b.put_u32(O_TICK, 0);
        b.put_u32(O_FLAGS, FLAG_ENGINE_ALIVE);
        b.put_u32(O_NCOUNT, neuron_count);
        b.put_u32(O_STRIDE, REC_SIZE as u32);
        b.put_u32(O_WBUF, 0);
        b.put_u32(O_HEARTBEAT, 0);
        b.put_u32(O_SENSE_SEQ, 0);
        b.put_u32(O_SENS_OFF, sens_off as u32);
        b.put_u32(O_SENS_VEC, sens.sense_vec as u32);
        b.put_u32(O_SENS_AUD, sens.audio as u32);
        b.put_u32(O_SENS_EW, sens.eye_w as u32);
        b.put_u32(O_SENS_EH, sens.eye_h as u32);
        b.put_u32(O_MOTOR_OFF, motor_off as u32);
        b.put_u32(O_COMMAND, CMD_NONE);
        b.put_u32(O_TEACH_VALID, 0);
        b.put_u32(O_INTERIOR_OFF, interior_off as u32);
        b.put_u32(interior_off, 0); // interior not yet valid
        b.put_u32(sens_off, 0); // senses not yet valid
        b.put_u32(motor_off, 0); // motor_tick = 0
        b.put_u32(motor_off + O_GAZE + 4 * GAZE, 0); // gaze_tick = 0
        b.mmap.flush().ok();

        println!(
            "bridge      : {} ({} MB, {} neurons)",
            path.display(),
            total / (1024 * 1024),
            neuron_count
        );
        Ok(b)
    }

    #[inline]
    fn put_u32(&mut self, off: usize, v: u32) {
        self.mmap[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn put_f32(&mut self, off: usize, v: f32) {
        self.mmap[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn get_u32(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.mmap[off..off + 4].try_into().unwrap())
    }
    #[inline]
    fn get_f32(&self, off: usize) -> f32 {
        f32::from_le_bytes(self.mmap[off..off + 4].try_into().unwrap())
    }
    #[inline]
    fn get_f32_vec(&self, off: usize, n: usize) -> Vec<f32> {
        (0..n).map(|i| self.get_f32(off + 4 * i)).collect()
    }

    /// Consume senses written by Unity, if any (clears the valid flag).
    /// Returns None when no fresh senses are present — caller uses synthetic input.
    /// A frame Unity overwrote while it was being read (sense_seq odd or
    /// changed) is skipped — retried a few times, then left for next cycle.
    pub fn read_senses(&mut self) -> Option<RawSenses> {
        use std::sync::atomic::{fence, Ordering};
        let base = self.sens_off;
        for _ in 0..4 {
            if self.get_u32(base) != 1 {
                return None;
            }
            let seq = self.get_u32(O_SENSE_SEQ);
            if seq & 1 == 1 {
                std::thread::yield_now(); // Unity is mid-write
                continue;
            }
            fence(Ordering::SeqCst);
            let s = self.sens;
            let mut off = base + 4;
            let sense_value = if s.sense_vec > 0 { self.get_f32(off) } else { 0.0 };
            off += 4 * s.sense_vec;
            let audio = self.get_f32_vec(off, s.audio);
            off += 4 * s.audio;
            let eye_l = self.get_f32_vec(off, s.eye());
            off += 4 * s.eye();
            let eye_r = self.get_f32_vec(off, s.eye());
            fence(Ordering::SeqCst);
            if self.get_u32(O_SENSE_SEQ) != seq {
                continue; // torn: Unity started the next frame while we read
            }
            self.put_u32(base, 0); // consumed
            return Some(RawSenses { sense_value, audio, eye_l, eye_r });
        }
        None
    }

    /// Bump the heartbeat: call every loop iteration (also while paused), so
    /// Unity can tell a live engine from one killed with the alive flag set.
    pub fn heartbeat(&mut self) {
        let hb = self.get_u32(O_HEARTBEAT).wrapping_add(1).max(1); // 0 = not kept
        self.put_u32(O_HEARTBEAT, hb);
    }

    /// Read (and clear) a pending command from Unity.
    pub fn take_command(&mut self) -> u32 {
        let c = self.get_u32(O_COMMAND);
        if c != CMD_NONE {
            self.put_u32(O_COMMAND, CMD_NONE);
        }
        c
    }

    /// Publish a frame: write into the non-displayed buffer, then flip.
    pub fn publish(&mut self, records: &[ActivityRecord], sim_time_ms: f32, wall_dt_ms: f32) {
        debug_assert_eq!(records.len(), self.neuron_count as usize);
        let idx = self.next_buf;
        let off = self.act_off[idx];
        let bytes: &[u8] = bytemuck::cast_slice(records);
        self.mmap[off..off + self.act_bytes].copy_from_slice(&bytes[..self.act_bytes]);

        self.put_f32(O_SIMT, sim_time_ms);
        self.put_f32(O_WDT, wall_dt_ms);
        self.put_u32(O_WBUF, idx as u32); // mark this buffer fresh
        let tick = self.get_u32(O_TICK).wrapping_add(1);
        self.put_u32(O_TICK, tick);

        self.next_buf = 1 - idx;
    }

    /// Publish the decoded motor state (engine → Unity).
    pub fn publish_motor(&mut self, activation: &[f32; N_CONTROLS], pressed: &[bool; N_CONTROLS]) {
        let base = self.motor_off;
        for i in 0..N_CONTROLS {
            self.put_f32(base + 4 + 4 * i, activation[i]);
            self.put_u32(base + 4 + 4 * N_CONTROLS + 4 * i, pressed[i] as u32);
        }
        self.motor_tick = self.motor_tick.wrapping_add(1);
        self.put_u32(base, self.motor_tick); // publish last: marks frame complete
    }

    /// Publish one gaze decision (left, right, up, down; 1 = step that way).
    pub fn publish_gaze(&mut self, gaze: &[f32; GAZE]) {
        let base = self.motor_off + O_GAZE;
        for (i, g) in gaze.iter().enumerate() {
            self.put_f32(base + 4 * i, *g);
        }
        let tick = self.get_u32(base + 4 * GAZE).wrapping_add(1);
        self.put_u32(base + 4 * GAZE, tick); // last: marks the decision complete
    }

    /// Publish what the brain is doing (the dashboard block).
    pub fn publish_mind(&mut self, fixating: bool, memory_dir: Option<usize>, memory_dirs: usize, dopamine: f32) {
        let base = self.motor_off + O_MIND;
        self.put_u32(base, fixating as u32);
        self.put_u32(base + 4, memory_dir.map(|d| d as i32).unwrap_or(-1) as u32);
        self.put_u32(base + 8, memory_dirs as u32);
        self.put_f32(base + 12, dopamine);
    }

    /// Consume the tutor's view of the target, if Unity wrote one since the
    /// last read (clears the valid flag, like `read_senses`). A reading left
    /// behind by a Unity that has stopped is therefore never reused.
    pub fn read_teacher(&mut self) -> Option<Teacher> {
        if self.get_u32(O_TEACH_VALID) != 1 {
            return None;
        }
        let t = Teacher {
            tx: self.get_f32(O_TEACH_TX),
            ty: self.get_f32(O_TEACH_TY),
            visible: self.get_f32(O_TEACH_VIS) > 0.5,
        };
        self.put_u32(O_TEACH_VALID, 0); // consumed
        Some(t)
    }

    /// How Caine's body is (protocol v5 interior block), if Unity writes it.
    pub fn read_interior(&self) -> Option<Interior> {
        let off = self.get_u32(O_INTERIOR_OFF) as usize;
        if off == 0 || off + INTERIOR_BYTES > self.mmap.len() {
            return None;
        }
        Interior::decode(&self.mmap[off..off + INTERIOR_BYTES])
    }
}

/// Interoception, written by Unity (protocol v5): how Caine's body is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interior {
    pub energy: f32,
    pub pain: f32,
    /// Bridge tick_counter when he last ate (0 = never).
    pub last_eat_tick: u32,
    /// Bumped once per meal: a change means he just ate.
    pub eat_count: u32,
    /// Bumped once per pain/startle event.
    pub startle_count: u32,
    pub hazard: f32,
}

impl Interior {
    /// Decode an interior block (`INTERIOR_BYTES` long); None unless valid.
    pub fn decode(b: &[u8]) -> Option<Interior> {
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        if b.len() < INTERIOR_BYTES || u(0) != 1 {
            return None;
        }
        Some(Interior {
            energy: f(4),
            pain: f(8),
            last_eat_tick: u(12),
            eat_count: u(16),
            startle_count: u(20),
            hazard: f(24),
        })
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        // clear alive flag on clean exit
        self.put_u32(O_FLAGS, 0);
        self.mmap.flush().ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A bridge in its own temp file, never the live %TEMP%/caine_bridge.shm.
    /// The file is removed when the guard goes (after the bridge is dropped).
    struct TempBridge {
        b: Option<Bridge>,
        path: PathBuf,
    }
    impl TempBridge {
        fn new(name: &str, n: u32, sens: SensorySizes) -> Self {
            let path = std::env::temp_dir().join(format!("caine_bridge_test_{}_{name}.shm", std::process::id()));
            assert_ne!(path.file_name().unwrap(), "caine_bridge.shm");
            let b = Bridge::create_at(&path, n, sens).unwrap();
            TempBridge { b: Some(b), path }
        }
        fn b(&mut self) -> &mut Bridge {
            self.b.as_mut().unwrap()
        }
        /// Drop the bridge and read the file's bytes as Unity would see them.
        fn close_and_read(&mut self) -> Vec<u8> {
            self.b = None;
            std::fs::read(&self.path).unwrap()
        }
    }
    impl Drop for TempBridge {
        fn drop(&mut self) {
            self.b = None;
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn small() -> SensorySizes {
        SensorySizes { sense_vec: 2, audio: 3, eye_w: 4, eye_h: 2 }
    }
    fn u32_at(bytes: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    }

    #[test]
    fn bridge_protocol_offsets_match_the_unity_client() {
        // Fixed by protocol v4 (v5 only appends) and mirrored in CaineBridge.cs.
        assert_eq!(std::mem::size_of::<ActivityRecord>(), REC_SIZE);
        assert_eq!(O_COMMAND, HEADER_SIZE);
        assert_eq!(O_HEARTBEAT, 0x1C);
        assert_eq!((O_TEACH_VALID, O_TEACH_TX, O_TEACH_TY, O_TEACH_VIS), (0x84, 0x88, 0x8C, 0x90));
        assert_eq!(O_SENSE_SEQ, 0x94);
        assert!(O_SENSE_SEQ + 4 <= HEADER_SIZE + CONTROL_SIZE, "control block overflows");
        assert_eq!(O_GAZE, 52, "gaze[4] after tick + activation[6] + pressed[6]");
        assert_eq!(O_GAZE + 4 * GAZE, 68, "gaze_tick");
        assert_eq!(O_MIND, 72);
        assert_eq!(MOTOR_BYTES, 88);

        let n = 5u32;
        let s = small();
        let mut t = TempBridge::new("offsets", n, s);
        let (sens_off, motor_off) = (t.b().sens_off, t.b().motor_off);
        assert_eq!(sens_off, HEADER_SIZE + CONTROL_SIZE + 2 * n as usize * REC_SIZE);
        assert_eq!(motor_off, sens_off + 4 + 4 * (2 + 3 + 2 * 8));
        t.b().publish_gaze(&[0.0, 1.0, 0.0, 1.0]);
        t.b().publish_mind(true, None, 12, -0.2);
        let alive_before = t.b().get_u32(O_FLAGS);
        let f = t.close_and_read();
        assert_eq!(f.len(), motor_off + MOTOR_BYTES + INTERIOR_BYTES, "v5: interior region last");
        assert_eq!(u32_at(&f, O_MAGIC), MAGIC);
        assert_eq!(u32_at(&f, O_PROTO), PROTO);
        assert_eq!(u32_at(&f, O_NCOUNT), n);
        assert_eq!(u32_at(&f, O_STRIDE), REC_SIZE as u32);
        assert_eq!(u32_at(&f, O_SENS_OFF) as usize, sens_off);
        assert_eq!(u32_at(&f, O_MOTOR_OFF) as usize, motor_off);
        assert_eq!((u32_at(&f, O_SENS_EW), u32_at(&f, O_SENS_EH)), (4, 2));
        // gaze: left, right, up, down at motor+52.., tick at +68
        assert_eq!(f32::from_bits(u32_at(&f, motor_off + 56)), 1.0, "right");
        assert_eq!(f32::from_bits(u32_at(&f, motor_off + 64)), 1.0, "down");
        assert_eq!(u32_at(&f, motor_off + 68), 1, "gaze_tick");
        // mind block at +72: fixating, memory_dir (-1 = none), dirs, dopamine
        assert_eq!(u32_at(&f, motor_off + 72), 1);
        assert_eq!(u32_at(&f, motor_off + 76) as i32, -1);
        assert_eq!(u32_at(&f, motor_off + 80), 12);
        assert_eq!(f32::from_bits(u32_at(&f, motor_off + 84)), -0.2);
        // alive while running, cleared on a clean exit
        assert_eq!(alive_before & FLAG_ENGINE_ALIVE, FLAG_ENGINE_ALIVE);
        assert_eq!(u32_at(&f, O_FLAGS) & FLAG_ENGINE_ALIVE, 0);
    }

    #[test]
    fn bridge_tutor_reading_is_consumed_once() {
        let mut t = TempBridge::new("teacher", 1, small());
        let b = t.b();
        assert!(b.read_teacher().is_none(), "nothing written yet");
        b.put_f32(O_TEACH_TX, 0.5);
        b.put_f32(O_TEACH_TY, -0.25);
        b.put_f32(O_TEACH_VIS, 1.0);
        b.put_u32(O_TEACH_VALID, 1);
        let r = b.read_teacher().expect("fresh reading");
        assert_eq!((r.tx, r.ty, r.visible), (0.5, -0.25, true));
        assert_eq!(b.get_u32(O_TEACH_VALID), 0, "cleared");
        assert!(b.read_teacher().is_none(), "a stale reading is never reused");
    }

    #[test]
    fn bridge_heartbeat_counts_and_never_reads_zero() {
        let mut t = TempBridge::new("heartbeat", 1, small());
        let b = t.b();
        assert_eq!(b.get_u32(O_HEARTBEAT), 0, "0 = not kept, until the first beat");
        b.heartbeat();
        b.heartbeat();
        assert_eq!(b.get_u32(O_HEARTBEAT), 2);
        b.put_u32(O_HEARTBEAT, u32::MAX);
        b.heartbeat();
        assert_eq!(b.get_u32(O_HEARTBEAT), 1, "wraps past 0");
    }

    #[test]
    fn bridge_sense_counter_skips_half_written_frames() {
        let mut t = TempBridge::new("seq", 1, small());
        let b = t.b();
        let base = b.sens_off;
        let eye_l = base + 4 + 4 * (2 + 3);
        // a writer that never touches the counter (older Unity builds): read
        b.put_f32(eye_l, 0.25);
        b.put_u32(base, 1);
        assert_eq!(b.read_senses().expect("counter 0").eye_l[0], 0.25);
        assert_eq!(b.get_u32(base), 0, "consumed");
        // odd: Unity is mid-write, so the frame is left for the next cycle
        b.put_u32(O_SENSE_SEQ, 7);
        b.put_u32(base, 1);
        assert!(b.read_senses().is_none());
        assert_eq!(b.get_u32(base), 1, "not consumed");
        b.put_u32(O_SENSE_SEQ, 8);
        assert!(b.read_senses().is_some(), "complete once even again");
    }

    /// A writer on another mapping of the file rewrites big frames as fast as
    /// it can, each frame one value throughout; every frame the reader
    /// accepts must be whole (no mix of two frames).
    #[test]
    fn bridge_sense_counter_rejects_torn_frames_under_a_racing_writer() {
        let sens = SensorySizes { sense_vec: 1, audio: 0, eye_w: 64, eye_h: 64 };
        let mut t = TempBridge::new("race", 1, sens);
        let base = t.b().sens_off;
        let floats = 1 + 2 * sens.eye();
        let file = OpenOptions::new().read(true).write(true).open(&t.path).unwrap();
        let mut w = unsafe { MmapMut::map_mut(&file).unwrap() };
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_w = stop.clone();
        let writer = std::thread::spawn(move || {
            use std::sync::atomic::fence;
            let put = |m: &mut MmapMut, off: usize, v: u32| m[off..off + 4].copy_from_slice(&v.to_le_bytes());
            let mut frame = 1u32;
            while !stop_w.load(Ordering::Relaxed) {
                let seq = u32::from_le_bytes(w[O_SENSE_SEQ..O_SENSE_SEQ + 4].try_into().unwrap()) & !1;
                put(&mut w, O_SENSE_SEQ, seq + 1);
                fence(Ordering::SeqCst);
                let v = (frame as f32).to_bits();
                for i in 0..floats {
                    put(&mut w, base + 4 + 4 * i, v);
                }
                fence(Ordering::SeqCst);
                put(&mut w, O_SENSE_SEQ, seq + 2);
                put(&mut w, base, 1);
                frame += 1;
                // uneven gaps: some reads land between frames, some overlap one
                for _ in 0..(frame % 64) * 40 {
                    std::hint::spin_loop();
                }
            }
            drop(w);
        });
        let (mut accepted, start) = (0u32, std::time::Instant::now());
        while accepted < 500 && start.elapsed() < std::time::Duration::from_secs(5) {
            if let Some(s) = t.b().read_senses() {
                let v = s.sense_value;
                assert!(
                    s.eye_l.iter().chain(s.eye_r.iter()).all(|&x| x == v),
                    "torn frame accepted: sense {v}, eyes {}..{}",
                    s.eye_l[0],
                    s.eye_r[s.eye_r.len() - 1]
                );
                accepted += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
        drop(file);
        assert!(accepted > 0, "the reader never got a whole frame");
    }
}

#[cfg(test)]
mod interior_tests {
    use super::*;

    #[test]
    fn v4_offsets_unchanged_and_interior_appended() {
        // every v4 header/control offset stays where it was
        assert_eq!((O_MAGIC, O_PROTO, O_TICK, O_FLAGS), (0x00, 0x04, 0x08, 0x0C));
        assert_eq!((O_NCOUNT, O_STRIDE, O_WBUF, O_SIMT, O_WDT), (0x10, 0x14, 0x18, 0x20, 0x24));
        assert_eq!((O_SENS_OFF, O_SENS_VEC, O_SENS_AUD, O_SENS_EW, O_SENS_EH), (0x28, 0x2C, 0x30, 0x34, 0x38));
        assert_eq!(O_MOTOR_OFF, 0x3C);
        assert_eq!((O_COMMAND, O_TEACH_VALID, O_TEACH_TX, O_TEACH_TY, O_TEACH_VIS), (0x80, 0x84, 0x88, 0x8C, 0x90));
        // motor region internals (v4)
        assert_eq!(O_GAZE, 52);
        assert_eq!(O_MIND, 72);
        assert_eq!(MOTOR_BYTES, 88);
        // the v5 header slot is free space in the v4 header, before control
        assert!(O_INTERIOR_OFF >= O_MOTOR_OFF + 4 && O_INTERIOR_OFF + 4 <= HEADER_SIZE);
        assert_eq!(O_INTERIOR_OFF, 0x40);
        assert_eq!(INTERIOR_BYTES, 32);
        assert_eq!(PROTO, 5);
    }

    #[test]
    fn interior_decodes_fields_at_their_offsets() {
        let mut b = [0u8; INTERIOR_BYTES];
        assert_eq!(Interior::decode(&b), None); // valid = 0
        b[0..4].copy_from_slice(&1u32.to_le_bytes());
        b[4..8].copy_from_slice(&0.75f32.to_le_bytes());
        b[8..12].copy_from_slice(&0.5f32.to_le_bytes());
        b[12..16].copy_from_slice(&1234u32.to_le_bytes());
        b[16..20].copy_from_slice(&7u32.to_le_bytes());
        b[20..24].copy_from_slice(&3u32.to_le_bytes());
        b[24..28].copy_from_slice(&0.25f32.to_le_bytes());
        let i = Interior::decode(&b).expect("valid");
        assert_eq!(
            i,
            Interior { energy: 0.75, pain: 0.5, last_eat_tick: 1234, eat_count: 7, startle_count: 3, hazard: 0.25 }
        );
        assert_eq!(Interior::decode(&b[..16]), None); // too short
    }
}
