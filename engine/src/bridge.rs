//! Shared-memory bridge to Unity (file-backed mmap, double-buffered activity).
//!
//! Layout (little-endian):
//!   0x00 u32 magic = "CAIN"      0x14 u32 activity_stride_bytes
//!   0x04 u32 protocol_version    0x18 u32 write_buffer_index (fresh buffer: 0/1)
//!   0x08 u32 tick_counter        0x1C u32 reserved
//!   0x0C u32 flags               0x20 f32 sim_time_ms
//!   0x10 u32 neuron_count        0x24 f32 wall_dt_ms
//!   0x28 u32 sensory_region_offset  0x2C u32 sense_vec_floats
//!   0x30 u32 audio_samples          0x34 u32 eye_w   0x38 u32 eye_h
//!   0x3C u32 motor_region_offset
//!   0x40 u32 interior_region_offset (protocol v5; 0 = none)
//!   0x80 u32 command (Unity→engine)
//!   0x84 teacher block (Unity→engine, protocol v4): where the target really
//!        is, for the tutor and for logging — never shown to the brain:
//!        0x84 u32 teacher_valid (1 = fields below are current)
//!        0x88 f32 tx  0x8C f32 ty  (target offset from the centre of gaze,
//!                                   [-1,1] across the eye's field of view;
//!                                   +x right, +y up)
//!        0x90 f32 visible (1 = in view and unoccluded)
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
    pub fn create(neuron_count: u32, sens: SensorySizes) -> std::io::Result<Bridge> {
        let n = neuron_count as usize;
        let act_bytes = n * REC_SIZE;
        let sens_off = HEADER_SIZE + CONTROL_SIZE + 2 * act_bytes;
        let motor_off = sens_off + sens.bytes();
        let interior_off = motor_off + MOTOR_BYTES; // v5: appended last
        let total = interior_off + INTERIOR_BYTES;

        let path = std::env::temp_dir().join("caine_bridge.shm");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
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
    pub fn read_senses(&mut self) -> Option<RawSenses> {
        let base = self.sens_off;
        if self.get_u32(base) != 1 {
            return None;
        }
        let s = self.sens;
        let mut off = base + 4;
        let sense_value = if s.sense_vec > 0 { self.get_f32(off) } else { 0.0 };
        off += 4 * s.sense_vec;
        let audio = self.get_f32_vec(off, s.audio);
        off += 4 * s.audio;
        let eye_l = self.get_f32_vec(off, s.eye());
        off += 4 * s.eye();
        let eye_r = self.get_f32_vec(off, s.eye());
        self.put_u32(base, 0); // consumed
        Some(RawSenses { sense_value, audio, eye_l, eye_r })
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

    /// The tutor's view of the target, if Unity is writing it.
    pub fn read_teacher(&self) -> Option<Teacher> {
        if self.get_u32(O_TEACH_VALID) != 1 {
            return None;
        }
        Some(Teacher {
            tx: self.get_f32(O_TEACH_TX),
            ty: self.get_f32(O_TEACH_TY),
            visible: self.get_f32(O_TEACH_VIS) > 0.5,
        })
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
