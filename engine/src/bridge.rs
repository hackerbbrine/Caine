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
pub const PROTO: u32 = 4;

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
    pub fn create(neuron_count: u32, sens: SensorySizes) -> std::io::Result<Bridge> {
        let n = neuron_count as usize;
        let act_bytes = n * REC_SIZE;
        let sens_off = HEADER_SIZE + CONTROL_SIZE + 2 * act_bytes;
        let motor_off = sens_off + sens.bytes();
        let total = motor_off + MOTOR_BYTES;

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
}

impl Drop for Bridge {
    fn drop(&mut self) {
        // clear alive flag on clean exit
        self.put_u32(O_FLAGS, 0);
        self.mmap.flush().ok();
    }
}
