//! Shared-memory bridge to Unity (file-backed mmap, double-buffered activity).
//!
//! Layout (little-endian):
//!   0x00 u32 magic = "CAIN"      0x14 u32 activity_stride_bytes
//!   0x04 u32 protocol_version    0x18 u32 write_buffer_index (fresh buffer: 0/1)
//!   0x08 u32 tick_counter        0x1C u32 reserved
//!   0x0C u32 flags               0x20 f32 sim_time_ms
//!   0x10 u32 neuron_count        0x24 f32 wall_dt_ms
//!   0x80 u32 command (Unity→engine)   0x84 f32[8] params
//!   activity buffer 0, then activity buffer 1 (neuron_count records each)
//!
//! Sync is flag-based (newest-wins): engine writes the non-fresh buffer, then
//! atomically flips write_buffer_index and bumps tick_counter. Unity always
//! reads the buffer named by write_buffer_index. No OS semaphores needed.

use memmap2::MmapMut;
use std::fs::OpenOptions;

pub const MAGIC: u32 = 0x4341_494E; // "CAIN"
pub const PROTO: u32 = 1;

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
const O_COMMAND: usize = 0x80;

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

pub struct Bridge {
    mmap: MmapMut,
    neuron_count: u32,
    act_off: [usize; 2],
    act_bytes: usize,
    next_buf: usize, // which buffer the engine writes next
}

impl Bridge {
    pub fn create(neuron_count: u32) -> std::io::Result<Bridge> {
        let n = neuron_count as usize;
        let act_bytes = n * REC_SIZE;
        let total = HEADER_SIZE + CONTROL_SIZE + 2 * act_bytes;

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
        };

        b.put_u32(O_MAGIC, MAGIC);
        b.put_u32(O_PROTO, PROTO);
        b.put_u32(O_TICK, 0);
        b.put_u32(O_FLAGS, FLAG_ENGINE_ALIVE);
        b.put_u32(O_NCOUNT, neuron_count);
        b.put_u32(O_STRIDE, REC_SIZE as u32);
        b.put_u32(O_WBUF, 0);
        b.put_u32(O_COMMAND, CMD_NONE);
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
}

impl Drop for Bridge {
    fn drop(&mut self) {
        // clear alive flag on clean exit
        self.put_u32(O_FLAGS, 0);
        self.mmap.flush().ok();
    }
}
