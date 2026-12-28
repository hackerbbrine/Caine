//! Spatial working memory that moves with the eyes: remapping by corollary
//! discharge.
//!
//! The direction memory of `recall.rs` holds *which way* a hidden target was,
//! and nothing tells it that Caine has since moved his own gaze. In the body
//! that fails: after a few steps toward a hidden ball the memory still says
//! "right", so he keeps going past it. Primates solve this with *remapping*
//! (Duhamel, Colby & Goldberg 1992): just as the eyes move, neurons in LIP /
//! FEF / the superior colliculus shift the remembered location by the size of
//! the movement, driven by a corollary discharge — a copy of the motor command
//! (Sommer & Wurtz 2002: superior colliculus → MD thalamus → FEF).
//!
//! Here the memory is a **retinotopic map**: one memory slot per retinal
//! position (13×9, minus the fovea, which belongs to fixation), written by fast
//! thresholded detectors under each pixel. One gaze step moves the image by
//! exactly one pixel per axis, so a move shifts what is remembered by exactly
//! one cell. **Shifter cells** do it: shifter (c, m) listens to memory cell c
//! and to the corollary discharge of move m, fires only when both are active,
//! and writes cell c − m. The memory pool's rule — a new write evicts the old
//! one — clears the source. If the target lands on the fovea, nothing is
//! written: it should now be straight ahead.
//!
//! ```text
//!   retina ─► detectors ─► memory map (116 cells, one held) ─► gaze (learned)
//!                            │    ▲
//!                            ▼    │ write c − m
//!                      shifters (c, m)  ◄── corollary discharge of move m
//!   fovea ─► fixation ─► (holds gaze, clears the map)
//! ```
//!
//! `--remaptest` checks the circuit itself (no learning), like `--memtest`.
//!
//! STATUS (work in progress, roadmap A7). What holds: writes land on one cell
//! (29-30/30 with the strong retinal surround), no false memories in the dark
//! (0/20), and a SINGLE remap lands on the right cell 97-100% of the time. What
//! does not yet: fast sequences (one move every ~50 ms) degrade by move 2-3.
//! Calibration (`CAINE_REMAP_CAL=1 --remaptest`, the env-driven sweep in
//! `remapcal`) traced it to five causes, written up with the literature in
//! `docs/research/REMAPPING.md`: an ignition burst ~τ_rec/τ_shifter times the
//! held drive; ghost shifts from slow shifters; slow (120 ms) pool inhibition
//! ratcheting across moves; huge negative gates breaking Izhikevich numerics;
//! and eviction as a contest the held source wins. The recommended fix (§4.1)
//! — fast shifters with a burst veto and push-pull kill cells — is wired here
//! (`veto`, `kill`, `w_wv`), but needs receptor-typed synapses (fast pool
//! inhibition into memory cells) and a v floor in the engine first; those are
//! on branch `claude/receptor-synapses-03067c`. Until then the veto loses the
//! race against the write burst and the defaults below do not pass.
//!
//! Last sweep on the current engine (veto + kill wired, memory -> shifter gain
//! 0.3, feedforward veto 8): every memory holds (30/30) and no shifter fires
//! without a move, but a move never carries the memory either: the
//! destination never ignites, for corollary pulses of 20, 40 or 60 ms and
//! drives of 6 to 24. Beware the scores this gives: "correct by move" of
//! ~17% at move 2 is only the random walk stepping back onto the start cell
//! (each move's "stuck" equals the previous move's "correct"). A stronger
//! shifter -> memory write (w_sm 12) erases the memory instead. Every input
//! into a memory cell shares its 120 ms decay, so a 20-60 ms hand-over can't
//! be both fast and clean: the dead end REMAPPING.md predicts.
//!
//! With receptor-typed synapses (`receptor: true`; merged 2026-12-28) inputs
//! into memory cells are fast, so the write needs w_dm ~15-36 (vs 1.5) and
//! then every memory holds again (30/30). Moves still don't carry it: with
//! kill cells the source returns once the 20 ms kill ends (its slow NMDA-like
//! recurrence outlasts any fast inhibition, the same "old slot comes back"
//! the receptor branch measured); without them (newest write wins, w_inh
//! 4-12, w_sm 12-24) the best run is 7-23% correct per move with 3-4/20
//! false memories. Every shifter variant has now failed on both engines.
//! Next: REMAPPING.md design 2 (neighbour-coupled sliding bump, nothing
//! re-ignites from silence), or a slow inhibitory channel (GABA-B-like) so a
//! kill can outlast the recurrence.

use crate::brain::{Brain, BrainScalars, T_FS, T_RS, T_RS_MID};
use crate::circuit::{Assembled, Circuit};
use crate::gpu::Gpu;
use crate::memory::{self, WmParams};
use crate::recall::K;
use crate::rng::Rng;
use crate::sensory::Retina;
use crate::world::OrientWorld;
use std::ops::Range;

const SUPPRESS: f32 = -8.0;
const BABBLE: f32 = 7.0;
const ABLATE: f32 = -30.0;
const W_OE: f32 = 0.7;
const W_FB: f32 = 2.5;
pub const CUE_MS: u32 = 150;
pub const REMAP_MS: u32 = 20; // the corollary discharge pulse: short, so a freshly written cell cannot shift again
pub const ACTION_MS: u32 = 40;

/// The eight gaze moves as (net horizontal, net vertical): +h = right, +v = up.
pub const MOVES: [(i32, i32); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

/// Index into `MOVES` of a gaze combo (left, right, up, down activations).
pub fn move_of(combo: &[f32; 4]) -> Option<usize> {
    let h = (combo[1] - combo[0]).round() as i32;
    let v = (combo[2] - combo[3]).round() as i32;
    MOVES.iter().position(|&m| m == (h, v))
}

/// The retinotopic map: one cell per retinal pixel position except the fovea.
#[derive(Clone, Debug)]
pub struct Map {
    pub ew: usize,
    pub eh: usize,
    pub cells: Vec<(usize, usize)>,    // (column, row) of each cell; row 0 = top
    pub index: Vec<Option<usize>>,     // per pixel (row-major): its cell, None = fovea
}

impl Map {
    pub fn new(ew: usize, eh: usize) -> Self {
        let (fx, fy) = (ew / 2, eh / 2);
        let mut cells = Vec::new();
        let mut index = vec![None; ew * eh];
        for y in 0..eh {
            for x in 0..ew {
                if (x, y) != (fx, fy) {
                    index[y * ew + x] = Some(cells.len());
                    cells.push((x, y));
                }
            }
        }
        Map { ew, eh, cells, index }
    }
    pub fn n(&self) -> usize {
        self.cells.len()
    }
    pub fn cell_at(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || y < 0 || x >= self.ew as i32 || y >= self.eh as i32 {
            return None;
        }
        self.index[y as usize * self.ew + x as usize]
    }
    /// Where something remembered at cell `c` is after gaze move `m`: a move
    /// right shifts the image left; a move up shifts it down. None = it left
    /// the field, or it is now on the fovea.
    pub fn dest(&self, c: usize, m: usize) -> Option<usize> {
        let (x, y) = self.cells[c];
        let (h, v) = MOVES[m];
        self.cell_at(x as i32 - h, y as i32 + v)
    }
    /// The cell's position in field-of-view units ([-1,1], +x right, +y up).
    pub fn offset(&self, c: usize) -> (f32, f32) {
        let (x, y) = self.cells[c];
        (
            x as f32 / (self.ew - 1) as f32 * 2.0 - 1.0,
            1.0 - y as f32 / (self.eh - 1) as f32 * 2.0,
        )
    }
    /// The cell holding a field position, if any (nearest pixel).
    pub fn cell_of(&self, tx: f32, ty: f32) -> Option<usize> {
        let x = ((tx + 1.0) * 0.5 * (self.ew - 1) as f32).round() as i32;
        let y = ((1.0 - ty) * 0.5 * (self.eh - 1) as f32).round() as i32;
        self.cell_at(x, y)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpatialParams {
    pub wm: WmParams,    // the memory map (slots = map cells)
    pub retina_amp: f32,
    pub surround: f32,   // retinal surround strength (see sensory::Retina)
    pub pix_bias: f32,
    pub det_n: usize,    // detectors per cell
    pub det_bias: f32,
    pub w_pd: f32,       // pixel -> its cell's detectors (both eyes)
    pub w_dm: f32,       // detector -> its memory cell
    pub dinh_n: usize,   // detector inhibitory pool: the brightest spot wins the write
    pub w_di: f32,       // detector -> pool
    pub w_id: f32,       // pool -| detectors
    pub fix_n: usize,
    pub w_pf: f32,       // foveal pixel -> fixation
    pub fix_bias: f32,
    pub w_fg: f32,       // fixation -| gaze
    pub w_fm: f32,       // fixation -| memory map
    pub shift_n: usize,  // shifter cells per (cell, move)
    pub w_ms: f32,       // memory cell -> its shifters
    pub shift_bias: f32,
    pub cd_drive: f32,   // corollary discharge onto the executed move's shifters
    pub w_sm: f32,       // shifter -> destination memory cell
    pub cd_gate: f32,    // corollary discharge onto the memory pool: the old cell lets go
    pub w_sl: f32,       // shifter (c, m) -> lockout (dest, m)
    pub w_ls: f32,       // lockout (d, m) -| shifters (d, m): no chained shifts in one move
    pub w_sls: f32,      // shifter (c, any move) -> source lockout (c)
    pub w_lss: f32,      // source lockout (c) -| all of c's shifters: a cell just left can't shift again
    pub w_mv: f32,       // slot c -> veto V(c) (fast FS: fires only while c is bursting)
    pub w_vs: f32,       // veto V(c) -| all of c's shifters: no shifting a cell that was just written
    pub w_sk: f32,       // shifter (c, any move) -> kill K(c)
    pub w_km: f32,       // kill K(c) -| slot c: the source lets go (push-pull)
    pub w_wv: f32,       // feedforward veto: whatever writes cell c (its detectors, a shifter into it) -> V(c)
    pub shift_mid: bool, // shifters on medium (T_RS_MID) synapses instead of fast ones
    pub receptor: bool,  // receptor-typed synapses: slow only for memory -> memory recurrence
    pub out_n: usize,
    pub k_inh: usize,
    pub w_mg0: f32,      // initial memory -> gaze weight (learned)
    pub mg_gain: f32,
    pub w_max: f32,
    pub tau_mem: f32,    // memory synapses (tau_syn_slow): how fast a bump can move
    pub std_u: f32,      // memory short-term depression: use per spike ...
    pub std_rec: f32,    // ... and recovery (ms)
}

pub fn default_params() -> SpatialParams {
    let map = Map::new(13, 9);
    SpatialParams {
        wm: WmParams {
            slots: map.n(),
            per_slot: 20,
            inh: 12,
            w_rec: 2.0,
            w_inh: 0.8,
            w_me: 0.1,
            i_write: 0.0,
            i_gate: 0.0,
            i_rest: -3.5,
        },
        retina_amp: 240.0,
        surround: 1.2,
        pix_bias: -5.0,
        det_n: 6,
        det_bias: -5.0,
        w_pd: 12.0,
        w_dm: 1.5,
        dinh_n: 10,
        w_di: 0.3,
        w_id: 2.0,
        fix_n: 8,
        w_pf: 6.0,
        fix_bias: -4.0,
        w_fg: 3.0,
        w_fm: 1.0,
        shift_n: 4,
        w_ms: 2.0,
        shift_bias: -4.0,
        cd_drive: 6.0,
        w_sm: 6.0,
        cd_gate: 0.0,
        w_sl: 4.0,
        w_ls: 0.0,
        w_sls: 0.0,
        w_lss: 0.0,
        w_mv: 0.25,
        w_vs: 40.0,
        w_sk: 3.0,
        w_km: 10.0,
        w_wv: 3.0,
        shift_mid: false,
        receptor: false,
        out_n: 24,
        k_inh: 10,
        w_mg0: 0.1,
        mg_gain: 0.3,
        w_max: 6.0,
        tau_mem: 120.0,
        std_u: 0.3,
        std_rec: 100.0,
    }
}

/// Neuron ranges of the assembled brain.
#[derive(Clone, Debug)]
pub struct Regions {
    pub eye_l: Range<usize>,
    pub eye_r: Range<usize>,
    pub grp: Vec<Range<usize>>,
    pub inh: Vec<Range<usize>>,
    pub det: Range<usize>,
    pub mem: Range<usize>,
    pub fix: Range<usize>,
    pub shift: Range<usize>,
}

impl Regions {
    fn from(a: &Assembled) -> Self {
        Regions {
            eye_l: a.region("eye_l"),
            eye_r: a.region("eye_r"),
            grp: (0..K).map(|g| a.region(&format!("gaze{g}"))).collect(),
            inh: (0..K).map(|g| a.region(&format!("gaze_inh{g}"))).collect(),
            det: a.region("detectors"),
            mem: a.region("memory"),
            fix: a.region("fixation"),
            shift: a.region("shifters"),
        }
    }
}

fn det_cells(r: &Regions, p: &SpatialParams, c: usize) -> Range<usize> {
    let lo = r.det.start + c * p.det_n;
    lo..lo + p.det_n
}
fn shifters(r: &Regions, p: &SpatialParams, cells: usize, m: usize, c: usize) -> Range<usize> {
    let lo = r.shift.start + (m * cells + c) * p.shift_n;
    lo..lo + p.shift_n
}

pub fn assemble(map: &Map, p: &SpatialParams) -> Assembled {
    let wm = &p.wm;
    let n_eye = map.ew * map.eh;
    let mut c = Circuit::new();
    let eye_l = c.region("eye_l", n_eye, T_RS);
    let eye_r = c.region("eye_r", n_eye, T_RS);
    let grp: Vec<_> = (0..K).map(|g| c.region(&format!("gaze{g}"), p.out_n, T_RS)).collect();
    let inh: Vec<_> = (0..K).map(|g| c.region(&format!("gaze_inh{g}"), p.k_inh, T_FS)).collect();
    let det = c.region("detectors", map.n() * p.det_n, T_RS);
    let det_inh = c.region("detector_inh", p.dinh_n, T_FS);
    let mem = c.region_typed("memory", &memory::type_ids(wm));
    let fix = c.region("fixation", p.fix_n, T_FS);
    // shifters integrate their memory input at medium speed: a smooth "this
    // cell is held" level that the corollary discharge gates — not per-spike
    // kicks that a write's onset burst makes huge (fast synapses), and not a
    // level that lingers ~120 ms after the memory has moved on (slow ones)
    let shift = c.region("shifters", MOVES.len() * map.n() * p.shift_n, if p.shift_mid { T_RS_MID } else { T_RS });
    let lock = c.region("lockout", MOVES.len() * map.n(), T_FS);
    let lock_src = c.region("source_lockout", map.n(), T_FS);
    let veto = c.region("veto", 2 * map.n(), T_FS);
    let kill = c.region("kill", 2 * map.n(), T_FS);
    let slot = |s: usize| wm.slot_range(mem.start, s);
    let det_of = |cell: usize| {
        let lo = det.start + cell * p.det_n;
        lo..lo + p.det_n
    };
    let shift_of = |m: usize, cell: usize| {
        let lo = shift.start + (m * map.n() + cell) * p.shift_n;
        lo..lo + p.shift_n
    };
    let map_cells = mem.start..mem.start + wm.n_mem();

    // gaze: read the map (learned); two-axis competition; fixation holds still
    for g in 0..K {
        for post in grp[g].clone() {
            c.all_to_all(map_cells.clone(), post..post + 1, p.w_mg0, p.mg_gain);
            c.all_to_all(inh[g ^ 1].clone(), post..post + 1, -W_FB, 0.0);
            c.all_to_all(fix.clone(), post..post + 1, -p.w_fg, 0.0);
        }
        c.all_to_all(grp[g].clone(), inh[g].clone(), W_OE, 0.0);
    }
    // the memory attractor (fixed)
    c.edges(memory::edges(wm, mem.start as u32), 0.0);
    // retina -> detectors -> memory cell; fovea -> fixation
    for y in 0..map.eh {
        for x in 0..map.ew {
            let px = y * map.ew + x;
            match map.index[px] {
                Some(cell) => {
                    // the dominant (left) eye only: the right eye sees the
                    // target ~half a pixel over (disparity), which would drive
                    // the neighbouring cell as hard as the true one
                    c.all_to_all(eye_l.start + px..eye_l.start + px + 1, det_of(cell), p.w_pd, 0.0);
                }
                None => {
                    for eye in [&eye_l, &eye_r] {
                        c.all_to_all(eye.start + px..eye.start + px + 1, fix.clone(), p.w_pf, 0.0);
                    }
                }
            }
        }
    }
    for cell in 0..map.n() {
        c.all_to_all(det_of(cell), slot(cell), p.w_dm, 0.0);
    }
    // peak picking: a blob lights its neighbours almost as much as its centre
    c.all_to_all(det.clone(), det_inh.clone(), p.w_di, 0.0);
    c.all_to_all(det_inh.clone(), det.clone(), -p.w_id, 0.0);
    // per-cell veto (hears its slot fast: silent at hold, fires on a burst) and
    // kill (hears the cell's shifters, releases the slot) interneurons
    for cell in 0..map.n() {
        let v = veto.start + 2 * cell..veto.start + 2 * cell + 2;
        let k = kill.start + 2 * cell..kill.start + 2 * cell + 2;
        c.all_to_all(slot(cell), v.clone(), p.w_mv, 0.0);
        c.all_to_all(det_of(cell), v, p.w_wv, 0.0);
        c.all_to_all(k, slot(cell), -p.w_km, 0.0);
    }
    // fixation clears the map
    c.all_to_all(fix.clone(), map_cells.clone(), -p.w_fm, 0.0);
    // remapping: shifter (cell, move) hears its cell; writes the destination
    for m in 0..MOVES.len() {
        for cell in 0..map.n() {
            c.all_to_all(slot(cell), shift_of(m, cell), p.w_ms, 0.0);
            if p.w_sls > 0.0 {
                let ls = lock_src.start + cell;
                c.all_to_all(shift_of(m, cell), ls..ls + 1, p.w_sls, 0.0);
                c.all_to_all(ls..ls + 1, shift_of(m, cell), -p.w_lss, 0.0);
            }
            let v = veto.start + 2 * cell..veto.start + 2 * cell + 2;
            let k = kill.start + 2 * cell..kill.start + 2 * cell + 2;
            c.all_to_all(v, shift_of(m, cell), -p.w_vs, 0.0);
            c.all_to_all(shift_of(m, cell), k, p.w_sk, 0.0);
            if let Some(d) = map.dest(cell, m) {
                c.all_to_all(shift_of(m, cell), slot(d), p.w_sm, 0.0);
                let vd = veto.start + 2 * d..veto.start + 2 * d + 2;
                c.all_to_all(shift_of(m, cell), vd, p.w_wv, 0.0);
                // the cell just written by move m must not shift by m again
                if p.w_ls > 0.0 {
                    let lk = lock.start + m * map.n() + d;
                    c.all_to_all(shift_of(m, cell), lk..lk + 1, p.w_sl, 0.0);
                    c.all_to_all(lk..lk + 1, shift_of(m, d), -p.w_ls, 0.0);
                }
            }
        }
    }
    c.build()
}

pub struct SpatialBrain {
    pub brain: Brain,
    pub wiring: Assembled,
    pub r: Regions,
    pub map: Map,
    pub p: SpatialParams,
    retina: Retina,
    i_ext: Vec<f32>,
    pub lesion_shift: bool, // control: silence the shifters (no remapping)
}

/// What the brain did in one window.
#[derive(Clone, Copy, Debug)]
pub struct Readout {
    pub combo: [f32; 4],
    pub cell: Option<usize>, // the map cell held (if any)
    pub fixating: bool,
}

impl SpatialBrain {
    pub fn new(gpu: &Gpu, map: Map, p: SpatialParams, seed: u64) -> Self {
        let wiring = assemble(&map, &p);
        let sc = BrainScalars {
            dt: 1.0,
            syn_scale: 1.0,
            tau_syn: 5.0,
            tau_syn_slow: p.tau_mem,
            receptor_mode: p.receptor,
            tau_ou: 5.0,
            bg_mu: 0.0,
            bg_sigma: 1.0,
            plastic: true,
            tau_pre: 20.0,
            tau_post: 20.0,
            tau_elig: 200.0,
            a_plus: 1.0,
            a_minus: 0.0,
            lr: 0.03,
            w_max: p.w_max,
            std_u: p.std_u,
            std_tau_rec: p.std_rec,
        };
        let n = wiring.types.len();
        let brain = Brain::new_masked(
            &gpu.device,
            &gpu.queue,
            n as u32,
            &wiring.types,
            &wiring.conn,
            sc,
            seed,
            Some(&wiring.mask),
        );
        let r = Regions::from(&wiring);
        SpatialBrain {
            brain,
            r,
            retina: Retina { surround: p.surround, ..Retina::new(map.ew, map.eh, p.retina_amp) },
            map,
            p,
            i_ext: vec![0.0; n],
            wiring,
            lesion_shift: false,
        }
    }

    pub fn synapses(&self) -> usize {
        self.wiring.conn.synapses()
    }

    /// Drive the brain: what the eyes see, an explored gaze group (or none),
    /// the memory map at rest (or silenced), and the corollary discharge of a
    /// move just made (`cd`, an index into `MOVES`).
    pub fn set_input(
        &mut self,
        eyes: Option<(&[f32], &[f32])>,
        babble: Option<usize>,
        ablate_mem: bool,
        cd: Option<usize>,
        hold_gaze: bool,
    ) {
        let r = self.r.clone();
        self.i_ext.fill(0.0);
        if let Some((el, er)) = eyes {
            self.retina.encode(el, &mut self.i_ext[r.eye_l.clone()]);
            self.retina.encode(er, &mut self.i_ext[r.eye_r.clone()]);
        }
        for v in self.i_ext[r.eye_l.start..r.eye_r.end].iter_mut() {
            *v += self.p.pix_bias;
        }
        for v in self.i_ext[r.det.clone()].iter_mut() {
            *v = self.p.det_bias;
        }
        for v in self.i_ext[r.fix.clone()].iter_mut() {
            *v = self.p.fix_bias;
        }
        let shift_rest = self.p.shift_bias + if self.lesion_shift { ABLATE } else { 0.0 };
        for v in self.i_ext[r.shift.clone()].iter_mut() {
            *v = shift_rest;
        }
        if let (Some(m), false) = (cd, self.lesion_shift) {
            for cell in 0..self.map.n() {
                for v in self.i_ext[shifters(&r, &self.p, self.map.n(), m, cell)].iter_mut() {
                    *v += self.p.cd_drive;
                }
            }
        }
        for g in 0..K {
            let drive = match babble {
                Some(a) if a == g => BABBLE,
                Some(_) => SUPPRESS,
                None if hold_gaze => SUPPRESS,
                None => 0.0,
            };
            for v in self.i_ext[r.grp[g].clone()].iter_mut() {
                *v = drive;
            }
        }
        memory::write_input(&self.p.wm, r.mem.start, None, &mut self.i_ext);
        if cd.is_some() && !self.lesion_shift {
            for v in self.i_ext[self.p.wm.inh_range(r.mem.start)].iter_mut() {
                *v = self.p.cd_gate;
            }
        }
        if ablate_mem {
            for v in self.i_ext[r.mem.start..r.mem.start + self.p.wm.n_mem()].iter_mut() {
                *v = ABLATE;
            }
        }
        self.brain.set_i_ext(&self.i_ext);
    }

    pub fn forget(&mut self) {
        self.brain.clear_activity();
    }

    /// Read what happened over the last `window_ms` (counts since reset).
    pub fn read(&self, window_ms: u32) -> Readout {
        let counts = self.brain.read_spike_counts();
        let mut gc = [0u32; K];
        for (g, c) in gc.iter_mut().enumerate() {
            *c = counts[self.r.grp[g].clone()].iter().sum();
        }
        let min_spikes = (self.p.out_n / 3) as u32;
        let mut combo = [0.0f32; 4];
        if gc[0].max(gc[1]) >= min_spikes {
            combo[if gc[0] >= gc[1] { 0 } else { 1 }] = 1.0;
        }
        if gc[2].max(gc[3]) >= min_spikes {
            combo[if gc[2] >= gc[3] { 2 } else { 3 }] = 1.0;
        }
        let wm = &self.p.wm;
        let (mut best, mut best_c) = (0u32, 0usize);
        for cell in 0..self.map.n() {
            let n: u32 = counts[wm.slot_range(self.r.mem.start, cell)].iter().sum();
            if n > best {
                best = n;
                best_c = cell;
            }
        }
        let hz = best as f32 / wm.per_slot as f32 / (window_ms as f32 / 1000.0);
        let fix: u32 = counts[self.r.fix.clone()].iter().sum();
        Readout {
            combo,
            cell: (hz > 15.0).then_some(best_c),
            fixating: fix as f32 / self.p.fix_n as f32 / (window_ms as f32 / 1000.0) > 20.0,
        }
    }

    /// Show the eyes `eyes` for `ms` with gaze held (no moves), no learning.
    pub fn look(&mut self, eyes: Option<(&[f32], &[f32])>, ms: u32) {
        self.set_input(eyes, None, false, None, true);
        self.brain.step_network(ms);
    }

    /// Deliver the corollary discharge of move `m` (gaze held, eyes dark).
    pub fn remap(&mut self, m: Option<usize>) {
        self.set_input(None, None, false, m, true);
        self.brain.step_network(REMAP_MS);
    }
}

/// Render a target at a map cell's position into both eyes.
fn render_at(world: &mut OrientWorld, map: &Map, cell: usize) -> (Vec<f32>, Vec<f32>) {
    let (tx, ty) = map.offset(cell);
    world.tx = tx;
    world.ty = ty;
    world.render()
}

/// Calibration harness for the WIP circuit (`CAINE_REMAP_CAL=1 --remaptest`):
/// every parameter can be swept as a comma list in a `CAINE_*` variable
/// (see `list` below); `CAINE_SHIFT_MID`, `CAINE_DARK`, `CAINE_PROBE`,
/// `CAINE_LESION` and `CAINE_WHY` switch probes and traces on.
pub fn remapcal(gpu: &Gpu, seed: u64) {
    let map = Map::new(13, 9);
    let base = default_params();
    if std::env::var("CAINE_DARK").is_ok() {
        let mut sb = SpatialBrain::new(gpu, map.clone(), base, seed ^ 0x5A7);
        for _ in 0..10 {
            sb.forget();
            sb.brain.reset_counts();
            sb.look(None, 1000);
            let c = sb.brain.read_spike_counts();
            let r = &sb.r;
            let sum = |rg: Range<usize>| c[rg].iter().sum::<u32>();
            let mem = r.mem.start..r.mem.start + base.wm.n_mem();
            let pool = base.wm.inh_range(r.mem.start);
            println!(
                "dark 1 s: eyes {} gaze {} det {} det_inh {} memory {} pool {} fix {} shifters {}",
                sum(r.eye_l.start..r.eye_r.end),
                sum(r.grp[0].start..r.inh[K - 1].end),
                sum(r.det.clone()),
                sum(r.det.end..r.mem.start),
                sum(mem),
                sum(pool),
                sum(r.fix.clone()),
                sum(r.shift.clone())
            );
        }
        return;
    }
    if std::env::var("CAINE_PROBE").is_ok() {
        // the synaptic drive a source cell puts on its shifters (w_ms = 1):
        // peak while being written vs. steady while held
        let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let p = SpatialParams {
            w_ms: 1.0,
            shift_bias: -60.0,
            w_sls: 0.0,
            w_dm: envf("CAINE_DM", base.w_dm),
            receptor: std::env::var("CAINE_RECEPTOR").is_ok(),
            wm: WmParams { w_inh: envf("CAINE_WINH", base.wm.w_inh), ..base.wm },
            ..base
        };
        let mut sb = SpatialBrain::new(gpu, map.clone(), p, seed ^ 0x5A7);
        let mut world = OrientWorld::with_mode(map.ew, map.eh, seed ^ 0x77, true);
        for cell in [map.cell_at(9, 2).unwrap(), map.cell_at(2, 6).unwrap()] {
            sb.forget();
            let sh: Vec<usize> = (0..MOVES.len()).flat_map(|m| shifters(&sb.r, &p, map.n(), m, cell)).collect();
            let (el, er) = render_at(&mut world, &map, cell);
            let mut line = String::new();
            let mut rates = String::new();
            let slot = p.wm.slot_range(sb.r.mem.start, cell);
            sb.brain.reset_counts();
            for t in 0..60 {
                if t < 15 { sb.look(Some((&el, &er)), 10) } else { sb.look(None, 10) }
                let st = sb.brain.read_state();
                let m: f32 = sh.iter().map(|&i| st.i_syn[i]).sum::<f32>() / sh.len() as f32;
                if t % 3 == 2 {
                    line += &format!("{m:.1} ");
                    let c = sb.brain.read_spike_counts();
                    let hz = c[slot.clone()].iter().sum::<u32>() as f32 / 20.0 / 0.03;
                    let best = (0..map.n()).max_by_key(|&k| c[p.wm.slot_range(sb.r.mem.start, k)].iter().sum::<u32>()).unwrap();
                    rates += &format!("{hz:.0}{} ", if best == cell { "" } else { "*" });
                    sb.brain.reset_counts();
                }
            }
            println!("cell {cell}: mean shifter i_syn every 30 ms (cue 0-150 ms): {line}");
            println!("          slot rate Hz (* = another slot is stronger):     {rates}");
        }
        return;
    }
    let list = |k: &str, d: f32| -> Vec<f32> {
        std::env::var(k).map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![d])
    };
    let mut world = OrientWorld::with_mode(map.ew, map.eh, seed ^ 0x77, true);
    for &w_ms in &list("CAINE_MS", base.w_ms) {
    for &shift_bias in &list("CAINE_SB", base.shift_bias) {
    for &cd_drive in &list("CAINE_CD", base.cd_drive) {
    for &w_sm in &list("CAINE_SM", base.w_sm) {
    for &remap_ms in &list("CAINE_RMS", REMAP_MS as f32) {
    for &w_inh in &list("CAINE_WINH", base.wm.w_inh) {
    for &w_me in &list("CAINE_WME", base.wm.w_me) {
    for &delay in &list("CAINE_DELAY", 150.0) {
    for &w_dm in &list("CAINE_DM", base.w_dm) {
    for &w_rec in &list("CAINE_REC", base.wm.w_rec) {
    for &w_di in &list("CAINE_DI", base.w_di) {
    for &w_id in &list("CAINE_ID", base.w_id) {
    for &det_bias in &list("CAINE_DB", base.det_bias) {
    for &surround in &list("CAINE_SUR", base.surround) {
    for &retina_amp in &list("CAINE_AMP", base.retina_amp) {
    for &w_pd in &list("CAINE_PD", base.w_pd) {
    for &pix_bias in &list("CAINE_PB", base.pix_bias) {
    for &i_rest in &list("CAINE_REST", base.wm.i_rest) {
    for &shift_n in &list("CAINE_SN", base.shift_n as f32) {
    for &tau_mem in &list("CAINE_TMEM", base.tau_mem) {
    for &std_u in &list("CAINE_STDU", base.std_u) {
    for &std_rec in &list("CAINE_STDREC", base.std_rec) {
    for &cd_gate in &list("CAINE_GATE", base.cd_gate) {
    for &w_ls in &list("CAINE_LS", base.w_ls) {
    for &w_sls in &list("CAINE_SLS", base.w_sls) {
    for &w_lss in &list("CAINE_LSS", base.w_lss) {
    for &w_mv in &list("CAINE_MV", base.w_mv) {
    for &w_vs in &list("CAINE_VS", base.w_vs) {
    for &w_sk in &list("CAINE_SK", base.w_sk) {
    for &w_km in &list("CAINE_KM", base.w_km) {
    for &w_wv in &list("CAINE_WV", base.w_wv) {
        let shift_n = shift_n as usize;
        let p = SpatialParams { receptor: std::env::var("CAINE_RECEPTOR").is_ok(), shift_mid: std::env::var("CAINE_SHIFT_MID").is_ok(), w_wv, w_mv, w_vs, w_sk, w_km, w_sls, w_lss, w_ls, cd_gate, tau_mem, std_u, std_rec, shift_n, pix_bias, surround, retina_amp, w_pd, w_ms, shift_bias, cd_drive, w_sm, w_dm, w_di, w_id, det_bias, wm: WmParams { w_inh, w_me, w_rec, i_rest, ..base.wm }, ..base };
        let mut sb = SpatialBrain::new(gpu, map.clone(), p, seed ^ 0x5A7);
        sb.lesion_shift = std::env::var("CAINE_LESION").is_ok();
        let mut rng = Rng::new(seed ^ 0x2E3A);
        let reps = 30;
        let mut false_mem = 0;
        for _ in 0..20 {
            sb.forget();
            sb.look(None, 1000);
            sb.brain.reset_counts();
            sb.look(None, ACTION_MS);
            false_mem += sb.read(ACTION_MS).cell.is_some() as usize;
        }
        let (mut held_n, mut wleak, mut hleak, mut fire) = (0usize, 0u32, 0u32, 0u32);
        let mut at = [[0usize; 4]; 3]; // window x (dest, source, other cell, none)
        let mut post_leak = 0u32;
        let mut double = 0usize;
        let mut _coactive = 0usize;
        let mut seq_ok = [0usize; SEQ];
        let mut seq_stuck = [0usize; SEQ];
        for _ in 0..reps {
            let cell = loop {
                let c = (rng.f32() * map.n() as f32) as usize % map.n();
                let (x, y) = map.cells[c];
                if x >= 2 && y >= 1 && x + 2 < map.ew && y + 1 < map.eh && ((x as i32 - 6).abs() > 2 || (y as i32 - 4).abs() > 1) {
                    break c;
                }
            };
            sb.forget();
            sb.brain.reset_counts();
            let (el, er) = render_at(&mut world, &map, cell);
            sb.look(Some((&el, &er)), CUE_MS);
            let why = std::env::var("CAINE_WHY").is_ok();
            let topn = |sb: &SpatialBrain, k: usize| -> Vec<((usize, usize), u32)> {
                let c = sb.brain.read_spike_counts();
                let mut r: Vec<(u32, usize)> = (0..map.n()).map(|q| (c[p.wm.slot_range(sb.r.mem.start, q)].iter().sum::<u32>(), q)).collect();
                r.sort_unstable_by(|a, b| b.cmp(a));
                r[..k].iter().map(|&(n, q)| (map.cells[q], n)).collect()
            };
            let dets = |sb: &SpatialBrain| -> Vec<((usize, usize), u32)> {
                let c = sb.brain.read_spike_counts();
                let mut r: Vec<(u32, usize)> = (0..map.n()).map(|q| (c[det_cells(&sb.r, &p, q)].iter().sum::<u32>(), q)).collect();
                r.sort_unstable_by(|a, b| b.cmp(a));
                r[..3].iter().map(|&(n, q)| (map.cells[q], n)).collect()
            };
            let during = if why { format!("cue {:?}: dets {:?} mem {:?}", map.cells[cell], dets(&sb), topn(&sb, 3)) } else { String::new() };
            sb.brain.reset_counts();
            sb.look(None, delay as u32);
            if why {
                println!("   {during} | after delay mem {:?}", topn(&sb, 3));
            }
            let c0 = sb.brain.read_spike_counts();
            wleak += c0[sb.r.shift.clone()].iter().sum::<u32>();
            sb.brain.reset_counts();
            sb.look(None, ACTION_MS);
            let Some(held) = sb.read(ACTION_MS).cell else { continue };
            held_n += 1;
            {
                let c = sb.brain.read_spike_counts();
                let mut r: Vec<u32> = (0..map.n()).map(|k| c[p.wm.slot_range(sb.r.mem.start, k)].iter().sum::<u32>()).collect();
                r.sort_unstable_by(|a, b| b.cmp(a));
                if r[1] * 4 > r[0] {
                    _coactive += 1;
                }
            }
            if std::env::var("CAINE_WHY").is_ok() {
                let c = sb.brain.read_spike_counts();
                let mut r: Vec<(u32, usize)> = (0..map.n()).map(|k| (c[p.wm.slot_range(sb.r.mem.start, k)].iter().sum::<u32>(), k)).collect();
                r.sort_unstable_by(|a, b| b.cmp(a));
                println!("   held {:?} cue {:?}: top slots {:?} {:?} {:?}", map.cells[held], map.cells[cell], (map.cells[r[0].1], r[0].0), (map.cells[r[1].1], r[1].0), (map.cells[r[2].1], r[2].0));
            }
            hleak += sb.brain.read_spike_counts()[sb.r.shift.clone()].iter().sum::<u32>();
            let mut cur = held;
            for k in 0..SEQ {
                let opts: Vec<usize> = (0..MOVES.len()).filter(|&m| map.dest(cur, m).is_some()).collect();
                let m = opts[(rng.f32() * opts.len() as f32) as usize % opts.len()];
                sb.brain.reset_counts();
                sb.set_input(None, None, false, Some(m), true);
                sb.brain.step_network(remap_ms as u32);
                fire += sb.brain.read_spike_counts()[shifters(&sb.r, &p, map.n(), m, cur)].iter().sum::<u32>();
                let dest = map.dest(cur, m).unwrap();
                sb.brain.reset_counts();
                sb.look(None, ACTION_MS);
                post_leak += sb.brain.read_spike_counts()[sb.r.shift.clone()].iter().sum::<u32>();
                let got = sb.read(ACTION_MS).cell;
                if std::env::var("CAINE_WHY").is_ok() {
                    let c = sb.brain.read_spike_counts();
                    let mut r: Vec<(u32, usize)> = (0..map.n()).map(|q| (c[p.wm.slot_range(sb.r.mem.start, q)].iter().sum::<u32>(), q)).collect();
                    r.sort_unstable_by(|a, b| b.cmp(a));
                    // which cells' shifters fired after the pulse
                    let mut sh: Vec<((usize, usize), (i32, i32), u32)> = Vec::new();
                    for mm in 0..MOVES.len() {
                        for q in 0..map.n() {
                            let n: u32 = c[shifters(&sb.r, &p, map.n(), mm, q)].iter().sum();
                            if n > 0 { sh.push((map.cells[q], MOVES[mm], n)); }
                        }
                    }
                    let pool: u32 = c[p.wm.inh_range(sb.r.mem.start)].iter().sum();
                    println!("   move {} {:?}: {:?} -> {:?} got {:?} | mem {:?} {:?} pool {} | shifters after {:?}",
                        k + 1, MOVES[m], map.cells[cur], map.cells[dest], got.map(|g| map.cells[g]),
                        (map.cells[r[0].1], r[0].0), (map.cells[r[1].1], r[1].0), pool, sh);
                }
                if got == Some(dest) {
                    seq_ok[k] += 1;
                } else if got == Some(cur) {
                    seq_stuck[k] += 1;
                }
                cur = dest;
            }
            let _ = (&mut at, &mut double);
        }
        let n_sh = sb.r.shift.len() as f32;
        let hz = |c: u32, ms: f32| c as f32 / n_sh / (ms / 1000.0);
        let pct = |a: usize| (100.0 * a as f32 / held_n.max(1) as f32).round() as i32;
        println!(
            "dm {w_dm:.1} inh {w_inh:.1} wv {w_wv:.1} mv {w_mv:.2} vs {w_vs:.0} sk {w_sk:.1} km {w_km:.0} sls {w_sls:.1} lss {w_lss:.0} ls {w_ls:.0} gate {cd_gate:.0} ms {w_ms:.2} sb {shift_bias:.0} tmem {tau_mem:.0} u {std_u:.2} rec {std_rec:.0} cd {cd_drive:.0} false {false_mem}/20 rest {i_rest:.1} sm {w_sm:.0} rms {remap_ms} n {}: held {held_n:>2}/{reps} | leak write {:.2} hold {:.2} Hz | spikes/move {:.1} after {:.1} | correct by move {:?} stuck {:?}",
            p.shift_n,
            hz(wleak, reps as f32 * (CUE_MS + 150) as f32),
            hz(hleak, held_n.max(1) as f32 * ACTION_MS as f32),
            fire as f32 / (held_n.max(1) * SEQ) as f32,
            post_leak as f32 / (held_n.max(1) * SEQ) as f32,
            seq_ok.iter().map(|&a| pct(a)).collect::<Vec<_>>(),
            seq_stuck.iter().map(|&a| pct(a)).collect::<Vec<_>>(),
        );
    }}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
}
const SEQ: usize = 6;

/// The remapping circuit on its own (no learning), like `--memtest`: write a
/// remembered location from a real retinal image, then fire the corollary
/// discharge of a few random gaze moves and check the memory lands on the
/// right cell each time. Controls: no move (the memory must stay put) and
/// shifters lesioned (the memory must NOT follow).
pub fn remaptest(gpu: &Gpu, seed: u64) {
    if std::env::var("CAINE_REMAP_CAL").is_ok() {
        remapcal(gpu, seed);
        return;
    }
    let map = Map::new(13, 9);
    let p = default_params();
    let mut sb = SpatialBrain::new(gpu, map.clone(), p, seed ^ 0x5A7);
    println!("\n=== remapping: does the memory of where something is move with Caine's gaze? ===");
    println!(
        "brain       : {} neurons, {} synapses  ({}-cell retinotopic memory map; {} shifter cells)",
        sb.wiring.types.len(),
        sb.synapses(),
        map.n(),
        sb.r.shift.len()
    );
    let mut world = OrientWorld::with_mode(map.ew, map.eh, seed ^ 0x77, true);
    let mut rng = Rng::new(seed ^ 0x2E3A);
    let trials = 60;
    let steps = 3;

    // false memories: fresh starts in the dark
    let mut false_mem = 0;
    for _ in 0..20 {
        sb.forget();
        sb.look(None, 1000);
        sb.brain.reset_counts();
        sb.look(None, ACTION_MS);
        false_mem += sb.read(ACTION_MS).cell.is_some() as usize;
    }

    let mut run = |sb: &mut SpatialBrain, moves: bool, label: &str| {
        let (mut wrote, mut ok) = (0usize, vec![0usize; steps]);
        let mut stayed_at_source = 0usize;
        let mut n_eval = 0usize;
        for _ in 0..trials {
            // a cell with room to move: not on the border, not next to the fovea
            let cell = loop {
                let c = (rng.f32() * map.n() as f32) as usize % map.n();
                let (x, y) = map.cells[c];
                let (fx, fy) = (map.ew / 2, map.eh / 2);
                if x >= 2 && y >= 1 && x + 2 < map.ew && y + 1 < map.eh
                    && ((x as i32 - fx as i32).abs() > 2 || (y as i32 - fy as i32).abs() > 1)
                {
                    break c;
                }
            };
            sb.forget();
            let (el, er) = render_at(&mut world, &map, cell);
            sb.look(Some((&el, &er)), CUE_MS);
            sb.look(None, 150);
            sb.brain.reset_counts();
            sb.look(None, ACTION_MS);
            let held = sb.read(ACTION_MS).cell;
            if held != Some(cell) {
                continue;
            }
            wrote += 1;
            n_eval += 1;
            let mut expect = Some(cell);
            let mut path = vec![map.cells[cell]];
            for k in 0..steps {
                let m = if moves {
                    // a move that keeps the target in the map and off the fovea
                    let cur = expect.unwrap();
                    let opts: Vec<usize> = (0..MOVES.len()).filter(|&m| map.dest(cur, m).is_some()).collect();
                    Some(opts[(rng.f32() * opts.len() as f32) as usize % opts.len()])
                } else {
                    None
                };
                sb.remap(m);
                if let Some(m) = m {
                    expect = expect.and_then(|c| map.dest(c, m));
                }
                sb.brain.reset_counts();
                sb.look(None, ACTION_MS);
                let got = sb.read(ACTION_MS).cell;
                if got == expect {
                    ok[k] += 1;
                }
                if let Some(e) = expect {
                    path.push(map.cells[e]);
                }
                if got != expect && std::env::var("CAINE_WHY").is_ok() {
                    println!("   step {} path {:?} got {:?}", k + 1, path, got.map(|g| map.cells[g]));
                }
                if k == steps - 1 && got == Some(cell) {
                    stayed_at_source += 1;
                }
            }
        }
        let pct = |a: usize| 100.0 * a as f32 / n_eval.max(1) as f32;
        println!(
            "{label:<16}: written {wrote}/{trials}  | correct cell after move 1 {:>3.0}%  2 {:>3.0}%  3 {:>3.0}%  | still at the original cell {:>3.0}%",
            pct(ok[0]),
            pct(ok[1]),
            pct(ok[2]),
            pct(stayed_at_source)
        );
        (pct(ok[0]), pct(ok[steps - 1]), pct(stayed_at_source))
    };
    let (m1, m3, _) = run(&mut sb, true, "moves");
    let (_, still3, _) = run(&mut sb, false, "no move (control)");
    sb.lesion_shift = true;
    let (l1, _, lstay) = run(&mut sb, true, "shifters lesioned");
    sb.lesion_shift = false;
    println!("false memory: {false_mem}/20 fresh starts");
    let pass = m1 >= 85.0 && m3 >= 75.0 && still3 >= 85.0 && l1 <= 15.0 && false_mem <= 1;
    println!(
        "verdict: {}",
        if pass {
            "PASS — the remembered location moves with his gaze, by exactly the move, and only because of the corollary discharge"
        } else {
            "CHECK — see above"
        }
    );
    let _ = lstay;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_skips_the_fovea_and_shifts_against_the_move() {
        let map = Map::new(13, 9);
        assert_eq!(map.n(), 13 * 9 - 1);
        assert_eq!(map.cell_at(6, 4), None, "the fovea belongs to fixation");
        let c = map.cell_at(9, 2).unwrap();
        // move right (+h): the image shifts left
        let right = MOVES.iter().position(|&m| m == (1, 0)).unwrap();
        assert_eq!(map.dest(c, right), map.cell_at(8, 2));
        // move up (+v): the image shifts down (higher row)
        let up = MOVES.iter().position(|&m| m == (0, 1)).unwrap();
        assert_eq!(map.dest(c, up), map.cell_at(9, 3));
        // onto the fovea: nothing left to remember there
        let near = map.cell_at(7, 4).unwrap();
        assert_eq!(map.dest(near, right), None);
        // off the edge: gone (moving right shifts the left edge out of view)
        let edge = map.cell_at(0, 0).unwrap();
        assert_eq!(map.dest(edge, right), None);
        let left = MOVES.iter().position(|&m| m == (-1, 0)).unwrap();
        assert_eq!(map.dest(edge, left), map.cell_at(1, 0));
        // offsets round-trip
        for cell in 0..map.n() {
            let (tx, ty) = map.offset(cell);
            assert_eq!(map.cell_of(tx, ty), Some(cell));
        }
    }

    #[test]
    fn moves_match_combos() {
        assert_eq!(move_of(&[0.0, 1.0, 0.0, 0.0]).map(|m| MOVES[m]), Some((1, 0)));
        assert_eq!(move_of(&[1.0, 0.0, 0.0, 1.0]).map(|m| MOVES[m]), Some((-1, -1)));
        assert_eq!(move_of(&[0.0; 4]), None);
    }

    #[test]
    fn shifters_write_only_the_destination() {
        let map = Map::new(13, 9);
        let p = default_params();
        let a = assemble(&map, &p);
        let r = Regions::from(&a);
        let right = MOVES.iter().position(|&m| m == (1, 0)).unwrap();
        let c = map.cell_at(9, 2).unwrap();
        let d = map.dest(c, right).unwrap();
        let sh = shifters(&r, &p, map.n(), right, c);
        let dest_first = p.wm.slot_range(r.mem.start, d).start;
        let inputs: Vec<usize> = (a.conn.offsets[dest_first] as usize..a.conn.offsets[dest_first + 1] as usize)
            .map(|i| a.conn.pre_index[i] as usize)
            .collect();
        assert!(sh.clone().all(|s| inputs.contains(&s)), "shifter (c, right) must write c's left neighbour");
        let src_first = p.wm.slot_range(r.mem.start, c).start;
        let src_in: Vec<usize> = (a.conn.offsets[src_first] as usize..a.conn.offsets[src_first + 1] as usize)
            .map(|i| a.conn.pre_index[i] as usize)
            .collect();
        assert!(!sh.clone().any(|s| src_in.contains(&s)), "and not its own cell");
        assert_eq!(det_cells(&r, &p, c).len(), p.det_n);
    }
}
