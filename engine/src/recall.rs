//! Memory-guided orienting: Caine looks where a target **was**.
//!
//! The classic test of working memory in primates is the oculomotor delayed
//! response: a target flashes, disappears, and only after a delay may the eyes
//! move — to a place that is now empty. A reflex brain has nothing to go on by
//! then. This brain has two routes from eye to gaze:
//!
//! ```text
//!   reflex : retina ─────────────────────────────────────────► gaze  (learned)
//!   memory : retina ─► direction detectors ─► memory map ─────► gaze  (learned)
//!                  (innate, fast)        (innate)   holds after the target is gone
//! ```
//!
//! The retina → memory wiring is innate and retinotopic: 12 direction detectors
//! each listen to the pixels in one 30° direction of the visual field (like the
//! visual layer of the superior colliculus), and each drives the memory slot for
//! its direction. The detectors matter: they have fast synapses and a threshold,
//! so they fire for a real, sustained bright spot but not for scattered noise
//! spikes — wiring pixels straight onto slow memory cells lets them sum the
//! background noise of a whole sector and imagine targets that were never there.
//! The
//! memory itself is the working-memory attractor of `memory.rs` (slow synapses,
//! short-term depression, a thresholded inhibitory pool), now living inside a
//! brain whose sensorimotor cells keep fast synapses (per-type `tau_syn`).
//! What each remembered direction should make Caine *do* is not given: the
//! tutor teaches the memory → gaze wiring with reward, on trials where the
//! target is already gone when Caine acts.
//!
//! **Fixation.** The pixels at the very centre of gaze (the fovea) have no
//! direction; instead they drive *fixation cells* (the rostral pole of the
//! superior colliculus). When the target is foveated they fire, hold the gaze
//! groups still, and cancel the memory map — the target is here now, so there
//! is nothing left to look toward. Trials never foveate the target (it always
//! starts well off-centre), so this matters only in continuous life
//! (`life.rs`), where without it the memory of where the target *was* would
//! keep pushing Caine past it.

use crate::brain::{Brain, BrainScalars, T_FS, T_RS};
use crate::circuit::{Assembled, Circuit};
use crate::gpu::Gpu;
use crate::memory::{self, WmParams};
use crate::rng::Rng;
use crate::sensory::Retina;
use crate::teacher::ActorCritic;
use crate::world::OrientWorld;
use std::f32::consts::TAU;
use std::ops::Range;

/// Gaze groups: left, right, up, down (two independent axis competitions).
pub const K: usize = 4;
const CUE_MS: u32 = 150; // how long the target is shown
const ACTION_MS: u32 = 40; // training: babbled gaze window
const REWARD_MS: u32 = 12; // training: dopamine window
const EVAL_MS: u32 = 60; // probe: Caine's own gaze window
const BABBLE: f32 = 7.0; // drive forced onto the explored gaze group
// Action selection: while one gaze group is explored, the others are held
// below threshold, so only the action actually taken can earn credit (or blame).
// Without it, memory-driven firing of the *right* group during a wrong
// exploration gets punished, and good learning keeps being erased.
const SUPPRESS: f32 = -8.0;
const ABLATE: f32 = -30.0; // drive that silences the memory map (lesion control)
const W_OE: f32 = 0.7; // gaze group -> its inhibitory pool
const W_FB: f32 = 2.5; // inhibitory pool -> the axis partner group
const DISPARITY: f32 = 0.08; // right-eye offset; must match `OrientWorld::render`

/// The nine one-step gaze moves: stay, four single axes, four diagonals.
pub const COMBOS: [[f32; 4]; 9] = [
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
];

/// A gaze move is correct when it captures ≥85% of the best one-step centring
/// available — the same scale-free bar as the embodied orient task.
pub fn is_best_combo(w: &OrientWorld, combo: &[f32; 4]) -> bool {
    let best = COMBOS.iter().map(|c| w.preview(*c)).fold(f32::MIN, f32::max);
    best > 1e-3 && w.preview(*combo) >= 0.85 * best
}

/// Which of `sectors` equal directions (sector 0 centred on "right", counting
/// counter-clockwise) the offset `(ox, oy)` points in.
pub fn direction_of(ox: f32, oy: f32, sectors: usize) -> usize {
    let width = TAU / sectors as f32;
    let a = oy.atan2(ox);
    ((a + 0.5 * width).rem_euclid(TAU) / width) as usize % sectors
}

/// Shape and strengths of the memory-guided orienting brain.
#[derive(Clone, Copy, Debug)]
pub struct RecallParams {
    pub wm: WmParams,         // the memory map (slots = directions)
    pub retina_amp: f32,      // retina gain: on-centre contrast -> pixel-cell current
    pub pix_bias: f32,        // resting bias on pixel cells (≤ 0): quiets dark noise
    pub det_bias: f32,        // resting bias on direction detectors (≤ 0)
    pub w_pd: f32,            // retina pixel -> direction detector (innate, fast, fixed)
    pub w_dm: f32,            // direction detector -> its memory slot (innate, fixed)
    pub dead: f32,            // pixels this near the centre of gaze have no direction
    pub w_init: f32,          // initial retina -> gaze weight (learned)
    pub pix_gain: f32,        // learning-rate gain on retina -> gaze synapses
    pub w_mg0: f32,           // initial memory -> gaze weight (learned)
    pub mg_gain: f32,         // learning-rate gain on memory -> gaze synapses
    pub w_max: f32,           // weight ceiling for learned synapses
    pub fovea: f32,           // pixels this near the centre of gaze drive fixation cells
    pub w_pf: f32,            // foveal pixel -> fixation cell (innate)
    pub fix_bias: f32,        // resting bias on fixation cells (≤ 0)
    pub w_fg: f32,            // fixation -> gaze groups (inhibition, innate)
    pub w_fm: f32,            // fixation -> memory slots (inhibition, innate)
    pub sal: Option<SalienceParams>, // A5 salience stage (None = the A3 brain, unchanged)
}

/// The salience stage (roadmap A5): a priority map in front of the memory.
///
/// The direction detectors stop being independent: each direction gets a few
/// fast inhibitory cells that it drives, and those inhibit the detectors of the
/// *other* directions (sparing their own and, with `spare = 1`, the immediate
/// neighbours: long-range inhibition, as in the superior colliculus). Two
/// blobs then compete before either can write the memory, and the stronger
/// input silences the weaker. All of it is innate and frozen.
#[derive(Clone, Copy, Debug)]
pub struct SalienceParams {
    pub per_dir: usize, // inhibitory cells per direction
    pub w_ds: f32,      // detector -> its direction's inhibitory cells
    pub w_sd: f32,      // inhibitory cell -> detectors of other directions
    pub spare: i32,     // directions within this circular distance are spared (0 = only itself; -1 = none, a global pool)
    pub w_self: f32,    // detector group -> itself (recurrent excitation; 0 = none)
    pub w_top: f32,     // memory slot -> its own direction's detectors (top-down bias; 0 = none)
    pub surround: f32,  // retinal surround weight (1.0 = the A3 retina)
    pub bias: f32,      // resting bias on the inhibitory cells
}

/// Neuron index layout: pixels (both eyes), gaze groups, gaze inhibitory
/// pools, direction detectors, the memory map (slots, then its pool), then
/// the fixation cells.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub ew: usize,
    pub eh: usize,
    pub n_eye: usize,
    pub n_pix: usize,
    pub out_n: usize,
    pub k_inh: usize,
    pub det_n: usize, // detector cells per direction
    pub det_base: usize,
    pub mem_base: usize,
    pub fix_n: usize,
    pub fix_base: usize,
    pub sal_n: usize, // salience-stage inhibitory cells (0 = no stage); placed last
    pub sal_base: usize,
    pub n: usize,
}

impl Layout {
    /// The same layout with a salience stage of `n` cells appended after the
    /// fixation cells (every other index is unchanged).
    pub fn with_salience(mut self, n: usize) -> Self {
        self.sal_base = self.fix_base + self.fix_n;
        self.sal_n = n;
        self.n = self.sal_base + n;
        self
    }
    pub fn sal(&self) -> Range<usize> {
        self.sal_base..self.sal_base + self.sal_n
    }
    pub fn new(
        ew: usize,
        eh: usize,
        out_n: usize,
        k_inh: usize,
        det_n: usize,
        fix_n: usize,
        wm: &WmParams,
    ) -> Self {
        let n_eye = ew * eh;
        let n_pix = 2 * n_eye;
        let det_base = n_pix + K * out_n + K * k_inh;
        let mem_base = det_base + wm.slots * det_n;
        let fix_base = mem_base + wm.n();
        let n = fix_base + fix_n;
        Layout { ew, eh, n_eye, n_pix, out_n, k_inh, det_n, det_base, mem_base, fix_n, fix_base, sal_n: 0, sal_base: n, n }
    }
    pub fn fix(&self) -> Range<usize> {
        self.fix_base..self.fix_base + self.fix_n
    }
    #[cfg(test)]
    pub fn det(&self, d: usize) -> Range<usize> {
        let lo = self.det_base + d * self.det_n;
        lo..lo + self.det_n
    }
    pub fn grp(&self, g: usize) -> Range<usize> {
        let lo = self.n_pix + g * self.out_n;
        lo..lo + self.out_n
    }
}

/// Wire the brain as named regions (see `circuit.rs`). Regions, in order:
/// `eye_l`, `eye_r` (pixel cells), `gaze0..3` (left/right/up/down groups),
/// `gaze_inh0..3` (their inhibitory pools), `det0..` (one detector group per
/// direction), `memory` (the memory map: slots, then its pool), `fixation`.
pub fn assemble(l: &Layout, p: &RecallParams) -> Assembled {
    let wm = &p.wm;
    let mut c = Circuit::new();
    let eye_l = c.region("eye_l", l.n_eye, T_RS);
    let eye_r = c.region("eye_r", l.n_eye, T_RS);
    let grp: Vec<_> = (0..K).map(|g| c.region(&format!("gaze{g}"), l.out_n, T_RS)).collect();
    let inh: Vec<_> = (0..K).map(|g| c.region(&format!("gaze_inh{g}"), l.k_inh, T_FS)).collect();
    let det: Vec<_> = (0..wm.slots).map(|d| c.region(&format!("det{d}"), l.det_n, T_RS)).collect();
    let mem = c.region_typed("memory", &memory::type_ids(wm));
    let fix = c.region("fixation", l.fix_n, T_FS);
    debug_assert_eq!((eye_r.end, det[0].start, mem.start, c.n()), (l.n_pix, l.det_base, l.mem_base, l.n));
    let pixels = eye_l.start..eye_r.end;
    let slots = mem.start..mem.start + wm.n_mem();
    for g in 0..K {
        for post in grp[g].clone() {
            // reflex route: every pixel of both eyes (learned)
            c.all_to_all(pixels.clone(), post..post + 1, p.w_init, p.pix_gain);
            // memory route: every memory slot (learned)
            c.all_to_all(slots.clone(), post..post + 1, p.w_mg0, p.mg_gain);
            // two-axis competition: inhibited only by the axis partner's pool
            c.all_to_all(inh[g ^ 1].clone(), post..post + 1, -W_FB, 0.0);
        }
        c.all_to_all(grp[g].clone(), inh[g].clone(), W_OE, 0.0);
    }
    // the memory attractor itself (fixed)
    c.edges(memory::edges(wm, mem.start as u32), 0.0);
    // innate retinotopic map: each pixel excites the detectors of its direction,
    // and each direction's detectors excite that direction's memory slot
    for d in 0..wm.slots {
        c.all_to_all(det[d].clone(), wm.slot_range(mem.start, d), p.w_dm, 0.0);
    }
    for (eye, cells) in [(0, &eye_l), (1, &eye_r)] {
        let disp = if eye == 1 { DISPARITY } else { 0.0 };
        for y in 0..l.eh {
            for x in 0..l.ew {
                let ox = x as f32 / (l.ew - 1) as f32 * 2.0 - 1.0 - disp;
                let oy = 1.0 - y as f32 / (l.eh - 1) as f32 * 2.0;
                let pre = cells.start + y * l.ew + x;
                if ox.hypot(oy) < p.fovea {
                    c.all_to_all(pre..pre + 1, fix.clone(), p.w_pf, 0.0);
                }
                if ox.hypot(oy) < p.dead {
                    continue;
                }
                let d = direction_of(ox, oy, wm.slots);
                c.all_to_all(pre..pre + 1, det[d].clone(), p.w_pd, 0.0);
            }
        }
    }
    // fixation: hold the gaze still and cancel the pending memory-guided move
    for g in grp.iter() {
        c.all_to_all(fix.clone(), g.clone(), -p.w_fg, 0.0);
    }
    c.all_to_all(fix.clone(), slots.clone(), -p.w_fm, 0.0);
    if let Some(s) = &p.sal {
        // salience: the direction detectors compete before they write the memory
        assert_eq!(l.sal_n, wm.slots * s.per_dir, "layout salience size must match its params");
        let sal = c.region("salience", l.sal_n, T_FS);
        debug_assert_eq!(sal.start, l.sal_base);
        let n_dir = wm.slots;
        for d in 0..n_dir {
            let own = sal.start + d * s.per_dir..sal.start + (d + 1) * s.per_dir;
            c.all_to_all(det[d].clone(), own.clone(), s.w_ds, 0.0);
            for e in 0..n_dir {
                let dist = (d + n_dir - e) % n_dir;
                if dist.min(n_dir - dist) as i32 > s.spare {
                    c.all_to_all(own.clone(), det[e].clone(), -s.w_sd, 0.0);
                }
            }
            if s.w_self > 0.0 {
                c.all_to_all(det[d].clone(), det[d].clone(), s.w_self, 0.0);
            }
            if s.w_top > 0.0 {
                c.all_to_all(wm.slot_range(mem.start, d), det[d].clone(), s.w_top, 0.0);
            }
        }
    }
    c.build()
}

/// What Caine did in one response window.
#[derive(Clone, Copy, Debug)]
pub struct Response {
    pub combo: [f32; 4],    // the gaze move the body executes
    pub slot: Option<usize>, // the direction the memory map holds (if any)
    pub fixating: bool,      // the fixation cells are firing (target foveated)
}

/// The memory-guided orienting brain on the GPU, plus its input buffer.
pub struct RecallBrain {
    pub brain: Brain,
    pub wiring: Assembled, // regions, connectivity and learning-rate mask
    sc: BrainScalars,
    pub lesion_fix: bool, // control: silence the fixation cells
    lesion_sal: bool,     // control: the salience cells' output synapses are cut (`set_salience_lesion`)
    pub l: Layout,
    pub p: RecallParams,
    retina: Retina,
    i_ext: Vec<f32>,
}

impl RecallBrain {
    pub fn new(gpu: &Gpu, l: Layout, p: RecallParams, seed: u64) -> Self {
        let wiring = assemble(&l, &p);
        let sc = BrainScalars {
            dt: 1.0,
            syn_scale: 1.0,
            tau_syn: 5.0,       // sensorimotor cells: fast synapses
            tau_syn_slow: 120.0, // memory cells: slow, NMDA-like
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
            std_u: 0.3, // short-term depression on memory cells
            std_tau_rec: 300.0,
            receptor_mode: false,
        };
        let brain = Brain::new_masked(
            &gpu.device,
            &gpu.queue,
            l.n as u32,
            &wiring.types,
            &wiring.conn,
            sc,
            seed,
            Some(&wiring.mask),
        );
        let mut retina = Retina::new(l.ew, l.eh, p.retina_amp);
        if let Some(s) = &p.sal {
            retina.surround = s.surround;
        }
        RecallBrain { brain, wiring, sc, lesion_fix: false, lesion_sal: false, l, p, retina, i_ext: vec![0.0; l.n] }
    }

    /// Persist the whole brain: wiring, learned weights, learning-rate mask,
    /// region map and current activity (snapshot v4).
    pub fn save(&self, path: &str, seed: u64) -> std::io::Result<()> {
        let state = self.brain.read_state();
        let positions = vec![[0.0f32; 3]; self.l.n]; // no 3D layout for this brain
        crate::snapshot::save(
            path,
            self.l.n as u32,
            seed,
            &self.sc,
            &self.wiring.types,
            &positions,
            &self.wiring.conn,
            &state,
            &self.wiring.regions,
        )
    }

    /// Resume a saved brain as the brain Caine lives with (`live_params`).
    ///
    /// The same brain resumes exactly (weights, mask and activity). A brain
    /// saved by an older or smaller build *grows* into this one instead
    /// (`carry_weights`): every learned synapse whose two ends still exist in
    /// a region of the same name and size keeps its weight, and new circuits
    /// start from their innate wiring, like development adding a new stage
    /// to a brain that has already lived. Activity starts fresh after a growth.
    pub fn load(gpu: &Gpu, path: &str) -> std::io::Result<Self> {
        let (l, p) = live_params();
        Self::load_as(gpu, path, l, p)
    }

    /// `load`, into the brain built from `l`, `p`.
    pub fn load_as(gpu: &Gpu, path: &str, l: Layout, p: RecallParams) -> std::io::Result<Self> {
        let mut snap = crate::snapshot::load(path)?;
        let rb = RecallBrain::new(gpu, l, p, snap.seed);
        let bad = |why: String| Err(std::io::Error::new(std::io::ErrorKind::InvalidData, why));
        let same = snap.n as usize == l.n
            && snap.offsets == rb.wiring.conn.offsets
            && snap.pre_index == rb.wiring.conn.pre_index
            && (snap.regions.is_empty() || snap.regions == rb.wiring.regions);
        if !same && !snap.regions.is_empty() {
            let mut fresh = rb.brain.read_state();
            let g = carry_weights(
                &rb.wiring.regions,
                &rb.wiring.conn.offsets,
                &rb.wiring.conn.pre_index,
                &snap.regions,
                &snap.offsets,
                &snap.pre_index,
                &snap.state.weight,
                &mut fresh.weight,
            );
            if g.carried == 0 {
                return bad(format!(
                    "snapshot shares no learned synapse with this engine's brain ({} regions there, none matching here)",
                    snap.regions.len()
                ));
            }
            println!(
                "grown       : {path} -> this brain: kept {} of its {} synapses' weights; {} new synapses start innate ({} neurons -> {})",
                g.carried,
                snap.pre_index.len(),
                fresh.weight.len() - g.carried,
                snap.n,
                l.n
            );
            rb.brain.restore(&fresh);
            return Ok(rb);
        }
        if snap.n as usize != l.n {
            return bad(format!(
                "snapshot has {} neurons, this engine's memory-guided orienting brain has {} \
                 (saved by an older build — e.g. before the fixation cells; retrain with --recall --save)",
                snap.n, l.n
            ));
        }
        if snap.offsets != rb.wiring.conn.offsets || snap.pre_index != rb.wiring.conn.pre_index {
            return bad("snapshot wiring differs from this engine's memory-guided orienting brain \
                        (same size, different synapses; retrain with --recall --save)"
                .to_string());
        }
        // Snapshots older than v4 carry no region map and no learning-rate
        // mask (they load with the mask all 1). With identical wiring they are
        // the same brain: keep this engine's mask, or every innate, frozen
        // pathway would wake up plastic.
        let legacy = snap.regions.is_empty();
        if !legacy && snap.regions != rb.wiring.regions {
            return bad("snapshot region map differs from this engine's brain".to_string());
        }
        if legacy {
            snap.state.plastic_mask = rb.wiring.mask.clone();
        }
        rb.brain.restore(&snap.state);
        Ok(rb)
    }

    pub fn synapses(&self) -> usize {
        self.wiring.conn.synapses()
    }
}

/// What `carry_weights` kept.
#[derive(Debug, PartialEq)]
pub struct Carried {
    pub carried: usize, // new synapses that took an old learned weight
}

/// Grow an old brain's learned weights into a new wiring. A neuron maps
/// across when it sits in a region with the same name and the same size in
/// both brains (index by offset in the region); a new synapse takes the old
/// weight when both its ends map and the old brain had that exact synapse.
/// Everything else keeps the value already in `new_weight` (its innate init).
/// Both connectivities are post-major CSR (`offsets` by post, `pre_index`).
pub fn carry_weights(
    new_regions: &[crate::circuit::Region],
    new_offsets: &[u32],
    new_pre: &[u32],
    old_regions: &[crate::circuit::Region],
    old_offsets: &[u32],
    old_pre: &[u32],
    old_weight: &[f32],
    new_weight: &mut [f32],
) -> Carried {
    let n_new = new_offsets.len() - 1;
    let mut to_old = vec![u32::MAX; n_new];
    for r in new_regions {
        if let Some(o) = old_regions.iter().find(|o| o.name == r.name && o.range.len() == r.range.len()) {
            for (k, i) in r.range.clone().enumerate() {
                to_old[i] = (o.range.start + k) as u32;
            }
        }
    }
    let mut carried = 0;
    for post in 0..n_new {
        let op = to_old[post];
        if op == u32::MAX {
            continue;
        }
        let (olo, ohi) = (old_offsets[op as usize] as usize, old_offsets[op as usize + 1] as usize);
        for s in new_offsets[post] as usize..new_offsets[post + 1] as usize {
            let opre = to_old[new_pre[s] as usize];
            if opre == u32::MAX {
                continue;
            }
            if let Some(k) = old_pre[olo..ohi].iter().position(|&x| x == opre) {
                new_weight[s] = old_weight[olo + k];
                carried += 1;
            }
        }
    }
    Carried { carried }
}

impl RecallBrain {
    /// Drive: what the eyes see (`None` = darkness), an optional babbled gaze
    /// group, and the memory map at rest — or silenced (`ablate`).
    fn set_input(&mut self, see: Option<&OrientWorld>, babble: Option<usize>, ablate: bool) {
        let imgs = see.map(|w| w.render());
        self.set_input_eyes(imgs.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())), babble, ablate);
    }

    /// As `set_input`, from raw eye images (grayscale [0,1], row-major, row 0
    /// at the top) — e.g. Caine's two cameras in Unity.
    fn set_input_eyes(&mut self, eyes: Option<(&[f32], &[f32])>, babble: Option<usize>, ablate: bool) {
        let l = self.l;
        self.i_ext.fill(0.0);
        if let Some((el, er)) = eyes {
            self.retina.encode(el, &mut self.i_ext[0..l.n_eye]);
            self.retina.encode(er, &mut self.i_ext[l.n_eye..l.n_pix]);
        }
        for v in self.i_ext[..l.n_pix].iter_mut() {
            *v += self.p.pix_bias;
        }
        for v in self.i_ext[l.det_base..l.mem_base].iter_mut() {
            *v = self.p.det_bias;
        }
        let fix_drive = if self.lesion_fix { ABLATE } else { self.p.fix_bias };
        for v in self.i_ext[l.fix()].iter_mut() {
            *v = fix_drive;
        }
        if let Some(s) = &self.p.sal {
            for v in self.i_ext[l.sal()].iter_mut() {
                *v = s.bias;
            }
        }
        if let Some(a) = babble {
            for g in 0..K {
                let drive = if g == a { BABBLE } else { SUPPRESS };
                for v in self.i_ext[l.grp(g)].iter_mut() {
                    *v = drive;
                }
            }
        }
        memory::write_input(&self.p.wm, l.mem_base, None, &mut self.i_ext);
        if ablate {
            for v in self.i_ext[l.mem_base..l.mem_base + self.p.wm.n_mem()].iter_mut() {
                *v = ABLATE;
            }
        }
        self.brain.set_i_ext(&self.i_ext);
    }

    /// Lesion control for the salience stage: cut every synapse the salience
    /// cells make (their inhibition of the detectors), or put them back. The
    /// cells keep firing but reach nothing. Silencing them with a negative
    /// drive does not work: a synchronous detector volley (8 cells x 8) punches
    /// through -30 (they kept ~17 Hz, enough to still protect the memory), and
    /// a drive strong enough to stop that makes the Izhikevich integration
    /// blow up (the cells then fire every step). The stage is innate and
    /// frozen, so restoring writes back exactly the wired weights.
    pub fn set_salience_lesion(&mut self, on: bool) {
        if self.p.sal.is_none() || self.lesion_sal == on {
            return;
        }
        let mut st = self.brain.read_state();
        let conn = &self.wiring.conn;
        let sal = self.l.sal();
        for i in 0..conn.synapses() {
            if sal.contains(&(conn.pre_index[i] as usize)) {
                st.weight[i] = if on { 0.0 } else { conn.weight[i] };
            }
        }
        self.brain.restore(&st);
        self.lesion_sal = on;
    }

    /// A fresh start: all activity back to rest (nothing held in memory), the
    /// learned wiring kept.
    pub fn forget(&mut self) {
        self.brain.clear_activity();
    }

    /// Let time pass in darkness (nothing shown, memory free to hold).
    pub fn dark(&mut self, ms: u32) {
        self.set_input(None, None, false);
        self.brain.step_network(ms);
    }

    /// One delayed-response trial: show the target for `CUE_MS`, hide it for
    /// `delay` ms (or keep it visible if `visible`), then a response window.
    /// With `babble = Some(g)` the window is a plastic training window with gaze
    /// group `g` explored; otherwise Caine's own gaze is read out (no learning).
    pub fn trial(
        &mut self,
        w: &OrientWorld,
        delay: u32,
        visible: bool,
        ablate: bool,
        babble: Option<usize>,
    ) -> Response {
        self.set_input(Some(w), None, ablate);
        self.brain.step_network(CUE_MS);
        let during = if visible { Some(w) } else { None };
        if delay > 0 {
            self.set_input(during, None, ablate);
            self.brain.step_network(delay);
        }
        self.set_input(during, babble, ablate);
        self.brain.reset_counts();
        let window = if babble.is_some() {
            self.brain.reset_elig();
            self.brain.reset_traces();
            self.brain.set_reward(0.0);
            self.brain.step_learn(ACTION_MS);
            ACTION_MS
        } else {
            self.brain.step_network(EVAL_MS);
            EVAL_MS
        };
        self.read_response(window)
    }

    /// Hand the tutor's dopamine to the synapses that were just eligible. The
    /// gaze groups stay held below threshold meanwhile: the memory keeps
    /// driving the *right* group, and if it fired now it would soak up the
    /// dopamine meant for the move actually tried (punished whenever that move
    /// was wrong). Only the action window's eligibility should be credited.
    pub fn reinforce(&mut self, dopamine: f32) {
        self.reinforce_seeing(None, false, dopamine);
    }

    /// As `reinforce`, with the eyes open (continuous life: the world does not
    /// go dark while dopamine arrives).
    pub fn reinforce_seeing(&mut self, see: Option<&OrientWorld>, ablate: bool, dopamine: f32) {
        let imgs = see.map(|w| w.render());
        self.reinforce_eyes(imgs.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())), ablate, dopamine);
    }

    /// As `reinforce_seeing`, from raw eye images.
    pub fn reinforce_eyes(&mut self, eyes: Option<(&[f32], &[f32])>, ablate: bool, dopamine: f32) {
        self.set_input_eyes(eyes, None, ablate);
        for g in 0..K {
            for v in self.i_ext[self.l.grp(g)].iter_mut() {
                *v = SUPPRESS;
            }
        }
        self.brain.set_i_ext(&self.i_ext);
        self.brain.set_reward(dopamine);
        self.brain.step_learn(REWARD_MS);
        self.brain.set_reward(0.0);
    }

    /// One control cycle of continuous life: the eyes see `see` (`None` =
    /// nothing visible), Caine's own gaze is read out (or group `babble` is
    /// explored), and the synapses that took part become eligible for the
    /// dopamine that follows. Nothing is reset: memory and activity carry on.
    pub fn live_cycle(&mut self, see: Option<&OrientWorld>, babble: Option<usize>, ablate: bool) -> Response {
        let imgs = see.map(|w| w.render());
        self.live_cycle_eyes(imgs.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())), babble, ablate)
    }

    /// As `live_cycle`, from raw eye images.
    pub fn live_cycle_eyes(
        &mut self,
        eyes: Option<(&[f32], &[f32])>,
        babble: Option<usize>,
        ablate: bool,
    ) -> Response {
        self.set_input_eyes(eyes, babble, ablate);
        self.brain.reset_counts();
        self.brain.reset_elig();
        self.brain.reset_traces();
        self.brain.set_reward(0.0);
        self.brain.step_learn(ACTION_MS);
        self.read_response(ACTION_MS)
    }

    /// Mean weight of the two learned routes onto the gaze groups:
    /// (retina -> gaze, memory -> gaze).
    pub fn route_means(&self) -> (f32, f32) {
        let conn = &self.wiring.conn;
        let w = self.brain.read_weights();
        let (mut pix, mut np, mut mem, mut nm) = (0.0f32, 0usize, 0.0f32, 0usize);
        let mem_end = self.l.mem_base + self.p.wm.n_mem();
        for g in 0..K {
            for post in self.l.grp(g) {
                for i in conn.offsets[post] as usize..conn.offsets[post + 1] as usize {
                    let pre = conn.pre_index[i] as usize;
                    if pre < self.l.n_pix {
                        pix += w[i];
                        np += 1;
                    } else if pre >= self.l.mem_base && pre < mem_end {
                        mem += w[i];
                        nm += 1;
                    }
                }
            }
        }
        (pix / np.max(1) as f32, mem / nm.max(1) as f32)
    }

    /// The learned memory -> gaze wiring: mean weight from each memory slot
    /// (direction) onto each gaze group (left, right, up, down).
    pub fn readout(&self) -> Vec<[f32; K]> {
        let conn = &self.wiring.conn;
        let w = self.brain.read_weights();
        let wm = &self.p.wm;
        let mut m = vec![[0.0f32; K]; wm.slots];
        let mut cnt = vec![[0u32; K]; wm.slots];
        for g in 0..K {
            for post in self.l.grp(g) {
                for i in conn.offsets[post] as usize..conn.offsets[post + 1] as usize {
                    let pre = conn.pre_index[i] as usize;
                    if pre >= self.l.mem_base && pre < self.l.mem_base + wm.n_mem() {
                        let s = (pre - self.l.mem_base) / wm.per_slot;
                        m[s][g] += w[i];
                        cnt[s][g] += 1;
                    }
                }
            }
        }
        for s in 0..wm.slots {
            for g in 0..K {
                m[s][g] /= cnt[s][g].max(1) as f32;
            }
        }
        m
    }

    fn read_response(&self, window_ms: u32) -> Response {
        let counts = self.brain.read_spike_counts();
        let l = &self.l;
        let mut gc = [0u32; K];
        for (g, c) in gc.iter_mut().enumerate() {
            *c = counts[l.grp(g)].iter().sum();
        }
        let min_spikes = (l.out_n / 3) as u32;
        let mut combo = [0.0f32; 4];
        if gc[0].max(gc[1]) >= min_spikes {
            combo[if gc[0] >= gc[1] { 0 } else { 1 }] = 1.0;
        }
        if gc[2].max(gc[3]) >= min_spikes {
            combo[if gc[2] >= gc[3] { 2 } else { 3 }] = 1.0;
        }
        let wm = &self.p.wm;
        let (mut best, mut best_s) = (0u32, 0usize);
        for s in 0..wm.slots {
            let c: u32 = counts[wm.slot_range(l.mem_base, s)].iter().sum();
            if c > best {
                best = c;
                best_s = s;
            }
        }
        let mem_hz = best as f32 / wm.per_slot as f32 / (window_ms as f32 / 1000.0);
        // a slot "holds" a memory when it fires like an ignited assembly (>15 Hz)
        let slot = if mem_hz > 15.0 { Some(best_s) } else { None };
        let fix: u32 = counts[l.fix()].iter().sum();
        let fixating = fix as f32 / l.fix_n as f32 / (window_ms as f32 / 1000.0) > 20.0;
        Response { combo, slot, fixating }
    }
}

/// Default operating point. How it was found (development sweeps, 2026-12-15):
///
/// * **Detectors, not raw pixels, write the memory.** Wiring ~18 pixels of a
///   sector straight onto slow memory cells summed their background noise over
///   120 ms and ignited slots with nothing shown — and two such false memories
///   then blocked every real cue (the target's own slot got 0 spikes).
/// * **The retina must be loud and the dark quiet.** At the old retina gain (16)
///   a target drives pixel cells only to ~threshold; gain 64 plus resting biases
///   on pixels (−2) and detectors (−4) gives detectors ~99% on-target and
///   ~0 Hz in the dark. A detector weight of 8 let one stray pixel spike fire a
///   whole detector group in sync and ignite a slot (false memory in 24/30 fresh
///   starts); 6 gives 1/30 with the cue still writing within ±1 slot ~90%.
///   Neighbouring settings (weight 5/8, bias −3/−4, write 0.8–1.2) score alike.
/// * **Ceiling.** Hand-wiring the memory → gaze readout reaches ~87–90% after a
///   second of darkness (memory-map errors + 30° quantization); learning gets
///   to ~85%.
/// * **Learning rates.** Memory cells fire persistently, so their synapses build
///   eligibility fast: their learning-rate gain is 0.3 (pixels 0.5).
/// The brain Caine lives with (`--mind`, `--life`): the memory-guided
/// orienting brain (A3, `default_params`) plus the A5 salience stage, so two
/// things in view compete before one is remembered. `--recall` still trains
/// and measures the A3 brain; a brain it saves grows into this one on load.
pub fn live_params() -> (Layout, RecallParams) {
    let (l, p) = default_params();
    with_salience(l, p, default_salience())
}

pub fn default_params() -> (Layout, RecallParams) {
    let wm = WmParams {
        slots: 12,
        per_slot: 20,
        inh: 12,
        w_rec: 2.0,
        w_inh: 0.5,
        w_me: 0.1,
        i_write: 0.0, // written by the retina, not by an external current
        i_gate: 0.0,
        i_rest: -3.0,
    };
    let p = RecallParams {
        wm,
        retina_amp: 64.0,
        pix_bias: -2.0,
        det_bias: -4.0,
        w_pd: 6.0,
        w_dm: 1.0,
        dead: 0.2,
        w_init: 0.1,
        pix_gain: 0.5,
        w_mg0: 0.1,
        mg_gain: 0.3,
        w_max: 6.0,
        fovea: 0.12,
        w_pf: 6.0,
        fix_bias: -4.0,
        w_fg: 3.0,
        w_fm: 1.0,
        sal: None,
    };
    (Layout::new(13, 9, 24, 10, 8, 8, &wm), p)
}

/// The A3 brain plus a salience stage `s` (layout grows by its cells, at the end).
pub fn with_salience(l: Layout, mut p: RecallParams, s: SalienceParams) -> (Layout, RecallParams) {
    p.sal = Some(s);
    (l.with_salience(p.wm.slots * s.per_dir), p)
}

/// Scores of a brain on the delayed-response task.
pub struct Scores {
    pub visible: f32,
    pub mem: Vec<(u32, f32)>, // (delay ms, accuracy)
    pub recall: f32,          // memory map holds the target's direction (±1 slot) after 1 s
    pub lesioned: f32,        // accuracy at 1 s with the memory map silenced
    pub still: f32,           // fraction of "nothing was shown" trials where Caine stays put
    pub false_mem: f32,       // ...of those, a memory slot ignited on its own
}

impl Scores {
    /// Accuracy after a 1 s delay.
    pub fn mem1(&self) -> f32 {
        self.mem.iter().find(|(d, _)| *d == 1000).map(|x| x.1).unwrap_or(0.0)
    }
}

fn accuracy(
    rb: &mut RecallBrain,
    reps: usize,
    delay: u32,
    visible: bool,
    ablate: bool,
    seed: u64,
) -> (f32, f32) {
    accuracy_cluttered(rb, reps, delay, visible, ablate, 0.0, seed)
}

/// As `accuracy`, with a dimmer distractor blob (`distractor` × the target's
/// brightness) shown alongside the target. Only centring the TRUE target counts.
fn accuracy_cluttered(
    rb: &mut RecallBrain,
    reps: usize,
    delay: u32,
    visible: bool,
    ablate: bool,
    distractor: f32,
    seed: u64,
) -> (f32, f32) {
    let mut w = OrientWorld::with_mode(rb.l.ew, rb.l.eh, seed, true);
    w.set_distractor(distractor);
    let (mut ok, mut rec) = (0usize, 0usize);
    let slots = rb.p.wm.slots;
    for _ in 0..reps {
        w.respawn();
        let r = rb.trial(&w, delay, visible, ablate, None);
        if is_best_combo(&w, &r.combo) {
            ok += 1;
        }
        let want = direction_of(w.tx, w.ty, slots);
        if let Some(s) = r.slot {
            let d = (s + slots - want) % slots;
            if d <= 1 || d == slots - 1 {
                rec += 1;
            }
        }
    }
    (ok as f32 / reps as f32, rec as f32 / reps as f32)
}

pub fn score(rb: &mut RecallBrain, reps: usize, rng: &mut Rng) -> Scores {
    let mut seed = || rng.f32().to_bits() as u64;
    let (visible, _) = accuracy(rb, reps, 0, true, false, seed());
    let mut mem = Vec::new();
    let mut recall = 0.0;
    for d in [500u32, 1000, 2000] {
        let (a, r) = accuracy(rb, reps, d, false, false, seed());
        if d == 1000 {
            recall = r;
        }
        mem.push((d, a));
    }
    let (lesioned, _) = accuracy(rb, reps, 1000, false, true, seed());
    // Nothing shown: wipe the memory, wait a second in the dark, then look.
    let (mut still, mut false_mem) = (0usize, 0usize);
    for _ in 0..reps {
        rb.forget();
        rb.dark(1000);
        rb.set_input(None, None, false);
        rb.brain.reset_counts();
        rb.brain.step_network(EVAL_MS);
        let r = rb.read_response(EVAL_MS);
        if r.combo == [0.0; 4] {
            still += 1;
        }
        if r.slot.is_some() {
            false_mem += 1;
        }
    }
    let n = reps as f32;
    Scores { visible, mem, recall, lesioned, still: still as f32 / n, false_mem: false_mem as f32 / n }
}

/// Print a score battery on two lines.
pub fn print_scores(tag: &str, s: &Scores) {
    let mem: Vec<String> =
        s.mem.iter().map(|(d, a)| format!("{:.1}s {:>3.0}%", *d as f32 / 1000.0, a * 100.0)).collect();
    println!(
        "{tag:<7}: visible {:>3.0}%   from memory: {}   memory lesioned (1s) {:>3.0}%",
        s.visible * 100.0,
        mem.join("  "),
        s.lesioned * 100.0
    );
    println!(
        "         memory map holds the target's direction after 1 s: {:.0}%   nothing shown -> stays still {:.0}% (false memory {:.0}%)",
        s.recall * 100.0,
        s.still * 100.0,
        s.false_mem * 100.0
    );
}

/// Teach the brain with the tutor: 12,000 delayed-response trials, half with
/// the target visible, half with it hidden 0.3–1 s before Caine may move.
pub fn train(rb: &mut RecallBrain, seed: u64, eval_rng: &mut Rng) {
    train_for(rb, seed, 12000, eval_rng);
}

/// As `train`, with a chosen number of trials (the dopamine taper still
/// spans the second half).
pub fn train_for(rb: &mut RecallBrain, seed: u64, trials: usize, eval_rng: &mut Rng) {
    let mut tutor = ActorCritic::new(4, 24, K, 0.03, 0.9, 1.0, seed ^ 0xDEE9);
    let mut rng = Rng::new(seed ^ 0x2EC4_7EAC);
    let mut live = OrientWorld::with_mode(rb.l.ew, rb.l.eh, seed ^ 0xA_C710, true);
    let block = 1000usize;
    println!("training    : {trials} trials (half visible, half with the target hidden 0.3-1 s before Caine may move;");
    println!("              dopamine tapers to 20% over the second half so learning settles)");
    let mut block_reward = 0.0f32;
    for t in 0..trials {
        live.respawn();
        let state = live.state();
        let visible = rng.f32() < 0.5;
        let delay = if visible { 0 } else { 300 + (rng.f32() * 700.0) as u32 };
        let action = (rng.f32() * K as f32) as usize % K;
        rb.trial(&live, delay, visible, false, Some(action));
        let mut act4 = [0.0f32; 4];
        act4[action] = 1.0;
        let reward = live.step(act4);
        block_reward += reward;
        tutor.teach(&state, action, reward, None);
        // Dopamine = the tutor's estimate of what this move is worth compared
        // with *not moving* (which always earns exactly 0). Measuring it against
        // the mean of all four moves instead makes mediocre moves look good —
        // the terrible opposite move drags the mean down — so a straight-right
        // target would also teach "up" and "down", and learning drifts.
        let mut dopamine = tutor.q(&state)[action].clamp(-1.0, 1.0);
        if t >= trials / 2 {
            // Settle: dopamine tapers from full strength to 20% over the second
            // half (learning-rate annealing); without it the readout keeps
            // drifting between ~50% and ~80% instead of converging.
            let f = (t - trials / 2) as f32 / (trials - trials / 2) as f32;
            dopamine *= 1.0 - 0.8 * f;
        }
        rb.reinforce(dopamine);
        if (t + 1) % block == 0 {
            let (vis, _) = accuracy(rb, 40, 0, true, false, eval_rng.f32().to_bits() as u64);
            let (mem, rec) = accuracy(rb, 40, 1000, false, false, eval_rng.f32().to_bits() as u64);
            println!(
                "  trial {:>5}  visible {:>3.0}%   from memory (1s) {:>3.0}%   map holds direction {:>3.0}%   mean reward {:+.2}",
                t + 1,
                vis * 100.0,
                mem * 100.0,
                rec * 100.0,
                block_reward / block as f32
            );
            block_reward = 0.0;
        }
    }
}

/// The experiment: train Caine (via the tutor) on delayed-response trials and
/// test whether he looks where the target was — with a lesion control.
pub fn experiment(gpu: &Gpu, seed: u64, save: Option<&str>) {
    let (l, p) = default_params();
    let mut rb = RecallBrain::new(gpu, l, p, seed ^ 0x2EC4);
    println!("\n=== memory-guided orienting: Caine looks where a target WAS ===");
    println!(
        "brain       : {} neurons, {} synapses  (2x{}x{} retinas -> {} gaze groups; {}-direction memory map, {} cells)",
        l.n,
        rb.synapses(),
        l.ew,
        l.eh,
        K,
        p.wm.slots,
        p.wm.n()
    );
    println!("task        : target shown {CUE_MS} ms, then hidden; Caine may only move after the delay");

    let mut eval_rng = Rng::new(seed ^ 0xE7A1);
    let reps = 80;
    let before = score(&mut rb, reps, &mut eval_rng);
    print_scores("before", &before);
    train(&mut rb, seed, &mut eval_rng);

    let after = score(&mut rb, 200, &mut eval_rng);
    println!();
    print_scores("after", &after);
    // Clutter (a generalization probe; training never shows a distractor): a
    // dimmer blob appears with the target. The memory map is winner-take-all, so
    // it should keep the brighter, true target — selection by competition.
    let mut clutter = Vec::new();
    for amp in [0.35f32, 0.6] {
        let (vis, _) = accuracy_cluttered(&mut rb, 200, 0, true, false, amp, eval_rng.f32().to_bits() as u64);
        let (mem, rec) = accuracy_cluttered(&mut rb, 200, 1000, false, false, amp, eval_rng.f32().to_bits() as u64);
        clutter.push(format!(
            "{amp:.2}x distractor: visible {:.0}%, from memory {:.0}% (map kept the true target {:.0}%)",
            vis * 100.0,
            mem * 100.0,
            rec * 100.0
        ));
    }
    println!("clutter: {}", clutter.join("   |   "));
    println!("learned memory -> gaze wiring (mean weight; direction 0 = right, counter-clockwise, 30° apart):");
    for (s, row) in rb.readout().iter().enumerate() {
        println!(
            "   {:>3}°  left {:>4.2}  right {:>4.2}  up {:>4.2}  down {:>4.2}",
            s * 360 / p.wm.slots,
            row[0],
            row[1],
            row[2],
            row[3]
        );
    }
    if let Some(path) = save {
        match rb.save(path, seed) {
            Ok(()) => println!("saved brain : {path}"),
            Err(e) => eprintln!("save failed : {path}: {e}"),
        }
    }
    let (mem1, mem1_before) = (after.mem1(), before.mem1());
    let pass = mem1 >= 0.6
        && mem1 > mem1_before + 0.3
        && after.lesioned <= 0.15
        && after.visible >= 0.6
        && after.still >= 0.9;
    println!(
        "verdict: {}",
        if pass {
            "PASS — Caine looks where the target was, and it is the memory that does it (lesion it and he can't)"
        } else {
            "CHECK — see the scores above"
        }
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// A5 — salience: which of two blobs gets written into the memory map.
// ─────────────────────────────────────────────────────────────────────────────

fn circ_dist(a: usize, b: usize, n: usize) -> usize {
    let d = (a + n - b) % n;
    d.min(n - d)
}

/// How a cue gets written. Only innate wiring is involved (retina → detectors
/// → memory map; the salience stage if present), so this is meaningful on an
/// untrained brain. Each trial: target (+ distractor) shown for `CUE_MS`, then
/// `delay` ms of darkness, then the memory map is read.
#[derive(Clone, Copy, Debug, Default)]
pub struct WriteProbe {
    pub kept: f32,    // the map holds the true target's direction (±1 slot)
    pub took: f32,    // ...the distractor's direction instead
    pub empty: f32,   // nothing held
    pub d_share: f32, // during the cue: distractor detectors' share of target+distractor detector spikes
    pub t_hz: f32,    // during the cue: mean rate of the target direction's detectors
    pub s_hz: f32,    // during the cue: mean rate of the target direction's salience cells (0 if no stage)
}

pub fn write_probe(rb: &mut RecallBrain, reps: usize, amp: f32, delay: u32, seed: u64) -> WriteProbe {
    let mut w = OrientWorld::with_mode(rb.l.ew, rb.l.eh, seed, true);
    w.set_distractor(amp);
    let slots = rb.p.wm.slots;
    let det = |c: &[u32], d: usize, l: &Layout| -> u32 {
        let lo = l.det_base + d * l.det_n;
        c[lo..lo + l.det_n].iter().sum()
    };
    let (mut kept, mut took, mut empty) = (0usize, 0usize, 0usize);
    let (mut share, mut n_share, mut t_hz, mut s_hz) = (0.0f32, 0usize, 0.0f32, 0.0f32);
    let per_dir = rb.p.sal.map_or(0, |s| s.per_dir);
    for _ in 0..reps {
        w.respawn();
        rb.set_input(Some(&w), None, false);
        rb.brain.reset_counts();
        rb.brain.step_network(CUE_MS);
        let c = rb.brain.read_spike_counts();
        let want = direction_of(w.tx, w.ty, slots);
        let tc = det(&c, want, &rb.l);
        t_hz += tc as f32 / rb.l.det_n as f32 / (CUE_MS as f32 / 1000.0);
        if per_dir > 0 {
            let lo = rb.l.sal_base + want * per_dir;
            let sc: u32 = c[lo..lo + per_dir].iter().sum();
            s_hz += sc as f32 / per_dir as f32 / (CUE_MS as f32 / 1000.0);
        }
        let dist_dir = w.distractor().map(|(x, y)| direction_of(x, y, slots));
        if let Some(dd) = dist_dir {
            if circ_dist(dd, want, slots) >= 2 {
                let dc = det(&c, dd, &rb.l);
                if tc + dc > 0 {
                    share += dc as f32 / (tc + dc) as f32;
                    n_share += 1;
                }
            }
        }
        rb.set_input(None, None, false);
        rb.brain.step_network(delay);
        rb.brain.reset_counts();
        rb.brain.step_network(EVAL_MS);
        let r = rb.read_response(EVAL_MS);
        match r.slot {
            None => empty += 1,
            Some(s) if circ_dist(s, want, slots) <= 1 => kept += 1,
            Some(s) if dist_dir.is_some_and(|dd| circ_dist(s, dd, slots) <= 1) => took += 1,
            Some(_) => {}
        }
    }
    let n = reps as f32;
    WriteProbe {
        kept: kept as f32 / n,
        took: took as f32 / n,
        empty: empty as f32 / n,
        d_share: if n_share > 0 { share / n_share as f32 } else { 0.0 },
        t_hz: t_hz / n,
        s_hz: s_hz / n,
    }
}

/// One row of the A5 battery: gaze accuracy and what the memory map kept, at
/// one distractor brightness.
#[derive(Clone, Copy, Debug)]
pub struct ClutterRow {
    pub amp: f32,
    pub visible: f32, // target in view when Caine moves
    pub reflex: f32,  // ...with the memory map silenced (the reflex route alone)
    pub memory: f32,  // target hidden 1 s before Caine may move
    pub kept: f32,    // after that second, the map holds the true target's direction (±1)
}

fn clutter_rows(rb: &mut RecallBrain, reps: usize, seed: u64) -> Vec<ClutterRow> {
    let mut rng = Rng::new(seed);
    let mut next = || rng.f32().to_bits() as u64;
    [0.0f32, 0.35, 0.6]
        .iter()
        .map(|&amp| {
            let (visible, _) = accuracy_cluttered(rb, reps, 0, true, false, amp, next());
            let (reflex, _) = accuracy_cluttered(rb, reps, 0, true, true, amp, next());
            let (memory, kept) = accuracy_cluttered(rb, reps, 1000, false, false, amp, next());
            ClutterRow { amp, visible, reflex, memory, kept }
        })
        .collect()
}

fn print_rows(tag: &str, rows: &[ClutterRow]) {
    for r in rows {
        println!(
            "  {tag:<16} {:>4.2}x   visible {:>3.0}%  (reflex only {:>3.0}%)   from memory (1s) {:>3.0}%   map kept the target {:>3.0}%",
            r.amp,
            r.visible * 100.0,
            r.reflex * 100.0,
            r.memory * 100.0,
            r.kept * 100.0
        );
    }
}

/// Nothing shown: does Caine stay still, and does a memory ignite on its own?
fn quiet_check(rb: &mut RecallBrain, reps: usize) -> (f32, f32) {
    let (mut still, mut false_mem) = (0usize, 0usize);
    for _ in 0..reps {
        rb.forget();
        rb.dark(1000);
        rb.set_input(None, None, false);
        rb.brain.reset_counts();
        rb.brain.step_network(EVAL_MS);
        let r = rb.read_response(EVAL_MS);
        still += (r.combo == [0.0; 4]) as usize;
        false_mem += r.slot.is_some() as usize;
    }
    (still as f32 / reps as f32, false_mem as f32 / reps as f32)
}

/// The salience stage's operating point. How it was found (innate write probe,
/// `salience_sweep`, 2026-12-24; untrained brains, 2 seeds x 60 trials, 1 s
/// delay; "map kept the target" at no distractor / 0.35x / 0.60x):
///
/// * **A3 fails by forgetting both blobs, not by keeping the wrong one**:
///   89 / 89 / 58%, and at 0.60x the map is *empty* 31% of the time (it held
///   the distractor only 4%). Two driven slots push the memory's own pool over
///   threshold, and clear-and-load then evicts both.
/// * **The salience cells must actually fire.** At detector -> salience weight
///   2 they reach ~16 Hz (83% at 0.60x); at 8, ~44 Hz: 88 / 91 / 85%.
/// * Stronger inhibition (6) or drive (12) lets noise pick the winner more often
///   (0.60x: 76-77%, more distractor captures); a tonic bias on the salience
///   cells inhibits every detector at rest (63%); self-recurrence in the
///   detectors (1.5) and sparing ±2 neighbours score like the default (85 / 82%).
/// * A stronger retinal surround (1.2) starves the detectors (~5 Hz) and breaks
///   the write everywhere (21-27%), with or without the stage.
pub fn default_salience() -> SalienceParams {
    SalienceParams { per_dir: 4, w_ds: 8.0, w_sd: 3.0, spare: 1, w_self: 0.0, w_top: 0.0, surround: 1.0, bias: 0.0 }
}

/// Roadmap A5: does a salience stage let the brighter (true) target win the
/// memory write and the gaze when a dimmer distractor is shown with it?
///
/// Results (2026-12-24; seeds 1, 7, 42; 4000 tutor trials per arm, none with
/// a distractor; 200 test trials per cell; 1 s delay):
///
/// | 0.60x distractor        | A3          | A5          | A5, stage lesioned |
/// |-------------------------|-------------|-------------|--------------------|
/// | map kept target, untrained | 48/42/55 | 83/83/85    | 48/42/55 (= A3)    |
/// | map kept target, trained   | 44/45/48 | 80/78/80    | 58/39/52           |
/// | from memory (1 s)          | 10/13/12 | 26/18/23    | 21/8/18            |
///
/// With no distractor nothing got worse on the map (kept 87/92/88 -> 86/92/86)
/// or from memory (20/28/18 -> 29/20/20); visible gaze was 2-6 points lower
/// on all three seeds (39 -> 35% mean), which is within per-cell noise but
/// consistent. At 0.35x the arms tie. False memories 3/6/2 -> 2/5/1%.
/// The stage mostly cures A3's "empty" failure (untrained, 0.60x: 46/38/32%
/// empty -> 0/0/2%); captures by the distractor barely change (4/16/10 ->
/// 9/10/4%). Visible gaze with a distractor does not improve: the reflex route
/// bypasses the stage. 4000 trials leave the gaze readout undertrained (A3
/// reaches ~85% from memory at 12000), so the gaze numbers are low for both
/// arms; at 1500 trials neither arm learned the gaze at all (~2%).
pub fn salience_experiment(gpu: &Gpu, seed: u64, trials: usize) {
    let (l0, p0) = default_params();
    let (l1, p1) = with_salience(l0, p0, default_salience());
    println!("\n=== A5 salience: with a distractor in view, which blob does Caine remember and look at? ===");
    println!("stage       : {:?}", p1.sal.unwrap());
    println!("brains      : A3 {} neurons / A5 {} neurons (+{} salience cells)", l0.n, l1.n, l1.sal_n);

    let reps = 200;
    let probe_reps = 100;
    println!("\n-- how the cue is written (innate wiring only; untrained brains; {probe_reps} trials per row, 1 s delay) --");
    for (tag, l, p, lesion) in [("A3", l0, p0, false), ("A5", l1, p1, false), ("A5, stage lesioned", l1, p1, true)] {
        let mut rb = RecallBrain::new(gpu, l, p, seed ^ 0x2EC4);
        rb.set_salience_lesion(lesion);
        for amp in [0.0f32, 0.35, 0.6] {
            let w = write_probe(&mut rb, probe_reps, amp, 1000, seed ^ 0x5A11 ^ amp.to_bits() as u64);
            println!(
                "  {tag:<18} {amp:>4.2}x  map kept target {:>3.0}%  took distractor {:>3.0}%  empty {:>3.0}%   cue: target detectors {:>3.0} Hz (its salience cells {:>3.0} Hz), distractor share {:>3.0}%",
                w.kept * 100.0,
                w.took * 100.0,
                w.empty * 100.0,
                w.t_hz,
                w.s_hz,
                w.d_share * 100.0
            );
        }
    }

    println!("\n-- trained: both arms get the same {trials} tutor trials (no distractor in training), then the same tests --");
    let mut summary = Vec::new();
    for (tag, l, p) in [("A3", l0, p0), ("A5", l1, p1)] {
        let mut rb = RecallBrain::new(gpu, l, p, seed ^ 0x2EC4);
        let mut eval_rng = Rng::new(seed ^ 0xE7A1);
        println!("[{tag}]");
        train_for(&mut rb, seed, trials, &mut eval_rng);
        let rows = clutter_rows(&mut rb, reps, seed ^ 0xC1A7);
        print_rows(tag, &rows);
        let (still, false_mem) = quiet_check(&mut rb, reps / 2);
        println!("  {tag:<16} nothing shown -> stays still {:.0}% (false memory {:.0}%)", still * 100.0, false_mem * 100.0);
        summary.push((tag.to_string(), rows.clone()));
        if p.sal.is_some() {
            rb.set_salience_lesion(true);
            let rows = clutter_rows(&mut rb, reps, seed ^ 0xC1A7);
            print_rows("A5, stage lesioned", &rows);
            summary.push(("A5, stage lesioned".to_string(), rows));
            rb.set_salience_lesion(false);
        }
    }
    println!("\nsummary (seed {seed:#x}, {trials} training trials per arm, {reps} test trials per cell):");
    println!("  {:<20} {:>22} {:>22} {:>22}", "", "no distractor", "0.35x distractor", "0.60x distractor");
    println!("  {:<20} {:>22} {:>22} {:>22}", "", "vis / mem / kept", "vis / mem / kept", "vis / mem / kept");
    for (tag, rows) in &summary {
        let cells: Vec<String> = rows
            .iter()
            .map(|r| format!("{:>3.0} / {:>3.0} / {:>3.0}", r.visible * 100.0, r.memory * 100.0, r.kept * 100.0))
            .collect();
        println!("  {tag:<20} {:>22} {:>22} {:>22}", cells[0], cells[1], cells[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Growth: the A3 brain's wiring is a strict subset of the live brain's
    /// (salience appended last), so every A3 synapse carries over and only
    /// the salience stage's own synapses start innate.
    #[test]
    fn a3_brain_grows_into_the_live_brain_keeping_every_synapse() {
        let (l0, p0) = default_params();
        let (l1, p1) = live_params();
        let (old, new) = (assemble(&l0, &p0), assemble(&l1, &p1));
        assert!(l1.n > l0.n);
        let learned: Vec<f32> = (0..old.conn.weight.len()).map(|i| 1000.0 + i as f32).collect();
        let mut w = new.conn.weight.clone();
        let g = carry_weights(
            &new.regions,
            &new.conn.offsets,
            &new.conn.pre_index,
            &old.regions,
            &old.conn.offsets,
            &old.conn.pre_index,
            &learned,
            &mut w,
        );
        assert_eq!(g.carried, old.conn.weight.len(), "every learned synapse kept");
        let tagged = w.iter().filter(|&&x| x >= 1000.0).count();
        assert_eq!(tagged, old.conn.weight.len());
        // the salience stage keeps its innate weights
        let sal = new.regions.iter().find(|r| r.name == "salience").unwrap().range.clone();
        for post in 0..l1.n {
            for s in new.conn.offsets[post] as usize..new.conn.offsets[post + 1] as usize {
                let pre = new.conn.pre_index[s] as usize;
                if sal.contains(&pre) || sal.contains(&post) {
                    assert_eq!(w[s], new.conn.weight[s]);
                }
            }
        }
    }

    /// A region that changed size doesn't map; synapses into it start innate.
    #[test]
    fn carry_weights_skips_resized_regions() {
        use crate::circuit::Region;
        // old: a(0..2) -> b(2..3); new: a(0..2) -> b(2..4) (b grew)
        let old_r = vec![Region { name: "a".into(), range: 0..2 }, Region { name: "b".into(), range: 2..3 }];
        let new_r = vec![Region { name: "a".into(), range: 0..2 }, Region { name: "b".into(), range: 2..4 }];
        // old CSR (post-major): post 2 <- pre 0, 1
        let (oo, op, ow) = (vec![0u32, 0, 0, 2], vec![0u32, 1], vec![5.0f32, 6.0]);
        // new: posts 2, 3 <- pre 0, 1; plus a <-> a synapse post 1 <- pre 0
        let (no, np) = (vec![0u32, 0, 1, 3, 5], vec![0u32, 0, 1, 0, 1]);
        let mut w = vec![0.5f32; 5];
        let g = carry_weights(&new_r, &no, &np, &old_r, &oo, &op, &ow, &mut w);
        assert_eq!(g.carried, 0);
        assert_eq!(w, vec![0.5; 5]);
        // same sizes: the a -> b synapses carry, the new a -> a one doesn't exist in old
        let new_r2 = vec![Region { name: "a".into(), range: 0..2 }, Region { name: "b".into(), range: 2..3 }];
        let (no2, np2) = (vec![0u32, 0, 1, 3], vec![0u32, 0, 1]);
        let mut w2 = vec![0.5f32; 3];
        let g2 = carry_weights(&new_r2, &no2, &np2, &old_r, &oo, &op, &ow, &mut w2);
        assert_eq!(g2.carried, 2);
        assert_eq!(w2, vec![0.5, 5.0, 6.0]);
    }

    /// Development probe for the salience stage (needs the GPU; run by hand):
    /// `CAINE_SAL="off;4,2,3,1,0,0,1,0" cargo test --release salience_sweep -- --ignored --nocapture`
    /// Each config: per_dir, w_ds, w_sd, spare, w_self, w_top, surround, bias.
    /// Optional: CAINE_REPS (default 100), CAINE_DELAY ms (300), CAINE_SEEDS ("1,2,3").
    #[test]
    #[ignore]
    fn salience_sweep() {
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
        let reps: usize = env("CAINE_REPS", "100").parse().unwrap();
        let lesion = env("CAINE_LESION", "0") == "1";
        let delay: u32 = env("CAINE_DELAY", "300").parse().unwrap();
        let seeds: Vec<u64> = env("CAINE_SEEDS", "1,2,3").split(',').map(|x| x.trim().parse().unwrap()).collect();
        let gpu = Gpu::new();
        for cfg in env("CAINE_SAL", "off").split(';') {
            let (l0, p0) = default_params();
            let (l, p) = if cfg.trim() == "off" {
                (l0, p0)
            } else {
                let v: Vec<f32> = cfg.split(',').map(|x| x.trim().parse().unwrap()).collect();
                let s = SalienceParams {
                    per_dir: v[0] as usize,
                    w_ds: v[1],
                    w_sd: v[2],
                    spare: v[3] as i32,
                    w_self: v[4],
                    w_top: v[5],
                    surround: v[6],
                    bias: v[7],
                };
                with_salience(l0, p0, s)
            };
            let mut acc = [WriteProbe::default(); 3];
            for &seed in &seeds {
                let mut rb = RecallBrain::new(&gpu, l, p, seed ^ 0x2EC4);
                rb.set_salience_lesion(lesion);
                for (i, amp) in [0.0f32, 0.35, 0.6].into_iter().enumerate() {
                    let w = write_probe(&mut rb, reps, amp, delay, seed ^ 0x5A11 ^ amp.to_bits() as u64);
                    acc[i].kept += w.kept;
                    acc[i].took += w.took;
                    acc[i].empty += w.empty;
                    acc[i].d_share += w.d_share;
                    acc[i].t_hz += w.t_hz;
                    acc[i].s_hz += w.s_hz;
                }
            }
            let k = seeds.len() as f32;
            let row: Vec<String> = acc
                .iter()
                .map(|w| {
                    format!(
                        "kept {:>3.0} took {:>3.0} empty {:>3.0} share {:>3.0} hz {:>3.0}/{:>3.0}",
                        w.kept / k * 100.0,
                        w.took / k * 100.0,
                        w.empty / k * 100.0,
                        w.d_share / k * 100.0,
                        w.t_hz / k,
                        w.s_hz / k
                    )
                })
                .collect();
            println!("[{cfg:<28}] 0x: {} | .35x: {} | .6x: {}", row[0], row[1], row[2]);
        }
    }

    #[test]
    fn directions_cover_the_circle() {
        assert_eq!(direction_of(1.0, 0.0, 12), 0); // right
        assert_eq!(direction_of(0.0, 1.0, 12), 3); // up
        assert_eq!(direction_of(-1.0, 0.0, 12), 6); // left
        assert_eq!(direction_of(0.0, -1.0, 12), 9); // down
        assert_eq!(direction_of(1.0, -0.01, 12), 0); // just below "right" is still right
        assert_eq!(direction_of(0.87, 0.5, 12), 1); // 30°
    }

    #[test]
    fn recall_brain_wiring_is_sane() {
        let (l, p) = default_params();
        let a = assemble(&l, &p);
        let (conn, mask, types) = (&a.conn, &a.mask, &a.types);
        assert_eq!(types.len(), l.n);
        assert_eq!(a.region("memory").start, l.mem_base);
        assert_eq!(mask.len(), conn.synapses());
        // only the two gaze routes learn; everything else is frozen
        for post in 0..l.n {
            let lo = conn.offsets[post] as usize;
            let hi = conn.offsets[post + 1] as usize;
            let is_gaze = (0..K).any(|g| l.grp(g).contains(&post));
            for s in lo..hi {
                let pre = conn.pre_index[s] as usize;
                if mask[s] != 0.0 {
                    assert!(is_gaze, "only gaze cells may have learning synapses");
                    assert!(pre < l.n_pix || pre >= l.mem_base, "learned input must be retina or memory");
                }
                if (types[pre] & 1) == 1 {
                    assert!(conn.weight[s] < 0.0, "inhibitory cells must inhibit");
                } else {
                    assert!(conn.weight[s] >= 0.0, "excitatory cells must excite");
                }
            }
        }
        // every direction is covered: its detectors hear some pixel, and its
        // memory slot hears its own detectors (and no other direction's)
        let inputs = |post: usize| -> Vec<usize> {
            (conn.offsets[post] as usize..conn.offsets[post + 1] as usize)
                .map(|i| conn.pre_index[i] as usize)
                .collect()
        };
        for d in 0..p.wm.slots {
            assert!(inputs(l.det(d).start).iter().any(|&pre| pre < l.n_pix), "direction {d} sees nothing");
            let slot_in = inputs(p.wm.slot_range(l.mem_base, d).start);
            for other in 0..p.wm.slots {
                let hears = l.det(other).any(|c| slot_in.contains(&c));
                assert_eq!(hears, other == d, "slot {d} / detectors {other} wiring");
            }
        }
        // the fovea drives fixation, and fixation reaches every gaze group
        let fix_in = inputs(l.fix_base);
        assert!(!fix_in.is_empty() && fix_in.iter().all(|&pre| pre < l.n_pix), "fixation hears only the fovea");
        for g in 0..K {
            assert!(inputs(l.grp(g).start).contains(&l.fix_base), "fixation holds gaze group {g}");
        }
    }

    #[test]
    fn salience_stage_is_additive_and_long_range() {
        let (l0, p0) = default_params();
        let base = assemble(&l0, &p0);
        let s = default_salience();
        let (l, p) = with_salience(l0, p0, s);
        let a = assemble(&l, &p);
        // every A3 neuron keeps its index and type; the stage is appended last
        assert_eq!(&a.types[..l0.n], &base.types[..]);
        assert_eq!(&a.regions[..base.regions.len()], &base.regions[..]);
        assert_eq!(a.region("salience"), l.sal());
        assert_eq!(l.sal_base, l0.n);
        assert!(a.types[l.sal()].iter().all(|&t| t == T_FS), "salience cells are fast inhibitory cells");
        let conn = &a.conn;
        let inputs = |post: usize| -> Vec<(usize, f32, f32)> {
            (conn.offsets[post] as usize..conn.offsets[post + 1] as usize)
                .map(|i| (conn.pre_index[i] as usize, conn.weight[i], a.mask[i]))
                .collect()
        };
        let slots = p.wm.slots;
        for d in 0..slots {
            // a detector is inhibited by the salience cells of every direction
            // farther than `spare` away, and by none nearer (itself included)
            let det_in = inputs(l.det(d).start);
            for e in 0..slots {
                let cells = l.sal_base + e * s.per_dir..l.sal_base + (e + 1) * s.per_dir;
                let hit = det_in.iter().filter(|(pre, _, _)| cells.contains(pre)).count();
                let far = circ_dist(d, e, slots) as i32 > s.spare;
                assert_eq!(hit, if far { s.per_dir } else { 0 }, "detector {d} <- salience {e}");
            }
            // the salience cells of direction d hear only direction d's detectors
            let sal_in = inputs(l.sal_base + d * s.per_dir);
            assert!(sal_in.iter().all(|(pre, w, _)| l.det(d).contains(pre) && *w > 0.0));
            assert_eq!(sal_in.len(), l.det_n);
        }
        // innate and frozen: nothing touching the stage learns
        for post in 0..l.n {
            for (pre, w, m) in inputs(post) {
                if l.sal().contains(&pre) || l.sal().contains(&post) {
                    assert_eq!(m, 0.0, "salience synapses are innate");
                }
                if l.sal().contains(&pre) {
                    assert!(w < 0.0, "salience cells only inhibit");
                }
            }
        }
    }
}
