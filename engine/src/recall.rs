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

use crate::brain::{Brain, BrainScalars, Connectivity, T_FS, T_RS};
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
    pub w_mg0: f32,           // initial memory -> gaze weight (learned)
    pub mg_gain: f32,         // learning-rate gain on memory -> gaze synapses
    pub w_max: f32,           // weight ceiling for learned synapses
    pub oracle: Option<f32>,  // calibration: hand-wire memory -> gaze at this weight
}

/// Neuron index layout: pixels (both eyes), gaze groups, gaze inhibitory
/// pools, direction detectors, then the memory map (slots, then its pool).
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
    pub n: usize,
}

impl Layout {
    pub fn new(ew: usize, eh: usize, out_n: usize, k_inh: usize, det_n: usize, wm: &WmParams) -> Self {
        let n_eye = ew * eh;
        let n_pix = 2 * n_eye;
        let det_base = n_pix + K * out_n + K * k_inh;
        let mem_base = det_base + wm.slots * det_n;
        Layout { ew, eh, n_eye, n_pix, out_n, k_inh, det_n, det_base, mem_base, n: mem_base + wm.n() }
    }
    pub fn det(&self, d: usize) -> Range<usize> {
        let lo = self.det_base + d * self.det_n;
        lo..lo + self.det_n
    }
    pub fn grp(&self, g: usize) -> Range<usize> {
        let lo = self.n_pix + g * self.out_n;
        lo..lo + self.out_n
    }
    pub fn inh(&self, g: usize) -> Range<usize> {
        let lo = self.n_pix + K * self.out_n + g * self.k_inh;
        lo..lo + self.k_inh
    }
}

/// Hand-wired "right answer" for calibration only: which gaze groups a slot's
/// centre direction calls for (a 30° slot can mean a single axis or a diagonal).
fn oracle_drives(slot: usize, slots: usize, g: usize) -> bool {
    let a = slot as f32 * TAU / slots as f32;
    let (c, s) = (a.cos(), a.sin());
    match g {
        0 => c < -0.3,
        1 => c > 0.3,
        2 => s > 0.3,
        _ => s < -0.3,
    }
}

/// Wire the brain. Returns the connectivity, the per-synapse plasticity gain
/// (aligned with the CSC order) and the neuron types.
pub fn build(l: &Layout, p: &RecallParams) -> (Connectivity, Vec<f32>, Vec<u32>) {
    let wm = &p.wm;
    // (post, pre, weight, learning-rate gain)
    let mut e: Vec<(u32, u32, f32, f32)> = Vec::new();
    for g in 0..K {
        for post in l.grp(g) {
            let post = post as u32;
            // reflex route: every pixel of both eyes (learned)
            for pre in 0..l.n_pix {
                e.push((post, pre as u32, p.w_init, 1.0));
            }
            // memory route: every memory slot (learned, unless calibrating)
            for s in 0..wm.slots {
                let (w, gain) = match p.oracle {
                    Some(wo) => (if oracle_drives(s, wm.slots, g) { wo } else { 0.0 }, 0.0),
                    None => (p.w_mg0, p.mg_gain),
                };
                for pre in wm.slot_range(l.mem_base, s) {
                    e.push((post, pre as u32, w, gain));
                }
            }
            // two-axis competition: inhibited only by the axis partner's pool
            for pre in l.inh(g ^ 1) {
                e.push((post, pre as u32, -W_FB, 0.0));
            }
        }
        for post in l.inh(g) {
            for pre in l.grp(g) {
                e.push((post as u32, pre as u32, W_OE, 0.0));
            }
        }
    }
    // the memory attractor itself (fixed)
    for (post, pre, w) in memory::edges(wm, l.mem_base as u32) {
        e.push((post, pre, w, 0.0));
    }
    // innate retinotopic map: each pixel excites the detectors of its direction,
    // and each direction's detectors excite that direction's memory slot
    for d in 0..wm.slots {
        for post in wm.slot_range(l.mem_base, d) {
            for pre in l.det(d) {
                e.push((post as u32, pre as u32, p.w_dm, 0.0));
            }
        }
    }
    for eye in 0..2 {
        let disp = if eye == 1 { DISPARITY } else { 0.0 };
        for y in 0..l.eh {
            for x in 0..l.ew {
                let ox = x as f32 / (l.ew - 1) as f32 * 2.0 - 1.0 - disp;
                let oy = 1.0 - y as f32 / (l.eh - 1) as f32 * 2.0;
                if ox.hypot(oy) < p.dead {
                    continue;
                }
                let d = direction_of(ox, oy, wm.slots);
                let pre = (eye * l.n_eye + y * l.ew + x) as u32;
                for post in l.det(d) {
                    e.push((post as u32, pre, p.w_pd, 0.0));
                }
            }
        }
    }
    e.sort_by_key(|x| x.0); // stable: per-post order (and so the mask) is kept
    let mask: Vec<f32> = e.iter().map(|x| x.3).collect();
    let conn = Connectivity::from_edges(l.n, e.iter().map(|x| (x.0, x.1, x.2)).collect());
    let mut t = vec![T_RS; l.n];
    for g in 0..K {
        for i in l.inh(g) {
            t[i] = T_FS;
        }
    }
    t[l.mem_base..].copy_from_slice(&memory::type_ids(wm));
    (conn, mask, t)
}

/// What Caine did in one response window.
#[derive(Clone, Copy, Debug)]
pub struct Response {
    pub gc: [u32; K],       // spikes per gaze group
    pub combo: [f32; 4],    // the gaze move the body executes
    pub slot: Option<usize>, // the direction the memory map holds (if any)
    pub mem_hz: f32,        // firing rate of the most active slot
}

/// The memory-guided orienting brain on the GPU, plus its input buffer.
pub struct RecallBrain {
    pub brain: Brain,
    pub l: Layout,
    pub p: RecallParams,
    retina: Retina,
    i_ext: Vec<f32>,
}

impl RecallBrain {
    pub fn new(gpu: &Gpu, l: Layout, p: RecallParams, seed: u64) -> Self {
        let (conn, mask, types) = build(&l, &p);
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
        };
        let brain =
            Brain::new_masked(&gpu.device, &gpu.queue, l.n as u32, &types, &conn, sc, seed, Some(&mask));
        RecallBrain { brain, l, p, retina: Retina::new(l.ew, l.eh, p.retina_amp), i_ext: vec![0.0; l.n] }
    }

    pub fn synapses(&self) -> usize {
        build(&self.l, &self.p).0.synapses()
    }

    /// Drive: what the eyes see (`None` = darkness), an optional babbled gaze
    /// group, and the memory map at rest — or silenced (`ablate`).
    fn set_input(&mut self, see: Option<&OrientWorld>, babble: Option<usize>, ablate: bool) {
        let l = self.l;
        self.i_ext.fill(0.0);
        if let Some(w) = see {
            let (el, er) = w.render();
            self.retina.encode(&el, &mut self.i_ext[0..l.n_eye]);
            self.retina.encode(&er, &mut self.i_ext[l.n_eye..l.n_pix]);
        }
        for v in self.i_ext[..l.n_pix].iter_mut() {
            *v += self.p.pix_bias;
        }
        for v in self.i_ext[l.det_base..l.mem_base].iter_mut() {
            *v = self.p.det_bias;
        }
        if let Some(a) = babble {
            for v in self.i_ext[l.grp(a)].iter_mut() {
                *v = BABBLE;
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

    /// Silence the memory map for `ms` (a "fresh start": nothing held).
    pub fn forget(&mut self, ms: u32) {
        self.set_input(None, None, true);
        self.brain.step_network(ms);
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

    /// Hand the tutor's dopamine to the synapses that were just eligible.
    pub fn reinforce(&mut self, dopamine: f32) {
        self.set_input(None, None, false);
        self.brain.set_reward(dopamine);
        self.brain.step_learn(REWARD_MS);
        self.brain.set_reward(0.0);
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
        Response { gc, combo, slot, mem_hz }
    }
}

/// Default operating point (see `experiment` for how it is checked).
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
        retina_amp: 40.0,
        pix_bias: -1.0,
        det_bias: -1.0,
        w_pd: 3.0,
        w_dm: 1.0,
        dead: 0.2,
        w_init: 0.1,
        w_mg0: 0.1,
        mg_gain: 0.1,
        w_max: 6.0,
        oracle: None,
    };
    (Layout::new(13, 9, 24, 10, 8, &wm), p)
}

/// Scores of a brain on the delayed-response task.
struct Scores {
    visible: f32,
    mem: Vec<(u32, f32)>, // (delay ms, accuracy)
    recall: f32,          // memory map holds the target's direction (±1 slot) after 1 s
    lesioned: f32,        // accuracy at 1 s with the memory map silenced
    still: f32,           // fraction of "nothing was shown" trials where Caine stays put
}

fn accuracy(
    rb: &mut RecallBrain,
    reps: usize,
    delay: u32,
    visible: bool,
    ablate: bool,
    seed: u64,
) -> (f32, f32) {
    let mut w = OrientWorld::with_mode(rb.l.ew, rb.l.eh, seed, true);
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

fn score(rb: &mut RecallBrain, reps: usize, rng: &mut Rng) -> Scores {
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
    let mut still = 0usize;
    for _ in 0..reps {
        rb.forget(200);
        rb.dark(1000);
        rb.set_input(None, None, false);
        rb.brain.reset_counts();
        rb.brain.step_network(EVAL_MS);
        let r = rb.read_response(EVAL_MS);
        if r.combo == [0.0; 4] {
            still += 1;
        }
    }
    Scores { visible, mem, recall, lesioned, still: still as f32 / reps as f32 }
}

/// Calibration (development aid, `CAINE_RECALL_CAL=1`): does a flash of the
/// target write the right slot, and how strong must memory -> gaze be?
pub fn calibrate(gpu: &Gpu, seed: u64) {
    let (l, base) = default_params();
    let slots = base.wm.slots;
    // sums of spike counts per direction for a neuron-range family
    let per_dir = |c: &[u32], r: &dyn Fn(usize) -> Range<usize>| -> Vec<u32> {
        (0..slots).map(|d| c[r(d)].iter().sum()).collect()
    };
    let w_pds: Vec<f32> = std::env::var("CAINE_PD")
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or(vec![1.5, 2.0, 3.0, 4.0, 6.0]);
    let amps: Vec<f32> = std::env::var("CAINE_AMP")
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or(vec![base.retina_amp]);
    let dbs: Vec<f32> = std::env::var("CAINE_DB")
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or(vec![base.det_bias]);
    let w_dms: Vec<f32> = std::env::var("CAINE_DM")
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or(vec![0.5, 1.0, 2.0]);
    println!("calibration: detectors (cue {CUE_MS} ms) and memory writes (then 1 s dark)");
    for &det_bias in &dbs {
    for &retina_amp in &amps {
    for &w_pd in &w_pds {
        for &w_dm in &w_dms {
            let p = RecallParams { retina_amp, w_pd, w_dm, det_bias, oracle: Some(0.0), ..base };
            let mut rb = RecallBrain::new(gpu, l, p, seed);
            // detector noise floor and spontaneous memory in the dark
            rb.brain.reset_counts();
            rb.dark(2000);
            let c = rb.brain.read_spike_counts();
            let det_dark: u32 = c[l.det_base..l.mem_base].iter().sum();
            let mem_dark: u32 = c[l.mem_base..l.mem_base + p.wm.n_mem()].iter().sum();
            let mut w = OrientWorld::with_mode(l.ew, l.eh, seed ^ 0xCA1, true);
            let (mut exact, mut near, mut none, mut hz, mut sel) = (0, 0, 0, 0.0f32, 0.0f32);
            let mut on_hz = 0.0f32;
            let reps: usize = std::env::var("CAINE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
            for _ in 0..reps {
                w.respawn();
                let want = direction_of(w.tx, w.ty, slots);
                rb.set_input(Some(&w), None, false);
                rb.brain.reset_counts();
                rb.brain.step_network(CUE_MS);
                let dc = per_dir(&rb.brain.read_spike_counts(), &|d| l.det(d));
                let tot: u32 = dc.iter().sum();
                let mine = dc[want] + dc[(want + 1) % slots] + dc[(want + slots - 1) % slots];
                on_hz += dc[want] as f32 / l.det_n as f32 / (CUE_MS as f32 / 1000.0);
                sel += if tot > 0 { mine as f32 / tot as f32 } else { 0.0 };
                rb.dark(1000);
                rb.brain.reset_counts();
                rb.brain.step_network(EVAL_MS);
                let r = rb.read_response(EVAL_MS);
                match r.slot {
                    None => none += 1,
                    Some(s) => {
                        let d = (s + slots - want) % slots;
                        if d == 0 {
                            exact += 1;
                        }
                        if d <= 1 || d == slots - 1 {
                            near += 1;
                        }
                        hz += r.mem_hz;
                    }
                }
            }
            let held = (reps - none).max(1);
            let det_hz = det_dark as f32 / (slots * l.det_n) as f32 / 2.0;
            let mem_hz = mem_dark as f32 / p.wm.n_mem() as f32 / 2.0;
            println!(
                "  db {det_bias:>4.1} amp {retina_amp:>2.0} pd {w_pd:>3.1} dm {w_dm:>3.1}: dark det {det_hz:>4.1} Hz mem {mem_hz:>4.1} Hz | cue: target det {:>3.0} Hz, on-target {:>3.0}% | held exact {exact:>2}/{reps} ±1 {near:>2}/{reps} none {none:>2} @ {:.0} Hz",
                on_hz / reps as f32,
                100.0 * sel / reps as f32,
                hz / held as f32
            );
        }
    }
    }
    }
    if let Ok(v) = std::env::var("CAINE_ORACLE") {
        let (w_pd, w_dm, det_bias, retina_amp) = (w_pds[0], w_dms[0], dbs[0], amps[0]);
        println!("calibration: hand-wired memory -> gaze (pd {w_pd}, dm {w_dm}), accuracy after 1 s dark");
        for wo in v.split(',').filter_map(|x| x.parse::<f32>().ok()) {
            let p = RecallParams { w_pd, w_dm, det_bias, retina_amp, oracle: Some(wo), ..base };
            let mut rb = RecallBrain::new(gpu, l, p, seed);
            let (acc, rec) = accuracy(&mut rb, 60, 1000, false, false, seed ^ 0x0AC);
            println!("  w_mg {wo:>4.1}: accuracy {:.0}%  (memory held the direction {:.0}%)", acc * 100.0, rec * 100.0);
        }
    }
}

/// The experiment: train Caine (via the tutor) on delayed-response trials and
/// test whether he looks where the target was — with a lesion control.
pub fn experiment(gpu: &Gpu, seed: u64) {
    if std::env::var("CAINE_RECALL_CAL").is_ok() {
        calibrate(gpu, seed);
        return;
    }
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
    let show = |tag: &str, s: &Scores| {
        let mem: Vec<String> =
            s.mem.iter().map(|(d, a)| format!("{:.1}s {:>3.0}%", *d as f32 / 1000.0, a * 100.0)).collect();
        println!(
            "{tag:<7}: visible {:>3.0}%   from memory: {}   memory lesioned (1s) {:>3.0}%",
            s.visible * 100.0,
            mem.join("  "),
            s.lesioned * 100.0
        );
        println!(
            "         memory map holds the target's direction after 1 s: {:.0}%   nothing shown -> stays still {:.0}%",
            s.recall * 100.0,
            s.still * 100.0
        );
    };
    show("before", &before);

    let mut tutor = ActorCritic::new(4, 24, K, 0.03, 0.9, 1.0, seed ^ 0xDEE9);
    let mut rng = Rng::new(seed ^ 0x2EC4_7EAC);
    let mut live = OrientWorld::with_mode(l.ew, l.eh, seed ^ 0xA_C710, true);
    let trials = 8000usize;
    let block = 1000usize;
    println!("training    : {trials} trials (half visible, half with the target hidden 0.3-1 s before Caine may move)");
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
        let dopamine = tutor.advantage(&state, action);
        rb.reinforce(dopamine);
        if (t + 1) % block == 0 {
            let (vis, _) = accuracy(&mut rb, 40, 0, true, false, eval_rng.f32().to_bits() as u64);
            let (mem, rec) = accuracy(&mut rb, 40, 1000, false, false, eval_rng.f32().to_bits() as u64);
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

    let after = score(&mut rb, 200, &mut eval_rng);
    println!();
    show("after", &after);
    let mem1 = after.mem.iter().find(|(d, _)| *d == 1000).map(|x| x.1).unwrap_or(0.0);
    let mem1_before = before.mem.iter().find(|(d, _)| *d == 1000).map(|x| x.1).unwrap_or(0.0);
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

#[cfg(test)]
mod tests {
    use super::*;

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
        let (conn, mask, types) = build(&l, &p);
        assert_eq!(types.len(), l.n);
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
    }
}
