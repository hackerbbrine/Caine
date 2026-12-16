//! Does receptor-based synaptic decay help a working-memory attractor move?
//! (`--wmreceptor`)
//!
//! Runs the tuned `memory.rs` bank (as in `--memtest`) with the legacy
//! post-type synapses and with receptor mode, same weights, and measures what a
//! memory that must MOVE needs:
//!  * replacement latency — ms from the onset of a new write until the old slot
//!    is under 5 Hz and the new one over 15 Hz (trailing 20 ms window);
//!  * the ignition burst — peak 5 ms rate of the written slot in its first 30 ms
//!    — against the steady held rate (mean 0.5–2 s after the write);
//!  * stability — the held slot never drops under 5 Hz (trailing 100 ms) for 2 s
//!    of darkness, and no other slot passes 15 Hz in any 20 ms bin (false
//!    ignition); plus 1 s of dark before anything is written;
//!  * rapid moves — eight back-to-back 50 ms writes to different slots: how
//!    many switch within their 50 ms, and whether the last one then holds.
//!
//! In the bank, slot cells are memory RS (type 2) and the pool memory FS
//! (type 3), so receptor mode changes exactly one thing: pool → slot
//! inhibition becomes fast (GABA-A, tau_syn) instead of slow. The same spikes
//! then integrate to ~tau_syn/tau_syn_slow of the inhibitory current, so
//! `w_inh` is retuned by a small grid search (and `w_me` around its value).

use crate::brain::{Brain, BrainScalars, Connectivity};
use crate::gpu::Gpu;
use crate::memory::{self, WmParams};

/// Brain-level settings the bank runs under (mirrors `WmBrain` in main.rs).
#[derive(Clone, Copy, Debug)]
pub struct Synapses {
    pub tau_slow: f32,
    pub bg_sigma: f32,
    pub std_u: f32,
    pub std_tau_rec: f32,
}

const ON_HZ: f32 = 15.0;
const OFF_HZ: f32 = 5.0;

struct Bank {
    brain: Brain,
    p: WmParams,
    i_ext: Vec<f32>,
}

impl Bank {
    fn new(gpu: &Gpu, p: &WmParams, syn: &Synapses, receptor_mode: bool, seed: u64) -> Bank {
        let n = p.n();
        let conn = Connectivity::from_edges(n, memory::edges(p, 0));
        let types = memory::type_ids(p);
        let sc = BrainScalars {
            dt: 1.0,
            syn_scale: 1.0,
            tau_syn: 5.0,
            tau_syn_slow: syn.tau_slow,
            tau_ou: 5.0,
            bg_mu: 0.0,
            bg_sigma: syn.bg_sigma,
            plastic: false,
            tau_pre: 20.0,
            tau_post: 20.0,
            tau_elig: 200.0,
            a_plus: 1.0,
            a_minus: 0.0,
            lr: 0.0,
            w_max: 4.0,
            std_u: syn.std_u,
            std_tau_rec: syn.std_tau_rec,
            receptor_mode,
        };
        let brain = Brain::new(&gpu.device, &gpu.queue, n as u32, &types, &conn, sc, seed);
        Bank { brain, p: *p, i_ext: vec![0.0; n] }
    }

    /// Run `ms` with the given write input, in bins of `bin_ms`; per-bin,
    /// per-slot firing rate (Hz).
    fn run(&mut self, write: Option<usize>, ms: u32, bin_ms: u32) -> Vec<Vec<f32>> {
        memory::write_input(&self.p, 0, write, &mut self.i_ext);
        self.brain.set_i_ext(&self.i_ext);
        let per = 1000.0 / (self.p.per_slot as f32 * bin_ms as f32);
        (0..ms / bin_ms)
            .map(|_| {
                self.brain.reset_counts();
                self.brain.step_network(bin_ms);
                let c = self.brain.read_spike_counts();
                (0..self.p.slots)
                    .map(|s| c[self.p.slot_range(0, s)].iter().sum::<u32>() as f32 * per)
                    .collect()
            })
            .collect()
    }
}

/// Mean rate of slot `s` over the `w` bins ending at bin `k`.
fn trail(bins: &[Vec<f32>], k: usize, w: usize, s: usize) -> f32 {
    let lo = (k + 1).saturating_sub(w);
    bins[lo..=k].iter().map(|b| b[s]).sum::<f32>() / (k + 1 - lo) as f32
}

/// First time (ms from onset, 5 ms bins) at which `to` is on and `from` off.
fn latency(bins: &[Vec<f32>], from: Option<usize>, to: usize, within: usize) -> Option<u32> {
    (0..bins.len().min(within)).find_map(|k| {
        let on = trail(bins, k, 4, to) > ON_HZ;
        let off = from.map_or(true, |f| trail(bins, k, 4, f) < OFF_HZ);
        (on && off).then_some((k as u32 + 1) * 5)
    })
}

struct Hold {
    held_hz: f32,
    alive: bool,
    false_bins: u32,
}

/// 2 s (or `ms`) of darkness while `held` should persist, in 20 ms bins.
fn hold(bank: &mut Bank, held: usize, ms: u32) -> Hold {
    let bins = bank.run(None, ms, 20);
    let steady = &bins[25.min(bins.len() - 1)..];
    let held_hz = steady.iter().map(|b| b[held]).sum::<f32>() / steady.len() as f32;
    let alive = (4..bins.len()).all(|k| trail(&bins, k, 5, held) > OFF_HZ);
    let false_bins = bins
        .iter()
        .map(|b| b.iter().enumerate().filter(|&(s, &r)| s != held && r > ON_HZ).count() as u32)
        .sum();
    Hold { held_hz, alive, false_bins }
}

#[derive(Default)]
struct Trial {
    blank_false: u32,      // 20 ms bins with a slot > 15 Hz, 1 s before any write
    ignite_ms: Option<u32>, // first write (from a blank bank)
    burst_hz: f32,         // peak 5 ms rate of a written slot in its first 30 ms (mean of 2 writes)
    held_hz: f32,          // steady held rate (mean of 2 holds)
    switch_ms: Option<u32>, // 150 ms write: held A -> B
    holds_alive: u32,      // of 3 two-second holds
    hold_false: u32,       // false-ignition bins during those holds
    rapid_ok: u32,         // of 8 back-to-back 50 ms writes, switched within the window
    rapid_ms: Vec<u32>,    // their latencies
    rapid_holds: bool,     // the last rapid write then holds for 1 s
}

fn trial(gpu: &Gpu, p: &WmParams, syn: &Synapses, receptor: bool, seed: u64) -> Trial {
    let mut b = Bank::new(gpu, p, syn, receptor, seed);
    let mut t = Trial::default();
    b.run(None, 100, 100); // settle
    t.blank_false = b
        .run(None, 1000, 20)
        .iter()
        .map(|r| r.iter().filter(|&&x| x > ON_HZ).count() as u32)
        .sum();

    // write A from a blank bank: 150 ms, then 200 ms of dark, in 5 ms bins
    let (a, bb, c) = (1usize, p.slots - 2, 0usize);
    let mut w = b.run(Some(a), 150, 5);
    w.extend(b.run(None, 200, 5));
    t.ignite_ms = latency(&w, None, a, 70);
    let burst_a = w[..6].iter().map(|r| r[a]).fold(0.0, f32::max);
    let h1 = hold(&mut b, a, 2000);

    // rewrite: A -> B, 150 ms write
    let mut w = b.run(Some(bb), 150, 5);
    w.extend(b.run(None, 200, 5));
    t.switch_ms = latency(&w, Some(a), bb, 70);
    let burst_b = w[..6].iter().map(|r| r[bb]).fold(0.0, f32::max);
    let h2 = hold(&mut b, bb, 2000);

    // a short 50 ms write: B -> C, then hold
    b.run(Some(c), 50, 5);
    b.run(None, 200, 5);
    let h3 = hold(&mut b, c, 2000);

    t.burst_hz = (burst_a + burst_b) / 2.0;
    t.held_hz = (h1.held_hz + h2.held_hz) / 2.0;
    t.holds_alive = [&h1, &h2, &h3].iter().filter(|h| h.alive).count() as u32;
    t.hold_false = h1.false_bins + h2.false_bins + h3.false_bins;

    // rapid moves: a new slot every 50 ms, no gap between writes
    let mut cur = c;
    for k in 0..8 {
        let next = (cur + 1 + k % (p.slots - 1)) % p.slots;
        let next = if next == cur { (cur + 1) % p.slots } else { next };
        let w = b.run(Some(next), 50, 5);
        if let Some(ms) = latency(&w, Some(cur), next, 10) {
            t.rapid_ok += 1;
            t.rapid_ms.push(ms);
        }
        cur = next;
    }
    b.run(None, 200, 5);
    t.rapid_holds = hold(&mut b, cur, 1000).alive;
    t
}

struct Summary {
    blank_false: u32,
    ignite_ms: Vec<u32>,
    ignite_fail: u32,
    burst_hz: f32,
    held_hz: f32,
    switch_ms: Vec<u32>,
    switch_fail: u32,
    holds_alive: u32,
    holds: u32,
    hold_false: u32,
    rapid_ok: u32,
    rapid: u32,
    rapid_ms: Vec<u32>,
    rapid_holds: u32,
    seeds: u32,
}

fn median(v: &[u32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let mut v = v.to_vec();
    v.sort_unstable();
    v[v.len() / 2] as f32
}

impl Summary {
    fn of(trials: &[Trial]) -> Summary {
        let k = trials.len() as f32;
        Summary {
            blank_false: trials.iter().map(|t| t.blank_false).sum(),
            ignite_ms: trials.iter().filter_map(|t| t.ignite_ms).collect(),
            ignite_fail: trials.iter().filter(|t| t.ignite_ms.is_none()).count() as u32,
            burst_hz: trials.iter().map(|t| t.burst_hz).sum::<f32>() / k,
            held_hz: trials.iter().map(|t| t.held_hz).sum::<f32>() / k,
            switch_ms: trials.iter().filter_map(|t| t.switch_ms).collect(),
            switch_fail: trials.iter().filter(|t| t.switch_ms.is_none()).count() as u32,
            holds_alive: trials.iter().map(|t| t.holds_alive).sum(),
            holds: 3 * trials.len() as u32,
            hold_false: trials.iter().map(|t| t.hold_false).sum(),
            rapid_ok: trials.iter().map(|t| t.rapid_ok).sum(),
            rapid: 8 * trials.len() as u32,
            rapid_ms: trials.iter().flat_map(|t| t.rapid_ms.iter().copied()).collect(),
            rapid_holds: trials.iter().filter(|t| t.rapid_holds).count() as u32,
            seeds: trials.len() as u32,
        }
    }
    /// Stable memory: every hold survives and nothing ignites on its own.
    fn stable(&self) -> bool {
        self.blank_false == 0
            && self.hold_false == 0
            && self.holds_alive == self.holds
            && self.ignite_fail == 0
            && self.switch_fail == 0
    }
    fn line(&self, label: &str) -> String {
        format!(
            "{label:<26} switch {:>4.0} ms ({} fail)  ignite {:>3.0} ms  burst {:>4.0} Hz / held {:>3.0} Hz  \
             holds {}/{}  false {:>2}+{:<2}  rapid50 {:>2}/{} ({:>3.0} ms) then-holds {}/{}",
            median(&self.switch_ms),
            self.switch_fail,
            median(&self.ignite_ms),
            self.burst_hz,
            self.held_hz,
            self.holds_alive,
            self.holds,
            self.blank_false,
            self.hold_false,
            self.rapid_ok,
            self.rapid,
            median(&self.rapid_ms),
            self.rapid_holds,
            self.seeds,
        )
    }
}

fn evaluate(gpu: &Gpu, p: &WmParams, syn: &Synapses, receptor: bool, seed: u64, seeds: u64) -> Summary {
    let trials: Vec<Trial> = (0..seeds)
        .map(|k| trial(gpu, p, syn, receptor, seed ^ (k + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)))
        .collect();
    Summary::of(&trials)
}

/// Diagnostic: per-slot rates through one trial (write A, hold, write B, hold),
/// in 50 ms windows. Set CAINE_WMR_TRACE=w_inh,w_me to print it for receptor
/// mode at that setting (and legacy at the default) instead of the sweep.
fn trace(gpu: &Gpu, p: &WmParams, syn: &Synapses, receptor: bool, seed: u64) {
    let mut b = Bank::new(gpu, p, syn, receptor, seed);
    b.run(None, 1100, 100);
    let show = |label: &str, t0: u32, bins: &[Vec<f32>]| {
        for (k, w) in bins.chunks(10).enumerate() {
            let m: Vec<String> = (0..p.slots)
                .map(|s| format!("{:>4.0}", w.iter().map(|r| r[s]).sum::<f32>() / w.len() as f32))
                .collect();
            println!("  {label:<8} t={:>5} ms  [{} ]", t0 + k as u32 * 50, m.join(" "));
        }
    };
    let (a, bb) = (1usize, p.slots - 2);
    show("write A", 0, &b.run(Some(a), 150, 5));
    show("dark", 150, &b.run(None, 600, 5));
    show("write B", 0, &b.run(Some(bb), 150, 5));
    show("dark", 150, &b.run(None, 600, 5));
}

pub fn run(gpu: &Gpu, seed: u64, p: WmParams, syn: Synapses) {
    if let Ok(v) = std::env::var("CAINE_WMR_TRACE") {
        let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let q = WmParams { w_inh: f[0], w_me: f[1], ..p };
        println!("\nlegacy, default weights (slots 0..{}):", p.slots);
        trace(gpu, &p, &syn, false, seed);
        println!("\nreceptor, w_inh {} w_me {}:", q.w_inh, q.w_me);
        trace(gpu, &q, &syn, true, seed);
        return;
    }
    println!("\n=== receptor-based synapses vs a working-memory attractor ===");
    println!(
        "bank: {} slots x {} + {} pool, w_rec {} w_inh {} w_me {} i_write {} i_rest {}; \
         slow tau {} ms, STD U={} rec {} ms, noise {}",
        p.slots, p.per_slot, p.inh, p.w_rec, p.w_inh, p.w_me, p.i_write, p.i_rest,
        syn.tau_slow, syn.std_u, syn.std_tau_rec, syn.bg_sigma
    );
    println!("legend: switch = 150 ms write, held A -> B (old < {OFF_HZ} Hz, new > {ON_HZ} Hz); burst = peak 5 ms rate");
    println!("        in the first 30 ms of a write; holds = 2 s dark holds alive; false = blank+hold bins with");
    println!("        an unwritten slot > {ON_HZ} Hz; rapid50 = back-to-back 50 ms writes that switched in time.\n");

    const SEEDS: u64 = 5;
    let off = evaluate(gpu, &p, &syn, false, seed, SEEDS);
    println!("{}", off.line("legacy (post-type decay)"));
    let on = evaluate(gpu, &p, &syn, true, seed, SEEDS);
    println!("{}", on.line("receptor, same weights"));

    // retune: fast inhibition integrates to ~tau_syn/tau_slow of the slow
    // current, so scan w_inh up by up to that factor, w_me around its value
    println!("\nretuning receptor mode (3 seeds each):");
    let mut best: Option<(f32, f32, (u32, f32))> = None;
    for &w_me in &[p.w_me * 0.7, p.w_me, p.w_me * 1.4] {
        for &w_inh in &[2.0f32, 4.0, 8.0, 12.0, 16.0, 24.0] {
            let q = WmParams { w_inh, w_me, ..p };
            let s = evaluate(gpu, &q, &syn, true, seed ^ 0x51, 3);
            println!("{}", s.line(&format!("  w_inh {w_inh:>4} w_me {w_me:.3}")));
            if s.stable() {
                // rank: most rapid switches, then fastest 150 ms switch
                let key = (s.rapid_ok, -median(&s.switch_ms));
                if best.map_or(true, |(_, _, b)| key.0 > b.0 || (key.0 == b.0 && key.1 > b.1)) {
                    best = Some((w_inh, w_me, key));
                }
            }
        }
    }
    match best {
        Some((w_inh, w_me, _)) => {
            let q = WmParams { w_inh, w_me, ..p };
            println!("\nbest stable receptor setting, re-run on the {SEEDS} headline seeds:");
            println!("{}", off.line("legacy (post-type decay)"));
            let s = evaluate(gpu, &q, &syn, true, seed, SEEDS);
            println!("{}", s.line(&format!("receptor w_inh {w_inh} w_me {w_me:.3}")));
        }
        None => println!("\nno receptor-mode setting in the grid was stable on all 3 seeds"),
    }
}
