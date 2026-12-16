//! Continuous life: one brain, always on.
//!
//! Every skill so far was measured in *trials* — show a target, wait, read one
//! move, wipe the brain, repeat. Trials are a laboratory convenience; a mind
//! doesn't get wiped between moments. Here the same brain (`recall.rs`: retina,
//! direction detectors, memory map, gaze, fixation) simply lives: a target
//! drifts around, jumps somewhere new now and then, and is hidden behind
//! occluders for stretches; Caine's own gaze moves every 52 ms control cycle
//! and changes what he sees next. Nothing is ever reset — whatever the memory
//! holds, it holds because of what happened before.
//!
//! Learning stays on the whole time (on-policy): each cycle the synapses that
//! drove the move Caine actually made become eligible, and the world's verdict
//! on that move (did the target get closer to the centre of gaze?) arrives as
//! dopamine. A fraction of cycles explore a random move instead.
//!
//! The question this answers: do the skills survive — and keep working — when
//! the brain is left running, learning from its own behaviour, instead of
//! being drilled and wiped?

use crate::gpu::Gpu;
use crate::recall::{self, RecallBrain, Response, K};
use crate::rng::Rng;
use crate::world::OrientWorld;

pub const CYCLE_MS: f32 = 52.0; // action window (40) + dopamine window (12)
const LIFE_MIN: u32 = 30; // simulated minutes of continuous, learning life
const REPORT_MIN: u32 = 5;
const PROBE_MIN: u32 = 3; // simulated minutes per no-learning probe
pub const EXPLORE: f32 = 0.2; // fraction of cycles that try a random move
// A mature brain learns gently: the same 20% dopamine the trial training
// tapers down to.
pub const DOPAMINE: f32 = 0.2;

/// The world Caine lives in: the orient world, plus time. The target drifts
/// (a smooth random velocity), jumps to a new place every few seconds, and is
/// hidden for 0.3–1 s every 1–3 s. While hidden it stays put, so any change in
/// where it is relative to the gaze is Caine's own doing.
struct LifeWorld {
    w: OrientWorld,
    rng: Rng,
    vx: f32,
    vy: f32,
    hidden: bool,
    phase_left: u32, // cycles left in the current visible/hidden phase
    jump_left: u32,  // cycles until the target jumps
}

fn cycles(ms: f32) -> u32 {
    (ms / CYCLE_MS).round().max(1.0) as u32
}

impl LifeWorld {
    fn new(ew: usize, eh: usize, seed: u64) -> Self {
        let mut w = OrientWorld::with_mode(ew, eh, seed, true);
        w.respawn();
        let mut lw = LifeWorld {
            w,
            rng: Rng::new(seed ^ 0x11FE),
            vx: 0.0,
            vy: 0.0,
            hidden: false,
            phase_left: 0,
            jump_left: 0,
        };
        lw.phase_left = lw.visible_span();
        lw.jump_left = lw.jump_span();
        lw
    }
    fn visible_span(&mut self) -> u32 {
        cycles(self.rng.range(1000.0, 3000.0))
    }
    fn hidden_span(&mut self) -> u32 {
        cycles(self.rng.range(300.0, 1000.0))
    }
    fn jump_span(&mut self) -> u32 {
        cycles(self.rng.range(2000.0, 5000.0))
    }
    fn see(&self) -> Option<&OrientWorld> {
        if self.hidden { None } else { Some(&self.w) }
    }

    /// Advance the world by one cycle. Returns what happened.
    fn advance(&mut self) -> Event {
        let mut ev = Event::None;
        if !self.hidden {
            // smooth drift: velocity is an OU process, ~0.3 units/s typical
            self.vx = 0.85 * self.vx + self.rng.range(-0.012, 0.012);
            self.vy = 0.85 * self.vy + self.rng.range(-0.012, 0.012);
            self.w.tx = (self.w.tx + self.vx).clamp(-1.0, 1.0);
            self.w.ty = (self.w.ty + self.vy).clamp(-1.0, 1.0);
            self.jump_left -= 1;
            if self.jump_left == 0 {
                self.w.respawn();
                self.jump_left = self.jump_span();
                ev = Event::Jump;
            }
        }
        self.phase_left -= 1;
        if self.phase_left == 0 {
            self.hidden = !self.hidden;
            if self.hidden {
                self.phase_left = self.hidden_span();
                ev = Event::Hide;
            } else {
                self.phase_left = self.visible_span();
                ev = Event::Show;
            }
        }
        ev
    }
}

#[derive(PartialEq)]
enum Event {
    None,
    Jump,
    Hide,
    Show,
}

/// What a stretch of life looked like.
#[derive(Default)]
struct Tally {
    visible: u64,
    on_target: u64,       // visible cycles with the target centred
    err_sum: f32,         // centring error summed over visible cycles
    jitter: u64,          // ...of on-target visible cycles, Caine moved anyway
    on_target_vis: u64,   // on-target visible cycles (denominator for jitter)
    jumps: u64,
    reacq_sum: u64,       // cycles from a jump to first centring
    reacq_n: u64,
    reacq_open: Option<u64>,
    hides: u64,
    closer: u64,          // the target was closer to the centre of gaze when it came back
    ratio_sum: f32,       // error at reappearance / error when hidden
    hide_err: f32,
    moves_hidden: u64,    // gaze moves made while the target was hidden
    hidden_cycles: u64,
    dopamine_sum: f32,
}

impl Tally {
    fn line(&self) -> String {
        let pct = |a: u64, b: u64| 100.0 * a as f32 / b.max(1) as f32;
        format!(
            "on target {:>3.0}%  err {:.2}  jitter {:>3.0}%  reacquire {:>4.0} ms  hidden: closer on return {:>3.0}% (err x{:.2}), moving {:>3.0}%",
            pct(self.on_target, self.visible),
            self.err_sum / self.visible.max(1) as f32,
            pct(self.jitter, self.on_target_vis),
            CYCLE_MS * self.reacq_sum as f32 / self.reacq_n.max(1) as f32,
            pct(self.closer, self.hides),
            self.ratio_sum / self.hides.max(1) as f32,
            pct(self.moves_hidden, self.hidden_cycles),
        )
    }
    fn on_target(&self) -> f32 {
        self.on_target as f32 / self.visible.max(1) as f32
    }
    fn closer(&self) -> f32 {
        self.closer as f32 / self.hides.max(1) as f32
    }
    fn jitter(&self) -> f32 {
        self.jitter as f32 / self.on_target_vis.max(1) as f32
    }
}

/// Live for `n_cycles` control cycles. `dopamine` scales learning (0 = a probe:
/// no learning, no exploration). `ablate` silences the memory map.
fn live(
    rb: &mut RecallBrain,
    world: &mut LifeWorld,
    rng: &mut Rng,
    n_cycles: u64,
    dopamine: f32,
    ablate: bool,
) -> Tally {
    let mut t = Tally::default();
    let explore = if dopamine > 0.0 { EXPLORE } else { 0.0 };
    for c in 0..n_cycles {
        let visible = !world.hidden;
        let centred = world.w.is_centered();
        let babble = if rng.f32() < explore { Some((rng.f32() * K as f32) as usize % K) } else { None };
        let r: Response = rb.live_cycle(world.see(), babble, ablate);
        let moved = r.combo != [0.0; 4];
        // the world's verdict on the move actually made
        let verdict = world.w.preview(r.combo).clamp(-1.0, 1.0);
        world.w.apply(r.combo);
        let d = if moved { dopamine * verdict } else { 0.0 };
        t.dopamine_sum += d;
        rb.reinforce_seeing(world.see(), ablate, d);

        if visible {
            t.visible += 1;
            t.err_sum += world.w.error();
            if world.w.is_centered() {
                t.on_target += 1;
                if let Some(start) = t.reacq_open.take() {
                    t.reacq_sum += c + 1 - start;
                    t.reacq_n += 1;
                }
            }
            if centred {
                t.on_target_vis += 1;
                if moved {
                    t.jitter += 1;
                }
            }
        } else {
            t.hidden_cycles += 1;
            if moved {
                t.moves_hidden += 1;
            }
        }
        match world.advance() {
            Event::Jump => {
                t.jumps += 1;
                t.reacq_open = Some(c + 1);
            }
            Event::Hide => {
                t.hides += 1;
                t.hide_err = world.w.error();
            }
            Event::Show => {
                let e = world.w.error();
                if e < t.hide_err - 0.05 {
                    t.closer += 1;
                }
                t.ratio_sum += e / t.hide_err.max(1e-3);
            }
            Event::None => {}
        }
    }
    t
}

pub fn experiment(gpu: &Gpu, seed: u64, load: Option<&str>, save: Option<&str>) {
    println!("\n=== continuous life: one brain, always on ===");
    let mut eval_rng = Rng::new(seed ^ 0xE7A1);
    let mut rb = match load {
        Some(path) => match RecallBrain::load(gpu, path) {
            Ok(rb) => {
                println!("brain       : loaded {path} (trained by --recall)");
                rb
            }
            Err(e) => {
                eprintln!("load failed : {path}: {e}");
                return;
            }
        },
        None => {
            let (l, p) = recall::default_params();
            let mut rb = RecallBrain::new(gpu, l, p, seed ^ 0x2EC4);
            println!("brain       : fresh; training it first with the delayed-response trials of --recall");
            recall::train(&mut rb, seed, &mut eval_rng);
            rb
        }
    };
    let regions: Vec<String> = rb.wiring.regions.iter().map(|r| r.name.clone()).collect();
    println!(
        "              {} neurons, {} synapses, {} regions ({} ...)",
        rb.l.n,
        rb.synapses(),
        regions.len(),
        regions.iter().filter(|n| !n.starts_with("det") && !n.starts_with("gaze")).cloned().collect::<Vec<_>>().join(", ")
    );
    let before = recall::score(&mut rb, 100, &mut eval_rng);
    recall::print_scores("trials ", &before);

    let per_min = cycles(60_000.0) as u64;
    let mut world = LifeWorld::new(rb.l.ew, rb.l.eh, seed ^ 0x11F3);
    let mut rng = Rng::new(seed ^ 0x2A11);
    rb.forget(); // waking up once, at the start of life — never again
    println!(
        "life        : {LIFE_MIN} simulated minutes, never reset; learning on ({:.0}% dopamine, {:.0}% of moves exploratory)",
        DOPAMINE * 100.0,
        EXPLORE * 100.0
    );
    println!("              target drifts, jumps every 2-5 s, hides for 0.3-1 s every 1-3 s");
    let (w_pix0, w_mem0) = rb.route_means();
    for m in (0..LIFE_MIN).step_by(REPORT_MIN as usize) {
        let t = live(&mut rb, &mut world, &mut rng, per_min * REPORT_MIN as u64, DOPAMINE, false);
        let (wp, wm) = rb.route_means();
        println!(
            "  min {:>3}-{:<3} {}  | weights retina {:.2} memory {:.2}",
            m,
            m + REPORT_MIN,
            t.line(),
            wp,
            wm
        );
    }
    println!("              (weights at birth: retina {w_pix0:.2} memory {w_mem0:.2})");

    // Probes: no learning, no exploration — what does the living brain do, and
    // what does each part contribute?
    let probe = per_min * PROBE_MIN as u64;
    let normal = live(&mut rb, &mut world, &mut rng, probe, 0.0, false);
    let no_mem = live(&mut rb, &mut world, &mut rng, probe, 0.0, true);
    rb.lesion_fix = true;
    let no_fix = live(&mut rb, &mut world, &mut rng, probe, 0.0, false);
    rb.lesion_fix = false;
    println!("probes (no learning, {PROBE_MIN} min each):");
    println!("  intact          {}", normal.line());
    println!("  memory lesioned {}", no_mem.line());
    println!("  no fixation     {}", no_fix.line());

    let after = recall::score(&mut rb, 100, &mut eval_rng);
    recall::print_scores("trials ", &after);
    if let Some(path) = save {
        match rb.save(path, seed) {
            Ok(()) => println!("saved brain : {path}"),
            Err(e) => eprintln!("save failed : {path}: {e}"),
        }
    }

    let kept = after.mem1() >= before.mem1() - 0.1
        && after.visible >= before.visible - 0.1
        && after.lesioned <= 0.15
        && after.still >= 0.9;
    let lives = normal.on_target() >= 0.4;
    let memory_used = normal.closer() >= no_mem.closer() + 0.2;
    let fixation_used = no_fix.jitter() >= normal.jitter() + 0.2;
    println!(
        "checks      : skills kept after {LIFE_MIN} min of life {} | tracks in life {} | memory carries him through occlusions {} | fixation holds him on target {}",
        yes(kept),
        yes(lives),
        yes(memory_used),
        yes(fixation_used)
    );
    println!(
        "verdict: {}",
        if kept && lives && memory_used && fixation_used {
            "PASS — one brain, left running and learning from its own behaviour, keeps (and uses) every skill"
        } else {
            "CHECK — see above"
        }
    );
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "NO" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn life_world_alternates_and_hidden_targets_stay_put() {
        let mut w = LifeWorld::new(13, 9, 5);
        let (mut hides, mut shows) = (0, 0);
        let mut pos = (w.w.tx, w.w.ty);
        for _ in 0..5000 {
            let was_hidden = w.hidden;
            let ev = w.advance();
            if was_hidden && ev != Event::Show {
                assert_eq!((w.w.tx, w.w.ty), pos, "a hidden target must not move by itself");
            }
            match ev {
                Event::Hide => hides += 1,
                Event::Show => shows += 1,
                _ => {}
            }
            pos = (w.w.tx, w.w.ty);
        }
        assert!(hides > 50 && (hides as i32 - shows as i32).abs() <= 1);
        assert!(w.w.tx.abs() <= 1.0 && w.w.ty.abs() <= 1.0);
    }
}
