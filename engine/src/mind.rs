//! Caine's mind in his body: the composed brain (`recall.rs`, as trained by
//! `--recall` and/or lived in by `--life`) running live, in real time, behind
//! the Unity body over the shared-memory bridge (protocol v4).
//!
//!   Unity eye cameras ──► retina ─► detectors ─► memory map ─► gaze ──► Unity turns his head
//!                                   fovea ─► fixation ────────┘
//!
//! Every 52 ms control cycle: the newest pair of eye images goes in, one gaze
//! decision comes out (one step left/right/up/down, or none). If Unity also
//! reports where the target really is (the tutor's block), the world's verdict
//! on each move becomes dopamine, so he keeps learning in his body exactly as
//! he did in `--life`; and the engine logs how well he is tracking. When no
//! fresh eye frame has arrived for 250 ms (Unity stopped, paused or lost
//! focus) his eyes go dark and he neither learns nor explores.
//! Nothing is reset while he runs, and with `--save` the whole brain is saved
//! every minute (and at the end), so a session that is simply closed loses at
//! most a minute of his life.

use crate::bridge::{ActivityRecord, Bridge, SensorySizes, Teacher, CMD_PAUSE, CMD_QUIT, CMD_RESET, CMD_RESUME};
use crate::gpu::Gpu;
use crate::life::{CYCLE_MS, DOPAMINE, EXPLORE};
use crate::recall::{self, RecallBrain, K};
use crate::rng::Rng;
use std::time::{Duration, Instant};

const STEP: f32 = 0.18; // one gaze step in field-of-view units (the practice world's gain)
const ON_TARGET: f32 = 0.12;
/// How old the newest eye frame (and tutor reading) may be. Past this, Unity
/// has stopped, paused or lost focus: the eyes go dark, and nothing is learned
/// or explored — the world is no longer answering his moves.
const FRESH: Duration = Duration::from_millis(250);

/// The world's verdict on a gaze move, from the tutor's view of the target:
/// how much closer to the centre of gaze it brings the target (≈[-1,1]).
fn verdict(t: &Teacher, combo: &[f32; 4]) -> f32 {
    let (nh, nv) = (combo[1] - combo[0], combo[2] - combo[3]);
    let before = t.tx.hypot(t.ty);
    let after = (t.tx - nh * STEP).hypot(t.ty - nv * STEP);
    ((before - after) / STEP).clamp(-1.0, 1.0)
}

/// Lay the neurons out in 3D by region so the visualizer shows the circuit:
/// the two retinas side by side at the front, the ring of direction detectors,
/// the memory map ring (fixation at its centre), and the four gaze groups.
fn positions(rb: &RecallBrain) -> Vec<[f32; 3]> {
    let l = &rb.l;
    let mut p = vec![[0.0f32; 3]; l.n];
    for eye in 0..2 {
        let x0 = if eye == 0 { -4.0 } else { 1.0 };
        for y in 0..l.eh {
            for x in 0..l.ew {
                p[eye * l.n_eye + y * l.ew + x] =
                    [x0 + x as f32 * 0.25, 2.0 - y as f32 * 0.25, 0.0];
            }
        }
    }
    let ring = |i: usize, n: usize, r: f32, z: f32, k: usize, kn: usize| -> [f32; 3] {
        let a = std::f32::consts::TAU * (i as f32 + 0.5 * k as f32 / kn.max(1) as f32) / n as f32;
        let rr = r + 0.25 * (k % 3) as f32;
        [rr * a.cos(), rr * a.sin(), z + 0.15 * (k / 3) as f32]
    };
    let slots = rb.p.wm.slots;
    for d in 0..slots {
        let r = rb.wiring.region(&format!("det{d}"));
        for (k, i) in r.clone().enumerate() {
            p[i] = ring(d, slots, 2.5, 3.0, k, r.len());
        }
        let m = rb.p.wm.slot_range(l.mem_base, d);
        for (k, i) in m.clone().enumerate() {
            p[i] = ring(d, slots, 1.8, 6.0, k, m.len());
        }
    }
    let pool = rb.p.wm.inh_range(l.mem_base);
    for (k, i) in pool.enumerate() {
        p[i] = ring(k, rb.p.wm.inh, 0.6, 6.5, 0, 1);
    }
    for (k, i) in l.fix().enumerate() {
        p[i] = ring(k, l.fix_n, 0.25, 6.0, 0, 1);
    }
    // gaze groups: left, right, up, down at the back; their pools just behind
    let at = [[-2.5f32, 0.0], [2.5, 0.0], [0.0, 2.5], [0.0, -2.5]];
    for g in 0..K {
        for (k, i) in rb.wiring.region(&format!("gaze{g}")).enumerate() {
            p[i] = [at[g][0] + 0.2 * (k % 5) as f32, at[g][1] + 0.2 * (k / 5) as f32, 9.0];
        }
        for (k, i) in rb.wiring.region(&format!("gaze_inh{g}")).enumerate() {
            p[i] = [at[g][0] + 0.2 * (k % 5) as f32, at[g][1] + 0.2 * (k / 5) as f32, 10.0];
        }
    }
    p
}

#[derive(Default)]
struct Window {
    cycles: u64,
    frames: u64, // fresh eye frames from Unity
    moves: u64,
    taught: u64, // cycles with a tutor reading
    visible: u64,
    on_target: u64,
    err_sum: f32,
    fixating: u64,
    holding: u64, // a memory slot is held
    dopamine: f32,
}

pub fn run(gpu: &Gpu, seed: u64, load: Option<&str>, save: Option<&str>, max_cycles: Option<u64>) {
    println!("\n=== Caine's mind, live in his body ===");
    let mut rb = match load {
        Some(path) => match RecallBrain::load(gpu, path) {
            Ok(rb) => {
                println!("brain       : {path} ({} neurons, {} synapses)", rb.l.n, rb.synapses());
                rb
            }
            Err(e) => {
                eprintln!("load failed : {path}: {e}");
                return;
            }
        },
        None => {
            let (l, p) = recall::default_params();
            let rb = RecallBrain::new(gpu, l, p, seed ^ 0x2EC4);
            println!(
                "brain       : newborn ({} neurons, {} synapses) — innate wiring only; he learns to look in his body",
                rb.l.n,
                rb.synapses()
            );
            println!("              (for a trained one:  engine --recall --save caine.bin  then  --mind --load caine.bin)");
            rb
        }
    };
    let sizes = SensorySizes { sense_vec: 8, audio: 0, eye_w: rb.l.ew, eye_h: rb.l.eh };
    let mut bridge = match Bridge::create(rb.l.n as u32, sizes) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("bridge      : failed: {e}");
            return;
        }
    };
    let mut records: Vec<ActivityRecord> =
        positions(&rb).into_iter().map(|pos| ActivityRecord { pos, v: -65.0, spike: 0 }).collect();
    println!("waiting     : start the Unity player (or press Play); eyes are dark until it connects");
    println!("running     : one gaze decision every {CYCLE_MS:.0} ms; Ctrl-C to stop (and save)\n");
    stop::install();

    let mut rng = Rng::new(seed ^ 0x3171D);
    let mut eyes: Option<(Vec<f32>, Vec<f32>)> = None;
    let mut last_frame: Option<Instant> = None;
    let mut last_teacher: Option<(Teacher, Instant)> = None;
    let mut paused = false;
    let mut cycle: u64 = 0;
    let mut sim_ms = 0.0f64; // f64: an f32 stops advancing by 52 ms after ~12 days
    let mut w = Window::default();
    let mut last_report = Instant::now();
    let mut last_save = Instant::now();
    let mut last = Instant::now();
    let period = Duration::from_secs_f32(CYCLE_MS / 1000.0);
    loop {
        let t0 = Instant::now();
        bridge.heartbeat();
        if stop::requested() {
            println!("\nstop requested (Ctrl-C / console closed); stopping.");
            break;
        }
        match bridge.take_command() {
            CMD_PAUSE => paused = true,
            CMD_RESUME => paused = false,
            CMD_RESET => rb.forget(),
            CMD_QUIT => {
                println!("\nquit requested over the bridge; stopping.");
                break;
            }
            _ => {}
        }
        if !paused {
            if let Some(raw) = bridge.read_senses() {
                if raw.eye_l.len() == rb.l.n_eye && raw.eye_r.len() == rb.l.n_eye {
                    eyes = Some((raw.eye_l, raw.eye_r));
                    last_frame = Some(Instant::now());
                    w.frames += 1;
                }
            }
            if let Some(t) = bridge.read_teacher() {
                last_teacher = Some((t, Instant::now()));
            }
            // No fresh frame: don't keep looking at (and learning from) the
            // last one; with no fresh tutor either, the verdict would be on a
            // target that is no longer where the reading says.
            let fresh = last_frame.is_some_and(|at| at.elapsed() <= FRESH);
            if !fresh {
                eyes = None;
            }
            let teacher = match last_teacher {
                Some((t, at)) if fresh && at.elapsed() <= FRESH => Some(t),
                _ => None,
            };
            let learning = teacher.is_some();
            let babble = if learning && rng.f32() < EXPLORE {
                Some((rng.f32() * K as f32) as usize % K)
            } else {
                None
            };
            let see = eyes.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice()));
            let r = rb.live_cycle_eyes(see, babble, false);
            bridge.publish_gaze(&r.combo);
            let moved = r.combo != [0.0; 4];
            let d = match teacher {
                Some(t) if moved => DOPAMINE * verdict(&t, &r.combo),
                _ => 0.0,
            };
            rb.reinforce_eyes(see, false, d);
            bridge.publish_mind(r.fixating, r.slot, rb.p.wm.slots, d);
            sim_ms += CYCLE_MS as f64;

            // what Unity sees: every neuron's membrane potential and spike
            let v = rb.brain.read_v();
            let sp = rb.brain.read_spike();
            for (rec, (&vv, &s)) in records.iter_mut().zip(v.iter().zip(sp.iter())) {
                rec.v = vv;
                rec.spike = s;
            }
            bridge.publish(&records, sim_ms as f32, last.elapsed().as_secs_f32() * 1000.0);
            last = Instant::now();

            w.cycles += 1;
            w.moves += moved as u64;
            w.fixating += r.fixating as u64;
            w.holding += r.slot.is_some() as u64;
            w.dopamine += d;
            if let Some(t) = teacher {
                w.taught += 1;
                if t.visible {
                    w.visible += 1;
                    let e = t.tx.hypot(t.ty);
                    w.err_sum += e;
                    w.on_target += (e <= ON_TARGET) as u64;
                }
            }
            cycle += 1;
        }

        if last_report.elapsed() >= Duration::from_secs(5) {
            let pct = |a: u64, b: u64| 100.0 * a as f32 / b.max(1) as f32;
            let tracking = if w.taught > 0 {
                format!(
                    "target visible {:>3.0}%: on target {:>3.0}%, mean err {:.2} | dopamine {:+.2}",
                    pct(w.visible, w.taught),
                    pct(w.on_target, w.visible),
                    w.err_sum / w.visible.max(1) as f32,
                    w.dopamine
                )
            } else {
                "no tutor (Unity not reporting a target)".to_string()
            };
            println!(
                "cycle {:>6}  eyes {:>3} frames  moves {:>3.0}%  fixating {:>3.0}%  memory held {:>3.0}%  | {}",
                cycle,
                w.frames,
                pct(w.moves, w.cycles),
                pct(w.fixating, w.cycles),
                pct(w.holding, w.cycles),
                tracking
            );
            w = Window::default();
            last_report = Instant::now();
        }
        if let Some(path) = save {
            if last_save.elapsed() >= Duration::from_secs(60) {
                if let Err(e) = rb.save(path, seed) {
                    eprintln!("autosave failed : {path}: {e}");
                }
                last_save = Instant::now();
            }
        }
        if max_cycles.is_some_and(|m| cycle >= m) {
            println!("\nreached --ticks {cycle}; stopping.");
            break;
        }
        if let Some(rest) = period.checked_sub(t0.elapsed()) {
            std::thread::sleep(rest);
        }
    }
    if let Some(path) = save {
        match rb.save(path, seed) {
            Ok(()) => println!("saved brain : {path}"),
            Err(e) => eprintln!("save failed : {path}: {e}"),
        }
    }
    drop(bridge); // clears the alive flag, so Unity sees him stop
    stop::finished();
}

/// Ctrl-C, Ctrl-Break and closing the console stop the loop cleanly instead of
/// killing the process, so the final save runs and the bridge's alive flag is
/// cleared. A second Ctrl-C kills as before (in case the loop is stuck).
mod stop {
    use std::sync::atomic::{AtomicBool, Ordering};

    static REQUESTED: AtomicBool = AtomicBool::new(false);
    static FINISHED: AtomicBool = AtomicBool::new(false);

    pub fn requested() -> bool {
        REQUESTED.load(Ordering::SeqCst)
    }

    pub fn finished() {
        FINISHED.store(true, Ordering::SeqCst);
    }

    #[cfg(windows)]
    pub fn install() {
        type Handler = unsafe extern "system" fn(u32) -> i32;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler: Option<Handler>, add: i32) -> i32;
        }
        const CTRL_C: u32 = 0;
        const CTRL_BREAK: u32 = 1;
        unsafe extern "system" fn on_ctrl(kind: u32) -> i32 {
            let again = REQUESTED.swap(true, Ordering::SeqCst);
            if kind == CTRL_C || kind == CTRL_BREAK {
                return if again { 0 } else { 1 }; // 0: default handler (exit)
            }
            // Console closed, logoff or shutdown: Windows ends the process
            // when this returns (or after ~5 s), so wait here for the save.
            for _ in 0..45 {
                if FINISHED.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            1
        }
        if unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 1) } == 0 {
            eprintln!("warning     : no Ctrl-C handler; stopping with Ctrl-C will not save");
        }
    }

    #[cfg(not(windows))]
    pub fn install() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_rewards_turning_toward_the_target() {
        let t = Teacher { tx: 0.6, ty: 0.0, visible: true };
        assert!(verdict(&t, &[0.0, 1.0, 0.0, 0.0]) > 0.9); // right: toward
        assert!(verdict(&t, &[1.0, 0.0, 0.0, 0.0]) < -0.9); // left: away
        let up = Teacher { tx: 0.0, ty: 0.5, visible: true };
        assert!(verdict(&up, &[0.0, 0.0, 1.0, 0.0]) > 0.9);
        assert_eq!(verdict(&t, &[0.0; 4]), 0.0);
    }
}
