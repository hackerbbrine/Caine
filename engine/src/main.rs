//! Caine Engine — Phase 0: skeleton + Unity bridge.
//!
//! Boots a vendor-neutral GPU, scatters neurons in 3D, and streams a dummy
//! activity frame to Unity over shared memory at a fixed tick rate. The GPU
//! brain core (Phase 1) replaces the dummy generator; everything around it
//! (config, bridge, tick loop) stays.

mod brain;
mod bridge;
mod config;
mod gpu;
mod rng;

use brain::Brain;
use bridge::{ActivityRecord, Bridge, CMD_PAUSE, CMD_RESET, CMD_RESUME};
use config::Config;
use gpu::Gpu;
use rng::Rng;
use std::time::{Duration, Instant};

struct Args {
    config: String,
    headless: bool,
    ticks: Option<u64>, // stop after N ticks (for tests); None = run forever
    selftest: bool,
    nettest: bool,
    n_override: Option<u32>,
}

fn parse_args() -> Args {
    let mut a = Args {
        config: "../configs/default.toml".into(),
        headless: false,
        ticks: None,
        selftest: false,
        nettest: false,
        n_override: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--headless" => a.headless = true,
            "--selftest" => a.selftest = true,
            "--nettest" => a.nettest = true,
            "--config" => a.config = it.next().unwrap_or(a.config.clone()),
            "--n" => a.n_override = it.next().and_then(|s| s.parse().ok()),
            "--ticks" => a.ticks = it.next().and_then(|s| s.parse().ok()),
            other => eprintln!("warning: unknown arg {other}"),
        }
    }
    a
}

/// f–I curve on single RS neurons: inject a current ramp, run 1 s, report Hz.
/// Validates Izhikevich dynamics on the GPU (catches the old HH-style flatline).
fn selftest(gpu: &Gpu) {
    println!("\n=== self-test: single-neuron f-I curve (RS, 1000 ms) ===");
    let n = 64u32;
    let type_id = vec![0u32; n as usize]; // all RS excitatory
    let conn = brain::Connectivity::empty(n as usize);
    let brain = Brain::new(
        &gpu.device,
        &gpu.queue,
        n,
        &type_id,
        &conn,
        brain::BrainScalars::quiet(1.0),
        1,
    );
    let i_ext: Vec<f32> = (0..n).map(|k| (k as f32) / (n as f32) * 20.0).collect();
    brain.set_i_ext(&i_ext);
    brain.step(1000); // 1000 steps @ dt=1 ms = 1 s
    let counts = brain.read_spike_counts();
    for k in (0..n as usize).step_by(8) {
        let bar = "#".repeat((counts[k] / 2) as usize);
        println!("  I={:>5.1}  {:>4} Hz  {}", i_ext[k], counts[k], bar);
    }
    let rheobase = i_ext
        .iter()
        .zip(&counts)
        .find(|(_, c)| **c > 0)
        .map(|(i, _)| *i);
    println!("approx rheobase: {:?} µA (expected ~3–5 for RS)", rheobase);
    let hi = *counts.last().unwrap();
    println!(
        "verdict: {}",
        if rheobase.is_some() && hi > 10 && hi < 500 {
            "PASS — smooth firing onset, no flatline, no runaway"
        } else {
            "CHECK — unexpected f-I shape"
        }
    );
}

/// Scatter neurons uniformly in a sphere (deterministic from seed).
fn scatter_positions(n: usize, radius: f32, seed: u64) -> Vec<[f32; 3]> {
    let mut r = Rng::new(seed ^ 0x5CA7715); // distinct stream
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // rejection sampling inside unit sphere
        loop {
            let x = r.range(-1.0, 1.0);
            let y = r.range(-1.0, 1.0);
            let z = r.range(-1.0, 1.0);
            if x * x + y * y + z * z <= 1.0 {
                out.push([x * radius, y * radius, z * radius]);
                break;
            }
        }
    }
    out
}

/// Network dynamics test: build a sparse E/I network, run 1 s, report population
/// firing stats. The key Phase-1 guard against flatline (0 Hz) and seizure (runaway).
fn nettest(gpu: &Gpu, cfg: &Config, n: u32) {
    println!("\n=== network test: sparse E/I network, 1000 ms ===");
    let positions = scatter_positions(n as usize, cfg.volume_radius, cfg.seed);
    let mut rng = Rng::new(cfg.seed ^ 0xEE11);
    let type_id: Vec<u32> =
        (0..n).map(|_| if rng.f32() < cfg.ei_ratio { 0 } else { 1 }).collect();
    let excit = type_id.iter().filter(|&&t| t == 0).count();

    let conn = brain::build_connectivity(n as usize, &positions, &type_id, cfg, cfg.seed);
    println!(
        "neurons {} ({} exc / {} inh), synapses {}, avg in-degree {:.1}",
        n,
        excit,
        n as usize - excit,
        conn.synapses(),
        conn.synapses() as f32 / n as f32
    );

    let brain = Brain::new(
        &gpu.device,
        &gpu.queue,
        n,
        &type_id,
        &conn,
        brain::BrainScalars::from_config(cfg),
        cfg.seed,
    );

    let ms = 1000u32;
    let t0 = std::time::Instant::now();
    brain.step_network(ms);
    let counts = brain.read_spike_counts();
    let wall = t0.elapsed().as_secs_f32();

    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let active = counts.iter().filter(|&&c| c > 0).count();
    let mean_hz = total as f32 / n as f32 / (ms as f32 / 1000.0);
    let max_hz = *counts.iter().max().unwrap();
    println!(
        "mean rate {:.2} Hz   active {}/{} ({:.0}%)   max {} Hz",
        mean_hz,
        active,
        n,
        100.0 * active as f32 / n as f32,
        max_hz
    );
    println!("compute: {:.0} bio-ms / wall-s  ({:.1}x realtime)", ms as f32 / wall, 1.0 / wall * (ms as f32 / 1000.0));

    let ok = mean_hz > 0.2 && mean_hz < 40.0 && max_hz < 500;
    println!(
        "verdict: {}",
        if ok {
            "PASS — sustained sparse activity (no flatline, no seizure)"
        } else {
            "TUNE — adjust bg_mu / bg_sigma / w_exc / w_inh"
        }
    );
}

fn main() {
    let args = parse_args();
    println!("=== Caine Engine (Phase 0) ===");
    let cfg = Config::load(&args.config);
    println!(
        "neurons     : {}   tick_hz: {}   seed: {:#x}",
        cfg.neuron_count, cfg.tick_hz, cfg.seed
    );

    let gpu = Gpu::new();
    gpu.report();

    if args.selftest {
        selftest(&gpu);
        return;
    }
    if args.nettest {
        nettest(&gpu, &cfg, args.n_override.unwrap_or(20_000));
        return;
    }

    let n = cfg.neuron_count as usize;
    let positions = scatter_positions(n, cfg.volume_radius, cfg.seed);
    let mut rng = Rng::new(cfg.seed ^ 0xEE11);
    let type_id: Vec<u32> =
        (0..n).map(|_| if rng.f32() < cfg.ei_ratio { 0 } else { 1 }).collect();
    println!("building connectivity for {n} neurons...");
    let conn = brain::build_connectivity(n, &positions, &type_id, &cfg, cfg.seed);
    println!(
        "synapses    : {} (avg in-degree {:.1})",
        conn.synapses(),
        conn.synapses() as f32 / n as f32
    );
    let brain = Brain::new(
        &gpu.device,
        &gpu.queue,
        cfg.neuron_count,
        &type_id,
        &conn,
        brain::BrainScalars::from_config(&cfg),
        cfg.seed,
    );

    let mut bridge = if args.headless {
        println!("mode        : headless (no bridge)");
        None
    } else {
        match Bridge::create(cfg.neuron_count) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("bridge      : failed ({e}); continuing headless");
                None
            }
        }
    };

    // activity scratch buffer, reused each tick
    let mut records: Vec<ActivityRecord> = positions
        .iter()
        .map(|&pos| ActivityRecord { pos, v: -65.0, spike: 0 })
        .collect();

    let tick_dt = Duration::from_secs_f32(1.0 / cfg.tick_hz.max(1.0));
    let mut sim_time_ms = 0.0f32;
    let mut paused = false;
    let mut tick: u64 = 0;
    let start = Instant::now();
    let mut last = Instant::now();
    let mut last_report = Instant::now();

    println!("running     : Ctrl-C to stop\n");

    loop {
        let frame_start = Instant::now();
        let wall_dt_ms = last.elapsed().as_secs_f32() * 1000.0;
        last = Instant::now();

        if let Some(b) = bridge.as_mut() {
            match b.take_command() {
                CMD_PAUSE => paused = true,
                CMD_RESUME => paused = false,
                CMD_RESET => {
                    sim_time_ms = 0.0;
                    tick = 0;
                }
                _ => {}
            }
        }

        if !paused {
            sim_time_ms += cfg.dt_ms * cfg.steps_per_tick as f32;
            // Real GPU brain: advance, then read membrane potential + spikes.
            brain.step_network(cfg.steps_per_tick);
            let v = brain.read_v();
            let sp = brain.read_spike();
            for (rec, (&vv, &s)) in records.iter_mut().zip(v.iter().zip(sp.iter())) {
                rec.v = vv;
                rec.spike = s;
            }
        }

        if let Some(b) = bridge.as_mut() {
            b.publish(&records, sim_time_ms, wall_dt_ms);
        }

        tick += 1;
        if last_report.elapsed() >= Duration::from_secs(2) {
            let active = records.iter().filter(|r| r.spike != 0).count();
            println!(
                "tick {:>7}  sim_t {:>8.1} ms  active {:>6} / {}  ({:.0} Hz)",
                tick,
                sim_time_ms,
                active,
                n,
                tick as f32 / start.elapsed().as_secs_f32()
            );
            last_report = Instant::now();
        }

        if let Some(limit) = args.ticks {
            if tick >= limit {
                println!("\nreached --ticks {limit}; exiting.");
                break;
            }
        }

        // maintain tick rate
        if let Some(rem) = tick_dt.checked_sub(frame_start.elapsed()) {
            std::thread::sleep(rem);
        }
    }
}
