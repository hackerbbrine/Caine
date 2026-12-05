//! Caine Engine — Phase 0: skeleton + Unity bridge.
//!
//! Boots a vendor-neutral GPU, scatters neurons in 3D, and streams a dummy
//! activity frame to Unity over shared memory at a fixed tick rate. The GPU
//! brain core (Phase 1) replaces the dummy generator; everything around it
//! (config, bridge, tick loop) stays.

mod bridge;
mod config;
mod gpu;
mod rng;

use bridge::{ActivityRecord, Bridge, CMD_PAUSE, CMD_RESET, CMD_RESUME};
use config::Config;
use gpu::Gpu;
use rng::Rng;
use std::time::{Duration, Instant};

struct Args {
    config: String,
    headless: bool,
    ticks: Option<u64>, // stop after N ticks (for tests); None = run forever
}

fn parse_args() -> Args {
    let mut a = Args { config: "../configs/default.toml".into(), headless: false, ticks: None };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--headless" => a.headless = true,
            "--config" => a.config = it.next().unwrap_or(a.config.clone()),
            "--ticks" => a.ticks = it.next().and_then(|s| s.parse().ok()),
            other => eprintln!("warning: unknown arg {other}"),
        }
    }
    a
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
    // (device/queue are held for Phase 1; silence unused warnings for now)
    let _ = (&gpu.device, &gpu.queue);

    let n = cfg.neuron_count as usize;
    let positions = scatter_positions(n, cfg.volume_radius, cfg.seed);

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
            // DUMMY dynamics (Phase 1 replaces this with the GPU brain):
            // a travelling wave of membrane potential across the 3D volume.
            let t = sim_time_ms * 0.01;
            for rec in records.iter_mut() {
                let phase = rec.pos[0] * 0.05 + rec.pos[1] * 0.03 + rec.pos[2] * 0.04;
                let v = -65.0 + 50.0 * (t + phase).sin();
                rec.v = v;
                rec.spike = if v >= 25.0 { 1 } else { 0 };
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
