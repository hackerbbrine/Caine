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
mod motor;
mod rng;
mod sensory;

use brain::Brain;
use bridge::{ActivityRecord, Bridge, SensorySizes, CMD_PAUSE, CMD_RESET, CMD_RESUME};
use config::Config;
use gpu::Gpu;
use motor::{MotorDecoder, MotorLayout, CONTROL_NAMES, N_CONTROLS};
use rng::Rng;
use sensory::{SensoryLayout, SensorySystem, SyntheticSenses};
use std::time::{Duration, Instant};

struct Args {
    config: String,
    headless: bool,
    ticks: Option<u64>, // stop after N ticks (for tests); None = run forever
    selftest: bool,
    nettest: bool,
    sensetest: bool,
    regiontest: bool,
    motortest: bool,
    n_override: Option<u32>,
}

fn parse_args() -> Args {
    let mut a = Args {
        config: "../configs/default.toml".into(),
        headless: false,
        ticks: None,
        selftest: false,
        nettest: false,
        sensetest: false,
        regiontest: false,
        motortest: false,
        n_override: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--headless" => a.headless = true,
            "--selftest" => a.selftest = true,
            "--nettest" => a.nettest = true,
            "--sensetest" => a.sensetest = true,
            "--regiontest" => a.regiontest = true,
            "--motortest" => a.motortest = true,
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

/// Phase 2 sensory tests: verify each encoder mathematically, then confirm a
/// sense input actually drives the right brain neurons.
fn sensetest(gpu: &Gpu) {
    use sensory::{Cochlea, PopulationCoder, Retina};
    println!("\n=== sensory encoders ===");

    // 1) Population coder: a value should light the neurons whose preferred value matches.
    let pc = PopulationCoder::new(32, 0.08, 1.0);
    let mut out = vec![0.0f32; 32];
    pc.encode(0.5, &mut out);
    let peak = argmax(&out);
    println!(
        "pop-coder   : value 0.5 -> peak at neuron {}/32 (expect ~16)  [{}]",
        peak,
        if (peak as i32 - 16).abs() <= 2 { "PASS" } else { "FAIL" }
    );

    // 2) Cochlea: a 1 kHz tone should peak the band nearest 1 kHz.
    let fs = 16000.0;
    let n_ch = 32;
    let mut coch = Cochlea::new(n_ch, 100.0, 8000.0, fs, 1.0);
    let tone: Vec<f32> = (0..1600)
        .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / fs).sin())
        .collect();
    let mut co = vec![0.0f32; n_ch];
    coch.encode(&tone, &mut co);
    let cpk = argmax(&co);
    println!(
        "cochlea     : 1 kHz tone -> peak band {} (center {:.0} Hz)  [{}]",
        cpk,
        coch.center_freqs[cpk],
        if (coch.center_freqs[cpk] - 1000.0).abs() < 300.0 { "PASS" } else { "FAIL" }
    );

    // 3) Retina: a bright spot should fire the ganglion cell at that pixel.
    let (w, h) = (16usize, 16usize);
    let mut img = vec![0.0f32; w * h];
    let (sx, sy) = (4usize, 4usize);
    img[sy * w + sx] = 1.0;
    let ret = Retina::new(w, h, 1.0);
    let mut ro = vec![0.0f32; w * h];
    ret.encode(&img, &mut ro);
    let rpk = argmax(&ro);
    println!(
        "retina      : spot at ({},{}) -> peak pixel ({},{})  [{}]",
        sx,
        sy,
        rpk % w,
        rpk / w,
        if rpk == sy * w + sx { "PASS" } else { "FAIL" }
    );

    // 4) Integration: drive a 128-neuron input population and confirm the brain
    //    fires most where the value points. Empty connectivity + no noise → clean.
    println!("--- integration: sense -> brain ---");
    let n = 256u32;
    let type_id = vec![0u32; n as usize];
    let conn = brain::Connectivity::empty(n as usize);
    let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, brain::BrainScalars::quiet(1.0), 7);

    let input_pop = 128usize;
    let value = 0.3f32;
    let coder = PopulationCoder::new(input_pop, 0.06, 8.0);
    let mut i_ext = vec![0.0f32; n as usize];
    coder.encode(value, &mut i_ext[0..input_pop]);
    brain.set_i_ext(&i_ext);
    brain.step(500);
    let counts = brain.read_spike_counts();
    let fired_peak = argmax(&counts[0..input_pop].iter().map(|&c| c as f32).collect::<Vec<_>>());
    let expected = (value * (input_pop - 1) as f32) as usize;
    println!(
        "drive value {} -> brain fires most at neuron {}/{} (expect ~{})  [{}]",
        value,
        fired_peak,
        input_pop,
        expected,
        if (fired_peak as i32 - expected as i32).abs() <= 6 { "PASS" } else { "FAIL" }
    );
}

/// Phase 2 part 2: drive the full sensory layout with synthetic stimuli on a
/// quiet brain and confirm every cortical input region lights up while the
/// interior (unstimulated) stays silent. Proves the live wiring routes each
/// sense into its own neuron population.
fn regiontest(gpu: &Gpu, cfg: &Config) {
    println!("\n=== sensory region routing (synthetic drive, quiet brain) ===");
    let layout = SensoryLayout::new(
        cfg.sense_vec_n as usize,
        cfg.audio_channels as usize,
        cfg.eye_w as usize,
        cfg.eye_h as usize,
    );
    let interior = 256usize;
    let n = (layout.total + interior) as u32;
    let type_id = vec![0u32; n as usize]; // all RS, empty connectivity, no bg noise
    let conn = brain::Connectivity::empty(n as usize);
    let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, brain::BrainScalars::quiet(cfg.dt_ms), cfg.seed);

    let mut senses = SensorySystem::new(layout, cfg.audio_fs, cfg.sense_amp);
    let mut synth = SyntheticSenses::new(cfg.audio_fs, cfg.audio_window as usize, cfg.eye_w as usize, cfg.eye_h as usize);
    let mut i_ext = vec![0.0f32; n as usize];

    let frames = 400u32;
    let steps = 5u32; // ms per frame
    let mut t = 0.0f32;
    for _ in 0..frames {
        let raw = synth.generate(t);
        senses.fill_i_ext(&raw, &mut i_ext);
        brain.set_i_ext(&i_ext);
        brain.step(steps);
        t += (steps * 1) as f32 * cfg.dt_ms;
    }
    let counts = brain.read_spike_counts();
    let region_spikes = |r: sensory::Region| -> u64 {
        counts[r.start..r.end()].iter().map(|&c| c as u64).sum()
    };
    let region_active = |r: sensory::Region| -> usize {
        counts[r.start..r.end()].iter().filter(|&&c| c > 0).count()
    };
    let interior_spikes: u64 = counts[layout.total..n as usize].iter().map(|&c| c as u64).sum();

    let regions = [
        ("sense_vec", layout.sense_vec),
        ("audio    ", layout.audio),
        ("eye_l    ", layout.eye_l),
        ("eye_r    ", layout.eye_r),
    ];
    let mut all_fired = true;
    for (name, r) in regions {
        let sp = region_spikes(r);
        let act = region_active(r);
        if sp == 0 {
            all_fired = false;
        }
        println!(
            "  {name}: {:>4}/{:<4} neurons active   {:>7} spikes",
            act, r.len, sp
        );
    }
    println!("  interior : {interior} neurons unstimulated   {interior_spikes} spikes");
    println!(
        "verdict: {}",
        if all_fired && interior_spikes == 0 {
            "PASS — every sense drives its own region; interior silent"
        } else if all_fired {
            "CHECK — regions fire but interior leaked spikes"
        } else {
            "FAIL — a sensory region stayed dark"
        }
    );
}

/// Phase 3: drive each motor group in turn and confirm the decoder reports the
/// matching control (and only it). Proves the brain→controls readout is wired.
fn motortest(gpu: &Gpu, cfg: &Config) {
    println!("\n=== motor readout: drive each group, decode the control ===");

    let group_n = cfg.motor_group_n as usize;
    let front = 64usize; // interior padding before the motor tail
    let n = (front + N_CONTROLS * group_n) as u32;
    let layout = MotorLayout::new_tail(n as usize, group_n);
    let type_id = vec![0u32; n as usize]; // all RS, empty connectivity, no noise
    let conn = brain::Connectivity::empty(n as usize);

    let window = (cfg.motor_window_ms / cfg.dt_ms).round().max(1.0) as usize;
    let drive = 25.0f32; // strong supra-rheobase push into the selected group

    let mut all_ok = true;
    for target in 0..N_CONTROLS {
        let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, brain::BrainScalars::quiet(cfg.dt_ms), cfg.seed + target as u64);
        let mut dec = MotorDecoder::new(layout, window, cfg.dt_ms, cfg.motor_ref_hz, cfg.motor_threshold);

        let mut i_ext = vec![0.0f32; n as usize];
        let g = layout.groups[target];
        for v in i_ext[g.start..g.end()].iter_mut() {
            *v = drive;
        }
        brain.set_i_ext(&i_ext);

        for _ in 0..(window * 2) {
            brain.step(1);
            let sp = brain.read_spike();
            dec.push(&sp);
        }
        let act = dec.activations();
        let press = dec.pressed();
        let winner = argmax(&act);
        let others_max = (0..N_CONTROLS)
            .filter(|&i| i != target)
            .map(|i| act[i])
            .fold(0.0f32, f32::max);
        let ok = winner == target && press[target] && others_max < cfg.motor_threshold;
        if !ok {
            all_ok = false;
        }
        println!(
            "  drive {:<7} -> act {:.2}  (next-highest {:.2})  pressed={:<5}  [{}]",
            CONTROL_NAMES[target],
            act[target],
            others_max,
            press[target],
            if ok { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "verdict: {}",
        if all_ok {
            "PASS — each control is driven independently by its own neuron group"
        } else {
            "FAIL — motor decode cross-talk or miss"
        }
    );
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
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
    if args.sensetest {
        sensetest(&gpu);
        return;
    }
    if args.regiontest {
        regiontest(&gpu, &cfg);
        return;
    }
    if args.motortest {
        motortest(&gpu, &cfg);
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

    // Sensory system: partition the first slice of neurons into cortical regions
    // and build the encoders that drive them. Synthetic stimuli stand in for
    // Unity until the body/world exist.
    let layout = SensoryLayout::new(
        cfg.sense_vec_n as usize,
        cfg.audio_channels as usize,
        cfg.eye_w as usize,
        cfg.eye_h as usize,
    );
    if layout.total > n {
        eprintln!(
            "warning: sensory input ({}) exceeds neuron_count ({}); senses truncated",
            layout.total, n
        );
    }
    println!(
        "senses      : input {} neurons  (sense {} | audio {} | eyes 2x{}x{})",
        layout.total, cfg.sense_vec_n, cfg.audio_channels, cfg.eye_w, cfg.eye_h
    );
    let mut senses = SensorySystem::new(layout, cfg.audio_fs, cfg.sense_amp);
    let mut synth = SyntheticSenses::new(
        cfg.audio_fs,
        cfg.audio_window as usize,
        cfg.eye_w as usize,
        cfg.eye_h as usize,
    );
    let sens_sizes = SensorySizes {
        sense_vec: cfg.sense_vec_n as usize,
        audio: cfg.audio_window as usize,
        eye_w: cfg.eye_w as usize,
        eye_h: cfg.eye_h as usize,
    };
    let mut i_ext = vec![0.0f32; n];

    // Motor system: the last 6*group_n neurons form six control groups; a
    // sliding-window rate decoder turns their firing into Caine's 6 controls.
    let motor_layout = MotorLayout::new_tail(n, cfg.motor_group_n as usize);
    let per_tick_ms = cfg.dt_ms * cfg.steps_per_tick as f32;
    let motor_window = (cfg.motor_window_ms / per_tick_ms).round().max(1.0) as usize;
    let mut motor = MotorDecoder::new(
        motor_layout,
        motor_window,
        per_tick_ms,
        cfg.motor_ref_hz,
        cfg.motor_threshold,
    );
    println!(
        "motor       : output {} neurons  (6 x {} @ idx {}..{})",
        motor_layout.total, cfg.motor_group_n, motor_layout.start, n
    );
    if motor_layout.start < layout.total {
        eprintln!("warning: motor region overlaps sensory input (neuron_count too small)");
    }

    let mut bridge = if args.headless {
        println!("mode        : headless (no bridge)");
        None
    } else {
        match Bridge::create(cfg.neuron_count, sens_sizes) {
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

            // Senses: prefer fresh data from Unity, else synthetic stimuli.
            let raw = bridge
                .as_mut()
                .and_then(|b| b.read_senses())
                .unwrap_or_else(|| synth.generate(sim_time_ms));
            senses.fill_i_ext(&raw, &mut i_ext);
            brain.set_i_ext(&i_ext);

            // Real GPU brain: advance, then read membrane potential + spikes.
            brain.step_network(cfg.steps_per_tick);
            let v = brain.read_v();
            let sp = brain.read_spike();
            for (rec, (&vv, &s)) in records.iter_mut().zip(v.iter().zip(sp.iter())) {
                rec.v = vv;
                rec.spike = s;
            }
            // Decode motor groups' firing into the 6 controls.
            motor.push(&sp);
        }

        let m_act = motor.activations();
        let m_press = motor.pressed();

        if let Some(b) = bridge.as_mut() {
            b.publish(&records, sim_time_ms, wall_dt_ms);
            b.publish_motor(&m_act, &m_press);
        }

        tick += 1;
        if last_report.elapsed() >= Duration::from_secs(2) {
            let active = records.iter().filter(|r| r.spike != 0).count();
            let held: Vec<&str> = CONTROL_NAMES
                .iter()
                .zip(m_press.iter())
                .filter(|&(_, &p)| p)
                .map(|(name, _)| *name)
                .collect();
            let motor_str = if held.is_empty() { "—".to_string() } else { held.join("+") };
            println!(
                "tick {:>7}  sim_t {:>8.1} ms  active {:>6} / {}  ({:.0} Hz)  motor: {}",
                tick,
                sim_time_ms,
                active,
                n,
                tick as f32 / start.elapsed().as_secs_f32(),
                motor_str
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
