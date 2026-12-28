//! Caine Engine — Phase 0: skeleton + Unity bridge.
//!
//! Boots a vendor-neutral GPU, scatters neurons in 3D, and streams a dummy
//! activity frame to Unity over shared memory at a fixed tick rate. The GPU
//! brain core (Phase 1) replaces the dummy generator; everything around it
//! (config, bridge, tick loop) stays.

mod brain;
mod bridge;
mod config;
mod critic;
mod gpu;
mod memory;
mod motor;
mod circuit;
mod life;
mod mind;
mod recall;
mod spatial;
mod rng;
mod sensory;
mod wmreceptor;
mod snapshot;
mod teacher;
mod world;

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
    learntest: bool,
    snaptest: bool,
    save: Option<String>,
    load: Option<String>,
    n_override: Option<u32>,
    reflextest: bool,
    teachtest: bool,
    embody: bool,
    memtest: bool,
    wmreceptor: bool,
    recall: bool,
    salience: bool,
    trials: Option<usize>,
    life: bool,
    remaptest: bool,
    mind: bool,
    bench: bool,
    seed_override: Option<u64>,
    help: bool,
}

/// Parse a seed as decimal or `0x`-prefixed hex.
fn parse_seed(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse().ok()
    }
}

fn print_usage() {
    println!(
        "Caine Engine — GPU spiking-neural-network core\n\n\
         USAGE: engine [MODE] [OPTIONS]\n\n\
         Default (no mode): run the live brain, stream activity to Unity over the\n\
         shared-memory bridge, drive senses (synthetic until Unity), decode motor.\n\n\
         MODES (run a self-test and exit):\n  \
           --selftest     single-neuron f-I curve (Izhikevich dynamics)\n  \
           --nettest      sparse E/I network stats + realtime factor\n  \
           --sensetest    sensory encoders (population / cochlea / retina)\n  \
           --regiontest   senses route into their own cortical regions\n  \
           --motortest    each of the 6 controls decodes from its own group\n  \
           --learntest    reward-modulated STDP learns a cue->action mapping\n  \
           --reflextest   full stack: a sense cue learns to trigger a control\n  \
           --teachtest    deep-RL Teacher (actor-critic) trains the student\n  \
           --embody       embodied: tutor teaches Caine to orient to a target\n  \
           --memtest      working memory: a recurrent attractor holds a thought\n  \
           --wmreceptor   working memory with receptor-based synapses vs legacy (switch speed, stability)\n  \
           --recall       memory-guided orienting: Caine looks where a target WAS\n  \
           --salience     A5 salience: a priority stage lets the brighter target win the memory and the gaze (--trials n, default 4000)\n  \
           --life         continuous life: the same brain left running, learning (--load a --recall brain)\n  \
           --mind         live in the Unity body: the composed brain drives his gaze (--load it)\n  \
           --remaptest    remapping: the memory of where something is moves with his gaze\n  \
           --snaptest     save/load round-trip is bit-for-bit identical\n  \
           --bench        realtime envelope across neuron counts\n\n\
         OPTIONS:\n  \
           --config <path>  config TOML (default ../configs/default.toml)\n  \
           --n <count>      override neuron_count\n  \
           --ticks <n>      stop the live loop after n ticks\n  \
           --headless       live loop without the Unity bridge\n  \
           --save <path>    write the brain on clean exit\n  \
           --load <path>    resume a saved brain instead of building fresh\n  \
           --help, -h       this message"
    );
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
        learntest: false,
        snaptest: false,
        save: None,
        load: None,
        n_override: None,
        reflextest: false,
        teachtest: false,
        embody: false,
        memtest: false,
        wmreceptor: false,
        recall: false,
        salience: false,
        trials: None,
        life: false,
        remaptest: false,
        mind: false,
        bench: false,
        seed_override: None,
        help: false,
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
            "--learntest" => a.learntest = true,
            "--snaptest" => a.snaptest = true,
            "--reflextest" => a.reflextest = true,
            "--teachtest" => a.teachtest = true,
            "--embody" => a.embody = true,
            "--memtest" => a.memtest = true,
            "--wmreceptor" => a.wmreceptor = true,
            "--recall" => a.recall = true,
            "--salience" => a.salience = true,
            "--trials" => a.trials = it.next().and_then(|s| s.parse().ok()),
            "--life" => a.life = true,
            "--remaptest" => a.remaptest = true,
            "--mind" => a.mind = true,
            "--bench" => a.bench = true,
            "--save" => a.save = it.next(),
            "--load" => a.load = it.next(),
            "--config" => a.config = it.next().unwrap_or(a.config.clone()),
            "--n" => a.n_override = it.next().and_then(|s| s.parse().ok()),
            "--seed" => a.seed_override = it.next().and_then(|s| parse_seed(&s)),
            "--ticks" => a.ticks = it.next().and_then(|s| s.parse().ok()),
            "--help" | "-h" => a.help = true,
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
        (0..n).map(|_| if rng.f32() < cfg.ei_ratio { brain::T_RS } else { brain::T_FS }).collect();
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

/// Phase 4: reward-modulated learning. A small input→output network with plastic
/// excitatory synapses is taught, by reward alone, that cue A should drive output
/// group X and cue B should drive group Y. No weights are hand-set toward the
/// answer — the Teacher only says "right" or "wrong" each trial.
fn learntest(gpu: &Gpu, cfg: &Config) {
    use teacher::{AssocLesson, Teacher};
    println!("\n=== reward-modulated learning: cue -> correct action ===");

    let n_in = 64usize;
    let n_out = 64usize;
    let k_inh = 12usize; // per-side cross-inhibition pool
    let n = (n_in + n_out + 2 * k_inh) as u32;
    let group = 32usize; // cue A = in[0..32], cue B = in[32..64]; X = out[0..32], Y = out[32..64]
    let in_lo = 0usize;
    let out_lo = n_in; // outputs [64..128): X = [64..96), Y = [96..128)
    let ox_lo = out_lo;
    let oy_lo = out_lo + group;
    let ihx_lo = n_in + n_out; // inhX: driven by X, suppresses Y
    let ihy_lo = ihx_lo + k_inh; // inhY: driven by Y, suppresses X
    let w_init = 0.1f32; // weak start: bias (not raw input drive) picks the winner
    let w_oe = 0.7f32; // output → its inhibitory pool (fixed, excitatory)
    let w_fb = 2.5f32; // inhibitory → opposing output (fixed, negative)

    // CSC-by-post with cross-inhibition (winner-take-all): the losing action
    // falls silent, so only the chosen pathway gathers eligibility — clean
    // credit assignment. Outputs list plastic input synapses FIRST.
    let mut offsets = vec![0u32; n as usize + 1];
    let mut pre_index = Vec::new();
    let mut weight = Vec::new();
    let edge = |p: usize, w: f32, pi: &mut Vec<u32>, ww: &mut Vec<f32>| {
        pi.push(p as u32);
        ww.push(w);
    };
    for post in 0..n as usize {
        if (ox_lo..ox_lo + group).contains(&post) {
            for pre in in_lo..in_lo + n_in {
                edge(pre, w_init, &mut pre_index, &mut weight);
            }
            for pre in ihy_lo..ihy_lo + k_inh {
                edge(pre, -w_fb, &mut pre_index, &mut weight);
            }
        } else if (oy_lo..oy_lo + group).contains(&post) {
            for pre in in_lo..in_lo + n_in {
                edge(pre, w_init, &mut pre_index, &mut weight);
            }
            for pre in ihx_lo..ihx_lo + k_inh {
                edge(pre, -w_fb, &mut pre_index, &mut weight);
            }
        } else if (ihx_lo..ihx_lo + k_inh).contains(&post) {
            for pre in ox_lo..ox_lo + group {
                edge(pre, w_oe, &mut pre_index, &mut weight);
            }
        } else if (ihy_lo..ihy_lo + k_inh).contains(&post) {
            for pre in oy_lo..oy_lo + group {
                edge(pre, w_oe, &mut pre_index, &mut weight);
            }
        }
        offsets[post + 1] = pre_index.len() as u32;
    }
    let out_syn_base: Vec<usize> = (0..n_out).map(|o| offsets[out_lo + o] as usize).collect();
    let conn = brain::Connectivity { offsets, pre_index, weight };
    let mut type_id = vec![brain::T_RS; n as usize]; // inputs + outputs excitatory
    for t in type_id[ihx_lo..ihx_lo + 2 * k_inh].iter_mut() {
        *t = brain::T_FS; // inhibitory pools
    }

    let sc = brain::BrainScalars {
        dt: 1.0,
        syn_scale: 1.0,
        tau_syn: 5.0,
        tau_ou: 5.0,
        bg_mu: 0.0,
        bg_sigma: 1.0, // mild noise; exploration comes from explicit action-babbling
        plastic: true,
        tau_pre: 20.0,
        tau_post: 20.0,
        tau_elig: 200.0,
        a_plus: 1.0,
        a_minus: 0.0, // Hebbian (non-negative) eligibility; reward's sign alone
        lr: 0.03,     //   decides potentiation vs depression (avoids sign flips)
        w_max: 4.0,
        std_u: 0.0, std_tau_rec: 200.0, tau_syn_slow: 120.0, // no memory cells
        receptor_mode: false,
    };
    let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, sc, cfg.seed ^ 0x1EA2);

    let drive = 12.0f32;
    let bias = 6.0f32; // exploratory nudge that makes one output group "try" an action
    let set_cue = |cue: usize| -> Vec<f32> {
        let mut i_ext = vec![0.0f32; n as usize];
        let lo = cue * group;
        for v in i_ext[lo..lo + group].iter_mut() {
            *v = drive;
        }
        i_ext
    };
    // cue drive + an exploratory bias onto output group `act` (0=X, 1=Y)
    let set_cue_act = |cue: usize, act: usize| -> Vec<f32> {
        let mut i_ext = set_cue(cue);
        let lo = n_in + act * group;
        for v in i_ext[lo..lo + group].iter_mut() {
            *v = bias;
        }
        i_ext
    };
    let out_groups = |counts: &[u32]| -> [u32; 2] {
        let x: u32 = counts[n_in..n_in + group].iter().sum();
        let y: u32 = counts[n_in + group..n_in + 2 * group].iter().sum();
        [x, y]
    };
    // mean weight of the four input-block → output-group pathways: AX, AY, BX, BY
    let blocks = |w: &[f32]| -> [f32; 4] {
        let mut sum = [0.0f64; 4];
        let mut cnt = [0u32; 4];
        for o in 0..n_out {
            let og = if o < group { 0 } else { 1 };
            for j in 0..n_in {
                let ib = if j < group { 0 } else { 1 };
                let b = ib * 2 + og; // AX=0, AY=1, BX=2, BY=3
                sum[b] += w[out_syn_base[o] + j] as f64;
                cnt[b] += 1;
            }
        }
        let mut out = [0.0f32; 4];
        for b in 0..4 {
            out[b] = (sum[b] / cnt[b].max(1) as f64) as f32;
        }
        out
    };
    // Gentle, bias-free probe: drive the cue near threshold so the learned
    // weight gap (not raw drive) decides which output group wins.
    let probe_drive = 6.0f32;
    let probe = |cue: usize| -> [u32; 2] {
        let mut i_ext = vec![0.0f32; n as usize];
        let lo = cue * group;
        for v in i_ext[lo..lo + group].iter_mut() {
            *v = probe_drive;
        }
        brain.set_i_ext(&i_ext);
        brain.set_reward(0.0);
        brain.reset_counts();
        brain.step_network(80); // no plasticity kernel → weights frozen
        out_groups(&brain.read_spike_counts())
    };

    let w0 = blocks(&brain.read_weights());
    let before_a = probe(0);
    let before_b = probe(1);

    let lesson = AssocLesson::default();
    let mut rng = Rng::new(0xBEEF_F00D);
    let trials = 800usize;
    let mut correct = 0usize;
    let mut correct_late = 0usize; // accuracy over the last quarter (post-learning)
    for t in 0..trials {
        let cue = t % 2;
        // explore: randomly "try" one action this trial (action babbling)
        let act = if rng.f32() < 0.5 { 0 } else { 1 };
        brain.reset_elig();
        brain.reset_traces();
        // cue + exploratory action window: eligibility builds, no reward yet
        brain.set_reward(0.0);
        brain.set_i_ext(&set_cue_act(cue, act));
        brain.reset_counts();
        brain.step_learn(40);
        let outs = out_groups(&brain.read_spike_counts());
        // Teacher rewards the action the student actually took (its winner).
        let r = lesson.reward(cue, &outs);
        correct += (lesson.winner(&outs) == Some(cue)) as usize;
        // reward window: dopamine turns eligibility into weight change (inputs off)
        brain.set_i_ext(&vec![0.0f32; n as usize]);
        brain.set_reward(r);
        brain.step_learn(12);
    }
    brain.set_reward(0.0);

    // Final unprompted policy: bias-free probes on the trained weights.
    let eval_trials = 200usize;
    for e in 0..eval_trials {
        let cue = e % 2;
        correct_late += (lesson.winner(&probe(cue)) == Some(cue)) as usize;
    }
    let late_trials = eval_trials;

    let w1 = blocks(&brain.read_weights());
    let after_a = probe(0);
    let after_b = probe(1);

    println!("mean weight       AX    AY    BX    BY");
    println!("  before          {:.2}  {:.2}  {:.2}  {:.2}", w0[0], w0[1], w0[2], w0[3]);
    println!("  after           {:.2}  {:.2}  {:.2}  {:.2}", w1[0], w1[1], w1[2], w1[3]);
    println!("behavior (output X spikes vs Y spikes):");
    println!(
        "  cue A  before X{:<4} Y{:<4}  after X{:<4} Y{:<4}   (want X>Y)",
        before_a[0], before_a[1], after_a[0], after_a[1]
    );
    println!(
        "  cue B  before X{:<4} Y{:<4}  after X{:<4} Y{:<4}   (want Y>X)",
        before_b[0], before_b[1], after_b[0], after_b[1]
    );
    let late_pct = 100.0 * correct_late as f32 / late_trials.max(1) as f32;
    println!(
        "exploration reward rate: {}/{}    final unprompted policy accuracy: {}/{} ({:.0}%)",
        correct, trials, correct_late, late_trials, late_pct
    );

    let weights_ok = w1[0] > w1[1] && w1[3] > w1[2];
    let behavior_ok = after_a[0] > after_a[1] && after_b[1] > after_b[0];
    let policy_ok = late_pct >= 80.0;
    println!(
        "verdict: {}",
        if weights_ok && behavior_ok && policy_ok {
            "PASS — reward alone taught cue A->X and cue B->Y"
        } else if weights_ok && behavior_ok {
            "PASS (weak) — correct associations, policy accuracy below target"
        } else if weights_ok {
            "PARTIAL — weights diverged correctly but behavior weak"
        } else {
            "FAIL — no correct association formed"
        }
    );
}

/// Benchmark the realtime envelope across neuron counts: how much biological
/// time the engine simulates per wall-second, and where it crosses 1x realtime.
fn bench(gpu: &Gpu, cfg: &Config) {
    println!("\n=== benchmark: realtime envelope (dt={} ms) ===", cfg.dt_ms);
    let sizes: [u32; 6] = [20_000, 50_000, 100_000, 200_000, 400_000, 800_000];
    println!("    neurons     synapses   mean Hz   build s   bio-ms/wall-s   xRT");
    for &n in &sizes {
        let t_build = Instant::now();
        let positions = scatter_positions(n as usize, cfg.volume_radius, cfg.seed);
        let mut rng = Rng::new(cfg.seed ^ 0xEE11);
        let type_id: Vec<u32> =
            (0..n).map(|_| if rng.f32() < cfg.ei_ratio { brain::T_RS } else { brain::T_FS }).collect();
        let conn = brain::build_connectivity(n as usize, &positions, &type_id, cfg, cfg.seed);
        let build_s = t_build.elapsed().as_secs_f32();
        let brain = Brain::new(
            &gpu.device,
            &gpu.queue,
            n,
            &type_id,
            &conn,
            brain::BrainScalars::from_config(cfg),
            cfg.seed,
        );

        brain.step_network(50);
        let _ = brain.read_spike_counts(); // flush warm-up
        brain.reset_counts();
        let ms = 500u32;
        let t0 = Instant::now();
        brain.step_network(ms);
        let counts = brain.read_spike_counts(); // forces GPU completion
        let wall = t0.elapsed().as_secs_f32();

        let total: u64 = counts.iter().map(|&c| c as u64).sum();
        let mean_hz = total as f32 / n as f32 / (ms as f32 / 1000.0);
        let bio_per_s = ms as f32 / wall;
        let xrt = bio_per_s / 1000.0;
        println!(
            "  {:>9}  {:>11}   {:>6.1}   {:>7.2}   {:>13.0}   {:>4.2}x",
            n,
            conn.synapses(),
            mean_hz,
            build_s,
            bio_per_s,
            xrt
        );
    }
    println!("(xRT >= 1.0 = faster than biological realtime at this dt)");
}

/// Full-stack sensorimotor reflex: a bright vertical bar on the LEFT vs RIGHT of
/// a (retina-encoded) visual field must learn to trigger the LEFT vs RIGHT motor
/// group — taught by reward alone. Exercises retina → brain → motor groups →
/// Teacher → reward-modulated STDP as one pipeline.
fn reflextest(gpu: &Gpu, cfg: &Config) {
    use sensory::Retina;
    use teacher::{AssocLesson, Teacher};
    println!("\n=== sensorimotor reflex: see a side -> move that way ===");

    let (w, h) = (8usize, 16usize);
    let n_pix = w * h; // retina input neurons
    let out_n = 32usize; // per motor group (LEFT, RIGHT)
    let k_inh = 12usize;
    let n = (n_pix + 2 * out_n + 2 * k_inh) as u32;
    let in_lo = 0usize;
    let lft_lo = n_pix; // LEFT motor group
    let rgt_lo = n_pix + out_n; // RIGHT motor group
    let ihl_lo = n_pix + 2 * out_n; // inh driven by LEFT, suppresses RIGHT
    let ihr_lo = ihl_lo + k_inh; // inh driven by RIGHT, suppresses LEFT
    let w_init = 0.1f32;
    let w_oe = 0.7f32;
    let w_fb = 2.5f32;

    let mut offsets = vec![0u32; n as usize + 1];
    let mut pre_index = Vec::new();
    let mut weight = Vec::new();
    let edge = |p: usize, wt: f32, pi: &mut Vec<u32>, ww: &mut Vec<f32>| {
        pi.push(p as u32);
        ww.push(wt);
    };
    for post in 0..n as usize {
        if (lft_lo..lft_lo + out_n).contains(&post) {
            for pre in in_lo..in_lo + n_pix {
                edge(pre, w_init, &mut pre_index, &mut weight);
            }
            for pre in ihr_lo..ihr_lo + k_inh {
                edge(pre, -w_fb, &mut pre_index, &mut weight);
            }
        } else if (rgt_lo..rgt_lo + out_n).contains(&post) {
            for pre in in_lo..in_lo + n_pix {
                edge(pre, w_init, &mut pre_index, &mut weight);
            }
            for pre in ihl_lo..ihl_lo + k_inh {
                edge(pre, -w_fb, &mut pre_index, &mut weight);
            }
        } else if (ihl_lo..ihl_lo + k_inh).contains(&post) {
            for pre in lft_lo..lft_lo + out_n {
                edge(pre, w_oe, &mut pre_index, &mut weight);
            }
        } else if (ihr_lo..ihr_lo + k_inh).contains(&post) {
            for pre in rgt_lo..rgt_lo + out_n {
                edge(pre, w_oe, &mut pre_index, &mut weight);
            }
        }
        offsets[post + 1] = pre_index.len() as u32;
    }
    let conn = brain::Connectivity { offsets, pre_index, weight };
    let mut type_id = vec![brain::T_RS; n as usize];
    for t in type_id[ihl_lo..ihl_lo + 2 * k_inh].iter_mut() {
        *t = brain::T_FS;
    }

    let sc = brain::BrainScalars {
        dt: 1.0, syn_scale: 1.0, tau_syn: 5.0, tau_ou: 5.0,
        bg_mu: 0.0, bg_sigma: 1.0,
        plastic: true,
        tau_pre: 20.0, tau_post: 20.0, tau_elig: 200.0,
        a_plus: 1.0, a_minus: 0.0, lr: 0.03, w_max: 4.0,
        std_u: 0.0, std_tau_rec: 200.0, tau_syn_slow: 120.0, // no memory cells
        receptor_mode: false,
    };
    let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, sc, cfg.seed ^ 0x5EE);

    // Retina-encoded cue: a bright vertical bar at a left or right column.
    let retina = Retina::new(w, h, 18.0);
    let cue_img = |cue: usize| -> Vec<f32> {
        let col = if cue == 0 { 1 } else { w - 2 }; // LEFT vs RIGHT column
        let mut img = vec![0.0f32; w * h];
        for y in 0..h {
            img[y * w + col] = 1.0;
        }
        img
    };
    let bias = 6.0f32;
    let make_input = |cue: usize, act: Option<usize>| -> Vec<f32> {
        let mut i_ext = vec![0.0f32; n as usize];
        retina.encode(&cue_img(cue), &mut i_ext[in_lo..in_lo + n_pix]);
        if let Some(a) = act {
            let lo = if a == 0 { lft_lo } else { rgt_lo };
            for v in i_ext[lo..lo + out_n].iter_mut() {
                *v += bias;
            }
        }
        i_ext
    };
    let out_groups = |counts: &[u32]| -> [u32; 2] {
        let l: u32 = counts[lft_lo..lft_lo + out_n].iter().sum();
        let r: u32 = counts[rgt_lo..rgt_lo + out_n].iter().sum();
        [l, r]
    };
    let probe = |cue: usize| -> [u32; 2] {
        brain.set_i_ext(&make_input(cue, None));
        brain.set_reward(0.0);
        brain.reset_counts();
        brain.step_network(80);
        out_groups(&brain.read_spike_counts())
    };

    let before = [probe(0), probe(1)];

    let lesson = AssocLesson::default();
    let mut rng = Rng::new(0x5EE_D);
    let trials = 800usize;
    for t in 0..trials {
        let cue = t % 2;
        let act = if rng.f32() < 0.5 { 0 } else { 1 };
        brain.reset_elig();
        brain.reset_traces();
        brain.set_reward(0.0);
        brain.set_i_ext(&make_input(cue, Some(act)));
        brain.reset_counts();
        brain.step_learn(40);
        let outs = out_groups(&brain.read_spike_counts());
        let r = lesson.reward(cue, &outs);
        brain.set_i_ext(&vec![0.0f32; n as usize]);
        brain.set_reward(r);
        brain.step_learn(12);
    }
    brain.set_reward(0.0);

    let eval = 200usize;
    let mut ok_count = 0usize;
    for e in 0..eval {
        let cue = e % 2;
        ok_count += (lesson.winner(&probe(cue)) == Some(cue)) as usize;
    }
    let after = [probe(0), probe(1)];
    let pct = 100.0 * ok_count as f32 / eval as f32;

    println!("response (LEFT-group spikes vs RIGHT-group spikes):");
    println!("  see-LEFT   before L{:<4} R{:<4}  after L{:<4} R{:<4}   (want L>R)", before[0][0], before[0][1], after[0][0], after[0][1]);
    println!("  see-RIGHT  before L{:<4} R{:<4}  after L{:<4} R{:<4}   (want R>L)", before[1][0], before[1][1], after[1][0], after[1][1]);
    println!("final reflex accuracy: {}/{} ({:.0}%)", ok_count, eval, pct);
    let ok = after[0][0] > after[0][1] && after[1][1] > after[1][0] && pct >= 80.0;
    println!(
        "verdict: {}",
        if ok {
            "PASS — learned to move toward the side it sees"
        } else {
            "FAIL — reflex did not form"
        }
    );
}

/// Deep-RL Teacher: a K-way sensorimotor association learned under an
/// actor-critic tutor. The student (a spiking WTA network) is the actor; it
/// explores actions. A learned value network (the critic) turns the world's raw
/// reward into a reward-prediction error (RPE) — the dopamine signal that gates
/// the student's three-factor STDP. Over training the student learns to pick the
/// action matching the cue it sees, and the critic's RPE anneals toward zero.
fn teachtest(gpu: &Gpu, cfg: &Config) {
    use sensory::Retina;
    use teacher::ActorCritic;

    const K: usize = 4; // cues / actions (directions)
    println!("\n=== deep-RL Teacher: {K}-way sense→act, actor-critic tutor ===");

    let (w, h) = (8usize, 12usize);
    let n_pix = w * h;
    let out_n = 24usize; // neurons per motor group
    let k_inh = 10usize; // neurons per inhibitory pool
    let in_lo = 0usize;
    let grp_lo = |g: usize| n_pix + g * out_n;
    let inh_lo = |g: usize| n_pix + K * out_n + g * k_inh;
    let n = (n_pix + K * out_n + K * k_inh) as u32;
    let w_init = 0.1f32;
    let w_oe = 0.7f32; // group → its inhibitory pool
    let w_fb = 2.5f32; // inhibitory pool → competing groups (cross-inhibition)

    // Post-centric connectivity (CSC): inputs → every group (plastic); each
    // group drives its own inhibitory pool, which suppresses all OTHER groups.
    let mut offsets = vec![0u32; n as usize + 1];
    let mut pre_index: Vec<u32> = Vec::new();
    let mut weight: Vec<f32> = Vec::new();
    for post in 0..n as usize {
        let in_group = (0..K).find(|&g| (grp_lo(g)..grp_lo(g) + out_n).contains(&post));
        let in_inh = (0..K).find(|&g| (inh_lo(g)..inh_lo(g) + k_inh).contains(&post));
        if let Some(_g) = in_group {
            for pre in in_lo..in_lo + n_pix {
                pre_index.push(pre as u32);
                weight.push(w_init);
            }
            // cross-inhibition from every other group's pool
            for other in 0..K {
                if other == _g {
                    continue;
                }
                for pre in inh_lo(other)..inh_lo(other) + k_inh {
                    pre_index.push(pre as u32);
                    weight.push(-w_fb);
                }
            }
        } else if let Some(g) = in_inh {
            for pre in grp_lo(g)..grp_lo(g) + out_n {
                pre_index.push(pre as u32);
                weight.push(w_oe);
            }
        }
        offsets[post + 1] = pre_index.len() as u32;
    }
    let conn = brain::Connectivity { offsets, pre_index, weight };
    let mut type_id = vec![brain::T_RS; n as usize];
    for g in 0..K {
        for t in type_id[inh_lo(g)..inh_lo(g) + k_inh].iter_mut() {
            *t = brain::T_FS; // inhibitory pools are FS
        }
    }

    let sc = brain::BrainScalars {
        dt: 1.0, syn_scale: 1.0, tau_syn: 5.0, tau_ou: 5.0,
        bg_mu: 0.0, bg_sigma: 1.0,
        plastic: true,
        tau_pre: 20.0, tau_post: 20.0, tau_elig: 200.0,
        a_plus: 1.0, a_minus: 0.0, lr: 0.03, w_max: 4.0,
        std_u: 0.0, std_tau_rec: 200.0, tau_syn_slow: 120.0, // no memory cells
        receptor_mode: false,
    };
    let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, sc, cfg.seed ^ 0x7EAC);

    // Cue: a bright vertical bar at one of K columns.
    let retina = Retina::new(w, h, 18.0);
    let cue_img = |cue: usize| -> Vec<f32> {
        let col = ((cue as f32) / (K as f32 - 1.0) * (w as f32 - 1.0)).round() as usize;
        let mut img = vec![0.0f32; w * h];
        for y in 0..h {
            img[y * w + col.min(w - 1)] = 1.0;
        }
        img
    };
    let bias = 6.0f32;
    let make_input = |cue: usize, act: Option<usize>| -> Vec<f32> {
        let mut i_ext = vec![0.0f32; n as usize];
        retina.encode(&cue_img(cue), &mut i_ext[in_lo..in_lo + n_pix]);
        if let Some(a) = act {
            for v in i_ext[grp_lo(a)..grp_lo(a) + out_n].iter_mut() {
                *v += bias;
            }
        }
        i_ext
    };
    let group_counts = |counts: &[u32]| -> Vec<u32> {
        (0..K).map(|g| counts[grp_lo(g)..grp_lo(g) + out_n].iter().sum()).collect()
    };
    let zeros = vec![0.0f32; n as usize];
    let probe = |cue: usize| -> usize {
        brain.set_i_ext(&make_input(cue, None));
        brain.set_reward(0.0);
        brain.reset_counts();
        brain.step_network(80);
        argmax_u32(&group_counts(&brain.read_spike_counts()))
    };
    let eval_accuracy = |reps: usize| -> f32 {
        let mut ok = 0usize;
        for c in 0..K {
            for _ in 0..reps {
                ok += (probe(c) == c) as usize;
            }
        }
        ok as f32 / (K * reps) as f32
    };

    let state = |cue: usize| -> Vec<f32> {
        let mut s = vec![0.0f32; K];
        s[cue] = 1.0;
        s
    };

    // The actor-critic tutor. Its critic is the "deep" value network.
    let mut teacher = ActorCritic::new(K, 24, K, 0.03, 0.9, 1.0, cfg.seed ^ 0xDEE9);
    let mut rng = Rng::new(cfg.seed ^ 0x7EAC_DEE9);

    let before = eval_accuracy(40);
    println!("before training: greedy accuracy {:.0}%  (chance {:.0}%)", before * 100.0, 100.0 / K as f32);

    let trials = 4000usize;
    let block = 500usize;
    println!("training {trials} trials (uniform action exploration, RPE-gated STDP):");
    let mut block_rpe = 0.0f32;
    for t in 0..trials {
        let cue = (rng.f32() * K as f32) as usize % K;
        let act = (rng.f32() * K as f32) as usize % K; // exploration (babble)

        // Action window: build eligibility (reward still 0, so no weight change).
        brain.reset_elig();
        brain.reset_traces();
        brain.set_reward(0.0);
        brain.set_i_ext(&make_input(cue, Some(act)));
        brain.reset_counts();
        brain.step_learn(40);

        // World reward for taking `act` in state `cue`. The tutor trains its
        // critic on it (RPE used only to track the critic's convergence)...
        let env_r = if act == cue { 1.0 } else { -1.0 };
        let rpe = teacher.teach(&state(cue), act, env_r, None);
        block_rpe += rpe.abs();

        // ...and gates the student's plasticity with the *advantage*, which
        // stays informative after the critic converges. Reward pulse applies
        // dopamine × eligibility to the weights.
        let dopamine = teacher.advantage(&state(cue), act);
        brain.set_i_ext(&zeros);
        brain.set_reward(dopamine);
        brain.step_learn(12);

        if (t + 1) % block == 0 {
            let acc = eval_accuracy(20);
            // critic quality: mean margin Q(correct) − mean Q(others)
            let mut margin = 0.0f32;
            for c in 0..K {
                let q = teacher.q(&state(c));
                let other: f32 = (0..K).filter(|&a| a != c).map(|a| q[a]).sum::<f32>() / (K as f32 - 1.0);
                margin += q[c] - other;
            }
            margin /= K as f32;
            println!(
                "  trial {:>5}  accuracy {:>3.0}%   mean|RPE| {:.3}   critic margin {:+.2}",
                t + 1,
                acc * 100.0,
                block_rpe / block as f32,
                margin
            );
            block_rpe = 0.0;
        }
    }
    brain.set_reward(0.0);

    let after = eval_accuracy(80);
    // critic learned the table: argmax Q(state=c) == c for every cue
    let critic_ok = (0..K).all(|c| argmax(&teacher.q(&state(c))) == c);
    println!("after training:  greedy accuracy {:.0}%", after * 100.0);
    println!("critic argmax matches cue for all {K} states: {critic_ok}");
    let pass = after >= 0.75 && after > before + 0.2 && critic_ok;
    println!(
        "verdict: {}",
        if pass {
            "PASS — the deep-RL Teacher trained the student to a competent policy"
        } else {
            "CHECK — learning trend present; see the per-block curve above"
        }
    );
}

/// Embodied teaching: the deep-RL tutor teaches Caine a real in-world task —
/// **orient toward a target**. A bright target sits off-centre in Caine's visual
/// field; it is rendered into both retinas and flows through the real
/// retina → cortex → motor pathway. Caine explores with its four gaze controls
/// (left/right/up/down); the world rewards moving the target toward centre; the
/// actor-critic tutor turns that reward into the advantage signal that gates the
/// student's three-factor STDP. Publishes to the bridge so Unity can watch Caine
/// learn to look at things. Fully verifiable headless.
fn embody(gpu: &Gpu, cfg: &Config, headless: bool, save: Option<&str>, load: Option<&str>) {
    use sensory::Retina;
    use teacher::ActorCritic;
    use world::{OrientWorld, ACT_NAMES};

    const K: usize = 4; // gaze actions: left, right, up, down (+ implicit "none")
    let (ew, eh) = (13usize, 9usize); // retina per eye
    let n_eye = ew * eh;
    let n_pix = 2 * n_eye; // two eyes
    let out_n = 24usize; // neurons per motor group
    let k_inh = 10usize; // neurons per inhibitory pool
    let grp_lo = |g: usize| n_pix + g * out_n;
    let inh_lo = |g: usize| n_pix + K * out_n + g * k_inh;
    let n = (n_pix + K * out_n + K * k_inh) as u32;
    let w_init = 0.1f32;
    let w_oe = 0.7f32;
    let w_fb = 2.5f32;

    println!("\n=== embodied: tutor teaches Caine to orient toward a target ===");
    println!(
        "brain       : {n} neurons  (2x{ew}x{eh} retinas -> {K} gaze groups, two-axis WTA)"
    );

    // Connectivity (CSC): every pixel of both eyes → every gaze group (plastic);
    // each group drives its own inhibitory pool, which suppresses ONLY its axis
    // partner (left↔right, up↔down) — two independent competitions, not one.
    let mut offsets = vec![0u32; n as usize + 1];
    let mut pre_index: Vec<u32> = Vec::new();
    let mut weight: Vec<f32> = Vec::new();
    for post in 0..n as usize {
        let in_group = (0..K).find(|&g| (grp_lo(g)..grp_lo(g) + out_n).contains(&post));
        let in_inh = (0..K).find(|&g| (inh_lo(g)..inh_lo(g) + k_inh).contains(&post));
        if let Some(g_self) = in_group {
            for pre in 0..n_pix {
                pre_index.push(pre as u32);
                weight.push(w_init);
            }
            // Two independent 2-way competitions: horizontal (left↔right) and
            // vertical (up↔down). A group is inhibited ONLY by its axis partner
            // (g ^ 1: 0↔1, 2↔3), so a diagonal target can drive one horizontal
            // AND one vertical group at once — the key to the full-field task
            // without any hidden layer.
            let partner = g_self ^ 1;
            for pre in inh_lo(partner)..inh_lo(partner) + k_inh {
                pre_index.push(pre as u32);
                weight.push(-w_fb);
            }
        } else if let Some(g) = in_inh {
            for pre in grp_lo(g)..grp_lo(g) + out_n {
                pre_index.push(pre as u32);
                weight.push(w_oe);
            }
        }
        offsets[post + 1] = pre_index.len() as u32;
    }
    let conn = brain::Connectivity { offsets, pre_index, weight };
    let mut type_id = vec![brain::T_RS; n as usize];
    for g in 0..K {
        for t in type_id[inh_lo(g)..inh_lo(g) + k_inh].iter_mut() {
            *t = brain::T_FS; // inhibitory pools are FS
        }
    }

    let sc = brain::BrainScalars {
        dt: 1.0, syn_scale: 1.0, tau_syn: 5.0, tau_ou: 5.0,
        bg_mu: 0.0, bg_sigma: 1.0,
        plastic: true,
        tau_pre: 20.0, tau_post: 20.0, tau_elig: 200.0,
        a_plus: 1.0, a_minus: 0.0, lr: 0.03, w_max: 4.0,
        std_u: 0.0, std_tau_rec: 200.0, tau_syn_slow: 120.0, // no memory cells
        receptor_mode: false,
    };
    let brain_seed = cfg.seed ^ 0xE_B0D;
    let brain = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, sc, brain_seed);

    // Resume a previously-taught brain (--load): restore its learned weights.
    let mut resumed = false;
    if let Some(path) = load {
        match snapshot::load(path) {
            Ok(snap) if snap.n == n => {
                brain.restore(&snap.state);
                resumed = true;
                println!("resume      : loaded {path} — a brain Caine was already taught");
            }
            Ok(snap) => {
                eprintln!("resume      : {path} has {} neurons, expected {n}; training fresh", snap.n)
            }
            Err(e) => eprintln!("resume      : could not load {path}: {e}; training fresh"),
        }
    }

    let retina = Retina::new(ew, eh, 16.0);
    // Encode both rendered eyes into the input region of i_ext.
    let encode_eyes = |world: &OrientWorld, i_ext: &mut [f32]| {
        for v in i_ext[..n_pix].iter_mut() {
            *v = 0.0;
        }
        let (el, er) = world.render();
        retina.encode(&el, &mut i_ext[0..n_eye]);
        retina.encode(&er, &mut i_ext[n_eye..n_pix]);
    };
    // Full-field targets, diagonals included — the hard task. Caine solves it by
    // decomposing gaze into two independent axes (the 2-way WTA wired above), so
    // a diagonal target drives a horizontal AND a vertical move in one step.
    let mk_world = |seed: u64| OrientWorld::with_mode(ew, eh, seed, true);
    let group_counts = |counts: &[u32]| -> [u32; K] {
        let mut gc = [0u32; K];
        for (g, c) in gc.iter_mut().enumerate() {
            *c = counts[grp_lo(g)..grp_lo(g) + out_n].iter().sum();
        }
        gc
    };
    // Decode the four group counts into graded activations plus a clean gaze
    // *move*: each axis independently picks its winner (if it fired enough), so
    // the move can be a single direction OR a diagonal (one horizontal + one
    // vertical). `combo` is the 2-hot action the body actually executes.
    let min_spikes = (out_n / 3) as u32;
    let decode = |gc: &[u32; K]| -> ([f32; 4], [f32; 4]) {
        let mut act = [0.0f32; 4];
        for i in 0..K {
            act[i] = (gc[i] as f32 / out_n as f32).min(1.0);
        }
        let mut combo = [0.0f32; 4];
        // horizontal axis: left (0) vs right (1)
        if gc[0].max(gc[1]) >= min_spikes {
            if gc[0] >= gc[1] { combo[0] = 1.0; } else { combo[1] = 1.0; }
        }
        // vertical axis: up (2) vs down (3)
        if gc[2].max(gc[3]) >= min_spikes {
            if gc[2] >= gc[3] { combo[2] = 1.0; } else { combo[3] = 1.0; }
        }
        (act, combo)
    };

    let mut i_ext = vec![0.0f32; n as usize];
    let zeros = vec![0.0f32; n as usize];
    const ACTION_MS: u32 = 40;
    const REWARD_MS: u32 = 12;
    const EVAL_MS: u32 = 60;

    // Non-plastic, no-babble probe: what does Caine do from vision alone?
    let probe_action = |world: &OrientWorld, i_ext: &mut [f32]| -> ([f32; 4], [f32; 4]) {
        encode_eyes(world, i_ext);
        for v in i_ext[n_pix..].iter_mut() {
            *v = 0.0;
        }
        brain.set_i_ext(i_ext);
        brain.set_reward(0.0);
        brain.reset_counts();
        brain.step_network(EVAL_MS);
        decode(&group_counts(&brain.read_spike_counts()))
    };

    // Open-loop competence: fraction of random targets for which Caine's gaze
    // move actually brings the target closer to centre (the honest embodied
    // success criterion — at a 45° target, both axes count).
    let one_hot = |a: usize| -> [f32; 4] {
        let mut v = [0.0f32; 4];
        if a < 4 {
            v[a] = 1.0;
        }
        v
    };
    // The nine one-step gaze moves: stay put, one of four single axes, or one of
    // four diagonals (a horizontal + a vertical together).
    let combos: [[f32; 4]; 9] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0],
    ];
    // Caine's chosen gaze (possibly a diagonal) counts as correct when it
    // captures at least 85% of the best one-step centring available from this
    // view — a scale-free bar that a true 45° target can only clear by moving
    // BOTH axes, not just the dominant one.
    let is_best_combo = |w: &OrientWorld, combo: &[f32; 4]| -> bool {
        let best = combos.iter().map(|c| w.preview(*c)).fold(f32::MIN, f32::max);
        best > 1e-3 && w.preview(*combo) >= 0.85 * best
    };
    // Single-axis criterion for scoring the 4-way discrete critic (it only ever
    // proposes one axis): is its pick the best of the four single moves?
    let is_best_single = |w: &OrientWorld, action: usize| -> bool {
        let best = (0..4).map(|a| w.preview(one_hot(a))).fold(f32::MIN, f32::max);
        best > 1e-3 && w.preview(one_hot(action)) >= best - 0.05
    };
    let mut eval_rng = Rng::new(cfg.seed ^ 0x_E_A1);
    let eval_accuracy = |reps: usize, rng: &mut Rng, i_ext: &mut [f32]| -> f32 {
        let mut ok = 0usize;
        let mut probe_world = mk_world(rng.f32().to_bits() as u64 ^ 0xA11);
        for _ in 0..reps {
            probe_world.respawn();
            let (_, combo) = probe_action(&probe_world, i_ext);
            if is_best_combo(&probe_world, &combo) {
                ok += 1;
            }
        }
        ok as f32 / reps as f32
    };

    // Closed-loop competence: drop a target off-centre and let Caine drive its
    // own gaze (vision only, no babble, no learning) for a short horizon; report
    // the mean final centring error. Lower = Caine learned to look at things.
    let eval_centering = |episodes: usize, rng: &mut Rng, i_ext: &mut [f32]| -> (f32, f32) {
        let mut start_err = 0.0f32;
        let mut final_err = 0.0f32;
        let mut world = mk_world(rng.f32().to_bits() as u64 ^ 0xB22);
        for _ in 0..episodes {
            world.respawn();
            start_err += world.error();
            for _ in 0..24 {
                let (_, combo) = probe_action(&world, i_ext);
                // Apply the brain's decoded gaze move (single axis or diagonal).
                world.step(combo);
            }
            final_err += world.error();
        }
        (start_err / episodes as f32, final_err / episodes as f32)
    };

    // Closed-loop TRACKING: the target drifts on its own (a slow random walk);
    // Caine must keep following it with vision alone. Reports the fraction of
    // steps the target stays centred — i.e. how well Caine holds its gaze on a
    // moving thing.
    // Returns the mean gaze error while chasing the drifting target — a
    // threshold-free measure (lower = Caine keeps the target nearer its gaze
    // centre). A still brain lets the target wander off (large error).
    let track = |steps: usize, rng: &mut Rng, i_ext: &mut [f32]| -> f32 {
        let mut w = mk_world(rng.f32().to_bits() as u64 ^ 0x7ACC);
        w.tx = 0.0;
        w.ty = 0.0;
        let mut err_sum = 0.0f32;
        for _ in 0..steps {
            w.drift(rng, 0.09);
            let (_, combo) = probe_action(&w, i_ext);
            w.apply(combo);
            err_sum += w.error();
        }
        err_sum / steps as f32
    };

    // Four directional actions (targets always start off-centre, so "none" is
    // never the right answer during training). Clean discrete credit assignment.
    let mut tutor = ActorCritic::new(4, 24, 4, 0.03, 0.9, 1.0, cfg.seed ^ 0xDEE9);
    let mut rng = Rng::new(cfg.seed ^ 0x_E_B0D_DEE9);

    let before_acc = eval_accuracy(120, &mut eval_rng, &mut i_ext);
    let (before_s, before_f) = eval_centering(40, &mut eval_rng, &mut i_ext);
    let before_track = track(600, &mut eval_rng, &mut i_ext);
    println!(
        "before:  orient-accuracy {:.0}%   centering {:.2} -> {:.2}   tracking error {:.2}",
        before_acc * 100.0, before_s, before_f, before_track
    );

    // Optional bridge so a Unity body can visualize the learning live.
    let positions = scatter_positions(n as usize, cfg.volume_radius, cfg.seed ^ 0xE_B0D);
    let sens_sizes = SensorySizes { sense_vec: 1, audio: 1, eye_w: ew, eye_h: eh };
    let mut bridge = if headless {
        None
    } else {
        match Bridge::create(n, sens_sizes) {
            Ok(b) => {
                println!("bridge      : open ({n} neurons) — attach the Unity body to watch");
                Some(b)
            }
            Err(e) => {
                eprintln!("bridge      : {e}; continuing headless");
                None
            }
        }
    };
    let mut records: Vec<ActivityRecord> = positions
        .iter()
        .map(|&pos| ActivityRecord { pos, v: -65.0, spike: 0 })
        .collect();

    let mut live = mk_world(cfg.seed ^ 0xA_C710);
    let trials = if resumed { 0 } else { 12000usize };
    let block = 2000usize;
    let bias = 7.0f32; // drive forced onto the explored group during its window
    println!("training    : {trials} orient steps (vision-driven, action babbling, advantage-gated STDP)");
    let mut sim_ms = 0.0f32;
    let mut block_reward = 0.0f32;

    for t in 0..trials {
        // Fresh off-centre target each step: an i.i.d. stream of orient problems
        // (the continuous body loop is exercised in the closed-loop eval below).
        live.respawn();
        let state = live.state();
        // Explore one gaze action (action babbling): drive ONLY that group so
        // the coincidence to credit is unambiguous — clean credit assignment.
        let action = (rng.f32() * K as f32) as usize % K;

        encode_eyes(&live, &mut i_ext);
        for v in i_ext[n_pix..].iter_mut() {
            *v = 0.0;
        }
        for v in i_ext[grp_lo(action)..grp_lo(action) + out_n].iter_mut() {
            *v += bias;
        }
        brain.reset_elig();
        brain.reset_traces();
        brain.set_reward(0.0);
        brain.set_i_ext(&i_ext);
        brain.reset_counts();
        brain.step_learn(ACTION_MS);
        let gc = group_counts(&brain.read_spike_counts());

        // The world advances in response to the one explored action; the tutor
        // learns its value and hands back the advantage as dopamine.
        let mut act4 = [0.0f32; 4];
        act4[action] = 1.0;
        let reward = live.step(act4);
        block_reward += reward;
        // One-shot orienting: each gaze step is judged on its own immediate
        // payoff (a contextual bandit), so the critic learns a clean value for
        // "this view, this gaze" without random-walk bootstrap noise.
        let _rpe = tutor.teach(&state, action, reward, None);
        let dopamine = tutor.advantage(&state, action);

        brain.set_i_ext(&zeros);
        brain.set_reward(dopamine);
        brain.step_learn(REWARD_MS);
        sim_ms += (ACTION_MS + REWARD_MS) as f32;
        let (act_pub, _) = decode(&gc);

        // Stream to Unity (cheap, every few trials).
        if let Some(b) = bridge.as_mut() {
            if t % 3 == 0 {
                let v = brain.read_v();
                let sp = brain.read_spike();
                for (rec, (&vv, &s)) in records.iter_mut().zip(v.iter().zip(sp.iter())) {
                    rec.v = vv;
                    rec.spike = s;
                }
                b.publish(&records, sim_ms, 0.0);
                let mut m_act = [0.0f32; N_CONTROLS];
                let mut m_press = [false; N_CONTROLS];
                // map gaze groups → the body's left/right/up/down controls
                for (gi, &ci) in [2usize, 3, 4, 5].iter().enumerate() {
                    m_act[ci] = act_pub[gi];
                    m_press[ci] = act_pub[gi] >= 0.3;
                }
                b.publish_motor(&m_act, &m_press);
            }
        }

        if (t + 1) % block == 0 {
            let acc = eval_accuracy(80, &mut eval_rng, &mut i_ext);
            let mut margin = 0.0f32;
            // critic value of the ideal action vs the mean, averaged over states
            for _ in 0..40 {
                let mut pw = mk_world(eval_rng.f32().to_bits() as u64);
                pw.respawn();
                let q = tutor.q(&pw.state());
                let ideal = pw.ideal_action();
                let mean = q.iter().sum::<f32>() / q.len() as f32;
                margin += q[ideal] - mean;
            }
            margin /= 40.0;
            println!(
                "  step {:>5}  orient-acc {:>3.0}%   mean reward {:+.2}   critic margin {:+.2}",
                t + 1,
                acc * 100.0,
                block_reward / block as f32,
                margin
            );
            block_reward = 0.0;
        }
    }
    brain.set_reward(0.0);

    let after_acc = eval_accuracy(200, &mut eval_rng, &mut i_ext);
    let (after_s, after_f) = eval_centering(60, &mut eval_rng, &mut i_ext);
    let after_track = track(600, &mut eval_rng, &mut i_ext);
    // Critic learned the task: its highest-valued action is a best gaze move.
    let mut critic_ok = 0usize;
    let mut critic_tot = 0usize;
    let mut cw = mk_world(cfg.seed ^ 0xC817);
    for _ in 0..200 {
        cw.respawn();
        if is_best_single(&cw, argmax(&tutor.q(&cw.state()))) {
            critic_ok += 1;
        }
        critic_tot += 1;
    }
    let critic_rate = critic_ok as f32 / critic_tot as f32;

    // Robustness to clutter: the same orient test, but a dimmer distractor blob
    // also sits in view, and Caine must look past it to the TRUE target
    // (is_best_combo scores centring the real target only). Training never sees a
    // distractor, so this is a generalization probe, not part of the pass bar —
    // it shows how much clutter the two-axis readout tolerates before the
    // brightness-weighted gaze gets pulled off the target.
    let eval_robust = |amp: f32, reps: usize, rng: &mut Rng, i_ext: &mut [f32]| -> f32 {
        let mut ok = 0usize;
        let mut pw = mk_world(rng.f32().to_bits() as u64 ^ 0xC1_7E);
        pw.set_distractor(amp);
        for _ in 0..reps {
            pw.respawn();
            let (_, combo) = probe_action(&pw, i_ext);
            if is_best_combo(&pw, &combo) {
                ok += 1;
            }
        }
        ok as f32 / reps as f32
    };
    let robust_dim = eval_robust(0.35, 200, &mut eval_rng, &mut i_ext);
    let robust_bright = eval_robust(0.6, 200, &mut eval_rng, &mut i_ext);

    let verb = if resumed { "resumed" } else { "after" };
    println!(
        "\n{verb}: orient-accuracy {:.0}%   centering {:.2} -> {:.2}   tracking error {:.2} (was {:.2})",
        after_acc * 100.0, after_s, after_f, after_track, before_track
    );
    println!(
        "clutter: orients to the true target {:.0}% with a dim distractor (0.35x), {:.0}% with a bright one (0.6x)",
        robust_dim * 100.0, robust_bright * 100.0
    );
    if !resumed {
        println!("critic:  best action points at target {:.0}% of the time", critic_rate * 100.0);
    }
    println!("sample responses (target -> Caine's gaze):");
    let combo_name = |c: &[f32; 4]| -> String {
        let mut s = String::new();
        if c[0] > 0.5 { s.push('L'); }
        if c[1] > 0.5 { s.push('R'); }
        if c[2] > 0.5 { s.push('U'); }
        if c[3] > 0.5 { s.push('D'); }
        if s.is_empty() { s.push('.'); }
        s
    };
    let mut demo = mk_world(0xD3A0);
    for _ in 0..6 {
        demo.respawn();
        let (_, combo) = probe_action(&demo, &mut i_ext);
        println!(
            "   target ({:+.2},{:+.2}) ideal {:>5} -> Caine {:>3} {}",
            demo.tx, demo.ty,
            ACT_NAMES[demo.ideal_action()],
            combo_name(&combo),
            if is_best_combo(&demo, &combo) { "ok" } else { ".." }
        );
    }

    let learned = if resumed {
        // The tutor isn't saved — only Caine's brain is — so a reloaded brain
        // just has to still be competent (orienting + holding a moving target).
        after_acc >= 0.6 && after_track < 0.35
    } else {
        after_acc >= 0.6
            && after_acc > before_acc + 0.2
            && after_f < before_f
            && after_track < before_track * 0.6 // clearly better at holding a moving target
            && critic_rate >= 0.6
    };
    println!(
        "verdict: {}",
        match (learned, resumed) {
            (true, true) => "PASS — the reloaded brain still orients toward, and tracks, what it sees",
            (true, false) => "PASS — the tutor taught Caine to orient toward, and track, what it sees",
            (false, _) => "CHECK — learning trend present; see the per-block curve above",
        }
    );

    // Persist the taught brain (--save), so the learned competence can be
    // reloaded later with `--embody --load <path>`.
    if let Some(path) = save {
        let state = brain.read_state();
        match snapshot::save(path, n, brain_seed, &sc, &type_id, &positions, &conn, &state, &[]) {
            Ok(()) => {
                let mb = std::fs::metadata(path).map(|m| m.len() as f32 / 1e6).unwrap_or(0.0);
                println!("saved brain : {path} ({mb:.2} MB) — resume with --embody --load {path}");
            }
            Err(e) => eprintln!("save failed : {path}: {e}"),
        }
    }
}

/// Persistence round-trip: run a plastic network, snapshot it, reload into a
/// fresh brain, then advance both identically and confirm they stay bit-for-bit
/// in lock-step — proving save/load preserves dynamics, weights, and RNG.
fn snaptest(gpu: &Gpu, cfg: &Config) {
    println!("\n=== snapshot save/load round-trip ===");
    let n = 2000u32;
    let positions = scatter_positions(n as usize, cfg.volume_radius, cfg.seed);
    let mut rng = Rng::new(cfg.seed ^ 0xEE11);
    let type_id: Vec<u32> =
        (0..n).map(|_| if rng.f32() < cfg.ei_ratio { brain::T_RS } else { brain::T_FS }).collect();
    let conn = brain::build_connectivity(n as usize, &positions, &type_id, cfg, cfg.seed);
    let mut sc = brain::BrainScalars::from_config(cfg);
    sc.plastic = true;
    sc.bg_mu = cfg.bg_mu;
    sc.bg_sigma = cfg.bg_sigma;

    let a = Brain::new(&gpu.device, &gpu.queue, n, &type_id, &conn, sc, cfg.seed);
    // exercise dynamics + learning so every buffer is non-trivial
    a.set_reward(0.2);
    a.step_learn(150);

    let path = std::env::temp_dir().join("caine_snaptest.bin");
    let path = path.to_string_lossy().to_string();
    let state = a.read_state();
    snapshot::save(&path, n, cfg.seed, &sc, &type_id, &positions, &conn, &state, &[])
        .expect("save");
    let file_mb = std::fs::metadata(&path).map(|m| m.len() as f32 / 1e6).unwrap_or(0.0);
    println!("saved {} ({:.2} MB, {} synapses)", path, file_mb, state.weight.len());

    let snap = snapshot::load(&path).expect("load");
    assert_eq!(snap.n, n);
    let b = Brain::new(
        &gpu.device,
        &gpu.queue,
        snap.n,
        &snap.type_id,
        &snap.connectivity(),
        snap.scalars,
        snap.seed,
    );
    b.restore(&snap.state);

    // advance both identically; they must produce identical spikes
    a.set_reward(0.0);
    b.set_reward(0.0);
    a.reset_counts();
    b.reset_counts();
    a.step_network(120);
    b.step_network(120);
    let ca = a.read_spike_counts();
    let cb = b.read_spike_counts();
    let mismatches = ca.iter().zip(&cb).filter(|(x, y)| x != y).count();
    let total_a: u64 = ca.iter().map(|&c| c as u64).sum();

    // weights must match exactly right after restore
    let wa = a.read_weights();
    let wb = b.read_weights();
    let wmis = wa.iter().zip(&wb).filter(|(x, y)| x != y).count();

    println!("post-reload: {} spikes over 120 ms, spike-count mismatches {}/{}", total_a, mismatches, n);
    println!("weight mismatches after restore: {}/{}", wmis, wa.len());
    println!(
        "verdict: {}",
        if mismatches == 0 && wmis == 0 && total_a > 0 {
            "PASS — reloaded brain is identical and resumes in lock-step"
        } else {
            "FAIL — snapshot did not round-trip exactly"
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

fn argmax_u32(v: &[u32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

/// Outcome of one working-memory trial (see `wm_trial`).
struct WmResult {
    baseline_hz: f32, // mean memory rate before anything is written (must stay ~0)
    persist: f32,     // share of held activity in the written slot, long after input
    rate_a: f32,      // that slot's firing rate while holding (Hz)
    update: f32,      // share in the newly-written slot after a rewrite
    rate_b: f32,
    moved: bool, // the bump really moved (new slot > old slot)
}

impl WmResult {
    fn pass(&self) -> bool {
        // alive, but not pathologically pinned to firing every step
        let sane = |hz: f32| (5.0..=250.0).contains(&hz);
        self.baseline_hz < 2.0
            && self.persist >= 0.8
            && sane(self.rate_a)
            && self.update >= 0.8
            && sane(self.rate_b)
            && self.moved
    }
}

/// One working-memory trial on the GPU. First stay silent and confirm nothing
/// ignites on its own (no hallucinated memory); then write slot A, wait out the
/// transient, and measure the hold; then write slot B and measure again. Holds
/// are measured only AFTER a grace period of zero input, so a decaying echo of
/// the write can't masquerade as memory.
/// Brain-level settings a working-memory bank runs under.
#[derive(Clone, Copy, Debug)]
struct WmBrain {
    tau_syn: f32,     // synaptic current decay (ms)
    bg_sigma: f32,    // background noise: desynchronizes each slot into a population
    std_u: f32,       // short-term depression: fraction of transmitter used per spike
    std_tau_rec: f32, // ... and its recovery time (ms)
}

fn wm_trial(gpu: &Gpu, seed: u64, p: &memory::WmParams, wb: &WmBrain, verbose: bool) -> WmResult {
    let n = p.n();
    let conn = brain::Connectivity::from_edges(n, memory::edges(p, 0));
    let type_id = memory::type_ids(p);
    let sc = brain::BrainScalars {
        dt: 1.0,
        syn_scale: 1.0,
        tau_syn: 5.0,               // fast default (no fast cells in this bank)
        tau_syn_slow: wb.tau_syn,   // the memory cells' slow synapses
        tau_ou: 5.0,
        bg_mu: 0.0,
        bg_sigma: wb.bg_sigma,
        plastic: false,
        tau_pre: 20.0,
        tau_post: 20.0,
        tau_elig: 200.0,
        a_plus: 1.0,
        a_minus: 0.0,
        lr: 0.0,
        w_max: 4.0,
        // depression makes recurrent drive saturate with rate, so the attractor
        // holds at a sane rate instead of running away to firing every step
        std_u: wb.std_u,
        std_tau_rec: wb.std_tau_rec,
        receptor_mode: false,
    };
    let brain = Brain::new(&gpu.device, &gpu.queue, n as u32, &type_id, &conn, sc, seed);
    let mut i_ext = vec![0.0f32; n];
    let mut phase = |write: Option<usize>, ms: u32| -> (Vec<u32>, u32) {
        memory::write_input(p, 0, write, &mut i_ext);
        brain.set_i_ext(&i_ext);
        brain.reset_counts();
        brain.step_network(ms);
        let c = brain.read_spike_counts();
        let slots: Vec<u32> =
            (0..p.slots).map(|s| c[p.slot_range(0, s)].iter().sum::<u32>()).collect();
        let inh = c[p.inh_range(0)].iter().sum::<u32>();
        (slots, inh)
    };
    let show = |label: &str, slots: &[u32], inh: u32| {
        if verbose {
            let bars = slots.iter().map(|s| format!("{s:>4}")).collect::<Vec<_>>().join(" ");
            println!("  {label:<28} slots [{bars} ]  inh {inh:>4}");
        }
    };
    let share = |slots: &[u32], s: usize| -> f32 {
        let t: u32 = slots.iter().sum();
        if t == 0 {
            0.0
        } else {
            slots[s] as f32 / t as f32
        }
    };
    let hz = |spikes: u32, neurons: usize, ms: u32| -> f32 {
        spikes as f32 / neurons as f32 / (ms as f32 / 1000.0)
    };

    const WRITE_MS: u32 = 150;
    const GRACE_MS: u32 = 150;
    const HOLD_MS: u32 = 300;
    let (a, b) = (1usize, p.slots - 2);

    // A full second of silence: spontaneous ignition is a per-second hazard,
    // and a working memory that "imagines" a target every few seconds is broken.
    const BLANK_MS: u32 = 1000;
    phase(None, 100); // settle
    let (blank, blank_inh) = phase(None, BLANK_MS);
    show("blank, 1 s (never written)", &blank, blank_inh);
    let baseline_hz = hz(blank.iter().sum::<u32>(), p.n_mem(), BLANK_MS);

    let (w1, w1i) = phase(Some(a), WRITE_MS);
    show(&format!("write slot {a}"), &w1, w1i);
    phase(None, GRACE_MS);
    let (h1, h1i) = phase(None, HOLD_MS);
    show(&format!("hold ({GRACE_MS}ms+ after input)"), &h1, h1i);

    let (w2, w2i) = phase(Some(b), WRITE_MS);
    show(&format!("write slot {b}"), &w2, w2i);
    phase(None, GRACE_MS);
    let (h2, h2i) = phase(None, HOLD_MS);
    show(&format!("hold ({GRACE_MS}ms+ after input)"), &h2, h2i);

    WmResult {
        baseline_hz,
        persist: share(&h1, a),
        rate_a: hz(h1[a], p.per_slot, HOLD_MS),
        update: share(&h2, b),
        rate_b: hz(h2[b], p.per_slot, HOLD_MS),
        moved: h2[b] > h2[a],
    }
}

/// The tuned working-memory operating point: bank shape + strengths, plus the
/// brain-level settings (synaptic τ, noise, short-term depression) it runs with.
///
/// Found by grid search (≈2,300 configurations, each scored over several seeds
/// with the full protocol). What the search taught:
///  * Linear synapses can't do it: an assembly is either off or runs away to
///    firing every 1 ms step. Short-term depression (U=0.3, 300 ms) makes the
///    recurrent drive saturate, so the held state sits at a sane rate.
///  * Fast synapses with big weights synchronize a slot into bursts that drain
///    it together. Slow (NMDA-like, 120 ms) synapses with small weights turn the
///    recurrence into a smooth drive and make a lone noise spike ~1/30 of it.
///  * The pool is tuned so ONE held slot drives it near threshold (free for the
///    winner) but TWO push it over — so a new write evicts the old memory
///    without any special gating signal.
///  * A resting bias (−3) stops noise igniting a slot on its own; w_rec 2.0 is
///    the centre of the plateau where both holding and rewriting are reliable.
fn wm_default() -> (memory::WmParams, WmBrain) {
    let p = memory::WmParams {
        slots: 6,
        per_slot: 20,
        inh: 12,
        w_rec: 2.0,
        w_inh: 0.5,
        w_me: 0.1,
        i_write: 15.0,
        i_gate: 0.0, // the thresholded pool alone handles clear-and-load
        i_rest: -3.0,
    };
    let wb = WmBrain { tau_syn: 120.0, bg_sigma: 1.0, std_u: 0.3, std_tau_rec: 300.0 };
    (p, wb)
}

/// Working memory: a recurrent winner-take-all attractor that HOLDS STATE (see
/// `memory.rs`). The first thing in Caine that is not a reflex: write a slot,
/// remove ALL input, and it keeps firing — a thought outliving its stimulus.
/// Write another slot and the memory updates. Checked across seeds, with a
/// no-hallucination control and holds measured well after the input is gone.
fn memtest(gpu: &Gpu, cfg: &Config) {
    println!("\n=== working memory: a recurrent attractor holds a thought ===");
    let (p, wb) = wm_default();
    println!(
        "brain       : {} slots x {} exc + {} inh = {} neurons  (recurrent winner-take-all attractor)",
        p.slots, p.per_slot, p.inh, p.n()
    );
    println!(
        "synapses    : slow (tau {} ms) with short-term depression U={} recovery {} ms",
        wb.tau_syn, wb.std_u, wb.std_tau_rec
    );
    let r = wm_trial(gpu, cfg.seed ^ 0x6E_6007, &p, &wb, true);
    println!(
        "\nno false memory : unwritten bank fires {:.1} Hz (silent = nothing imagined)",
        r.baseline_hz
    );
    println!(
        "persistence     : written slot holds {:.0}% of activity at {:.0} Hz, 150 ms+ after ALL input stopped",
        r.persist * 100.0, r.rate_a
    );
    println!(
        "update          : rewrite moves the bump -> new slot holds {:.0}% at {:.0} Hz (moved: {})",
        r.update * 100.0, r.rate_b, r.moved
    );

    // Robustness: the same protocol on fresh noise across many seeds.
    let seeds = 10u64;
    let mut passed = 0usize;
    for k in 0..seeds {
        let s = cfg.seed ^ (k + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let t = wm_trial(gpu, s, &p, &wb, false);
        if t.pass() {
            passed += 1;
        } else {
            println!(
                "  seed {k}: FAIL  blank {:.1} Hz  persist {:.0}% @ {:.0} Hz  update {:.0}% @ {:.0} Hz  moved {}",
                t.baseline_hz, t.persist * 100.0, t.rate_a, t.update * 100.0, t.rate_b, t.moved
            );
        }
    }
    println!("robustness      : {passed}/{seeds} seeds pass the full write/hold/rewrite protocol");

    let pass = r.pass() && passed as u64 >= seeds - 1;
    println!(
        "verdict: {}",
        if pass {
            "PASS — activity outlasts its stimulus, nothing is imagined, and the memory can be rewritten"
        } else {
            "CHECK — see the per-seed failures above"
        }
    );
}

fn main() {
    let args = parse_args();
    if args.help {
        print_usage();
        return;
    }
    println!("=== Caine Engine ===");
    let mut cfg = Config::load(&args.config);
    if let Some(n) = args.n_override {
        cfg.neuron_count = n; // --n overrides config for the live/save/load path
    }
    if let Some(s) = args.seed_override {
        cfg.seed = s; // --seed overrides for reproducibility sweeps
    }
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
    if args.learntest {
        learntest(&gpu, &cfg);
        return;
    }
    if args.snaptest {
        snaptest(&gpu, &cfg);
        return;
    }
    if args.reflextest {
        reflextest(&gpu, &cfg);
        return;
    }
    if args.teachtest {
        teachtest(&gpu, &cfg);
        return;
    }
    if args.embody {
        embody(&gpu, &cfg, args.headless, args.save.as_deref(), args.load.as_deref());
        return;
    }
    if args.memtest {
        memtest(&gpu, &cfg);
        return;
    }
    if args.remaptest {
        spatial::remaptest(&gpu, cfg.seed);
        return;
    }
    if args.wmreceptor {
        let (p, wb) = wm_default();
        let syn = wmreceptor::Synapses {
            tau_slow: wb.tau_syn,
            bg_sigma: wb.bg_sigma,
            std_u: wb.std_u,
            std_tau_rec: wb.std_tau_rec,
        };
        wmreceptor::run(&gpu, cfg.seed, p, syn);
        return;
    }
    if args.mind {
        mind::run(&gpu, cfg.seed, args.load.as_deref(), args.save.as_deref(), args.ticks);
        return;
    }
    if args.life {
        life::experiment(&gpu, cfg.seed, args.load.as_deref(), args.save.as_deref());
        return;
    }
    if args.recall {
        recall::experiment(&gpu, cfg.seed, args.save.as_deref());
        return;
    }
    if args.salience {
        recall::salience_experiment(&gpu, cfg.seed, args.trials.unwrap_or(4000));
        return;
    }
    if args.bench {
        bench(&gpu, &cfg);
        return;
    }

    // Build fresh from config, or resume from a snapshot (--load).
    let (n, positions, type_id, conn, scalars, seed, brain) = match args.load.as_deref() {
        Some(path) => match snapshot::load(path) {
            Ok(snap) => {
                let nn = snap.n as usize;
                println!(
                    "resume      : loaded {} ({} neurons, {} synapses)",
                    path,
                    nn,
                    snap.state.weight.len()
                );
                let conn = snap.connectivity();
                let brain = Brain::new(
                    &gpu.device,
                    &gpu.queue,
                    snap.n,
                    &snap.type_id,
                    &conn,
                    snap.scalars,
                    snap.seed,
                );
                brain.restore(&snap.state);
                (nn, snap.positions, snap.type_id, conn, snap.scalars, snap.seed, brain)
            }
            Err(e) => {
                eprintln!("resume      : failed to load {path}: {e}; starting fresh");
                build_fresh(&gpu, &cfg)
            }
        },
        None => build_fresh(&gpu, &cfg),
    };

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

    // Spontaneous action babbling: each control gets a slow random drive so an
    // untrained Caine explores on its own. fill_i_ext only clears the sensory
    // region, so the motor tail is overwritten (not added to) each tick.
    let mut babble = [0.0f32; N_CONTROLS];
    let mut babble_rng: u64 = seed ^ 0xBABB1E_5EED_u64;
    let babble_a = (-per_tick_ms / cfg.motor_babble_tau_ms.max(1.0)).exp();
    // OU noise coefficient: sqrt(1-a^2) gives the walk unit stationary variance
    // (using 1-a here would collapse the amplitude to near zero for large tau).
    let babble_q = (1.0 - babble_a * babble_a).sqrt();
    // splitmix64 → uniform(-1, 1)
    let next_unit = move |s: &mut u64| -> f32 {
        *s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    if cfg.motor_babble {
        println!(
            "babble      : on  (amp {:.1}, tau {:.0} ms)",
            cfg.motor_babble_amp, cfg.motor_babble_tau_ms
        );
    }

    let mut bridge = if args.headless {
        println!("mode        : headless (no bridge)");
        None
    } else {
        match Bridge::create(n as u32, sens_sizes) {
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

            // Action babbling: overwrite each motor group's drive this tick.
            if cfg.motor_babble {
                for c in 0..N_CONTROLS {
                    babble[c] = babble[c] * babble_a
                        + babble_q * next_unit(&mut babble_rng);
                    let drive = cfg.motor_babble_amp * babble[c].max(0.0);
                    let g = motor_layout.groups[c];
                    for idx in g.start..g.end().min(i_ext.len()) {
                        i_ext[idx] = drive;
                    }
                }
            }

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
            let act_str = m_act
                .iter()
                .map(|a| format!("{a:.2}"))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "tick {:>7}  sim_t {:>8.1} ms  active {:>6} / {}  ({:.0} Hz)  motor: {} [{}]",
                tick,
                sim_time_ms,
                active,
                n,
                tick as f32 / start.elapsed().as_secs_f32(),
                motor_str,
                act_str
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

    // Persist the brain on clean exit (--save).
    if let Some(path) = args.save.as_deref() {
        let state = brain.read_state();
        match snapshot::save(path, n as u32, seed, &scalars, &type_id, &positions, &conn, &state, &[]) {
            Ok(()) => {
                let mb = std::fs::metadata(path).map(|m| m.len() as f32 / 1e6).unwrap_or(0.0);
                println!("saved brain : {path} ({mb:.1} MB)");
            }
            Err(e) => eprintln!("save failed : {path}: {e}"),
        }
    }
}

/// Build a fresh brain + its scaffolding from config.
fn build_fresh(
    gpu: &Gpu,
    cfg: &Config,
) -> (usize, Vec<[f32; 3]>, Vec<u32>, brain::Connectivity, brain::BrainScalars, u64, Brain) {
    let n = cfg.neuron_count as usize;
    let positions = scatter_positions(n, cfg.volume_radius, cfg.seed);
    let mut rng = Rng::new(cfg.seed ^ 0xEE11);
    let type_id: Vec<u32> =
        (0..n).map(|_| if rng.f32() < cfg.ei_ratio { brain::T_RS } else { brain::T_FS }).collect();
    println!("building connectivity for {n} neurons...");
    let conn = brain::build_connectivity(n, &positions, &type_id, cfg, cfg.seed);
    println!(
        "synapses    : {} (avg in-degree {:.1})",
        conn.synapses(),
        conn.synapses() as f32 / n as f32
    );
    let scalars = brain::BrainScalars::from_config(cfg);
    let brain = Brain::new(&gpu.device, &gpu.queue, cfg.neuron_count, &type_id, &conn, scalars, cfg.seed);
    (n, positions, type_id, conn, scalars, cfg.seed, brain)
}
