//! Engine configuration (TOML). Fully-defaulted so a missing file still runs.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    // ── general / Phase 0 ──────────────────────────────────────────────
    pub neuron_count: u32,
    pub tick_hz: f32, // bridge publish / sim advance rate (wall clock)
    pub seed: u64,
    pub volume_radius: f32, // neurons scattered in a sphere of this radius

    // ── Phase 1 dynamics ───────────────────────────────────────────────
    pub dt_ms: f32,         // integration sub-step (Izhikevich stable at ~1.0)
    pub steps_per_tick: u32, // dt steps advanced per published tick
    pub ei_ratio: f32,      // fraction excitatory (0.8 = 80/20)
    pub k_out: u32,         // out-degree cap per neuron
    pub lambda: f32,        // distance decay for P(connect)
    pub p0: f32,            // base local connection probability
    pub long_range: f32,    // uniform long-range connection probability
    pub tau_syn_ms: f32,    // synaptic current decay
    pub tau_ou_ms: f32,     // OU background correlation time
    pub bg_mu: f32,         // mean background current (below rheobase)
    pub bg_sigma: f32,      // OU noise std-dev
    pub syn_scale: f32,     // synaptic weight scale
    pub w_exc: f32,         // excitatory synapse weight (positive)
    pub w_inh: f32,         // inhibitory synapse weight magnitude (applied negative)
    pub stdp_enabled: bool,

    // ── Phase 4 reward-modulated STDP ──────────────────────────────────
    pub tau_pre_ms: f32,    // presynaptic spike-trace decay
    pub tau_post_ms: f32,   // postsynaptic spike-trace decay
    pub tau_elig_ms: f32,   // eligibility-trace decay
    pub stdp_a_plus: f32,   // LTP magnitude
    pub stdp_a_minus: f32,  // LTD magnitude
    pub stdp_lr: f32,       // learning rate (scales reward·eligibility)
    pub w_max: f32,         // excitatory weight ceiling

    // ── Phase 2 senses ─────────────────────────────────────────────────
    // Input neurons occupy the first slice of the population, partitioned into
    // cortical regions by SensoryLayout. The remainder is interior brain.
    pub sense_vec_n: u32,    // raycast distances + self-state (population-coded)
    pub audio_channels: u32, // cochlea bands -> auditory cortex
    pub eye_w: u32,          // retina width  (per eye)
    pub eye_h: u32,          // retina height (per eye)
    pub audio_fs: f32,       // audio sample rate fed to the cochlea
    pub audio_window: u32,   // samples per tick the cochlea integrates
    pub sense_amp: f32,      // input current scale (drive strength into i_ext)

    // ── Phase 3 motor ──────────────────────────────────────────────────
    // Motor neurons occupy the last (6 * motor_group_n) indices of the
    // population; each of the 6 controls is decoded from its group's rate.
    pub motor_group_n: u32,    // neurons per control
    pub motor_window_ms: f32,  // sliding decode window
    pub motor_ref_hz: f32,     // group firing rate that maps to activation 1.0
    pub motor_threshold: f32,  // activation (0..1) at/above which a control fires

    // Spontaneous action babbling: a slow random drive into the motor groups so
    // an untrained Caine explores on its own (disable once a Teacher trains it).
    pub motor_babble: bool,       // enable the babble drive (live loop only)
    pub motor_babble_amp: f32,    // peak extra i_ext injected into a motor group
    pub motor_babble_tau_ms: f32, // time constant of the drive's random walk
}

impl Default for Config {
    fn default() -> Self {
        Config {
            neuron_count: 100_000,
            tick_hz: 60.0,
            seed: 0xCA1E,
            volume_radius: 50.0,

            dt_ms: 1.0,
            steps_per_tick: 1,
            ei_ratio: 0.8,
            k_out: 128,
            lambda: 12.0,
            p0: 0.9,
            long_range: 0.0005,
            tau_syn_ms: 5.0,
            tau_ou_ms: 5.0,
            bg_mu: 3.0,
            bg_sigma: 4.0,
            syn_scale: 1.0,
            w_exc: 0.5,
            w_inh: 3.0,
            stdp_enabled: false,

            tau_pre_ms: 20.0,
            tau_post_ms: 20.0,
            tau_elig_ms: 200.0,
            stdp_a_plus: 1.0,
            stdp_a_minus: 1.0,
            stdp_lr: 0.01,
            w_max: 4.0,

            sense_vec_n: 128,
            audio_channels: 32,
            eye_w: 32,
            eye_h: 32,
            audio_fs: 16000.0,
            audio_window: 256,
            sense_amp: 8.0,

            motor_group_n: 64,
            motor_window_ms: 50.0,
            motor_ref_hz: 80.0,
            motor_threshold: 0.25,

            motor_babble: true,
            motor_babble_amp: 20.0,
            motor_babble_tau_ms: 500.0,
        }
    }
}

impl Config {
    pub fn load(path: &str) -> Config {
        match std::fs::read_to_string(path) {
            Ok(s) => match toml::from_str::<Config>(&s) {
                Ok(c) => {
                    println!("config      : loaded {path}");
                    c
                }
                Err(e) => {
                    eprintln!("config      : parse error in {path}: {e}; using defaults");
                    Config::default()
                }
            },
            Err(_) => {
                println!("config      : {path} not found; using defaults");
                Config::default()
            }
        }
    }
}
