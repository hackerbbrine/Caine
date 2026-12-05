//! Motor output: decode the spiking of dedicated motor populations into Caine's
//! 6 discrete controls. No limbs — movement is six push-button axes, each driven
//! by its own neuron group's firing rate (the brain "pushes" a control by firing
//! that group hard). This is the engine side of the body; Unity reads the result
//! and moves the character.

use crate::sensory::Region;

pub const N_CONTROLS: usize = 6;
pub const CONTROL_NAMES: [&str; N_CONTROLS] =
    ["forward", "back", "left", "right", "up", "down"];

/// Where the motor neuron groups live in the population.
#[derive(Clone, Copy, Debug)]
pub struct MotorLayout {
    pub groups: [Region; N_CONTROLS], // one neuron group per control
    pub start: usize,                 // first motor neuron index
    pub total: usize,                 // motor neurons in all
    pub group_n: usize,
}

impl MotorLayout {
    /// Place the motor groups as the last `N_CONTROLS * group_n` neurons of `n`,
    /// so sensory input (front) and motor output (back) bracket the interior.
    pub fn new_tail(n: usize, group_n: usize) -> Self {
        let total = N_CONTROLS * group_n;
        let start = n.saturating_sub(total);
        let mut groups = [Region { start: 0, len: 0 }; N_CONTROLS];
        let mut cur = start;
        for g in groups.iter_mut() {
            *g = Region { start: cur, len: group_n };
            cur += group_n;
        }
        MotorLayout { groups, start, total, group_n }
    }
}

/// Sliding-window rate decoder. Each tick it is fed per-neuron spike flags; it
/// keeps the last `window` ticks of per-group spike counts and reports each
/// control's firing rate, a normalized activation in [0,1], and a pressed bit.
pub struct MotorDecoder {
    layout: MotorLayout,
    window: usize,     // ticks retained
    per_tick_ms: f32,  // sim time each pushed tick represents
    ref_hz: f32,       // firing rate mapped to activation 1.0
    threshold01: f32,  // activation at/above which a control counts as pressed
    ring: Vec<[u32; N_CONTROLS]>,
    head: usize,
    filled: usize,
    sums: [u64; N_CONTROLS],
}

impl MotorDecoder {
    pub fn new(
        layout: MotorLayout,
        window: usize,
        per_tick_ms: f32,
        ref_hz: f32,
        threshold01: f32,
    ) -> Self {
        let window = window.max(1);
        MotorDecoder {
            layout,
            window,
            per_tick_ms: per_tick_ms.max(1e-3),
            ref_hz: ref_hz.max(1.0),
            threshold01,
            ring: vec![[0; N_CONTROLS]; window],
            head: 0,
            filled: 0,
            sums: [0; N_CONTROLS],
        }
    }

    /// Feed one tick of per-neuron spike flags (0/1), length = neuron_count.
    pub fn push(&mut self, spikes: &[u32]) {
        let mut this = [0u32; N_CONTROLS];
        for (gi, g) in self.layout.groups.iter().enumerate() {
            let lo = g.start.min(spikes.len());
            let hi = g.end().min(spikes.len());
            this[gi] = spikes[lo..hi].iter().map(|&s| (s != 0) as u32).sum();
        }
        if self.filled == self.window {
            let old = self.ring[self.head];
            for i in 0..N_CONTROLS {
                self.sums[i] -= old[i] as u64;
            }
        } else {
            self.filled += 1;
        }
        self.ring[self.head] = this;
        for i in 0..N_CONTROLS {
            self.sums[i] += this[i] as u64;
        }
        self.head = (self.head + 1) % self.window;
    }

    /// Mean per-neuron firing rate (Hz) of each control group over the window.
    pub fn rates_hz(&self) -> [f32; N_CONTROLS] {
        let slots = (self.layout.group_n * self.filled.max(1)) as f32;
        let to_hz = 1000.0 / self.per_tick_ms;
        let mut r = [0.0f32; N_CONTROLS];
        for i in 0..N_CONTROLS {
            r[i] = (self.sums[i] as f32 / slots) * to_hz;
        }
        r
    }

    /// Activation per control in [0,1] = firing rate normalized by `ref_hz`.
    pub fn activations(&self) -> [f32; N_CONTROLS] {
        let hz = self.rates_hz();
        let mut a = [0.0f32; N_CONTROLS];
        for i in 0..N_CONTROLS {
            a[i] = (hz[i] / self.ref_hz).min(1.0);
        }
        a
    }

    pub fn pressed(&self) -> [bool; N_CONTROLS] {
        let a = self.activations();
        let mut p = [false; N_CONTROLS];
        for i in 0..N_CONTROLS {
            p[i] = a[i] >= self.threshold01;
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_layout_is_contiguous_and_at_the_end() {
        let n = 1000usize;
        let g = 16usize;
        let l = MotorLayout::new_tail(n, g);
        assert_eq!(l.total, N_CONTROLS * g);
        assert_eq!(l.groups[0].start, n - N_CONTROLS * g);
        assert_eq!(l.groups[N_CONTROLS - 1].end(), n);
        for w in l.groups.windows(2) {
            assert_eq!(w[0].end(), w[1].start); // no gaps/overlap
            assert_eq!(w[0].len, g);
        }
    }

    #[test]
    fn decodes_only_the_driven_control() {
        let n = N_CONTROLS * 8;
        let g = 8usize;
        let layout = MotorLayout::new_tail(n, g);
        let window = 10usize;
        let mut dec = MotorDecoder::new(layout, window, 1.0, 100.0, 0.2);
        // group 2 fires every neuron every tick; others silent
        let mut spikes = vec![0u32; n];
        for v in spikes[layout.groups[2].start..layout.groups[2].end()].iter_mut() {
            *v = 1;
        }
        for _ in 0..window {
            dec.push(&spikes);
        }
        let a = dec.activations();
        let p = dec.pressed();
        assert!(a[2] >= 0.99, "driven control activation {}", a[2]);
        assert!(p[2]);
        for i in 0..N_CONTROLS {
            if i != 2 {
                assert_eq!(a[i], 0.0);
                assert!(!p[i]);
            }
        }
        // rate: every neuron spikes every 1 ms tick → 1000 Hz
        assert!((dec.rates_hz()[2] - 1000.0).abs() < 1.0);
    }

    #[test]
    fn sliding_window_evicts_old_spikes() {
        let n = N_CONTROLS * 4;
        let layout = MotorLayout::new_tail(n, 4);
        let mut dec = MotorDecoder::new(layout, 5, 1.0, 1000.0, 0.5);
        let mut spikes = vec![0u32; n];
        for v in spikes[layout.groups[0].start..layout.groups[0].end()].iter_mut() {
            *v = 1;
        }
        for _ in 0..5 {
            dec.push(&spikes);
        }
        assert!(dec.activations()[0] > 0.0);
        let silent = vec![0u32; n];
        for _ in 0..5 {
            dec.push(&silent); // flush the window
        }
        assert_eq!(dec.activations()[0], 0.0);
    }
}
