//! Working memory: a recurrent winner-take-all attractor — the first circuit in
//! Caine that HOLDS STATE.
//!
//! Everything else in the brain so far is a reflex: take the input away and the
//! activity is gone. Here, a bank of *slots* each form a self-exciting assembly
//! (every neuron in a slot excites every other, itself included), and a shared
//! inhibitory pool makes the slots compete. Briefly drive one slot and then
//! remove ALL input: that slot keeps firing on its own — a thought outliving its
//! stimulus. Writing a different slot moves the bump: the memory updates.
//!
//! Clear-and-load comes from the pool's threshold: one held slot drives the
//! pool to just below firing (so holding costs the winner nothing), but a second
//! active slot pushes it over — so writing a new slot ignites strong inhibition
//! that evicts the old memory while the externally-driven newcomer survives.
//! An optional feedforward gate (`i_gate`, drive onto the pool while writing)
//! can force the clear; the tuned operating point doesn't need it.
//!
//! What makes the held state stable at a sane rate is in the synapses, not the
//! wiring: slow (NMDA-like) synapses so recurrence is a smooth drive rather than
//! synchronizing kicks, and short-term depression so that drive saturates with
//! rate instead of running away (see `BrainScalars::std_u`). A resting bias
//! (`i_rest`) keeps background noise from igniting a slot on its own.
//!
//! The bank is built as a flat edge list at an arbitrary neuron offset (`base`),
//! so it can be dropped into a larger brain with `Connectivity::from_edges`.

use crate::brain::{T_FS_MEM, T_RS_MEM};
use std::ops::Range;

/// Shape, synaptic strengths, and write drive of a working-memory bank.
#[derive(Clone, Copy, Debug)]
pub struct WmParams {
    pub slots: usize,    // how many distinct things it can hold (one at a time)
    pub per_slot: usize, // excitatory neurons per slot (a self-exciting assembly)
    pub inh: usize,      // shared inhibitory pool (competition + rate control)
    pub w_rec: f32,      // within-slot recurrent excitation — the memory itself
    pub w_inh: f32,      // inhibitory pool -> each memory neuron
    pub w_me: f32,       // each memory neuron -> each inhibitory neuron
    pub i_write: f32,    // external drive onto the slot being written
    pub i_gate: f32,     // feedforward-inhibition drive onto the pool while writing
    pub i_rest: f32,     // resting bias on slot neurons (≤ 0): keeps noise from igniting a false memory
}

impl WmParams {
    /// Total neurons in the bank (slots first, then the inhibitory pool).
    pub fn n(&self) -> usize {
        self.slots * self.per_slot + self.inh
    }

    pub fn n_mem(&self) -> usize {
        self.slots * self.per_slot
    }

    /// Neuron indices of slot `s`, for a bank starting at `base`.
    pub fn slot_range(&self, base: usize, s: usize) -> Range<usize> {
        let lo = base + s * self.per_slot;
        lo..lo + self.per_slot
    }

    /// Neuron indices of the inhibitory pool, for a bank starting at `base`.
    pub fn inh_range(&self, base: usize) -> Range<usize> {
        let lo = base + self.n_mem();
        lo..lo + self.inh
    }
}

/// `(post, pre, weight)` edges for a bank whose neurons start at `base`.
/// Dale's principle holds: slot neurons only excite, pool neurons only inhibit.
pub fn edges(p: &WmParams, base: u32) -> Vec<(u32, u32, f32)> {
    let base_u = base as usize;
    let mut e = Vec::new();
    for s in 0..p.slots {
        let slot = p.slot_range(base_u, s);
        for post in slot.clone() {
            // recurrent excitation from the whole slot (self included)
            for pre in slot.clone() {
                e.push((post as u32, pre as u32, p.w_rec));
            }
            // global inhibition from the shared pool
            for pre in p.inh_range(base_u) {
                e.push((post as u32, pre as u32, -p.w_inh));
            }
        }
    }
    // the pool is driven by every memory neuron
    for post in p.inh_range(base_u) {
        for pre in base_u..base_u + p.n_mem() {
            e.push((post as u32, pre as u32, p.w_me));
        }
    }
    e
}

/// Neuron types for the bank: slots are memory RS cells (`T_RS_MEM`), the pool
/// memory FS cells (`T_FS_MEM`) — both run slow, NMDA-like synapses
/// (`tau_syn_slow`), and the slot cells get short-term depression, so the bank
/// holds state even inside a brain whose other cells use fast synapses.
pub fn type_ids(p: &WmParams) -> Vec<u32> {
    let mut t = vec![T_RS_MEM; p.n()];
    for v in t[p.n_mem()..].iter_mut() {
        *v = T_FS_MEM;
    }
    t
}

/// Write the external input for this bank into `i_ext` (indices from `base`):
/// `Some(s)` drives slot `s` and gates the inhibitory pool (clear-and-load);
/// `None` leaves the bank to run on its own recurrence. Slot neurons not being
/// written sit at the resting bias `i_rest`, so background noise alone can't
/// ignite a slot (no imagined memories), while a held slot's own recurrent
/// drive easily overcomes it.
pub fn write_input(p: &WmParams, base: usize, slot: Option<usize>, i_ext: &mut [f32]) {
    for v in i_ext[base..base + p.n_mem()].iter_mut() {
        *v = p.i_rest;
    }
    for v in i_ext[p.inh_range(base)].iter_mut() {
        *v = 0.0;
    }
    if let Some(s) = slot {
        for v in i_ext[p.slot_range(base, s)].iter_mut() {
            *v = p.i_write;
        }
        for v in i_ext[p.inh_range(base)].iter_mut() {
            *v = p.i_gate;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::Connectivity;

    fn params() -> WmParams {
        WmParams {
            slots: 3,
            per_slot: 4,
            inh: 2,
            w_rec: 1.0,
            w_inh: 0.5,
            w_me: 0.25,
            i_write: 10.0,
            i_gate: 5.0,
            i_rest: -2.0,
        }
    }

    #[test]
    fn from_edges_builds_csc_by_post() {
        // posts out of order on purpose; per-post order must be kept
        let edges = vec![(2, 0, 0.5), (0, 1, 1.0), (2, 1, -0.5), (0, 2, 2.0)];
        let c = Connectivity::from_edges(3, edges);
        assert_eq!(c.offsets, vec![0, 2, 2, 4]);
        assert_eq!(c.pre_index, vec![1, 2, 0, 1]);
        assert_eq!(c.weight, vec![1.0, 2.0, 0.5, -0.5]);
        assert_eq!(c.synapses(), 4);
    }

    #[test]
    fn memory_bank_obeys_dale_and_isolates_slots() {
        let p = params();
        let base = 7u32; // embedded at an offset inside a bigger brain
        let e = edges(&p, base);
        let pool = p.inh_range(base as usize);
        for &(post, pre, w) in &e {
            let pre = pre as usize;
            let post = post as usize;
            if pool.contains(&pre) {
                assert!(w < 0.0, "pool neurons must only inhibit");
            } else {
                assert!(w > 0.0, "slot neurons must only excite");
                // excitation never crosses between slots (no leakage of memories)
                if !pool.contains(&post) {
                    let s_pre = (pre - base as usize) / p.per_slot;
                    let s_post = (post - base as usize) / p.per_slot;
                    assert_eq!(s_pre, s_post, "excitation leaked between slots");
                }
            }
        }
        // per slot neuron: per_slot recurrent + inh inhibitory; per pool neuron: n_mem
        let expect = p.n_mem() * (p.per_slot + p.inh) + p.inh * p.n_mem();
        assert_eq!(e.len(), expect);
        let t = type_ids(&p);
        assert_eq!(t.len(), p.n());
        assert_eq!(t.iter().filter(|&&x| x == T_FS_MEM).count(), p.inh);
        assert_eq!(t.iter().filter(|&&x| x == T_RS_MEM).count(), p.n_mem());
        // even = excitatory, odd = inhibitory (the plasticity kernel relies on it)
        assert_eq!(T_RS_MEM % 2, 0);
        assert_eq!(T_FS_MEM % 2, 1);
    }

    #[test]
    fn write_input_drives_slot_and_gates_pool() {
        let p = params();
        let base = 3usize;
        let mut i_ext = vec![9.9f32; base + p.n() + 2];
        write_input(&p, base, Some(1), &mut i_ext);
        for i in p.slot_range(base, 1) {
            assert_eq!(i_ext[i], p.i_write);
        }
        for i in p.slot_range(base, 0) {
            assert_eq!(i_ext[i], p.i_rest, "unwritten slots sit at the resting bias");
        }
        for i in p.inh_range(base) {
            assert_eq!(i_ext[i], p.i_gate);
        }
        // neurons outside the bank are untouched
        assert_eq!(i_ext[0], 9.9);
        assert_eq!(*i_ext.last().unwrap(), 9.9);
        write_input(&p, base, None, &mut i_ext);
        assert!(i_ext[base..base + p.n_mem()].iter().all(|&v| v == p.i_rest));
        assert!(i_ext[p.inh_range(base)].iter().all(|&v| v == 0.0));
    }
}
