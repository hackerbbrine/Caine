//! A tiny multilayer perceptron with Adam — the "deep" in the deep-RL Teacher.
//!
//! It is a value network: given a state it predicts the expected reward of each
//! action, Q(s, a). The Teacher uses it to turn a raw environment reward into a
//! reward-prediction error (RPE) δ = target − Q(s, a) — the dopamine signal that
//! gates the student brain's three-factor STDP. As Q learns the task, δ → 0 and
//! the student's plasticity naturally anneals.
//!
//! One hidden layer (tanh), linear Q-head, semi-gradient TD update via Adam.
//! Pure Rust, no external crates, fully seeded/reproducible. CPU-side and small;
//! this is the piece that later moves to the spare 3080.

use crate::rng::Rng;

pub struct Mlp {
    din: usize,
    dh: usize,
    dout: usize,
    p: Vec<f32>,  // params, flat: W1 | b1 | W2 | b2
    m: Vec<f32>,  // Adam 1st moment
    v: Vec<f32>,  // Adam 2nd moment
    g: Vec<f32>,  // grad scratch (same layout as p)
    t: u64,       // Adam timestep
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
}

impl Mlp {
    pub fn new(din: usize, dh: usize, dout: usize, lr: f32, seed: u64) -> Self {
        let n_w1 = dh * din;
        let n_b1 = dh;
        let n_w2 = dout * dh;
        let n_b2 = dout;
        let np = n_w1 + n_b1 + n_w2 + n_b2;
        let mut p = vec![0.0f32; np];
        let mut rng = Rng::new(seed ^ 0xC817_1C_u64);
        // Xavier/Glorot uniform for each weight matrix; biases start at 0.
        let lim1 = (6.0 / (din + dh) as f32).sqrt();
        for w in p[0..n_w1].iter_mut() {
            *w = rng.range(-lim1, lim1);
        }
        let lim2 = (6.0 / (dh + dout) as f32).sqrt();
        let o2 = n_w1 + n_b1;
        for w in p[o2..o2 + n_w2].iter_mut() {
            *w = rng.range(-lim2, lim2);
        }
        Mlp {
            din, dh, dout,
            m: vec![0.0; np],
            v: vec![0.0; np],
            g: vec![0.0; np],
            p,
            t: 0,
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
        }
    }

    #[inline]
    fn offsets(&self) -> (usize, usize, usize) {
        let o_b1 = self.dh * self.din;
        let o_w2 = o_b1 + self.dh;
        let o_b2 = o_w2 + self.dout * self.dh;
        (o_b1, o_w2, o_b2)
    }

    /// Forward pass; returns (hidden activations, Q-values).
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (o_b1, o_w2, o_b2) = self.offsets();
        let mut h = vec![0.0f32; self.dh];
        for i in 0..self.dh {
            let mut z = self.p[o_b1 + i];
            let row = i * self.din;
            for j in 0..self.din {
                z += self.p[row + j] * x[j];
            }
            h[i] = z.tanh();
        }
        let mut q = vec![0.0f32; self.dout];
        for k in 0..self.dout {
            let mut z = self.p[o_b2 + k];
            let row = o_w2 + k * self.dh;
            for i in 0..self.dh {
                z += self.p[row + i] * h[i];
            }
            q[k] = z;
        }
        (h, q)
    }

    pub fn predict(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x).1
    }

    /// Semi-gradient TD step on one (state, action) toward `target`.
    /// Returns the TD error δ = target − Q(s, a) (the RPE), computed *before* the
    /// update. Only the taken action's Q-head is regressed.
    pub fn td_update(&mut self, x: &[f32], action: usize, target: f32) -> f32 {
        let (o_b1, o_w2, o_b2) = self.offsets();
        let (h, q) = self.forward(x);
        let delta = target - q[action]; // RPE
        let err = -delta; // dL/dQ[action] for L = 0.5*(Q-target)^2

        for gi in self.g.iter_mut() {
            *gi = 0.0;
        }
        // output layer (only `action` has nonzero upstream grad)
        self.g[o_b2 + action] = err;
        let row2 = o_w2 + action * self.dh;
        for i in 0..self.dh {
            self.g[row2 + i] = err * h[i];
        }
        // hidden layer, through tanh: gz = (err * w2[action,i]) * (1 - h^2)
        for i in 0..self.dh {
            let gh = err * self.p[row2 + i];
            let gz = gh * (1.0 - h[i] * h[i]);
            self.g[o_b1 + i] = gz;
            let row1 = i * self.din;
            for j in 0..self.din {
                self.g[row1 + j] = gz * x[j];
            }
        }
        self.adam();
        delta
    }

    fn adam(&mut self) {
        self.t += 1;
        let t = self.t as f32;
        let bc1 = 1.0 - self.b1.powf(t);
        let bc2 = 1.0 - self.b2.powf(t);
        for i in 0..self.p.len() {
            let g = self.g[i];
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g;
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            self.p[i] -= self.lr * mh / (vh.sqrt() + self.eps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The critic should learn an arbitrary reward table r[state][action] from
    // sampled (state, action, reward) and then rank actions correctly per state.
    #[test]
    fn learns_a_reward_table() {
        let din = 4;
        let dout = 3;
        let mut net = Mlp::new(din, 16, dout, 0.02, 123);
        // ground-truth value of each (state, action)
        let table = [
            [1.0f32, -1.0, 0.2],
            [-0.5, 1.0, 0.0],
            [0.3, 0.1, 1.0],
            [-1.0, 0.5, -0.2],
        ];
        let onehot = |s: usize| {
            let mut x = vec![0.0f32; din];
            x[s] = 1.0;
            x
        };
        let mut rng = Rng::new(7);
        let mut last_delta_mag = 0.0f32;
        for step in 0..8000 {
            let s = (rng.f32() * din as f32) as usize % din;
            let a = (rng.f32() * dout as f32) as usize % dout;
            let d = net.td_update(&onehot(s), a, table[s][a]);
            if step >= 7900 {
                last_delta_mag += d.abs();
            }
        }
        last_delta_mag /= 100.0;
        assert!(last_delta_mag < 0.1, "late RPE should be small, got {last_delta_mag}");

        // predicted best action matches the table's best action for every state
        for s in 0..din {
            let q = net.predict(&onehot(s));
            let best_pred = (0..dout).max_by(|&a, &b| q[a].total_cmp(&q[b])).unwrap();
            let best_true =
                (0..dout).max_by(|&a, &b| table[s][a].total_cmp(&table[s][b])).unwrap();
            assert_eq!(best_pred, best_true, "state {s}: q={q:?} table={:?}", table[s]);
        }
    }

    #[test]
    fn rpe_shrinks_with_repetition() {
        let mut net = Mlp::new(2, 8, 1, 0.05, 1);
        let x = vec![1.0, 0.0];
        let first = net.td_update(&x, 0, 1.0).abs();
        for _ in 0..500 {
            net.td_update(&x, 0, 1.0);
        }
        let last = net.td_update(&x, 0, 1.0).abs();
        assert!(last < first * 0.1, "RPE should shrink: first {first}, last {last}");
    }
}
