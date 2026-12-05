//! The Teacher (Phase 4): supplies the reward signal that gates the student
//! brain's reward-modulated STDP — the "songbird tutor" / "Portal-2 defect
//! check" idea. It watches what the student did and hands back a scalar reward
//! in [-1, 1]; the engine multiplies that into every synapse's eligibility
//! trace, so recent coincidences that led to reward stick.
//!
//! This ships a hand-coded lesson. The eventual deep-RL Teacher (a pre-trained
//! policy, later offloaded to the 3080) plugs into the same `Teacher` trait: it
//! observes the student's senses + actions and emits reward the same way.

use crate::critic::Mlp;

pub trait Teacher {
    /// Reward for a trial, given the cue shown and each output group's spike count.
    fn reward(&self, cue: usize, out_spikes: &[u32]) -> f32;
}

/// The deep-RL Teacher: an actor-critic tutor. The student brain is the *actor*
/// (it explores actions through its spiking); this is the *critic* — a value
/// network that learns to predict the reward of each action in each state. It
/// turns the world's raw reward into a reward-prediction error (RPE) δ, the
/// dopamine signal the engine multiplies into the student's eligibility traces.
///
/// `teach` trains the critic on one transition and returns the clipped RPE to
/// hand to `Brain::set_reward`. Pass `next = None` for a terminal (single-step)
/// trial, or `Some(next_state)` to bootstrap over a multi-step episode.
pub struct ActorCritic {
    pub critic: Mlp,
    pub gamma: f32,
    pub rpe_clip: f32,
}

impl ActorCritic {
    pub fn new(
        state_dim: usize,
        hidden: usize,
        n_actions: usize,
        lr: f32,
        gamma: f32,
        rpe_clip: f32,
        seed: u64,
    ) -> Self {
        ActorCritic {
            critic: Mlp::new(state_dim, hidden, n_actions, lr, seed),
            gamma,
            rpe_clip,
        }
    }

    /// Current value estimate of each action in `state`.
    pub fn q(&self, state: &[f32]) -> Vec<f32> {
        self.critic.predict(state)
    }

    /// Advantage of `action` in `state`: Q(s,a) − mean_a Q(s,a). Unlike the raw
    /// RPE, this does NOT anneal to zero once the critic converges — it stays
    /// positive for better-than-average actions and negative for worse ones, so
    /// it keeps teaching the student a clean policy. Clipped to ±`rpe_clip`.
    pub fn advantage(&self, state: &[f32], action: usize) -> f32 {
        let q = self.critic.predict(state);
        let mean = q.iter().sum::<f32>() / q.len() as f32;
        (q[action] - mean).clamp(-self.rpe_clip, self.rpe_clip)
    }

    /// Train the critic on one (state, action, reward, next) transition and
    /// return the dopamine signal (RPE, clipped to ±`rpe_clip`).
    pub fn teach(
        &mut self,
        state: &[f32],
        action: usize,
        env_reward: f32,
        next: Option<&[f32]>,
    ) -> f32 {
        let target = match next {
            None => env_reward,
            Some(s2) => {
                let q2 = self.critic.predict(s2);
                let max2 = q2.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                env_reward + self.gamma * max2
            }
        };
        let rpe = self.critic.td_update(state, action, target);
        rpe.clamp(-self.rpe_clip, self.rpe_clip)
    }
}

/// Associative lesson: cue `k` should make output group `k` fire the most.
/// Reward when the correct group wins, punish a wrong winner, stay neutral when
/// the student didn't commit (too few output spikes to call).
pub struct AssocLesson {
    pub reward_correct: f32,
    pub reward_wrong: f32,
    pub min_spikes: u32,
}

impl Default for AssocLesson {
    fn default() -> Self {
        AssocLesson { reward_correct: 1.0, reward_wrong: -1.0, min_spikes: 2 }
    }
}

impl AssocLesson {
    /// Index of the winning group (most spikes), or None if below `min_spikes`.
    pub fn winner(&self, out_spikes: &[u32]) -> Option<usize> {
        let total: u32 = out_spikes.iter().sum();
        if total < self.min_spikes {
            return None;
        }
        out_spikes
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| **c)
            .map(|(i, _)| i)
    }
}

impl Teacher for AssocLesson {
    fn reward(&self, cue: usize, out_spikes: &[u32]) -> f32 {
        match self.winner(out_spikes) {
            None => 0.0,
            Some(w) if w == cue => self.reward_correct,
            Some(_) => self.reward_wrong,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewards_correct_punishes_wrong_neutral_when_silent() {
        let l = AssocLesson::default();
        assert_eq!(l.reward(0, &[20, 3]), 1.0); // group 0 wins, cue 0 → correct
        assert_eq!(l.reward(1, &[20, 3]), -1.0); // group 0 wins, cue 1 → wrong
        assert_eq!(l.reward(0, &[0, 0]), 0.0); // nothing fired → no decision
        assert_eq!(l.winner(&[0, 1]), None); // below min_spikes
        assert_eq!(l.winner(&[5, 2]), Some(0));
        assert_eq!(l.winner(&[2, 5]), Some(1));
    }

    // The actor-critic teacher's RPE should start large and anneal toward 0 as
    // the critic learns the world's reward, and it must honour the clip.
    #[test]
    fn rpe_anneals_as_critic_learns() {
        let mut ac = ActorCritic::new(2, 12, 2, 0.05, 0.9, 1.0, 42);
        let left = [1.0f32, 0.0];
        // World: in state `left`, action 0 pays +1, action 1 pays -1.
        let first = ac.teach(&left, 0, 1.0, None).abs();
        for _ in 0..600 {
            ac.teach(&left, 0, 1.0, None);
            ac.teach(&left, 1, -1.0, None);
        }
        let last = ac.teach(&left, 0, 1.0, None).abs();
        assert!(last < first * 0.25, "RPE should anneal: first {first}, last {last}");
        // Critic now prefers the rewarded action.
        let q = ac.q(&left);
        assert!(q[0] > q[1], "critic should value action 0 higher: {q:?}");
        // Clip is honoured.
        let big = ActorCritic::new(2, 4, 2, 0.01, 0.9, 0.5, 1).teach(&left, 0, 100.0, None);
        assert!(big.abs() <= 0.5 + 1e-6, "clip violated: {big}");
    }
}
