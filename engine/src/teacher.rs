//! The Teacher (Phase 4): supplies the reward signal that gates the student
//! brain's reward-modulated STDP — the "songbird tutor" / "Portal-2 defect
//! check" idea. It watches what the student did and hands back a scalar reward
//! in [-1, 1]; the engine multiplies that into every synapse's eligibility
//! trace, so recent coincidences that led to reward stick.
//!
//! This ships a hand-coded lesson. The eventual deep-RL Teacher (a pre-trained
//! policy, later offloaded to the 3080) plugs into the same `Teacher` trait: it
//! observes the student's senses + actions and emits reward the same way.

pub trait Teacher {
    /// Reward for a trial, given the cue shown and each output group's spike count.
    fn reward(&self, cue: usize, out_spikes: &[u32]) -> f32;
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
}
