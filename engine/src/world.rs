//! A tiny embodied world for the live, in-world teaching task: **orient toward
//! the target**. A single bright target sits somewhere in Caine's visual field;
//! Caine's job is to move its gaze (left/right/up/down controls) so the target
//! becomes centered — the simplest real sensorimotor competence for a floating
//! jaw with two eyes and no limbs.
//!
//! The world is deliberately engine-side so the whole teaching loop is
//! verifiable headless; when Unity is attached it visualizes the very same
//! brain over the bridge. The target is rendered into the two retinas (with a
//! little stereo disparity), so the reward flows through the real
//! retina → cortex → motor pathway, not a shortcut.

use crate::rng::Rng;

/// Action the tutor reasons about, decoded from the motor groups.
pub const N_ACT: usize = 5; // left, right, up, down, none
pub const ACT_NAMES: [&str; N_ACT] = ["left", "right", "up", "down", "none"];
pub const A_LEFT: usize = 0;
pub const A_RIGHT: usize = 1;
pub const A_UP: usize = 2;
pub const A_DOWN: usize = 3;
pub const A_NONE: usize = 4;

pub struct OrientWorld {
    pub tx: f32, // target horizontal offset from gaze centre, [-1,1]; + = right
    pub ty: f32, // target vertical offset,                     [-1,1]; + = up
    pub w: usize,
    pub h: usize,
    gain: f32,        // gaze shift per unit action per step (horizontal)
    gain_y: f32,      // ... vertical (equal to `gain` unless set by `set_steps`)
    spot_sigma: f32,  // target blob radius in pixels
    center_eps: f32,  // |offset| below this counts as "on target"
    rng: Rng,
    hard: bool, // true = target anywhere off-centre (diagonals too); false = axis-dominant
    pub centered_steps: u64,
    pub total_steps: u64,
    hold: u32, // consecutive on-target steps (used to respawn)
    // Optional distractor: a second, dimmer blob of clutter Caine must look past.
    d_amp: f32, // brightness relative to the true target (0 = no distractor)
    dx: f32,
    dy: f32,
}

impl OrientWorld {
    #[allow(dead_code)] // used by unit tests and as the simple-task constructor
    pub fn new(w: usize, h: usize, seed: u64) -> Self {
        Self::with_mode(w, h, seed, false)
    }

    /// `hard = true` spawns targets uniformly anywhere off-centre — including the
    /// ambiguous 45° diagonals — which a single linear pixel→action readout
    /// cannot separate well; it needs a nonlinear (hidden-layer) brain.
    pub fn with_mode(w: usize, h: usize, seed: u64, hard: bool) -> Self {
        let mut world = OrientWorld {
            tx: 0.0,
            ty: 0.0,
            w,
            h,
            gain: 0.18,
            gain_y: 0.18,
            spot_sigma: (w.min(h) as f32) * 0.16,
            center_eps: 0.12,
            rng: Rng::new(seed ^ 0x_C0FFEE_u64),
            hard,
            centered_steps: 0,
            total_steps: 0,
            hold: 0,
            d_amp: 0.0,
            dx: 0.0,
            dy: 0.0,
        };
        world.respawn();
        world
    }

    /// Turn on a distractor: a second blob at `amp` of the true target's
    /// brightness, placed well away from the target, that Caine must ignore.
    /// `amp = 0` disables it. Re-placed on every `respawn`.
    pub fn set_distractor(&mut self, amp: f32) {
        self.d_amp = amp;
        self.place_distractor();
    }

    /// Where the distractor is (offset from gaze centre), if there is one.
    pub fn distractor(&self) -> Option<(f32, f32)> {
        if self.d_amp > 0.0 { Some((self.dx, self.dy)) } else { None }
    }

    /// Put the distractor somewhere off-centre and clearly separated from the
    /// true target, so "look at the target" and "look at the distractor" are
    /// genuinely different gaze moves.
    fn place_distractor(&mut self) {
        if self.d_amp <= 0.0 {
            return;
        }
        for _ in 0..32 {
            let dx = self.rng.range(-0.9, 0.9);
            let dy = self.rng.range(-0.9, 0.9);
            let far_from_target = ((dx - self.tx).powi(2) + (dy - self.ty).powi(2)).sqrt() > 0.6;
            let off_centre = (dx * dx + dy * dy).sqrt() > 0.35;
            if far_from_target && off_centre {
                self.dx = dx;
                self.dy = dy;
                return;
            }
        }
        // Fallback: mirror the target to the opposite side.
        self.dx = -self.tx;
        self.dy = -self.ty;
    }

    /// Put the target clearly to one side — a well-posed orienting problem with
    /// an unambiguous best gaze move. One axis dominates (magnitude 0.5–0.9);
    /// the other carries only a small offset, so the target is plainly left,
    /// right, up or down rather than sitting on the 45° diagonal.
    pub fn respawn(&mut self) {
        let sx = if self.rng.f32() < 0.5 { -1.0 } else { 1.0 };
        let sy = if self.rng.f32() < 0.5 { -1.0 } else { 1.0 };
        if self.hard {
            // Anywhere off-centre, both axes free (diagonals included).
            loop {
                self.tx = self.rng.range(-0.9, 0.9);
                self.ty = self.rng.range(-0.9, 0.9);
                if self.error() > 0.35 {
                    break;
                }
            }
        } else {
            let dom = self.rng.range(0.5, 0.9);
            let off = self.rng.range(0.0, 0.25);
            if self.rng.f32() < 0.5 {
                self.tx = sx * dom;
                self.ty = sy * off;
            } else {
                self.tx = sx * off;
                self.ty = sy * dom;
            }
        }
        self.hold = 0;
        self.place_distractor();
    }

    /// Current centring error (0 = perfectly centred).
    pub fn error(&self) -> f32 {
        (self.tx * self.tx + self.ty * self.ty).sqrt()
    }

    pub fn is_centered(&self) -> bool {
        self.error() <= self.center_eps
    }

    /// Compact state handed to the tutor's critic: the target offset plus its
    /// magnitudes (so a tanh MLP can separate "far left" from "slightly left").
    pub fn state(&self) -> Vec<f32> {
        vec![self.tx, self.ty, self.tx.abs(), self.ty.abs()]
    }

    /// The action that best reduces the error from the current state — the
    /// embodied "right answer", used only to score competence (never shown to
    /// the brain or the tutor).
    pub fn ideal_action(&self) -> usize {
        if self.error() <= self.center_eps {
            return A_NONE;
        }
        if self.tx.abs() >= self.ty.abs() {
            if self.tx > 0.0 { A_RIGHT } else { A_LEFT }
        } else if self.ty > 0.0 {
            A_UP
        } else {
            A_DOWN
        }
    }

    /// Advance the world by one control step given the four directional
    /// activations (each in [0,1], order: left, right, up, down) and return the
    /// reward: how much more centred the target became this step. Turning toward
    /// the target pays off; turning away costs.
    pub fn step(&mut self, act: [f32; 4]) -> f32 {
        let prev = self.error();
        self.apply(act);
        let now = self.error();

        self.total_steps += 1;
        if self.is_centered() {
            self.centered_steps += 1;
            self.hold += 1;
        } else {
            self.hold = 0;
        }
        // Once Caine has held the target centred for a moment, move it again so
        // the task keeps teaching (an endless stream of orient problems).
        if self.hold >= 6 {
            self.respawn();
        }

        // Reward = error reduction, with a small bonus for actually sitting on
        // target. Scaled to roughly [-1,1].
        let improve = (prev - now) / self.gain; // in [-~1.4, ~1.4]
        let bonus = if now <= self.center_eps { 0.3 } else { 0.0 };
        (improve + bonus).clamp(-1.0, 1.0)
    }

    /// Move the gaze by one control step (no reward, no respawn bookkeeping):
    /// turning toward the target reduces its offset. Used for closed-loop
    /// tracking, where the respawn-on-hold logic of `step` is not wanted.
    pub fn apply(&mut self, act: [f32; 4]) {
        let net_h = act[1] - act[0]; // right − left
        let net_v = act[2] - act[3]; // up − down
        self.tx = (self.tx - net_h * self.gain).clamp(-1.0, 1.0);
        self.ty = (self.ty - net_v * self.gain_y).clamp(-1.0, 1.0);
    }

    /// Set the gaze step per axis (field-of-view units). `retina_steps` makes one
    /// step move the image by exactly one retinal pixel — what a retinotopic
    /// memory map needs to be remapped by whole cells.
    pub fn set_steps(&mut self, gx: f32, gy: f32) {
        self.gain = gx;
        self.gain_y = gy;
    }

    /// One retinal pixel per gaze step, per axis.
    pub fn retina_steps(&self) -> (f32, f32) {
        (2.0 / (self.w - 1) as f32, 2.0 / (self.h - 1) as f32)
    }

    /// Nudge the target by a small random walk — the world moving on its own, so
    /// Caine has to keep *following* it rather than parking on a static dot.
    pub fn drift(&mut self, rng: &mut Rng, amp: f32) {
        self.tx = (self.tx + rng.range(-amp, amp)).clamp(-1.0, 1.0);
        self.ty = (self.ty + rng.range(-amp, amp)).clamp(-1.0, 1.0);
    }

    /// Reward a one-hot gaze action *would* earn from the current state,
    /// without mutating the world. Positive ⇔ the move centres the target more.
    pub fn preview(&self, act: [f32; 4]) -> f32 {
        let prev = self.error();
        let net_h = act[1] - act[0];
        let net_v = act[2] - act[3];
        let tx = (self.tx - net_h * self.gain).clamp(-1.0, 1.0);
        let ty = (self.ty - net_v * self.gain_y).clamp(-1.0, 1.0);
        let now = (tx * tx + ty * ty).sqrt();
        (prev - now) / self.gain
    }

    /// Render the target as a bright Gaussian blob into both retinas. `+tx` is
    /// to the right (higher column); `+ty` is up (lower row). The right eye is
    /// shifted a little for stereo disparity, as real eyes would see it.
    pub fn render(&self) -> (Vec<f32>, Vec<f32>) {
        (self.render_eye(0.0), self.render_eye(0.08))
    }

    fn render_eye(&self, disparity: f32) -> Vec<f32> {
        let w = self.w as f32;
        let h = self.h as f32;
        let s2 = 2.0 * self.spot_sigma * self.spot_sigma;
        // offset [-1,1] → pixel centre
        let blob = |ox: f32, oy: f32, amp: f32, img: &mut [f32]| {
            let cx = ((ox + disparity + 1.0) * 0.5) * (w - 1.0);
            let cy = ((1.0 - oy) * 0.5) * (h - 1.0); // +oy up → smaller row
            for y in 0..self.h {
                for x in 0..self.w {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    img[y * self.w + x] += amp * (-(dx * dx + dy * dy) / s2).exp();
                }
            }
        };
        let mut img = vec![0.0f32; self.w * self.h];
        blob(self.tx, self.ty, 1.0, &mut img);
        if self.d_amp > 0.0 {
            blob(self.dx, self.dy, self.d_amp, &mut img);
        }
        // Clutter adds, but retinal brightness still saturates at 1.
        for v in img.iter_mut() {
            *v = v.min(1.0);
        }
        img
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_spawns_off_centre() {
        let w = OrientWorld::new(12, 9, 1);
        assert!(w.error() > 0.3, "target should start clearly off-centre");
    }

    #[test]
    fn turning_toward_target_is_rewarded() {
        let mut w = OrientWorld::new(12, 9, 2);
        w.tx = 0.8;
        w.ty = 0.0;
        // Target is to the right → turning right should reduce the error (reward > 0).
        let r_right = w.step([0.0, 1.0, 0.0, 0.0]);
        assert!(r_right > 0.0, "turning toward target should pay, got {r_right}");

        let mut w2 = OrientWorld::new(12, 9, 2);
        w2.tx = 0.8;
        w2.ty = 0.0;
        // Turning the wrong way (left) should cost.
        let r_left = w2.step([1.0, 0.0, 0.0, 0.0]);
        assert!(r_left < 0.0, "turning away should cost, got {r_left}");
    }

    #[test]
    fn ideal_action_points_at_the_target() {
        let mut w = OrientWorld::new(12, 9, 3);
        w.tx = 0.7;
        w.ty = 0.1;
        assert_eq!(w.ideal_action(), A_RIGHT);
        w.tx = 0.1;
        w.ty = -0.7;
        assert_eq!(w.ideal_action(), A_DOWN);
        w.tx = 0.0;
        w.ty = 0.0;
        assert_eq!(w.ideal_action(), A_NONE);
    }

    #[test]
    fn distractor_is_placed_away_from_target() {
        let mut w = OrientWorld::new(13, 9, 5);
        w.set_distractor(0.5);
        let sep = ((w.dx - w.tx).powi(2) + (w.dy - w.ty).powi(2)).sqrt();
        assert!(sep > 0.5, "distractor should be clearly separated, sep {sep}");
        // Rendering with a distractor must brighten some pixel away from the
        // target blob (there really is clutter in the image).
        let (eye, _) = w.render();
        let total: f32 = eye.iter().sum();
        let (clean_eye, _) = {
            let mut c = OrientWorld::new(13, 9, 5);
            c.tx = w.tx;
            c.ty = w.ty;
            c.render()
        };
        let clean_total: f32 = clean_eye.iter().sum();
        assert!(total > clean_total, "distractor should add brightness");
    }

    #[test]
    fn render_peaks_at_target_column() {
        let w = OrientWorld::new(13, 9, 4);
        let mut w = w;
        w.tx = 0.9; // far right
        w.ty = 0.0;
        let (eye, _) = w.render();
        // brightest pixel should be on the right half
        let (mut bi, mut bv) = (0usize, 0.0f32);
        for (i, &v) in eye.iter().enumerate() {
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        let col = bi % 13;
        assert!(col >= 9, "bright spot should be far right, col {col}");
    }
}
