//! Sensory encoders: turn raw sense data into input current for neuron populations.
//! These feed designated "input" neurons via i_ext. Real data arrives from Unity
//! later; for now they're driven by synthetic stimuli in the self-tests.
//!
//! Three pathways (Phase 2):
//!   - PopulationCoder : a scalar value → a Gaussian bump across a neuron group.
//!                       (used for the raycast "sense vector": distances, self-state)
//!   - Cochlea         : audio samples → per-frequency-band current (auditory cortex)
//!   - Retina          : an image → on-centre contrast current per pixel (visual cortex)

use std::f32::consts::PI;

// ─────────────────────────────────────────────────────────────────────────────
// Population coding: a value in [0,1] lights a bump of neurons whose preferred
// value is nearest. Robust, noise-tolerant, the standard way to inject a scalar.
// ─────────────────────────────────────────────────────────────────────────────
pub struct PopulationCoder {
    pub n: usize,
    pub sigma: f32, // tuning width (in [0,1] value space)
    pub amp: f32,   // peak injected current
}

impl PopulationCoder {
    pub fn new(n: usize, sigma: f32, amp: f32) -> Self {
        PopulationCoder { n, sigma, amp }
    }

    /// Write the encoded bump for `value01` into `out[0..n]`.
    pub fn encode(&self, value01: f32, out: &mut [f32]) {
        let denom = (self.n.max(2) - 1) as f32;
        let two_s2 = 2.0 * self.sigma * self.sigma;
        for j in 0..self.n {
            let mu = j as f32 / denom;
            let d = value01 - mu;
            out[j] = self.amp * (-(d * d) / two_s2).exp();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Cochlea: a bank of band-pass filters (RBJ biquads) across log-spaced centre
// frequencies, then energy per band → current. Mimics the inner ear's frequency
// decomposition that feeds auditory cortex.
// ─────────────────────────────────────────────────────────────────────────────
#[derive(Clone)]
struct BiquadBandpass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadBandpass {
    fn new(f0: f32, fs: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * f0 / fs;
        let (sw, cw) = (w0.sin(), w0.cos());
        let alpha = sw / (2.0 * q);
        let a0 = 1.0 + alpha;
        BiquadBandpass {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * cw / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        // transposed direct form II
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

pub struct Cochlea {
    bands: Vec<BiquadBandpass>,
    pub center_freqs: Vec<f32>,
    pub amp: f32,
}

impl Cochlea {
    /// `channels` log-spaced band-pass filters from `f_lo` to `f_hi` Hz.
    pub fn new(channels: usize, f_lo: f32, f_hi: f32, fs: f32, amp: f32) -> Self {
        let mut bands = Vec::with_capacity(channels);
        let mut center_freqs = Vec::with_capacity(channels);
        let ratio = (f_hi / f_lo).powf(1.0 / (channels.max(2) - 1) as f32);
        let mut f = f_lo;
        for _ in 0..channels {
            bands.push(BiquadBandpass::new(f, fs, 4.0));
            center_freqs.push(f);
            f *= ratio;
        }
        Cochlea { bands, center_freqs, amp }
    }

    /// Process a block of mono samples → per-channel current (RMS energy, log-compressed).
    pub fn encode(&mut self, samples: &[f32], out: &mut [f32]) {
        for b in self.bands.iter_mut() {
            b.reset();
        }
        let inv = 1.0 / (samples.len().max(1) as f32);
        for (ch, band) in self.bands.iter_mut().enumerate() {
            let mut energy = 0.0f32;
            for &x in samples {
                let y = band.process(x);
                energy += y * y;
            }
            let rms = (energy * inv).sqrt();
            // log compression (dB-ish), mapped to current
            out[ch] = self.amp * (1.0 + rms).ln();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Retina: on-centre contrast. Each pixel's current = positive local contrast
// (pixel minus neighbourhood mean), like retinal ganglion cells. Two eyes → two
// populations; stereo disparity is extracted later in visual cortex.
// ─────────────────────────────────────────────────────────────────────────────
pub struct Retina {
    pub w: usize,
    pub h: usize,
    pub amp: f32,
    /// Surround strength: current = amp·(centre − surround·mean). 1.0 is plain
    /// local contrast; > 1 is a stronger antagonistic surround, which sharpens
    /// a blurred blob down to its brightest pixel (where it is, not how big).
    pub surround: f32,
}

impl Retina {
    pub fn new(w: usize, h: usize, amp: f32) -> Self {
        Retina { w, h, amp, surround: 1.0 }
    }

    /// `img` is row-major grayscale in [0,1], length w*h. Writes w*h currents.
    pub fn encode(&self, img: &[f32], out: &mut [f32]) {
        let (w, h) = (self.w, self.h);
        for y in 0..h {
            for x in 0..w {
                let c = img[y * w + x];
                // 3x3 neighbourhood mean (clamped edges)
                let mut sum = 0.0;
                let mut cnt = 0.0;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                            sum += img[ny as usize * w + nx as usize];
                            cnt += 1.0;
                        }
                    }
                }
                let mean = sum / cnt;
                out[y * w + x] = self.amp * (c - self.surround * mean).max(0.0); // on-centre
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SensoryLayout: the input neurons are the first slice of the population,
// partitioned into cortical regions. Each region is a half-open index range
// [start, end) into the neuron arrays, so the encoders write straight into the
// matching slice of i_ext. The remainder of the population is interior brain.
// ─────────────────────────────────────────────────────────────────────────────
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub start: usize,
    pub len: usize,
}
impl Region {
    #[inline]
    pub fn end(&self) -> usize {
        self.start + self.len
    }
    #[inline]
    pub fn slice<'a>(&self, buf: &'a mut [f32]) -> &'a mut [f32] {
        &mut buf[self.start..self.start + self.len]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SensoryLayout {
    pub sense_vec: Region, // raycast distances / self-state
    pub audio: Region,     // cochlea bands → auditory cortex
    pub eye_l: Region,     // left retina  (w*h, row-major)
    pub eye_r: Region,     // right retina (w*h, row-major)
    pub eye_w: usize,
    pub eye_h: usize,
    pub total: usize, // total input neurons (first `total` indices)
}

impl SensoryLayout {
    pub fn new(sense_vec_n: usize, audio_channels: usize, eye_w: usize, eye_h: usize) -> Self {
        let eye = eye_w * eye_h;
        let mut cur = 0usize;
        let mut take = |n: usize| {
            let r = Region { start: cur, len: n };
            cur += n;
            r
        };
        let sense_vec = take(sense_vec_n);
        let audio = take(audio_channels);
        let eye_l = take(eye);
        let eye_r = take(eye);
        SensoryLayout { sense_vec, audio, eye_l, eye_r, eye_w, eye_h, total: cur }
    }
}

// Raw sense data as it will arrive from Unity (or synthetic stimuli for now).
pub struct RawSenses {
    pub sense_value: f32, // single population-coded scalar (e.g. nearest obstacle)
    pub audio: Vec<f32>,  // mono audio window
    pub eye_l: Vec<f32>,  // grayscale [0,1], row-major, len = eye_w*eye_h
    pub eye_r: Vec<f32>,
}

// Owns the encoders sized to a layout and writes raw senses into i_ext.
pub struct SensorySystem {
    pub layout: SensoryLayout,
    sense_coder: PopulationCoder,
    cochlea: Cochlea,
    retina: Retina,
}

impl SensorySystem {
    pub fn new(layout: SensoryLayout, audio_fs: f32, amp: f32) -> Self {
        let sense_coder = PopulationCoder::new(layout.sense_vec.len, 0.06, amp);
        let cochlea = Cochlea::new(layout.audio.len.max(1), 100.0, audio_fs * 0.45, audio_fs, amp);
        let retina = Retina::new(layout.eye_w, layout.eye_h, amp);
        SensorySystem { layout, sense_coder, cochlea, retina }
    }

    /// Clear the input region of i_ext, then encode every sense into its region.
    /// Interior neurons (index >= layout.total) are left untouched.
    pub fn fill_i_ext(&mut self, s: &RawSenses, i_ext: &mut [f32]) {
        let clear = self.layout.total.min(i_ext.len());
        for v in i_ext[..clear].iter_mut() {
            *v = 0.0;
        }
        let l = self.layout;
        self.sense_coder.encode(s.sense_value, l.sense_vec.slice(i_ext));
        self.cochlea.encode(&s.audio, l.audio.slice(i_ext));
        if s.eye_l.len() == l.eye_l.len {
            self.retina.encode(&s.eye_l, l.eye_l.slice(i_ext));
        }
        if s.eye_r.len() == l.eye_r.len {
            self.retina.encode(&s.eye_r, l.eye_r.slice(i_ext));
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Synthetic stimuli: until Unity is wired in, drive the senses with moving,
// time-varying patterns so the cortical regions visibly track their input.
// ─────────────────────────────────────────────────────────────────────────────
pub struct SyntheticSenses {
    pub fs: f32,
    pub window: usize,
    pub w: usize,
    pub h: usize,
    phase: f32, // audio phase accumulator (continuous across windows)
}

impl SyntheticSenses {
    pub fn new(fs: f32, window: usize, w: usize, h: usize) -> Self {
        SyntheticSenses { fs, window, w, h, phase: 0.0 }
    }

    pub fn generate(&mut self, t_ms: f32) -> RawSenses {
        let t = t_ms / 1000.0;

        // scalar sweeps slowly over [0,1]
        let sense_value = 0.5 + 0.45 * (0.3 * t * std::f32::consts::TAU).sin();

        // tone whose frequency glides between 300 Hz and 3 kHz
        let freq = 300.0 + 1350.0 * (1.0 + (0.5 * t * std::f32::consts::TAU).sin());
        let dphi = std::f32::consts::TAU * freq / self.fs;
        let mut audio = Vec::with_capacity(self.window);
        for _ in 0..self.window {
            audio.push(self.phase.sin());
            self.phase += dphi;
            if self.phase > std::f32::consts::TAU {
                self.phase -= std::f32::consts::TAU;
            }
        }

        // a bright spot circling the visual field; right eye lags (stereo disparity)
        let eye_l = moving_spot(self.w, self.h, t, 0.0);
        let eye_r = moving_spot(self.w, self.h, t, 0.15);
        RawSenses { sense_value, audio, eye_l, eye_r }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argmax(v: &[f32]) -> usize {
        let mut b = 0;
        for i in 1..v.len() {
            if v[i] > v[b] {
                b = i;
            }
        }
        b
    }

    #[test]
    fn population_coder_peaks_at_value() {
        let pc = PopulationCoder::new(32, 0.08, 1.0);
        let mut out = vec![0.0; 32];
        pc.encode(0.5, &mut out);
        assert!((argmax(&out) as i32 - 16).abs() <= 1);
        pc.encode(0.0, &mut out);
        assert_eq!(argmax(&out), 0);
        pc.encode(1.0, &mut out);
        assert_eq!(argmax(&out), 31);
    }

    #[test]
    fn cochlea_peaks_near_tone() {
        let fs = 16000.0;
        let n = 32;
        let mut c = Cochlea::new(n, 100.0, 8000.0, fs, 1.0);
        let tone: Vec<f32> =
            (0..1600).map(|i| (std::f32::consts::TAU * 1000.0 * i as f32 / fs).sin()).collect();
        let mut out = vec![0.0; n];
        c.encode(&tone, &mut out);
        assert!((c.center_freqs[argmax(&out)] - 1000.0).abs() < 300.0);
    }

    #[test]
    fn retina_fires_at_bright_spot() {
        let (w, h) = (16, 16);
        let mut img = vec![0.0; w * h];
        img[5 * w + 7] = 1.0;
        let r = Retina::new(w, h, 1.0);
        let mut out = vec![0.0; w * h];
        r.encode(&img, &mut out);
        assert_eq!(argmax(&out), 5 * w + 7);
    }

    #[test]
    fn layout_partitions_without_overlap() {
        let l = SensoryLayout::new(128, 32, 32, 32);
        assert_eq!(l.sense_vec.start, 0);
        assert_eq!(l.sense_vec.end(), l.audio.start);
        assert_eq!(l.audio.end(), l.eye_l.start);
        assert_eq!(l.eye_l.end(), l.eye_r.start);
        assert_eq!(l.eye_l.len, 32 * 32);
        assert_eq!(l.total, 128 + 32 + 2 * 32 * 32);
        assert_eq!(l.eye_r.end(), l.total);
    }
}

fn moving_spot(w: usize, h: usize, t: f32, lag: f32) -> Vec<f32> {
    let mut img = vec![0.0f32; w * h];
    let ang = (0.4 * (t - lag) * std::f32::consts::TAU) % std::f32::consts::TAU;
    let cx = (w as f32 - 1.0) * 0.5 * (1.0 + 0.7 * ang.cos());
    let cy = (h as f32 - 1.0) * 0.5 * (1.0 + 0.7 * ang.sin());
    // Sharp point: on-centre retinal cells detect local bright spots / edges,
    // so a tight spot gives strong contrast (a smooth blob is near-invisible).
    let sigma = 0.9f32;
    let two_s2 = 2.0 * sigma * sigma;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            img[y * w + x] = (-(dx * dx + dy * dy) / two_s2).exp();
        }
    }
    img
}
