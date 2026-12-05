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
}

impl Retina {
    pub fn new(w: usize, h: usize, amp: f32) -> Self {
        Retina { w, h, amp }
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
                out[y * w + x] = self.amp * (c - mean).max(0.0); // on-centre
            }
        }
    }
}
