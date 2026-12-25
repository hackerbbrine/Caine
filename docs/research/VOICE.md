# A voice, the biological way

*Roadmap Phase G (expression and voice). A staged design, with the first and smallest experiment spelled out and the bridge fields it needs. Written 2026-12-15. Speech is not the focus of the project. This plan only makes sure that when Caine makes a sound, the sound comes from the same kind of mechanism as everything else he does: babbling, hearing himself, and learning from reward.*

**Short answer.** Build the voice the way songbirds and infants get one:

1. **Babble.** A voice motor population drives a small source-filter synthesizer with four controls: pitch, loudness and two formants.
2. **Hear yourself.** The existing `Cochlea` feeds an auditory region. A **corollary discharge** (a copy of the voice command) learns to predict, and so cancel, the sound of his own voice. What it fails to cancel is an error signal.
3. **Imitate for reward.** The player makes sounds; matching them earns dopamine. First the dopamine comes from the tutor, then from Caine's own template match, as in the songbird basal ganglia.
4. **Proto-words.** A sound heard while an object is in view is bound to that object by the Phase E memory. Later, hearing the sound makes him look for the object, and seeing the object makes him produce the sound.

The first experiment is stage 2 with a single control (pitch), run headless: **does Caine learn to suppress his own voice and not anyone else's, and does a pitch shift in what he hears come through as an error?** It needs no imitation, no reward from outside, and no new learning rule.

---

## 1. What already exists

**Hearing.** `engine/src/sensory.rs` has a `Cochlea`: `channels` RBJ biquad band-pass filters (Q = 4) with log-spaced centre frequencies from 100 Hz to 0.45·fs. Each block of mono samples becomes one current per band: RMS energy, log-compressed (`amp·ln(1 + rms)`). The default config runs 32 bands at 16 kHz on 256-sample windows (16 ms). With 32 bands, neighbouring centres are about 15% apart and each band is about 25% wide, so they overlap. The lowest harmonics of a voice resolve as separate bands, and formants show up as the spectral envelope. It is checked by `--sensetest` (a 1 kHz tone peaks in the right band) and by the unit test `cochlea_peaks_near_tone`. Today it only hears the synthetic stimuli of the default 100k live loop. `--mind` publishes `audio_samples = 0`, and `CaineSenseWriter` leaves the audio silent.

One limitation must be fixed before stage 1: `Cochlea::encode` **resets every filter at the start of each block**. That is harmless for a single tone test, but for continuous sound each 16 ms window starts from rest. The 100 Hz band's time constant (about Q/(π·f) ≈ 13 ms) is as long as the window, so low bands under-read and every window carries a start-up transient. Streaming audio needs the filter state carried across blocks (a `reset` only on demand).

**Learning.** Three-factor STDP on excitatory→excitatory synapses, with one global dopamine scalar per step, weights clamped to [0, w_max], and a per-synapse learning-rate gain (the plasticity mask), so a projection can be made the only thing that learns. Inhibitory synapses are fixed. Stage 1 is designed to fit within this.

**Body.** Caine is a floating jaw. Opening the jaw raises the first formant (F1) in a real vocal tract. That gives the voice a visible articulator that is not animation: the jaw opens because the voice command opens it.

**Building blocks to reuse.** `circuit.rs` (regions and projections with learning-rate gains), the two-axis competition from gaze (left/right and up/down become F2 front/back and F1 open/closed), `PopulationCoder` (scalar → population), the actor-critic tutor, `--life` style continuous running, and bridge protocol v4.

## 2. What biology does

### 2.1 Songbirds: a template, babbling, and feedback

A young songbird first memorises a tutor's song (the **template**), then practises: early "subsong" is highly variable babbling, which is refined by comparing his own song with the template (Marler 1970; Konishi 1965). The comparison needs hearing: birds deafened before practising never develop normal song (Konishi 1965). Brainard & Doupe (2000, 2002) frame this as sensorimotor learning driven by auditory feedback, and Doupe & Kuhl (1999) lay out the parallels with infant speech.

The circuit is a reinforcement learner:

- **Variability is generated on purpose.** The basal ganglia–forebrain pathway (LMAN) injects the variability of babbling into the motor nucleus RA. Without LMAN, juvenile song becomes stereotyped too early (Ölveczky, Andalman & Fee 2005).
- **Reward is internal.** Dopamine neurons projecting to the song basal ganglia (Area X) respond to the *quality* of the bird's own song. They fire less after a syllable that was distorted by playback and more after an undistorted rendition that was expected to be distorted: a **performance error** (Gadagkar et al. 2016). Fee & Goldberg (2011) give the model: variable motor output + an evaluation signal = reinforcement learning of the song.
- **Adult song still listens.** Perturbing feedback in adults makes crystallised song deteriorate (Leonardo & Konishi 1999). Making white-noise bursts contingent on pitch shifts the pitch of the targeted syllable away from the noise (Tumer & Brainard 2007): reward-driven learning on a single acoustic parameter.
- **Mirror neurons for sound.** Some swamp-sparrow neurons respond the same way when the bird sings a note sequence and when it hears the same sequence (Prather et al. 2008), linking production and perception.

### 2.2 Telling one's own voice from others: corollary discharge

Every animal that makes sounds has to tell them apart from the world's sounds (review: Crapse & Sommer 2008).

- **Crickets.** A single corollary-discharge interneuron inhibits the cricket's auditory neurons in time with its own chirps, so it stays sensitive to other crickets while singing (Poulet & Hedwig 2006).
- **Electric fish.** In the mormyrid electrosensory lobe, the efference copy is turned into a **negative image** of the expected self-generated input, and the image is learned: it adapts when the input paired with the command changes (Bell 1981). The plasticity is anti-Hebbian and depends on spike timing (Bell et al. 1997).
- **Mice.** Motor cortex drives inhibitory interneurons in auditory cortex during movement (Schneider, Nelson & Mooney 2014). With experience, auditory cortex learns to suppress specifically the sound a movement makes, and not other sounds (Schneider, Sundararajan & Mooney 2018).
- **Primates.** In marmoset auditory cortex, most neurons are suppressed during the animal's own calls (Eliades & Wang 2003). The suppressed neurons are the ones most sensitive to a perturbation of the feedback (Eliades & Wang 2008): suppression and error detection are one mechanism.
- **Humans.** The auditory cortex response to one's own voice is smaller while speaking than when the same recording is played back (Curio et al. 2000; Houde et al. 2002). When the heard pitch is shifted, speakers correct their pitch within a few hundred milliseconds (Burnett et al. 1998). When formants are shifted consistently, speakers adapt and keep the adaptation briefly after the shift is removed (Houde & Jordan 1998). Speech models put a forward model of the sound inside this loop (Guenther's DIVA model: Tourville & Guenther 2011; review Hickok, Houde & Rong 2011).

For Caine: the prediction is **learned**, it is **specific** to what the command produces, and the **residual is the useful signal**. This is the auditory version of the self/world distinction that Phase F (forward model, AE-2) asks for, and of the surprise signal Phase A4 asks for.

### 2.3 Infants: babbling, reward and words

Infants move from vowel-like sounds to canonical syllabic babbling in the second half of the first year (Oller 2000), while their perception tunes to the sounds of the language they hear (Kuhl 2004). Social feedback shapes babbling: when caregivers respond contingently to babbling, infants produce more mature syllables (Goldstein & Schwade 2008). A spiking network with reward-modulated STDP driving an articulatory synthesizer has learned to babble more syllable-like sounds when reward followed salient or speech-like output (Warlaumont & Finnegan 2016). That is close to the engine we have.

Words come from co-occurrence. Infants can map words to objects across individually ambiguous scenes by tracking which word goes with which object over many situations (Smith & Yu 2008). Comprehension is tested by where they look when they hear a word (intermodal preferential looking: Golinkoff et al. 1987). On the brain side, words have been proposed as Hebbian cell assemblies binding a sound pattern to perceptual and motor patterns (Pulvermüller 1999).

## 3. The staged plan

Each stage is an engine mode with a pass bar, checked on seeds 1, 7 and 42, with a lesion control, as everywhere else in the roadmap.

| Stage | What Caine gains | Needs | Test (pass bar, sketched) |
|---|---|---|---|
| **G0** Ears in the loop | streaming audio into the composed brain | cochlea state across blocks; audio ring in the bridge (§5) | a tone played in Unity shows up in the right bands live, no dropped or doubled samples |
| **G1** Babble and hear himself | a voice (pitch only), and a learned corollary discharge that suppresses his own voice | voice motor population; engine-side synth; G0 | §4: self vs. playback suppression, pitch-shift error, CD lesion |
| **G2** Voice in the body | the same, in Unity, out loud; jaw driven by the voice command; F1/F2 added as a second axis pair | voice block, Unity synth | suppression survives real audio latency; vowel space covered by babbling |
| **G3** Imitate the player | learns to reproduce sounds the player makes, for reward | player sound source; template memory; tutor then internal dopamine | distance between his sound and the player's falls; lesion the dopamine → no improvement |
| **G4** Proto-words | a sound bound to an object, in both directions | Phase E one-shot binding; object identity in vision (A5) | hears a sound → looks at its object among two; sees an object → produces its sound |

### G0 — ears in the loop

Unity captures what Caine's head hears with an `AudioListener` on the head (or `OnAudioFilterRead` on a mixer that holds his voice plus the world), resamples it to 16 kHz, and writes it into a **ring buffer**, not into the per-frame `audio[]` field. Audio cannot use newest-wins framing: a slow frame loses samples, and a fast one repeats them. The engine keeps its own read position, encodes every 256 new samples into one cochlea frame, and holds that frame's currents for the next 16 ms of brain time. The auditory region is added to the composed brain with `circuit.rs` (32 band groups).

### G1 — babble and hear himself

This is the first experiment, §4.

### G2 — voice in the body

The voice block (§5) goes over the bridge. `CaineVoice` in Unity renders the same source-filter synth as the engine (§4.2) with `OnAudioFilterRead`, gliding to new parameters over about 20 ms. The **jaw opening is a fixed function of the F1 and loudness commands**, the physical relation of a real vocal tract, so the jaw moves only when the voice command moves it (no animation). Formants become a second pair of competing axes, F1 (open/closed) and F2 (front/back), built exactly like the two-axis gaze, so a vowel is one choice on each axis. Babbling now covers a vowel space. The test is that babbling over a session reaches the corners of the vowel triangle (/a/, /i/, /u/-like regions, Peterson & Barney 1952), and that G1's suppression still passes with Unity's real audio latency.

### G3 — imitate the player

The player gets a voice first through keys (for example, hold V and pick a vowel and pitch). It uses the same synth, so every target is something Caine's voice can actually reach and the test is repeatable. The player's real microphone comes later.

- **G3a, tutor dopamine.** The engine compares the cochlea frames of the player's last sound with the cochlea frames of Caine's reply (a distance in band space, the same signal Caine hears). Dopamine is the improvement over his recent average, and it gates three-factor STDP on the voice motor projections. This mirrors how the gaze tutor works today.
- **G3b, internal dopamine.** The player's sound is held in a template memory: an attractor in the auditory area, the `memory.rs` mechanism. The auditory error cells of G1 compare Caine's reply with the template instead of with his own prediction. Their summed mismatch drives the dopamine signal, as in Gadagkar et al. (2016). The tutor steps back, as in Phase D.
- **G3c, social reward.** A player response (a key at first, later the player's own voice answering) is a reward, as in Goldstein & Schwade (2008).

Test: over a session, his replies get closer to the player's sounds than his babbling did before, on held-out targets too. With dopamine lesioned there is no improvement. Like the Tumer & Brainard (2007) single-parameter experiment, a pitch-only version comes first.

### G4 — proto-words

The player holds an object in Caine's view (the grab system exists) and makes a sound. A Phase E hippocampus-like module binds the auditory pattern to the visual one in one shot, and replay consolidates the binding into slow cortical synapses (complementary learning systems).

- **Comprehension test** (preferential looking, as in Golinkoff et al. 1987): two objects are in view and the player makes one object's sound. Pass if Caine looks at that object well above chance. Controls: lesion the binding → chance; shuffle sound–object pairings during learning → chance.
- **Production test:** the player holds up an object in silence. Pass if Caine's next vocalisation is closer to that object's sound than to other objects' sounds.
- **Cross-situational version** (Smith & Yu 2008): every episode shows two objects and one sound; the mapping is learned only across episodes.
- **Persistence:** after save and reload, the bindings remain (the Phase E test).

G4 depends on vision telling objects apart. Today his eyes treat any bright blob as the target, which is why the props are kept off his eye layer, so G4 waits for salience (A5) and some object features (colour or shape), and for Phase E.

## 4. The first experiment: `--babble` (G1, headless)

**Question.** After babbling, does Caine's auditory cortex respond less to his own voice than to the identical sound coming from outside? Is a pitch shift in what he hears passed through as an error? Is it the corollary discharge that does it?

Headless first, as `--embody` came before Unity: the engine renders the synth itself and feeds the samples straight into the cochlea, so the experiment needs no bridge and runs faster than real time. The same brain then moves into Unity at G2.

### 4.1 Brain (assembled with `circuit.rs`)

| Region | Cells | Wiring | Learns |
|---|---|---|---|
| `voice0..4` — 5 pitch groups (f0 ≈ 150, 200, 260, 340, 450 Hz, log-spaced) | 20 E each, fast synapses | one 5-way competition through inhibitory pools (as in the gaze groups) | no (babbling is noise-driven in G1) |
| `aud` — auditory error cells, 32 band groups | 8 E each | cochlea band b → `aud` b (innate, as the retina drives its pixels) | no |
| `pred` — prediction cells, 32 band groups | 8 E each | cochlea band b → `pred` b, weak and **subthreshold alone** (innate); `pred` b → FS relay b → inhibits `aud` b (innate) | — |
| CD: `voice k` → `pred` (all bands) | — | starts weak (`w_init`), uniform | **yes**, the only plastic projection (gain 1, everything else 0) |

How it learns with today's rule: while Caine vocalises pitch k, the CD from `voice k` and the actual sound of pitch k arrive together at `pred`. Only the bands that pitch k actually excites get enough drive (CD + weak cochlea input) to fire, so only the CD synapses from `voice k` onto those bands become eligible. A tonic dopamine of +1 during each syllable (and 0 otherwise) turns the eligibility into weight. After babbling, `voice k` alone fires `pred` for the bands pitch k will excite, and they inhibit `aud` in those bands just as the sound arrives. An external sound gets no CD, so `pred` stays below threshold and nothing is suppressed. This is the Schneider et al. (2018) result, sound-specific learned suppression, built from excitatory Hebbian learning plus an innate inhibitory relay.

If the CD over-predicts (weights climb to `w_max` and suppress more than the sound), the fallback is the electric fish's rule: anti-Hebbian plasticity at the synapse onto the inhibited cell (Bell et al. 1997). That needs learning on E→I synapses with a sign of its own, an engine change. Try the version above first.

**Timing.** The CD must arrive with the sound, not before or after it. In the headless run the latency is exactly one cochlea window (16 ms) plus synaptic delays, and a fixed axonal delay on the CD projection matches it. In Unity the latency is set by the audio buffer. Schneider et al. (2018) found the mouse's suppression time-locked to the expected sound, so the delay may need to be learned. That is G2's problem, measured with `voice_echo` (§5).

### 4.2 Synth (engine-side; Unity mirrors it in G2)

A source-filter voice (Fant 1960; a two-formant cut-down of Klatt 1980) at 16 kHz:

- source: an impulse train at f0 through a −12 dB/octave glottal low-pass, times loudness, with 10 ms on and off ramps;
- filter: two second-order resonators in cascade, F1 = 500 Hz and F2 = 1500 Hz (a neutral /ə/, fixed in G1), bandwidths about 80 and 100 Hz.

About 40 lines of Rust. Unity implements the same equations so the brain hears the same voice in both worlds.

### 4.3 Procedure

Syllables of 200 ms, one every 300 ms (in the range of infant canonical babbling, Oller 2000). Babbling: Ornstein–Uhlenbeck noise on the five pitch groups plus a periodic breath drive that opens each syllable; whichever group wins the competition sets the pitch.

1. **Before**: 100 syllables of his own voice, and 100 playbacks of exactly the same rendered samples with the voice groups silenced (no CD). Record `aud` spikes during each syllable.
2. **Babble**: 2,000 syllables (10 simulated minutes), tonic dopamine during each syllable, CD → `pred` plastic.
3. **After**: no learning. 100 self syllables; 100 playbacks; 100 self syllables whose *heard* pitch is shifted one group up or down (the synth renders k ± 1 while the CD says k), as in altered auditory feedback (Burnett et al. 1998; Eliades & Wang 2008); 100 self syllables with the CD lesioned (`pred` silenced); 100 external syllables while he is silent.

### 4.4 Pass bar (seeds 1, 7, 42)

With `self` and `playback` the mean `aud` spike counts per syllable, the suppression index is SI = (playback − self) / (playback + self).

1. **He learns to suppress his own voice**: SI ≥ 0.3 after babbling; |SI| ≤ 0.1 before.
2. **The residual is an error signal**: the `aud` response to pitch-shifted feedback is ≥ 1.5× the response to unshifted self feedback.
3. **It is the corollary discharge**: with the CD lesioned, SI ≤ 0.1 after babbling.
4. **He does not go deaf**: the response to external sound after babbling is ≥ 80% of before.

The numbers are starting points, set like the other milestones' bars (a clear effect, a clean control). They get tuned once on seed 1 and then held fixed.

**Why this first.** It is the smallest step that is still a real mechanism: one motor parameter, one plastic projection, today's learning rule, no tutor. It builds the three things every later stage needs: a voice, ears in the loop, and his own sound told apart from the world's. The residual it produces is the error signal G3b uses for internal reward.

## 5. Bridge fields (protocol v5)

All additions extend v4 in place; nothing moves. A v4 client ignores them. Offsets as in `bridge.rs`.

**Header (free space 0x40–0x7F).** G0/G1b.

| off | type | field |
|---|---|---|
| 0x40 | u32 | audio_region_offset (0 = no audio ring) |
| 0x44 | u32 | audio_ring_samples (e.g. 8192 = 0.5 s at 16 kHz) |
| 0x48 | f32 | audio_fs (Hz; the cochlea's rate, 16000) |

**Audio region (Unity → engine).** G0. It replaces, for continuous sound, the per-frame `audio[audio_samples]` in the sensory region, which stays (and stays 0) for v4 compatibility.

```
+0  u32 write_pos                  // total samples written so far (wraps at 2^32);
                                   //   Unity writes samples first, then bumps this
+4  f32 ring[audio_ring_samples]   // mono, [-1,1], sample i at ring[i % audio_ring_samples]
```

The engine keeps its own read position. If it falls more than one ring behind, it skips ahead and counts the dropped samples in its log.

**Voice block (engine → Unity), motor region +88** (after the mind block, which ends at +88). G2; G1 headless renders the same fields internally.

```
+88  u32 voice_tick    // bumped on each new voice command
+92  f32 f0_hz         // pitch (0 = unvoiced)
+96  f32 loudness      // 0..1 (0 = silent)
+100 f32 f1_hz         // first formant (jaw opening: Unity sets the jaw from f1 and loudness)
+104 f32 f2_hz         // second formant (tongue front/back)
```

The motor region grows from 88 to 108 bytes. The synth glides to each new command over about 20 ms and holds it until the next one.

**Teacher block extension (Unity → engine, control region, free space 0x94–0xBF).** Tutor and logging only, never shown to the brain, like the existing teacher block.

| off | type | field | stage |
|---|---|---|---|
| 0x94 | u32 | voice_echo: the `voice_tick` in effect at the first sample of the newest audio written (measures the voice → ear latency) | G2 |
| 0x98 | u32 | player_voice: 1 while the player is making a sound | G3 |
| 0x9C | f32 | player_f0 | G3 |
| 0xA0 | f32 | player_f1 | G3 |
| 0xA4 | f32 | player_f2 | G3 |

The player fields are for logging imitation distance in parameter space. The reward itself is computed from what Caine hears (G3a), so a real microphone can replace the keyed voice without changing the learning.

**Unity side.** `CaineVoice` (the synth plus the jaw), `CaineEars` (capture, resample, ring), the player's keyed voice in `CainePlayer`, and a "voice" line in `CaineMindPanel` (pitch and loudness commanded, and whether his auditory error cells are firing).

## 6. Engine work, in order

1. `Cochlea`: carry filter state across blocks; encode a stream (G0).
2. `voice.rs`: the voice motor population (pitch groups; later the F1/F2 axis pair), the population → parameter decode, and the engine-side synth (G1).
3. `--babble`: the §4 experiment, its brain assembled with `circuit.rs`.
4. Bridge v5: header audio fields, audio ring, voice block, `voice_echo` (G0/G2).
5. Only if §4's Hebbian CD over-predicts: E→I plasticity with an anti-Hebbian sign on one masked projection.

## 7. How it ties to the rest of the roadmap

- **A4 (prediction, surprise):** the auditory residual is a prediction error, the same kind of signal A4 needs for vision.
- **C (workspace):** a sound that wins the workspace is what G4 binds to an object.
- **D (drives):** curiosity from his own prediction errors applies to sound too; arousal can only show in his voice through the motor populations it actually modulates.
- **E (long-term memory):** G4's binding is a Phase E episode, and so is G3b's template.
- **F (self-model):** G1 is the auditory half of telling self-caused change from the world changing (AE-2).

## References

- Bell, C. C. (1981). An efference copy which is modified by reafferent input. *Science* 214, 450–453.
- Bell, C. C., Han, V. Z., Sugawara, Y. & Grant, K. (1997). Synaptic plasticity in a cerebellum-like structure depends on temporal order. *Nature* 387, 278–281.
- Brainard, M. S. & Doupe, A. J. (2000). Auditory feedback in learning and maintenance of vocal behaviour. *Nature Reviews Neuroscience* 1, 31–40.
- Brainard, M. S. & Doupe, A. J. (2002). What songbirds teach us about learning. *Nature* 417, 351–358.
- Burnett, T. A., Freedland, M. B., Larson, C. R. & Hain, T. C. (1998). Voice F0 responses to manipulations in pitch feedback. *J. Acoust. Soc. Am.* 103, 3153–3161.
- Crapse, T. B. & Sommer, M. A. (2008). Corollary discharge across the animal kingdom. *Nature Reviews Neuroscience* 9, 587–600.
- Curio, G., Neuloh, G., Numminen, J., Jousmäki, V. & Hari, R. (2000). Speaking modifies voice-evoked activity in the human auditory cortex. *Human Brain Mapping* 9, 183–191.
- Doupe, A. J. & Kuhl, P. K. (1999). Birdsong and human speech: common themes and mechanisms. *Annual Review of Neuroscience* 22, 567–631.
- Eliades, S. J. & Wang, X. (2003). Sensory-motor interaction in the primate auditory cortex during self-initiated vocalizations. *J. Neurophysiol.* 89, 2194–2207.
- Eliades, S. J. & Wang, X. (2008). Neural substrates of vocalization feedback monitoring in primate auditory cortex. *Nature* 453, 1102–1106.
- Fant, G. (1960). *Acoustic Theory of Speech Production.* Mouton.
- Fee, M. S. & Goldberg, J. H. (2011). A hypothesis for basal ganglia-dependent reinforcement learning in the songbird. *Neuroscience* 198, 152–170.
- Gadagkar, V. et al. (2016). Dopamine neurons encode performance error in singing birds. *Science* 354, 1278–1282.
- Goldstein, M. H. & Schwade, J. A. (2008). Social feedback to infants' babbling facilitates rapid phonological learning. *Psychological Science* 19, 515–523.
- Golinkoff, R. M., Hirsh-Pasek, K., Cauley, K. M. & Gordon, L. (1987). The eyes have it: lexical and syntactic comprehension in a new paradigm. *Journal of Child Language* 14, 23–45.
- Hickok, G., Houde, J. & Rong, F. (2011). Sensorimotor integration in speech processing: computational basis and neural organization. *Neuron* 69, 407–422.
- Houde, J. F. & Jordan, M. I. (1998). Sensorimotor adaptation in speech production. *Science* 279, 1213–1216.
- Houde, J. F., Nagarajan, S. S., Sekihara, K. & Merzenich, M. M. (2002). Modulation of the auditory cortex during speech: an MEG study. *J. Cogn. Neurosci.* 14, 1125–1138.
- Klatt, D. H. (1980). Software for a cascade/parallel formant synthesizer. *J. Acoust. Soc. Am.* 67, 971–995.
- Konishi, M. (1965). The role of auditory feedback in the control of vocalization in the white-crowned sparrow. *Zeitschrift für Tierpsychologie* 22, 770–783.
- Kuhl, P. K. (2004). Early language acquisition: cracking the speech code. *Nature Reviews Neuroscience* 5, 831–843.
- Leonardo, A. & Konishi, M. (1999). Decrystallization of adult birdsong by perturbation of auditory feedback. *Nature* 399, 466–470.
- Marler, P. (1970). A comparative approach to vocal learning: song development in white-crowned sparrows. *J. Comp. Physiol. Psychol.* 71, 1–25.
- Oller, D. K. (2000). *The Emergence of the Speech Capacity.* Lawrence Erlbaum.
- Ölveczky, B. P., Andalman, A. S. & Fee, M. S. (2005). Vocal experimentation in the juvenile songbird requires a basal ganglia circuit. *PLoS Biology* 3, e153.
- Peterson, G. E. & Barney, H. L. (1952). Control methods used in a study of the vowels. *J. Acoust. Soc. Am.* 24, 175–184.
- Poulet, J. F. A. & Hedwig, B. (2006). The cellular basis of a corollary discharge. *Science* 311, 518–522.
- Prather, J. F., Peters, S., Nowicki, S. & Mooney, R. (2008). Precise auditory–vocal mirroring in neurons for learned vocal communication. *Nature* 451, 305–310.
- Pulvermüller, F. (1999). Words in the brain's language. *Behavioral and Brain Sciences* 22, 253–279.
- Schneider, D. M., Nelson, A. & Mooney, R. (2014). A synaptic and circuit basis for corollary discharge in the auditory cortex. *Nature* 513, 189–194.
- Schneider, D. M., Sundararajan, J. & Mooney, R. (2018). A cortical filter that learns to suppress the acoustic consequences of movement. *Nature* 561, 391–395.
- Smith, L. & Yu, C. (2008). Infants rapidly learn word-referent mappings via cross-situational statistics. *Cognition* 106, 1558–1568.
- Tourville, J. A. & Guenther, F. H. (2011). The DIVA model: a neural theory of speech acquisition and production. *Language and Cognitive Processes* 26, 952–981.
- Tumer, E. C. & Brainard, M. S. (2007). Performance variability enables adaptive plasticity of 'crystallized' adult birdsong. *Nature* 450, 1240–1244.
- Warlaumont, A. S. & Finnegan, M. K. (2016). Learning to produce syllabic speech sounds via reward-modulated neural plasticity. *PLoS ONE* 11, e0145096.
