# Long-term memory, the biological way

*Roadmap Phase E. A literature review plus an implementable design for the spiking engine. Written 2026-12-15 for the `e-ltm` session, which is building the first version. Docs only: nothing here has been run yet.*

**Short answer.** Build long-term memory (LTM) as **complementary learning systems in spiking form**, in four layers that can be landed and tested one at a time:

0. **Stability first.** The current online rule drifts weights upward. That is a known property of additive STDP in recurrent networks under a positive-mean third factor, and every later layer amplifies it. Fix it with:
   - a **mean-zero third factor** (reward-prediction error, not raw reward);
   - **soft weight bounds**;
   - a slight **LTD bias**;
   - fast **per-neuron heterosynaptic normalization**;
   - **inhibitory STDP** for rate homeostasis.
1. **Assemblies.** Show that repeated experience forms stable recurrent assemblies under that rule (Litwin-Kumar & Doiron 2014; Zenke et al. 2015).
2. **A hippocampal index** (Teyler & DiScenna 1986). A small, sparse, fast-plastic population binds whatever the cortical modules are doing into one pattern in one shot, and can reinstate it from a partial cue. New memories are held in **early weights with synaptic tags** (Frey & Morris 1997); only tagged synapses that meet a "capture" signal become late, persistent weights.
3. **Sleep replay** (sharp-wave-ripple analogue). Brief excitability pulses make the index complete stored patterns, which reinstate cortex. A consolidation third factor lets **slow cortical synapses** learn from these interleaved replays (McClelland, McNaughton & O'Reilly 1995), while homeostatic downscaling renormalises (Tononi & Cirelli 2014).

Engine changes needed, smallest first (§4):

- weight-dependent (soft-bound) updates;
- per-neuron normalization kernel;
- multiple neuromodulator channels selected per postsynaptic neuron;
- an `early` weight buffer with tag/capture;
- inhibitory STDP;
- a sleep mode;
- snapshot v5.

---

## 1. The biology, and what each idea demands of the engine

### 1.1 Hippocampal indexing theory (Teyler & DiScenna 1986; Teyler & Rudy 2007)

**Claim.** The hippocampus does not store the content of an episode. Content lives in the neocortical areas that processed it (what the scene looked like, where, who). The hippocampus stores an **index**: a sparse pattern of its own cells, linked by fast-learned synapses to the cortical patterns that were co-active. Retrieval is an index cue reactivating the whole distributed cortical pattern. Teyler & Rudy (2007) updated the theory: the index supports pattern completion (CA3) and pattern separation (dentate gyrus), and memories can later become independent of the index.

**For Caine.**

- The "content" is already distributed across the engine's modules: retina and detectors, the spatial map (`spatial.rs`), the gaze and motor state, the drives to come.
- The index is a **new population**, roughly 1–3k RS neurons. Three properties matter:
  - **Sparse:** 2–5% active, enforced by a strong FS pool (k-winners-take-all).
  - **Random feed-forward input from many modules:** pattern separation, so similar episodes get different indices.
  - **Fast-plastic recurrent and back-projections:** CA3-like pattern completion, and the index → cortex links.
- Only the **index's** synapses need one-shot learning rates. Cortex keeps slow rates. This is exactly what the per-synapse learning-rate mask already provides.

### 1.2 Complementary learning systems (McClelland, McNaughton & O'Reilly 1995; Kumaran, Hassabis & McClelland 2016)

**Claim.** One network cannot both learn fast and generalise well. Fast learning of new items in a distributed network overwrites old ones (**catastrophic interference**). So the brain has two systems:

- a **fast** hippocampal one, with sparse, pattern-separated codes, so that one-shot storage interferes little;
- a **slow** neocortical one, which extracts structure.

Cortex learns new material only through **interleaved** replay of new and old memories, driven by the hippocampus during rest and sleep. Kumaran et al. (2016) extend this: replay can be **prioritised** (reward, novelty), and schema-consistent memories consolidate fast.

**For Caine.**

- Two learning-rate classes, roughly **×30–100 apart** (mask gain on index synapses vs. cortical synapses).
- A **replay mode** in which only cortex learns.
- A scheduler that interleaves old and new episodes. This falls out of random completion from noise if the index holds many patterns.
- The test signature of CLS: learning B after A **without** replay destroys A in cortex; **with** interleaved replay both survive (§5, E5).

### 1.3 Sharp-wave ripples, replay and systems consolidation

**Findings.**

- During quiet waking and slow-wave sleep, CA3 emits **sharp-wave ripples** (SWRs): 50–150 ms population bursts with a ~150–250 Hz ripple in CA1. During them, place-cell sequences from recent experience are **replayed**, compressed in time (Wilson & McNaughton 1994), in forward and reverse order (Diba & Buzsáki 2007), coordinated with cortex (Ji & Wilson 2007). Buzsáki (2015) reviews SWRs as the substrate of both consolidation and planning.
- **Causal evidence:** selectively suppressing ripples during post-training sleep impairs spatial memory (Girardeau et al. 2009).
- Models show replay not only *transfers* memories into cortex but **maintains** them as cortex keeps changing (Káli & Dayan 2004).
- Spiking thalamocortical models show that sleep-like spontaneous reactivation, under STDP, **protects old memories from catastrophic forgetting** (Wei, Krishnan & Bazhenov 2016; González et al. 2020).
- Recent spiking/rate models of engram consolidation show the cortical engram becoming more selective over time (Tomé et al. 2024), and three-stage models chain fast → intermediate → slow stores with autonomous reinstatement (Fiebig & Lansner 2014).

**For Caine.**

- A **sleep mode**:
  - senses clamped off and motor output disconnected;
  - background noise σ raised;
  - **ripple events**: a 60–100 ms excitability pulse (bias, or disinhibition of the index FS pool) at 0.5–2 Hz.
- During a ripple, CA3-like recurrence completes whichever stored index is closest to the noise. Back-projections then reinstate its cortical pattern, and cortical synapses learn under the consolidation third factor.
- **Priority** can bias which pattern wins: a slowly decaying per-index-neuron salience trace (reward or novelty at encoding) adds a small bias.
- **Ripple suppression** (cancel the pulses but keep the sleep) is the control (E4).

### 1.4 Synaptic tagging and capture (Frey & Morris 1997; Redondo & Morris 2011; Clopath et al. 2008)

**Claim.** LTP has an early, transient phase (about 1–3 h) and a late, persistent one that needs plasticity-related proteins (PRPs). Weak stimulation sets a local **tag** at a synapse but produces only early LTP. Strong stimulation (or a novel or rewarding event) anywhere on the neuron, within a time window around the weak event, triggers PRP synthesis that **tagged** synapses **capture**, converting them to late LTP. Behavioural tagging is the same thing at the level of behaviour: a weak memory is kept if something important happens nearby in time. Clopath et al. (2008) built a spiking tag-trigger-consolidation model: a synaptic variable that can be in early (bistable-tagged) or late states, with consolidation triggered by a dopamine-like global signal.

**For Caine.**

- The engine's **eligibility trace is already a tag candidate**: Izhikevich (2007) showed that eligibility plus a delayed dopamine signal solves the distal-reward problem, and Frémaux & Gerstner (2016) and Gerstner et al. (2018) frame tags as long eligibility traces.
- What is missing is the **two-timescale weight**. Each plastic synapse needs:
  - an `early` component that decays (τ_early, minutes of simulated time);
  - a stable `late` remainder.
- A **capture signal** (strong novelty, reward or the sleep-consolidation factor) stops the early part of *tagged* synapses from decaying.
- This gives the two properties we want:
  - most of a day's coincidences fade on their own, which **also counters upward drift**;
  - what mattered stays.

### 1.5 STDP-based assembly formation in spiking networks

**Findings.**

- **Litwin-Kumar & Doiron (2014)** formed and maintained neuronal assemblies in a spiking E/I network by combining voltage-based STDP, **normalization** of each neuron's total excitatory input, and **inhibitory STDP** (Vogels et al. 2011). Assemblies formed from repeated stimulation, and **spontaneous activity reactivated and maintained them** instead of erasing them.
- **Zenke, Agnes & Gerstner (2015)** orchestrated several plasticity mechanisms (triplet STDP, heterosynaptic plasticity, transmitter-induced plasticity, inhibitory plasticity) to form and recall memories stably in a spiking network. They first showed (Zenke, Hennequin & Gerstner 2013) that Hebbian runaway needs a homeostatic control acting on a **fast** timescale (seconds to minutes). Slow synaptic scaling (hours to days; Turrigiano et al. 1998) alone cannot stabilise it.
- **Weight-dependence:**
  - Additive STDP with hard bounds is competitive and pushes weights to the bounds (bimodal), and is only stable if LTD slightly dominates (Song, Miller & Abbott 2000).
  - Soft-bound (multiplicative) STDP gives a stable unimodal distribution (van Rossum, Bi & Turrigiano 2000).
- **Memory lifetime:** in synapses with bounded efficacy, memories are overwritten. Multi-timescale synaptic cascades extend memory lifetime from a constant to growing with the number of synapses (Fusi, Drew & Abbott 2005; Benna & Fusi 2016). This is the theoretical basis for the early/late split.

**For Caine.**

- Assemblies are what an "object", a "place" or "the player" will be in cortex.
- The engine must reproduce the Litwin-Kumar & Doiron result **with Izhikevich neurons and our rule** before anything is built on it (E1).

### 1.6 Why the current online rule drifts upward

The rule in `brain.wgsl`:

- The eligibility trace gains `a_plus·pre_trace` on a post spike and loses `a_minus·post_trace` on a pre spike.
- The weight then moves by `lr·reward·gain·e`, hard-clamped to [0, w_max].
- The current values are a_plus = a_minus = 1 and τ_pre = τ_post = 20 ms.

The drift comes from four sources:

1. **Causality bias.** In a recurrent or feed-forward network a presynaptic spike *raises* the chance of a postsynaptic spike a few ms later. Pre-before-post pairs are over-represented, so the expected eligibility is **positive** even with a balanced window. Stronger weights produce more causal pairs, which is positive feedback (Hebbian runaway; Zenke et al. 2013).
2. **Positive-mean third factor.** If the dopamine averages > 0 (a tutor that mostly rewards), the product `reward·e` inherits the positive bias. R-STDP is only an unbiased learner when the modulator is **centred**: reward minus expected reward (Frémaux, Sprekeler & Gerstner 2010; Frémaux & Gerstner 2016).
3. **Hard bound with additive steps.** Weights pile up at w_max (Song et al. 2000) and never come back. Snapshots make this permanent.
4. **No homeostasis.** Nothing pulls rates or total input back to a set point.

**Fixes, cheapest first.** Each is a small kernel change, and all five are compatible.

| # | Fix | What it does | Biological basis |
|---|---|---|---|
| S1 | third factor = RPE (R − ⟨R⟩, running mean τ ≈ 10–60 s), or TD error if the critic provides it | removes the reward bias | dopamine as prediction error (Frémaux & Gerstner 2016) |
| S2 | soft bounds: LTP ∝ (w_max − w), LTD ∝ w | unimodal, stable weights; no pile-up | van Rossum et al. 2000 |
| S3 | LTD bias: a_minus·τ_post ≈ 1.05–1.2 × a_plus·τ_pre | cancels the causality bias on average | Song et al. 2000 |
| S4 | per-neuron heterosynaptic normalization: every T_norm (≈1 s), scale each post neuron's *plastic excitatory* inputs so their sum returns to a target (or drifts back with τ ≈ 10 s) | conserves total input; LTP at one synapse is paid for by the others | Litwin-Kumar & Doiron 2014; Zenke et al. 2015 |
| S5 | inhibitory STDP on I→E (Vogels rule) | holds each E neuron near a target rate ρ₀; makes assemblies selective | Vogels et al. 2011 |
| S6 | sleep downscaling: multiplicative shrink of non-captured weights during sleep | renormalises after a day of net potentiation | Tononi & Cirelli 2014 |

Recommendation: **S1 + S2 + S4 are mandatory**, S3 is free, and S5 is needed once assemblies are in recurrent E/I circuits. S6 comes with the sleep mode.

---

## 2. Mapping to the engine's constraints

| Constraint | Consequence for LTM |
|---|---|
| Izhikevich neurons, dt = 1 ms | Index cells: RS. Sparse firing comes from high-threshold bias plus a strong FS pool, not from a special neuron type. Ripple pulses must use moderate currents (|I| < ~50; see the floor clamp in `REMAPPING.md` §3.2). |
| Three-factor STDP, global `reward` | **One global third factor is not enough.** Encoding (index learns, cortex nearly frozen), replay (cortex learns, index frozen or slowly decaying) and reward learning (motor/critic) need **independent** modulators. Proposal: `modulator[4]` in Params plus a per-**post**-neuron `mod_class` (u32, n entries, cheap), selecting which modulator gates that neuron's incoming synapses. |
| Per-synapse learning-rate mask | Already the right tool for the fast/slow split: index synapses gain ≈ 30–100, cortex ≈ 0.3–1, everything else 0. Keep it static; the *phase* gating goes through `mod_class`. |
| Synapses stored per post neuron (CSR: `offsets`, `pre_index`) | Normalization (S4) is one thread per post neuron summing its plastic inputs, with no atomics. Good. |
| Snapshots | LTM makes the save file the most valuable artefact in the project. It needs v5 fields (`early`, optional `tag`, `mod_class`, the modulator state, the sim-time stamp), and the save must become **atomic** (write `.tmp`, rename, keep `.bak`). See the sibling note `review-last-3-commits.md` item 4: today a kill during autosave can truncate the file and make `load` panic. |
| Online learning, always on | The early/late split gives every day's learning a default expiry, and capture decides what stays. Sleep is when the cortex catches up. |

---

## 3. Ranked designs

### 3.1 (Recommended) Spiking CLS: hippocampal index + tag-and-capture + sleep replay + homeostasis

**Populations (sizes are starting points):**

```text
 cortex (existing modules: retina/detectors, spatial map, object/feature cells, drives, motor)
   │  fixed random, FAST            ▲  fast-plastic back-projection (index → cortex), FAST
   ▼                                │
 DG-like separator (2000 RS, ~2% active) ──► CA3-like index (1500 RS, ~3% active, recurrent fast-plastic)
   (k-WTA via FS pool, fixed weights)            │ k-WTA via FS pool; ripple pulses act here in sleep
                                                 └──► novelty cell(s): mismatch between cue and completion
 cortex ↔ cortex: slow-plastic recurrent (assemblies), learns from replay in sleep
```

**Learning classes (`mod_class` of the postsynaptic neuron):**

| Class | Synapses | Gain (mask) | Awake modulator | Sleep modulator |
|---|---|---|---|---|
| ENC | index recurrent; index → cortex back-projection | 30–100 | novelty/ACh (+1 for ~1 s after a novel event, else small) | 0 (frozen) or slightly negative (index decay) |
| CTX | cortex ↔ cortex, cortex → readouts used by behaviour | 0.3–1 | small (habits), mean-zero | consolidation factor (+c during ripples, 0 between) |
| RL | motor / critic projections (the existing tutor and dopamine learning) | as now | RPE (mean-zero, S1) | 0 |

**Encoding (awake).**

- Cortex activity drives the separator, which drives a fresh sparse index.
- Under ENC modulation, index ↔ index and index → cortex synapses potentiate in one exposure (1–2 s), into **early** weights, with eligibility as the tag.
- A strong event (big RPE, big novelty) emits a **capture** pulse: tagged early weights within the window (τ_capture ≈ the early decay) stop decaying.
- Untagged or uncaptured early weights fade (τ_early ≈ 5–20 min of simulated time).

**Retrieval (awake).**

- A partial cue (the object alone) re-activates the separator → index, and CA3-like recurrence completes it.
- The back-projections reinstate the rest: where it was, what happened.
- The **novelty cell** compares the cue-driven cortical pattern with the index-completed one. High mismatch or no completion means novel, which drives ENC modulation, curiosity and longer looking.

**Sleep (consolidation).**

- Senses and motor are gated off, noise rises, and ripples (an 80 ms excitability pulse to the index at ~1 Hz) complete random or prioritised stored indices.
- Cortex is reinstated, and CTX synapses learn under the consolidation factor during ripples.
- Many indices are replayed in random order, which **interleaves** old and new memories (CLS).
- After each sleep, apply downscaling (S6) to non-captured weights, and optionally decay index weights (systems consolidation: cortex no longer needs the index for well-consolidated items).

**Homeostasis.** S1–S5 are always on, and S6 runs in sleep.

**What it delivers for Phase E:**

- place memory (object ↔ map cell bound in the index);
- familiarity (completion succeeds → low novelty);
- recognising the player (a player-feature assembly in cortex, linked through many indices);
- persistence across save and reload.

**Failure modes:**

- **Index interference.** Too dense a code means completions blend episodes. Keep it ≤ 3% active and use a strong separator.
- **Replay locks onto one attractor.** One index dominates every ripple. Use adaptation in index cells, STD on index recurrence (useful here!), or a refractory salience decay.
- **Cortex learns the noise** between ripples. The consolidation factor must be 0 outside ripple windows.
- **Back-projection too strong:** retrieval hallucinates (reinstatement while awake overrides the senses). Gate the back-projections with a "retrieval" state or keep them weaker than the senses.
- **Upward drift reappears** under the high index gain. That is why the normalization (S4) covers the index too.

### 3.2 Synaptic consolidation only (tag-and-capture + cascade synapses, no index)

Keep memories where they are learned (in the existing modules and future cortex assemblies), and make each plastic synapse a **2–3-variable cascade** (Benna & Fusi 2016):

- visible weight u₁ (fast), coupled to u₂ (τ ≈ minutes), coupled to u₃ (τ ≈ hours);
- with capture (Clopath et al. 2008) deciding what passes from u₁ to u₂.

**Pros:**
- No new architecture.
- Lifetime grows with synapse count.
- Directly addresses the drift: the hidden variables low-pass the visible one.

**Cons:**
- No one-shot episodes and no pattern completion across modules.
- Recognition is limited to what each module can learn locally.

**Verdict.** This is the right **synapse model inside** design 3.1, so build it as the `early`/`late` split there, but it is not a memory *system* by itself.

### 3.3 Assembly-only (Litwin-Kumar & Doiron / Zenke 2015)

One recurrent E/I spiking "cortex" with STDP, iSTDP and normalization. Repeated exposure forms assemblies, and spontaneous activity reactivates and maintains them. There is no separate index or sleep mode.

**Pros:**
- The simplest biologically grounded LTM.
- It is milestone 1 of design 3.1 anyway.

**Cons:**
- It needs many repetitions (no one-shot learning).
- New assemblies erode old ones without interleaving (the CLS problem).
- Nothing like episodic recall.

**Verdict.** Build and test it first, as the cortex of design 3.1.

### 3.4 Build order for `e-ltm`

1. **S1–S4 in the shader**, plus the drift test (E0). Lands alone and helps the current mind immediately.
2. **Assembly experiment (E1)** with iSTDP (S5): the cortex substrate.
3. **`early` buffer, tag and capture**, with snapshot v5 (atomic save) (E3, E6).
4. **Index population, ENC modulator and novelty cell** (E2, E7).
5. **Sleep mode with ripples and consolidation factor** (E4, E5).

---

## 4. Engine changes, concretely

All in `brain.wgsl` / `brain.rs` / `snapshot.rs`. Buffer sizes: S = synapses, N = neurons.

1. **Soft bounds (S2).** In `plasticity`, replace the additive update:

   ```wgsl
   let dw = rstep_k * gain * e;              // rstep_k = lr * modulator[mod_class[i]]
   let w  = weight[s];
   let soft = select(w / P.w_max, (P.w_max - w) / P.w_max, dw > 0.0);
   weight[s] = clamp(w + dw * soft, 0.0, P.w_max);
   ```

   This is a one-line semantic change. Put it behind a `soft_bound: u32` param so old behaviour stays reproducible.

2. **Modulator channels.** Turn `reward: f32` into `modulator: vec4<f32>` (keep `reward` as `modulator[0]` for compatibility) and add `mod_class: array<u32>` (N). Then `rstep = P.lr * P.modulator[mod_class[i]]`. `set_reward` becomes `set_modulator(k, v)`.

3. **Normalization kernel (S4).** This is a new compute pass, `normalize`, with one thread per post neuron i, run every `T_norm` ms (host-scheduled):
   - sum the plastic excitatory inputs over `offsets[i]..offsets[i+1]` where `plastic_mask[s] > 0` and the presynaptic cell is excitatory;
   - compute `f = mix(1.0, target[i] / sum, k_norm)` (k_norm ≈ 0.1 per call gives a soft τ);
   - scale those weights by f.

   Store `target[i]` (N) at its value after wiring, or after E1 training. Snapshot it.

4. **Early weights and capture.** Add `early: array<f32>` (S). The effective weight stays in `weight` (so `gather` is unchanged), and each plastic update adds `dw` to both `weight` and `early`. Every step (or every 10 ms, to save bandwidth):

   ```wgsl
   let tagged = abs(elig[s]) > P.tag_theta;               // or a separate slow tag trace
   let keep   = P.capture > 0.0 && tagged;
   let dec    = select(early[s] * P.dt_early_frac, 0.0, keep);   // dt/τ_early
   early[s]  -= dec;  weight[s] -= dec;                    // the early part fades from the weight
   if (keep) { early[s] *= (1.0 - P.capture_rate); }       // captured: becomes late (stays in weight)
   ```

   The eligibility τ is 200 ms, too short for behavioural tagging (minutes). Either add a **slow tag trace** `tag[s]` (τ ≈ 1–10 min, incremented by |Δw_early|) or use `abs(early[s])` itself as the tag (simplest: a large recent early change counts as tagged). Start with `abs(early[s]) > tag_theta`.

5. **Inhibitory STDP (S5).** Allow I→E synapses whose mask is > 0 to learn with Vogels' rule, using the existing traces:
   - on a pre (I) spike: `w += η·(post_trace − α)`;
   - on a post (E) spike: `w += η·pre_trace`;
   - α = 2·ρ₀·τ, with ρ₀ ≈ 5 Hz.

   Note that it is unmodulated (no third factor), and it needs its own branch, because `type_id & 1` currently skips inhibitory presynaptic cells.

6. **Sleep mode** (host side, `mind.rs`):
   - set `mod`, clamp sensory input and gaze writes, raise noise σ (×1.5);
   - schedule ripples (add bias to the index region for 80 ms at ~1 Hz, jittered);
   - set `modulator[CTX] = c` only during ripples;
   - run S6 downscaling on non-captured weights at the end.

7. **Snapshot v5.** Add `early`, `tag` (if used), `mod_class`, `norm_target`, the modulator running means (for RPE) and `sim_ms` (as u64, see the review note on f32 time). Write atomically: `.tmp`, rename, `.bak`.

**Memory cost.** For 10 M synapses: `early` +40 MB, `tag` +40 MB. That is acceptable on the 16 GB card.

---

## 5. Experiments that would prove it

Each is an engine mode with a pass bar across ≥ 5 seeds and a control (roadmap rule 3).

| ID | Question | Protocol | Pass bar | Control / lesion |
|---|---|---|---|---|
| **E0** | Is online learning stable? | Run the Mind (or a recurrent test net) for 2 h sim with the tutor; log mean plastic weight, fraction at w_max, mean rate per region | Mean weight and rates within ±10% of the 10-min value; < 5% of weights at w_max | Same with S1–S4 off: drift reproduced (weights → w_max) |
| **E1** | Do assemblies form and persist? (Litwin-Kumar & Doiron) | 1000 E + 250 I; stimulate 5 groups of 80 E cells in random order, 1 s each, 20 times; then 1 h of spontaneous activity | Within-group / between-group mean weight ≥ 3 after training, still ≥ 2.5 after 1 h; spontaneous co-activation of groups | No iSTDP or no normalization: assemblies merge or one takes over |
| **E2** | One-shot episodic binding and completion | Show object X at map cell L once (1 s), with novelty; 5 min later cue X alone | Index reinstates L in the spatial map within 200 ms in ≥ 80% of trials; gaze goes there | Index lesion: chance. Same protocol without the novelty modulator: not stored |
| **E3** | Behavioural tagging (Frey & Morris analogue) | Weak episode (no capture) followed 0–30 min later by a strong novel event | Weak episode recalled at +1 h when the strong event came within the window, not when it came outside it | Strong event before vs. after vs. none; window shape measured |
| **E4** | Does sleep replay consolidate into cortex? | Encode 10 episodes; sleep 20 min sim with ripples; then lesion the index | Cortex-only recall ≥ 60% (vs ≤ chance without sleep) | **Ripple suppression** (sleep without pulses: Girardeau 2009 analogue) gives no consolidation |
| **E5** | Does interleaving prevent catastrophic interference? (CLS) | Learn set A (sleep), then set B; condition 1: B-only cortical training; condition 2: sleep replay of A + B | Condition 2 keeps A ≥ 80% of its pre-B recall; condition 1 drops A below 40% | That is the CLS signature (González et al. 2020) |
| **E6** | Does memory survive save and reload? | Encode and sleep, snapshot, kill (−Force), restart from the snapshot | Recall identical to before the kill; a kill during the save leaves the last good file | v4 non-atomic save: truncated-file failure reproduced |
| **E7** | Familiarity and novelty in behaviour | In Unity, present a familiar and a novel prop | Novel prop: higher novelty cell rate and ≥ 1.5× looking time; habituation curve over exposures | Index lesion: no difference |

Recognising the player (Phase E) is E2/E7 with the player's visual features as the cue, once vision gives features beyond "bright blob".

---

## References
**How these were verified.** Publisher and PubMed pages refuse automated access, so every entry was checked through the Crossref API on 2026-12-15:

- For each entry, a bibliographic query of the form `https://api.crossref.org/works?query.bibliographic=<title + authors>&rows=1` was run and returned the title, authors, venue, year and the DOI given below.
- Entries marked † were also opened directly at `https://api.crossref.org/works/<DOI>`.
- Links are given as doi.org links for convenience. The abstracts were not re-read, so the summaries in §1 are mine.

**Indexing and complementary learning systems**
- Teyler TJ, DiScenna P (1986). The hippocampal memory indexing theory. *Behav Neurosci* 100:147–154. <https://doi.org/10.1037/0735-7044.100.2.147>
- Teyler TJ, Rudy JW (2007). The hippocampal indexing theory and episodic memory: updating the index. *Hippocampus* 17:1158–1169. <https://doi.org/10.1002/hipo.20350>
- McClelland JL, McNaughton BL, O'Reilly RC (1995). Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory. *Psychol Rev* 102:419–457. † <https://doi.org/10.1037/0033-295X.102.3.419>
- Kumaran D, Hassabis D, McClelland JL (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends Cogn Sci* 20:512–534. <https://doi.org/10.1016/j.tics.2016.05.004>

**Sharp-wave ripples, replay, systems consolidation**
- Wilson MA, McNaughton BL (1994). Reactivation of hippocampal ensemble memories during sleep. *Science* 265:676–679. <https://doi.org/10.1126/science.8036517>
- Ji D, Wilson MA (2007). Coordinated memory replay in the visual cortex and hippocampus during sleep. *Nat Neurosci* 10:100–107. <https://doi.org/10.1038/nn1825>
- Diba K, Buzsáki G (2007). Forward and reverse hippocampal place-cell sequences during ripples. *Nat Neurosci* 10:1241–1242. <https://doi.org/10.1038/nn1961>
- Girardeau G, Benchenane K, Wiener SI, Buzsáki G, Zugaro MB (2009). Selective suppression of hippocampal ripples impairs spatial memory. *Nat Neurosci* 12:1222–1223. <https://doi.org/10.1038/nn.2384>
- Buzsáki G (2015). Hippocampal sharp wave-ripple: a cognitive biomarker for episodic memory and planning. *Hippocampus* 25:1073–1188. † <https://doi.org/10.1002/hipo.22488>
- Káli S, Dayan P (2004). Off-line replay maintains declarative memories in a model of hippocampal-neocortical interactions. *Nat Neurosci* 7:286–294. <https://doi.org/10.1038/nn1202>
- Wei Y, Krishnan GP, Bazhenov M (2016). Synaptic mechanisms of memory consolidation during sleep slow oscillations. *J Neurosci* 36:4231–4247. <https://doi.org/10.1523/JNEUROSCI.3648-15.2016>
- González OC, Sokolov Y, Krishnan GP, Delanois JE, Bazhenov M (2020). Can sleep protect memories from catastrophic forgetting? *eLife* 9:e51005. † <https://doi.org/10.7554/eLife.51005>
- Fiebig F, Lansner A (2014). Memory consolidation from seconds to weeks: a three-stage neural network model with autonomous reinstatement dynamics. *Front Comput Neurosci* 8:64. <https://doi.org/10.3389/fncom.2014.00064>
- Tomé DF, Zhang Y, Aida T, Mosto O, et al. (2024). Dynamic and selective engrams emerge with memory consolidation. *Nat Neurosci* 27. † <https://doi.org/10.1038/s41593-023-01551-w>
- Tononi G, Cirelli C (2014). Sleep and the price of plasticity: from synaptic and cellular homeostasis to memory consolidation and integration. *Neuron* 81:12–34. <https://doi.org/10.1016/j.neuron.2013.12.025>

**Synaptic tagging and capture; multi-timescale synapses**
- Frey U, Morris RGM (1997). Synaptic tagging and long-term potentiation. *Nature* 385:533–536. <https://doi.org/10.1038/385533a0>
- Redondo RL, Morris RGM (2011). Making memories last: the synaptic tagging and capture hypothesis. *Nat Rev Neurosci* 12:17–30. Crossref lists the 2010 online date. <https://doi.org/10.1038/nrn2963>
- Rogerson T, Cai DJ, Frank A, Sano Y, et al. (2014). Synaptic tagging during memory allocation. *Nat Rev Neurosci* 15:157–169. <https://doi.org/10.1038/nrn3667>
- Clopath C, Ziegler L, Vasilaki E, Büsing L, Gerstner W (2008). Tag-trigger-consolidation: a model of early and late long-term-potentiation and depression. *PLoS Comput Biol* 4:e1000248. <https://doi.org/10.1371/journal.pcbi.1000248>
- Fusi S, Drew PJ, Abbott LF (2005). Cascade models of synaptically stored memories. *Neuron* 45:599–611. <https://doi.org/10.1016/j.neuron.2005.02.001>
- Benna MK, Fusi S (2016). Computational principles of synaptic memory consolidation. *Nat Neurosci* 19:1697–1706. <https://doi.org/10.1038/nn.4401>

**Three-factor learning**
- Izhikevich EM (2007). Solving the distal reward problem through linkage of STDP and dopamine signaling. *Cereb Cortex* 17:2443–2452. † <https://doi.org/10.1093/cercor/bhl152>
- Frémaux N, Sprekeler H, Gerstner W (2010). Functional requirements for reward-modulated spike-timing-dependent plasticity. *J Neurosci* 30:13326–13337. <https://doi.org/10.1523/JNEUROSCI.6249-09.2010>
- Frémaux N, Gerstner W (2016). Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning rules. *Front Neural Circuits* 9:85. <https://doi.org/10.3389/fncir.2015.00085>
- Gerstner W, Lehmann M, Liakoni V, Corneil D, Brea J (2018). Eligibility traces and plasticity on behavioral time scales: experimental support of neoHebbian three-factor learning rules. *Front Neural Circuits* 12:53. <https://doi.org/10.3389/fncir.2018.00053>

**Assemblies, stability, homeostasis**
- Litwin-Kumar A, Doiron B (2014). Formation and maintenance of neuronal assemblies through synaptic plasticity. *Nat Commun* 5:5319. <https://doi.org/10.1038/ncomms6319>
- Zenke F, Agnes EJ, Gerstner W (2015). Diverse synaptic plasticity mechanisms orchestrated to form and retrieve memories in spiking neural networks. *Nat Commun* 6:6922. <https://doi.org/10.1038/ncomms7922>
- Zenke F, Hennequin G, Gerstner W (2013). Synaptic plasticity in neural networks needs homeostasis with a fast rate detector. *PLoS Comput Biol* 9:e1003330. <https://doi.org/10.1371/journal.pcbi.1003330>
- Vogels TP, Sprekeler H, Zenke F, Clopath C, Gerstner W (2011). Inhibitory plasticity balances excitation and inhibition in sensory pathways and memory networks. *Science* 334:1569–1573. <https://doi.org/10.1126/science.1211095>
- Song S, Miller KD, Abbott LF (2000). Competitive Hebbian learning through spike-timing-dependent synaptic plasticity. *Nat Neurosci* 3:919–926. <https://doi.org/10.1038/78829>
- van Rossum MCW, Bi GQ, Turrigiano GG (2000). Stable Hebbian learning from spike timing-dependent plasticity. *J Neurosci* 20:8812–8821. <https://doi.org/10.1523/JNEUROSCI.20-23-08812.2000>
- Turrigiano GG, Leslie KR, Desai NS, Rutherford LC, Nelson SB (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature* 391:892–896. <https://doi.org/10.1038/36103>
