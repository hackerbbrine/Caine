# The indicator properties as experiments

*Each of the 14 indicator properties of Butlin, Long et al. (2023), mapped to a circuit in Caine's engine, what exists today, the roadmap phase that covers it, an experiment, a pass bar and a lesion control. Written 2026-12-28. Docs only: nothing here has been run, unless it is quoted from `CAINE_ENGINE_STATUS.md`.*

## How to read this

Butlin et al. derive their indicators from the leading scientific theories of consciousness:

- recurrent processing theory (RPT);
- global workspace theory (GWT);
- higher-order theories (HOT);
- attention schema theory (AST);
- predictive processing (PP);
- agency and embodiment (AE).

They adopt computational functionalism as a working hypothesis. They do not claim that any one indicator is necessary or that any set is sufficient. Their claim is that a system with more of them is more likely to be conscious.

For RPT-1 they deliberately accept *algorithmic* recurrence (repeated processing of the input with shared weights) and set aside the stricter *implementational* recurrence (physical feedback loops). Caine runs on spiking dynamics, so any recurrence it has is implementational. That meets the stricter reading too.

Three rules make this list useful rather than flattering, in the spirit of roadmap §2 ("no puppetry", "nothing counts until it is tested"):

1. **Function, not presence.** A property counts only if behaviour depends on it. Every test pairs a behavioural or readout effect with a **lesion that removes that effect while leaving the rest intact**.
2. **Across seeds.** Pass bars hold on ≥ 3 seeds (1, 7, 42 by convention), with the numbers written into the status doc, failures included.
3. **No hand-coded shortcut.** The circuit that satisfies an indicator must be built from the engine's own neurons and plasticity. A monitor that reads stimulus contrast from the host instead of the brain's own state does not count.

### Status at a glance

"Merged" means on `caine-engine-rewrite` with recorded results. "Branch" means code exists on an unmerged `claude/*` branch, untuned or unverified.

| ID | Indicator (Butlin et al. 2023) | Caine today | Phase | Grade |
|---|---|---|---|---|
| RPT-1 | Input modules using algorithmic recurrence | A5 salience: recurrent competition inside the input stage, with a measured effect and lesion | A5 ✓, A8 (proposed) | **partial** |
| RPT-2 | Organised, integrated perceptual representations | none: vision is "a bright blob"; A4 motion and A6 stereo on branches | A8 (proposed), C | **absent** |
| GWT-1 | Specialised modules operating in parallel | regions in one composed brain; memory and fixation lesions dissociate | B1 ✓, C | **partial** |
| GWT-2 | Limited-capacity workspace, bottleneck, selective attention | 1-item memory stage plus A5 selection; workspace circuit on branch | C | **seed** |
| GWT-3 | Global broadcast | none merged; broadcast check on the `c-workspace` branch, untuned | C | **absent** |
| GWT-4 | State-dependent attention, serial querying of modules | none | C (second step) | **absent** |
| HOT-1 | Generative, top-down or noisy perception | per-neuron OU noise (the letter); no top-down generation yet | A4, E, F | **letter only** |
| HOT-2 | Metacognitive monitoring of perceptual reliability | hooks on the `f-metacog` branch | F | **absent** |
| HOT-3 | Belief-formation and action selection that update on metacognition | none | F (after C) | **absent** |
| HOT-4 | Sparse and smooth coding, a quality space | Gaussian population codes in `sensory.rs`; A6 disparity tuning on branch | A, F | **partial** |
| AST-1 | Predictive model of own attention, used to control it | none | F | **absent** |
| PP-1 | Input modules using predictive coding | expectation and surprise cells on the `a4-motion` branch (0 Hz, untuned) | A4 | **absent** |
| AE-1 | Learning from feedback, pursuing competing goals | three-factor learning with the tutor (one goal); arena interior merged; drives on branch | B ✓, D | **partial** |
| AE-2 | Modelling output→input contingencies, used in perception or control | A7 corollary discharge: single remaps 97–100%, sequences fail | A7, F | **partial** |

What exists today, in one place (from `CAINE_ENGINE_STATUS.md`, 2026-12-28):

- **Working memory** (`memory.rs`, `--memtest`): an attractor that holds and is rewritten, 39/40 seeded trials.
- **Memory-guided looking** (`recall.rs`, `--recall`): PASS on seeds 1, 7, 42. From memory 76–86%; **memory lesioned 0–1%**. Fixation cells stop overshoot.
- **A5 salience** (merged): against a 0.60× distractor the map keeps the true target **78–80% vs 44–48%** for A3. **Lesioning the stage reverts it** (untrained, exactly the A3 brain).
- **Receptor-typed synapses** (merged, opt-in `receptor_mode`): slow NMDA-like current only for recurrence inside memory. AMPA/GABA_A-like fast everywhere else.
- **Continuous life and mind** (`life.rs`, `mind.rs`): one composed brain, always on, learning online in the Unity body, persisting through atomic snapshots. **`--life` results across seeds are not yet recorded.**
- **B4 arena over bridge v5** (merged): energy, pain, startle, food, hazard and last meal arrive as interoception. Props, food and hazard are not yet on Caine's eye layer.
- **A7 remapping** (WIP): writes and single remaps work. Fast move sequences fail on both engine modes. The shifter design is recorded as exhausted; the next design is the sliding bump (`REMAPPING.md` §4.2).
- **Branches, unmerged and untuned:**
  - `a4-motion`: `motion.rs`, direction, expectation and surprise cells; the first run gave 0 Hz.
  - `a6-stereo`: `stereo.rs`, disparity cells and near/far pools, `--stereo`.
  - `c-workspace`: workspace circuit and four checks (ignition, competition, broadcast, lesion).
  - `d-drives`: `drives.rs`, energy → hunger → VTA dopamine from drive reduction.
  - `e-ltm`: `ltm.rs`, ripple-gated consolidation.
  - `f-metacog`: recall-brain extension hooks only.

---

## RPT: recurrent processing

### RPT-1: Input modules using algorithmic recurrence

**What it asks.** Perception that is not one feed-forward sweep. The input representation is refined by repeated processing: lateral and feedback loops that change what the input module holds over the first ~50–200 ms (Lamme & Roelfsema 2000; Lamme 2006).

**Today.**

- `retina → detectors` is feed-forward with fast synapses. The memory attractor is recurrent, but it is downstream of perception.
- **A5 salience is the first recurrence inside the input stage**: detectors drive fast inhibitory cells that suppress the detectors of distant directions, so the detector pattern *settles* through competition. Its effect and its lesion are already measured (78–80% vs 44–48%, lesion reverts).

**Circuit to complete it (proposed milestone A8, "objects").**

- A two-level visual hierarchy: a V1-like layer (the detectors, extended to all 13×9 positions) and a coarser V2-like layer of 3×3 position pools.
- V2 → V1 **feedback** on fast receptor synapses, modulatory: weak alone, multiplying a feed-forward-driven cell.
- V1 ↔ V1 **horizontal** connections between collinear and similar-feature neighbours.

**Experiment (Lamme's figure-ground modulation).**

- Present a textured square (figure) on a differently textured background. Record V1 cells whose receptive fields lie inside the figure versus on the background, with identical local input.
- Compare the **early** (0–50 ms after onset) and **late** (60–200 ms) responses. Super, Spekreijse & Lamme (2001) found that late figure enhancement in V1 tracks whether the figure is seen.

**Pass bar.**

- Late figure/ground rate ratio ≥ 1.3, with the early ratio ≤ 1.1.
- A downstream readout locates the figure ≥ 80% (chance 1/9).
- Both hold on 3 seeds.

**Lesion control.** Cut the V2 → V1 feedback, or silence V2 after 50 ms (a "backward mask"):
- the late ratio falls to ≤ 1.05;
- the early response is unchanged (±10%);
- figure localisation drops ≥ 30 points.

**Pitfalls.** Recurrence that only adds delay does not count. The late phase must carry information that the early phase did not.

### RPT-2: Organised, integrated perceptual representations

**What it asks.** Perception organised into objects and a scene: features (where, depth, motion, brightness, size) bound into units, figure separated from ground, objects completed behind occluders.

**Today.**

- Absent. Vision treats any bright blob as the target, which is why props, food and hazard are kept off Caine's eye layer.
- A4 (motion) and A6 (stereo depth) give the features, on branches.
- **No roadmap phase owns object perception.** This is a gap: propose **A8 "objects"**, between A6 and Phase C. The arena needs it before food, hazard and ball can be told apart.

**Circuit.**

- An object layer of K ≈ 8 "object files": assemblies of RS cells, each with conjunctive inputs from position (V1/V2), depth pools (A6), direction pools (A4) and brightness and size cells.
- Grouping happens by recurrence: horizontal excitation between V1 cells that share depth or motion (Gestalt *common fate* and *common depth*), and competition between object files through an FS pool.
- Each object file is a small attractor, so an object persists briefly under occlusion.

**Experiments.**

1. **Common fate.** Two interleaved dot sets, identical in brightness and position statistics, move in different directions. Decode each dot's group membership from the object layer.
2. **Common depth.** The same, with disparity (A6) in place of motion.
3. **Amodal completion.** A bar passes behind an occluder: the object file stays continuous, so the predicted reappearance point is decodable.

**Pass bar.**

- Group membership decoded ≥ 80% (chance 50%) in experiments 1 and 2.
- The same object file holds through a 300 ms occlusion in ≥ 70% of trials.
- Behaviour: Caine tracks the centroid of one group ≥ 60% on target.

**Lesion control.** Cut the horizontal grouping connections:
- membership decoding falls to ≤ 60%, while the local features (direction, depth per position) stay decodable ≥ 90%;
- in other words, the features survive and the binding goes.

---

## GWT: the global workspace

### GWT-1: Multiple specialised systems operating in parallel

**What it asks.** Distinct modules, each specialised, all running at once.

**Today (partial).**

- The composed brain (`circuit.rs`) is a set of named regions in one GPU step, all running in parallel every millisecond: retina, detectors, salience, the memory map, gaze groups, fixation cells, and the interoceptive inputs over bridge v5.
- Specialisation is already shown by **single dissociations**:
  - the memory lesion removes memory-guided looking (0–1%) but not visible tracking;
  - the fixation lesion adds jitter (a `--life` probe);
  - the salience lesion reverts distractor resistance and leaves no-distractor memory intact (86–92%).

**Experiment.** A full **double-dissociation matrix** over the modules present (memory, salience, fixation; later motion, stereo, drives, LTM). For each pair (X, Y), lesion X and measure X's own function and Y's function.

**Pass bar.**

- For every module, its own function drops ≥ 30 points while every other module's function drops ≤ 10 points.
- The parallel part: with two modules engaged at once (e.g. a hidden target held in memory while interoception reports pain), each performs within 10 points of performing alone.

**Lesion control.** The matrix *is* the lesion control. Also replace the modules with one undifferentiated recurrent network of the same size, trained the same way: no double dissociations should appear.

### GWT-2: Limited-capacity workspace, a bottleneck, selective attention

**What it asks.** A small stage that only a little can occupy at once. Modules compete to enter it, and attention biases the competition.

**Today (seed).**
- The memory map is a 1-item stage (winner-takes-all), and A5 salience decides what reaches it.
- The workspace circuit itself is on the `c-workspace` branch, untuned.

**Circuit (Phase C).**
- **The stage:** 8–16 content assemblies of RS-mem cells, slow recurrence within each (receptor mode), sharing one global FS inhibitory pool tuned so that at most one (two at most) can be active. This follows Dehaene, Kerszberg & Changeux (1998).
- **Entry:** each module projects to its own content assembly through an entry gain.
- **Attention:** salience (A5), drives (D) and the task state (GWT-4) bias the entry gains.

**Experiments.**
1. **Capacity.** Drive k = 1–4 modules at once with equal strength, and count the active contents.
2. **Attentional blink** (Sergent & Dehaene 2004). Present T1, then T2 after a lag of 100–1000 ms, both strong enough to ignite alone.
3. **Cued selection.** A cue raises one module's entry gain, then two equal contents compete.

**Pass bar.**
- Capacity is ≤ 2 for every k.
- T2 ignites at lags of 200–400 ms in ≤ 50% of the trials in which it ignites at lags ≥ 800 ms.
- The cued content wins ≥ 80% (chance 50%).

**Lesion control.** Weaken the global pool (×0.3):
- capacity rises (≥ 3 contents);
- the blink disappears;
- the downstream readout of "what is on the stage" degrades (mixtures).

This shows the bottleneck is what makes the content single and usable.

### GWT-3: Global broadcast

**What it asks.** Whatever wins the stage becomes available to *all* modules at once.

**Today.** Not merged. The `c-workspace` branch has an ignition sweep and a broadcast check, untuned.

**Circuit (Phase C).** Workspace → module feedback projections (fast) into:
- the memory map (write);
- the gaze groups (bias);
- the LTM index (encode, Phase E);
- the drive circuits (Phase D);
- later, the voice (Phase G).

**Experiments: the ignition signature of conscious access** (Dehaene & Changeux 2011; van Vugt et al. 2018; Mashour et al. 2020).

1. **Bimodality.** Present near-threshold stimuli at a fixed intensity on every trial. Plot the distribution of peak workspace rate across trials: it should be bimodal, with trials either fully ignited or not.
2. **Broadcast.** Compare ignited and non-ignited trials *at the same stimulus intensity*: does the content reach the other modules? Measure whether it is written into the memory map, whether it guides gaze from memory after a delay, and whether it is encoded by the LTM index once Phase E exists.

**Pass bar.**
- Bimodality coefficient > 0.555 on peak workspace rate at threshold intensity (3 seeds).
- Ignited vs non-ignited at matched intensity: memory write ≥ 70% vs ≤ 15%; memory-guided gaze accuracy ≥ 30 points higher; at least three modules show the difference.

**Lesion control.** Cut the workspace → module projections while leaving the workspace intact:
- ignition still occurs and is still bimodal;
- the downstream differences vanish (≤ 5 points).

This dissociates *being on the stage* from *being broadcast*, which is exactly the GWT claim.

### GWT-4: State-dependent attention, querying modules in succession

**What it asks.** The workspace content steers attention, so modules are queried one after another to solve a multi-step task.

**Today.** Absent.

**Circuit (Phase C, second step).** A small task-set attractor (prefrontal-like; 3–4 states, slow recurrence) driven by workspace content. Each task state raises the entry gain of one module and lowers the others. The next state depends on the current content: content plus state determines the next state.

**Experiment: a conditional two-step task in the arena.**
1. A cue's colour (or depth, via A6) says which module to consult: "where was the food?" (spatial memory or the LTM index) or "is the near object food?" (stereo plus object file).
2. The answer selects the gaze action.

**Pass bar.**
- ≥ 80% correct on two-step trials (chance ≤ 25%).
- In ≥ 70% of correct trials, two distinct workspace contents ignite *in order*: cue, then answer.
- The second step's latency exceeds the first's.

**Lesion control.** Clamp the task-set attractor to one state:
- single-step trials stay within 10 points of intact;
- two-step trials that need the other module fall to chance + 10;
- the sequential ignitions disappear.

---

## HOT: higher-order theories

### HOT-1: Generative, top-down or noisy perception modules

**What it asks.** Perception that can be produced or shaped from the top, not only driven by the input. The point is that a higher-order system then has a reason to monitor it.

**Today.**
- *Noisy*: every neuron has OU background noise (σ ≈ 1), so the letter of the indicator is met. That counts for little.
- *Top-down*: planned through A4 expectation cells (branch), Phase E replay (which reinstates cortical patterns from the index), and GWT-3 feedback.

**Circuit.** Feedback from the memory map, the workspace and the LTM index into the detector layer (fast, modulatory, the same route as RPT-1). This gives *imagery*: a retinotopic pattern without a stimulus.

**Experiment.**
- **Imagery.** In darkness, trigger LTM recall of "the food was at L", or hold L in the workspace, then decode L from the detector layer alone.
- **Expectation.** A4's predicted position appears in the detector layer before the stimulus arrives.

**Pass bar.**
- L decoded from detectors during recall ≥ 50% (chance 1/12).
- Detector-layer pre-activation at the predicted position ≥ 3 SD above baseline, at least 20 ms before the stimulus arrives.

**Lesion control.** Cut the feedback into detectors: decoding falls to chance and pre-activation vanishes, while the stimulus-driven responses are unchanged.

### HOT-2: Metacognitive monitoring that tells reliable perception from noise

**What it asks.** A second-order system that reads the brain's own perceptual state and knows when it is unreliable (for the higher-order theories behind it, see Lau & Rosenthal 2011).

**Today.** Absent. The `f-metacog` branch adds hooks that let extra circuits read the recall brain's state.

**Circuit (Phase F).**
- A monitor region (about 100 RS plus an FS pool) reads *internal* variables of the memory map: the margin between the winning slot and the runner-up, total activity, and settling time. A contrast "integrator" cell would be cheating, because it reads the stimulus.
- The monitor feeds two confidence assemblies (high/low), learned with the three-factor rule from trial outcome. This follows Fleming's higher-order state space (Fleming 2020) and confidence in LIP (Kiani & Shadlen 2009).

**Experiment: the animal metacognition paradigm** (Smith, Shields & Washburn 2003; Hampton 2001; Kiani & Shadlen 2009).
- Memory-guided trials vary in difficulty: delay, distractor ratio and target contrast.
- On half the trials Caine may **opt out**: look at a fixed "sure" spot for a small certain reward, instead of gambling on the remembered location for a large reward.

**Pass bar.**
- Opt-out rate rises with difficulty (Spearman ρ ≥ 0.8 over ≥ 5 levels).
- **Accuracy on accepted trials beats forced trials at the same difficulty by ≥ 10 points.** This is the key signature that confidence tracks the trial's internal fate, not only the stimulus.
- At *matched stimulus*, confidence separates correct from error trials: type-2 AUROC ≥ 0.65.

**Lesion control.** Cut the map → monitor synapses:
- opt-out becomes independent of difficulty (|ρ| ≤ 0.2);
- the accepted-vs-forced advantage falls to ≤ 3 points;
- first-order accuracy is unchanged.

### HOT-3: Agency that updates beliefs on what metacognition says

**What it asks.** A general belief-formation and action-selection system, with a strong disposition to act on the monitor: doubt leads to checking, and confidence leads to committing.

**Today.** Absent. It needs HOT-2 and the workspace (C).

**Circuit (Phase F, after C).**
- Low confidence on the workspace stage **re-queries perception**: it raises the entry gain of vision and holds gaze ("look again"), and **down-weights the memory content** (a weak inhibitory input to the held slot).
- High confidence lets the gaze command through. This is a basal-ganglia-like gate.

**Experiment.**
- Ambiguous trials in which a re-check is possible: the target briefly reappears if Caine waits 300 ms.
- Trials in which the memory is deliberately corrupted after the cue: a brief distractor pulse injected into the map, which the monitor should notice.

**Pass bar.**
- Re-check (wait) probability ≥ 2× higher on low- than on high-confidence trials, at matched stimulus.
- Trials with a re-check end ≥ 10 points more accurate than matched trials without one.
- After a corruption, Caine commits to the corrupted location ≤ 40% of the time, vs ≥ 70% without the monitor.

**Lesion control.** Cut the monitor → gate projection: re-checking becomes independent of confidence, and corrupted memories are acted on as if true.

### HOT-4: Sparse and smooth coding, a "quality space"

**What it asks.** Representations in which similar stimuli have similar codes (smooth) and each stimulus engages few cells (sparse). The space then has a structure, a "quality space".

**Today (partial).**
- `sensory.rs` uses Gaussian population codes: smooth by construction for position and the cochlear bands.
- A6 disparity pools (branch) and A4 direction tuning (branch) add smooth feature axes.
- The memory map is sparse but categorical (winner-takes-all slots), so it is not smooth.

**Experiment (representational geometry).**
- Sweep a stimulus along a feature axis: position, disparity, motion direction, brightness. Compute population-vector distances and population sparseness (Treves–Rolls).
- Then train one response on one stimulus value and probe its **generalisation gradient** to neighbouring values.

**Pass bar.**
- Code distance vs stimulus distance gives Spearman ρ ≥ 0.8 for small to medium distances.
- Treves–Rolls sparseness ≤ 0.2: few cells per stimulus.
- A graded, monotone generalisation gradient (half-width 1–3 steps).

**Lesion control.** Shuffle the tuning (the same cells and rates, randomly permuted preferred values):
- ρ ≤ 0.2;
- generalisation becomes flat or random;
- sparseness is unchanged.

This shows that smoothness, not sparseness, carries the structure.

---

## AST-1: A predictive model of one's own attention, used to control it

**What it asks.** A simplified model of the brain's own attentional state (where attention is now and where it will go next) that is used to control attention (Graziano & Webb 2015). Wilterson & Graziano (2021) showed that an artificial agent with an attention schema controlled its attention better, and that removing the schema impaired control.

**Today.** Absent. Its ingredients exist:
- "attention" is concretely the A5 salience winner and the memory-map winner, later the workspace content;
- the gaze corollary discharge (A7) says how it will move.

**Circuit (Phase F).**
- A coarse attention-schema region: 3×3 position pools plus "engaged / not engaged" cells, deliberately *lower-dimensional* than the thing it models.
- **Inputs:** the salience and workspace winners (where attention is) and the corollary discharge and salience trends (where it is going).
- **Output:** top-down bias back into the salience stage, holding the current focus against a distractor or releasing it on a task signal.
- **Learning:** it predicts the next attention state under the three-factor rule, with the dopamine replaced by its own prediction error.

**Experiments.**
1. **Prediction.** Decode the next salience or workspace winner from the schema 50 ms before it happens.
2. **Control.** A cued location must be held through bright distractors (the A5 0.60× distractor, presented after the cue).

**Pass bar.**
- Next winner decoded ≥ 60% (chance 1/9).
- With the schema, the map keeps the cued target ≥ 15 points more often than without top-down bias, and bottom-up salience (no cue) is unchanged.

**Lesion control.** Cut schema → salience:
- control under distraction drops ≥ 15 points, back to the A5 bottom-up level;
- attention itself still works (A5 numbers intact).

A dissociation worth recording: with the schema lesioned, Caine still attends but can no longer *hold* attention on purpose.

---

## PP-1: Input modules using predictive coding

**What it asks.** Input modules where top-down predictions are compared with input, and the error signals drive inference and learning (Rao & Ballard 1999; Friston 2010; Keller & Mrsic-Flogel 2018).

**Today.** Not merged. The `a4-motion` branch has direction-selective cells, expectation cells and surprise cells, but the first run gave 0 Hz in the direction cells, so nothing is claimed.

**Circuit (A4).**
- Prediction cells integrate direction-pool activity and the gaze corollary discharge. They predict where the target will be in the next 50 ms.
- They inhibit the detector-level **error cells** at the predicted position.
- Error cells excite where input arrives unpredicted. Their rate is the surprise signal: it goes to the dopamine and novelty channels (Phase D curiosity) and drives learning of the prediction weights.

**Experiments.**
1. **Expectation suppression.** Compare a target on a regular path with the same target at an unpredicted position.
2. **Omission.** The target vanishes at an expected time and place.
3. **Tracking.** Predictive lead vs reactive lag (the A4 roadmap bar).
4. **Learning.** Error decreases over exposure to a new regular path.

**Pass bar.**
- Error-cell response to predicted input ≥ 40% lower than to unpredicted input.
- The omission response is ≥ 3 SD above baseline (a response to *nothing*).
- Tracking error is ≥ 25% lower than the reactive baseline.
- Error halves within 30 s of exposure to a new path.

**Lesion control.** Cut prediction → error cells:
- predicted and unpredicted responses become equal;
- the omission response vanishes;
- tracking falls back to reactive lag.

---

## AE: agency and embodiment

### AE-1: Learning from feedback to pursue goals, flexibly, with competing goals

**What it asks.** Not only learning from reward, but choosing between goals that compete, with the choice depending on internal state.

**Today (partial).**
- Caine learns from feedback (the three-factor rule with tutor dopamine; online in `--life` and `--mind`) and selects his own outputs (gaze).
- There is only one goal (centre the target), and the reward is the tutor's.
- The arena interior is merged: energy, pain, startle, food and hazard arrive over bridge v5.
- The `d-drives` branch turns energy into hunger and VTA dopamine from drive reduction (untuned).

**Circuit (Phase D).**
- Drive populations for hunger (energy), harm avoidance (pain) and curiosity (PP-1 surprise and learning progress; Oudeyer & Kaplan 2007).
- Each produces dopamine from drive *reduction* (Schultz, Dayan & Montague 1997: dopamine as prediction error).
- They compete for the action gate: a basal-ganglia-like winner-takes-all over goal assemblies, whose entry gains scale with drive levels.
- The tutor steps back as intrinsic dopamine takes over.

**Experiments, in the arena, free-roaming:**
1. **State-dependent preference.** Ball and food in the same view.
2. **Trade-off.** Food placed near the hazard.
3. **Learning without the tutor.** A new food location.

**Pass bar.**
- P(orient to food | hungry) − P(orient to food | sated) ≥ 30 points, for the same scene.
- The approach probability near the hazard rises monotonically with hunger.
- The new food location is learned (≥ 60% first-look accuracy after 20 meals) with **tutor dopamine off**.

**Lesion control.**
- Clamp hunger (or cut drive → gate): food preference becomes independent of energy.
- Cut drive-reduction dopamine: the new location is never learned, while existing skills stay.

### AE-2: Modelling output→input contingencies, and using the model in perception or control

**What it asks.** An internal model of how one's own outputs change one's inputs, including systematic effects, used in perception or control (Wolpert, Ghahramani & Jordan 1995; Crapse & Sommer 2008).

**Today (partial).**
- **A7 remapping is the first instance**: the corollary discharge of each gaze move shifts the remembered location. Single remaps are 97–100% right, but fast sequences fail, and the sliding-bump design is next (`REMAPPING.md`).
- The contingency is hand-wired (dest(c, m)), not learned. That meets "uses a model in perception" but not "models", so the grade is partial.

**Circuit (A7, then Phase F).**
- **Remapping:** A7 is wired in.
- **Forward model (F):** an efference copy of each gaze or body command feeds a prediction region that learns, by three-factor STDP with its own prediction error as the third factor, the expected retinal change. Its output cancels self-caused change at the PP-1 error cells.

**Experiments.**
1. **Reacquisition** (the A7 bar). Memory-guided looking after 3–6 self-made moves.
2. **Self vs world.** Identical retinal image shifts, caused either by Caine's own gaze move or by the world (the ball moved). This is the visual analogue of the mismatch signals in Keller, Bonhoeffer & Hübener (2012) and the self-tickle cancellation of Blakemore, Wolpert & Frith (1998).
3. **Adaptation.** Swap the gaze mapping (left ↔ right) for 5 minutes, then restore it.

**Pass bar.**
- Reacquisition ≥ 30 points above the no-remapping control after 3 moves.
- Error-cell (surprise) response to world-caused shifts ≥ 3× that to self-caused shifts at matched retinal change.
- Under the swap, the prediction error halves within 200 moves, and there is an after-effect (elevated error) for ≥ 20 moves after restoring.

**Lesion control.** Cut the corollary discharge (the `lesion_shift` analogue for the forward model):
- reacquisition falls to the no-remapping level;
- self- and world-caused surprise become equal;
- no adaptation and no after-effect.

---

## Order of work and one integrated test

The indicators group naturally into the remaining milestones:

| Milestone | Indicators it should move | First experiment to run |
|---|---|---|
| A4 motion & prediction | PP-1, HOT-1 (expectation), HOT-4 | expectation suppression + omission |
| A7 sliding bump | AE-2 | reacquisition after 3–6 moves |
| A8 objects (proposed) | RPT-1 (complete), RPT-2 | figure-ground late modulation; common fate |
| C workspace | GWT-2, GWT-3, then GWT-4; GWT-1 matrix | ignition bimodality + broadcast at matched intensity |
| D drives | AE-1 | hunger-dependent preference, tutor off |
| E LTM | HOT-1 (imagery via reinstatement), GWT-3 (index as a receiver) | `LONG_TERM_MEMORY.md` E2, E4 |
| F self-model | HOT-2, HOT-3, AST-1, AE-2 (learned) | opt-out paradigm; schema-controlled attention |

**One integrated test in the arena, once C, D and F exist.**

- **Setup:** a hungry Caine; a dim, near-threshold food item partly behind a crate; the ball as a salient distractor.
- **Prediction if the architecture works:**
  - on trials where the food *ignites* the workspace (GWT-3), Caine remembers it, orients to it when hungry (AE-1), and reports confidence in line with accuracy (HOT-2);
  - on non-ignited trials at the same contrast, he does none of these;
  - each lesion removes exactly its own part of that chain.
- **Why it matters:** it is the closest functional analogue Caine can give of the contrast between conscious and unconscious processing that the theories are built on.

**How to keep the scorecard honest.**
- Update the grades in `ROADMAP.md` §2.1 only from runs written into the status doc.
- Keep each grade at "partial" until both the pass bar *and* the lesion control hold on 3 seeds.
- Indicators are evidence about functional architecture, and Butlin et al. are explicit that they raise or lower a credence. Passing them would make Caine a better candidate. It would not show that he experiences anything.

---

## References
**How these were verified.** All checks were made on 2026-12-15 and 2026-12-28.

- **Butlin et al. (2023)** was read on arXiv: the abstract page (<https://arxiv.org/abs/2308.08708>) and the full-text HTML (<https://arxiv.org/html/2308.08708v3>), from which the indicator labels and the algorithmic vs implementational point were taken.
- **Every other entry** was checked through the Crossref API. A bibliographic query of the form `https://api.crossref.org/works?query.bibliographic=<title + authors>&rows=1` returned the title, authors, venue, year and the DOI given below.
- **Entries marked †** were also opened directly at `https://api.crossref.org/works/<DOI>`.
- **What was not re-read:** the abstracts. Descriptions of the findings in the text are mine.

**The indicator framework**
- Butlin P, Long R, Elmoznino E, Bengio Y, et al. (2023). Consciousness in artificial intelligence: insights from the science of consciousness. arXiv:2308.08708. <https://arxiv.org/abs/2308.08708>

**Recurrent processing**
- Lamme VAF, Roelfsema PR (2000). The distinct modes of vision offered by feedforward and recurrent processing. *Trends Neurosci* 23:571–579. <https://doi.org/10.1016/S0166-2236(00)01657-X>
- Supèr H, Spekreijse H, Lamme VAF (2001). Two distinct modes of sensory processing observed in monkey primary visual cortex (V1). *Nat Neurosci* 4:304–310. <https://doi.org/10.1038/85170>
- Lamme VAF (2006). Towards a true neural stance on consciousness. *Trends Cogn Sci* 10:494–501. <https://doi.org/10.1016/j.tics.2006.09.001>

**Global workspace**
- Dehaene S, Kerszberg M, Changeux J-P (1998). A neuronal model of a global workspace in effortful cognitive tasks. *PNAS* 95:14529–14534. <https://doi.org/10.1073/pnas.95.24.14529>
- Sergent C, Dehaene S (2004). Is consciousness a gradual phenomenon? Evidence for an all-or-none bifurcation during the attentional blink. *Psychol Sci* 15:720–728. <https://doi.org/10.1111/j.0956-7976.2004.00748.x>
- Dehaene S, Changeux J-P (2011). Experimental and theoretical approaches to conscious processing. *Neuron* 70:200–227. <https://doi.org/10.1016/j.neuron.2011.03.018>
- van Vugt B, Dagnino B, Vartak D, Safaai H, et al. (2018). The threshold for conscious report: signal loss and response bias in visual and frontal cortex. *Science* 360:537–542. <https://doi.org/10.1126/science.aar7186>
- Mashour GA, Roelfsema P, Changeux J-P, Dehaene S (2020). Conscious processing and the global neuronal workspace hypothesis. *Neuron* 105:776–798. <https://doi.org/10.1016/j.neuron.2020.01.026>

**Higher-order theories and metacognition**
- Lau H, Rosenthal D (2011). Empirical support for higher-order theories of conscious awareness. *Trends Cogn Sci* 15:365–373. <https://doi.org/10.1016/j.tics.2011.05.009>
- Fleming SM (2020). Awareness as inference in a higher-order state space. *Neurosci Conscious* 2020:niz020. <https://doi.org/10.1093/nc/niz020>
- Smith JD, Shields WE, Washburn DA (2003). The comparative psychology of uncertainty monitoring and metacognition. *Behav Brain Sci* 26:317–339. <https://doi.org/10.1017/S0140525X03000086>
- Hampton RR (2001). Rhesus monkeys know when they remember. *PNAS* 98:5359–5362. <https://doi.org/10.1073/pnas.071600998>
- Kiani R, Shadlen MN (2009). Representation of confidence associated with a decision by neurons in the parietal cortex. *Science* 324:759–764. <https://doi.org/10.1126/science.1169405>

**Attention schema**
- Graziano MSA, Webb TW (2015). The attention schema theory: a mechanistic account of subjective awareness. *Front Psychol* 6:500. <https://doi.org/10.3389/fpsyg.2015.00500>
- Wilterson AI, Graziano MSA (2021). The attention schema theory in a neural network agent: controlling visuospatial attention using a descriptive model of attention. *PNAS* 118:e2102421118. <https://doi.org/10.1073/pnas.2102421118>

**Predictive processing**
- Rao RPN, Ballard DH (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nat Neurosci* 2:79–87. <https://doi.org/10.1038/4580>
- Friston K (2010). The free-energy principle: a unified brain theory? *Nat Rev Neurosci* 11:127–138. † <https://doi.org/10.1038/nrn2787>
- Keller GB, Mrsic-Flogel TD (2018). Predictive processing: a canonical cortical computation. *Neuron* 100:424–435. <https://doi.org/10.1016/j.neuron.2018.10.003>

**Agency and embodiment**
- Schultz W, Dayan P, Montague PR (1997). A neural substrate of prediction and reward. *Science* 275:1593–1599. † <https://doi.org/10.1126/science.275.5306.1593>
- Oudeyer P-Y, Kaplan F (2007). What is intrinsic motivation? A typology of computational approaches. *Front Neurorobot* 1:6. † <https://doi.org/10.3389/neuro.12.006.2007>
- Wolpert DM, Ghahramani Z, Jordan MI (1995). An internal model for sensorimotor integration. *Science* 269:1880–1882. <https://doi.org/10.1126/science.7569931>
- Blakemore S-J, Wolpert DM, Frith CD (1998). Central cancellation of self-produced tickle sensation. *Nat Neurosci* 1:635–640. <https://doi.org/10.1038/2870>
- Crapse TB, Sommer MA (2008). Corollary discharge across the animal kingdom. *Nat Rev Neurosci* 9:587–600. <https://doi.org/10.1038/nrn2457>
- Keller GB, Bonhoeffer T, Hübener M (2012). Sensorimotor mismatch signals in primary visual cortex of the behaving mouse. *Neuron* 74:809–815. <https://doi.org/10.1016/j.neuron.2012.03.040>

**Engine documents referred to:** [`CAINE_ENGINE_STATUS.md`](../CAINE_ENGINE_STATUS.md) (what exists, with numbers), [`ROADMAP.md`](../ROADMAP.md) (phases and the §2.1 scorecard), [`REMAPPING.md`](REMAPPING.md) (A7), [`LONG_TERM_MEMORY.md`](LONG_TERM_MEMORY.md) (Phase E).
