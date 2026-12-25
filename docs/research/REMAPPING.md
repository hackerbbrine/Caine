# Remapping spatial working memory with each gaze shift

*Roadmap item A7. A literature review plus a design recommendation for the spiking engine. Written 2026-12-15 as a second opinion on the first design in `engine/src/spatial.rs`.*

**Short answer.** The calibration findings (a)–(e) all come from one structural fact: in the current design every shift is a **re-ignition**. A fresh slot is lit, and the old one has to be evicted by competition. Re-ignition produces the burst that fools the shifters (a). It forces a slow shifter timescale, which causes the ghosts (b). It spends STD resources and builds up slow pool inhibition on every move, which kills fast sequences and revisits (c). It needs strong gating currents (d), and it leaves eviction to a contest the held source usually wins (e).

Nature avoids re-ignition. In the fly the heading bump is **pushed** to the neighbouring position by velocity-gated conjunctive cells, and global inhibition follows it. In cortex, recurrent excitation is slow (NMDA) while inhibition is fast (GABA_A).

Recommendation, ranked:

1. **Push-pull shifters with a burst veto, on receptor-typed synapses** (§4.1). This is the smallest change that fixes (a)–(e): keep the discrete map, add per-PRE-type synaptic channels, make each shifter inhibit its own source, and stop shifters with a fast per-slot veto cell instead of a deep bias.
2. **A neighbour-coupled continuous attractor with velocity-gated offset cells** (Zhang 1996, the fly's E-PG/P-EN ring, Burak & Fiete 2009) (§4.2). The bump slides instead of re-igniting, and the lattice pins it to whole cells. This is the right long-term design if gaze moves stop being unit steps.
3. **A spatiotopic, gain-field map** (Zipser & Andersen 1988, Pouget & Sejnowski 1997) (§4.3). Nothing moves, so there is nothing to remap, but it needs an eye-position signal. It is only worth it if Unity can supply eye-in-head position as proprioception.

The engine change that every option benefits from: **receptor-type (per-presynaptic-type) synaptic currents**, at least a fast channel (~5 ms, AMPA/GABA_A-like) and a slow one (~100 ms, NMDA-like) per neuron, plus a **floor clamp on v**, or conductance-based inhibition, so that gates cannot break the integration (§3.4).

---

## 1. What biology does

### 1.1 Remapping in parietal and frontal cortex

**Duhamel, Colby & Goldberg (1992)** recorded in macaque lateral intraparietal area (LIP). Many neurons respond, just before a saccade, to a stimulus at the location their receptive field *will* occupy after the saccade. Neurons also respond to a stimulus that was flashed and extinguished before the saccade, if the saccade brings its remembered location into the receptive field. Parietal cortex therefore anticipates the retinal consequences of an intended eye movement and updates the memory trace in eye-centred coordinates. That is exactly the Caine problem: the representation stays **retinotopic** and is **shifted by the motor command**, not recomputed from sensory input.

**Sommer & Wurtz (2002, 2006)** identified the corollary discharge (CD) that does this. Superior colliculus (SC) neurons project through mediodorsal (MD) thalamus to the frontal eye field (FEF). Relay neurons in MD carry a copy of the upcoming saccade vector. Inactivating MD impairs the second saccade of a double-step sequence (which needs the first move's vector) but not single saccades (2002). It also reduces the presaccadic receptive-field shifts in FEF (2006). Their review (2008) generalises this to corollary-discharge circuits across species.

Points that bear on the design:

- **The CD is a vector signal**, not a position signal. It says "the eye is about to move by Δ". Our CD of move *m* is the same thing.
- **Remapping is a transfer between neurons.** Activity at the new location rises while the old one falls. Quaia, Optican & Goldberg (1998) proposed an early network that keeps saccade-target locations accurate across saccades in eye-centred coordinates, using exactly this transfer.
- **Double-step sequences are the test.** The 2002 deficit (second saccade wrong when the CD is removed) is the behavioural signature of finding (c): sequences of moves must keep the memory accurate.

### 1.2 Continuous attractors moved by velocity: head direction

**Zhang (1996)** gave the canonical theory. Head-direction cells form a ring attractor with symmetric local excitation and broad inhibition, which holds a bump of activity at the current heading. Adding an **antisymmetric** weight component, scaled by angular velocity, makes the bump move at a speed proportional to that velocity. Biologically, the antisymmetric part is a set of **conjunctive cells** that fire for "head direction θ AND turning left (or right)" and project to θ ± δ. Xie, Hahnloser & Seung (2002) made this explicit as a **double ring**: two populations, each with connections offset to one side, with velocity unbalancing their drives. Song & Wang (2005) built a **spiking** version in which the bump is moved by velocity-modulated cross-inhibition and recurrent excitation is not needed.

**The fly made it anatomy.**

- **Kim, Rouault, Druckmann & Jayaraman (2017)** showed that the E-PG ("compass") neurons of the *Drosophila* ellipsoid body carry a single bump that persists in darkness, behaves like a ring attractor, and is consistent with local excitation plus global inhibition.
- **Green et al. (2017)** and **Turner-Evans et al. (2017)** identified the P-EN neurons. They receive the E-PG bump in the protocerebral bridge, are modulated by angular velocity (left P-ENs for one turn direction, right for the other), and project back to the ellipsoid body **shifted by one position**. They push the bump around the ring as the fly turns. P-EN is literally the shifter cell (c, m) of our design, with two key differences:
  1. The E-PG bump is **pushed into an already partially excited neighbour**. It slides; it is never re-ignited from nothing, so there is no ignition burst.
  2. The velocity signal is graded and lasts as long as the turn, and **global inhibition** (Δ7 / ring neurons) moves with the bump, so nothing has to "evict" the old position. It simply loses its share of excitation.

**Noorman et al. (2024)** analysed how a ring with very few neurons (the fly has about 8–16 wedges, about as coarse as our 13×9 map) can still hold and integrate accurately when its connectivity is tuned. Discreteness creates small energy barriers between positions. If the circuit is tuned correctly, the barriers help holding without blocking integration.

### 1.3 Path integration in 2D: Burak & Fiete (2009)

**Burak & Fiete (2009)** showed that a 2D continuous attractor (grid cells) can integrate velocity over long paths, provided that:

- every neuron has a **preferred direction**, and its outgoing weights are shifted slightly in that direction;
- the velocity input arrives as a **direction-tuned additive drive**, so that the subpopulation whose preferred direction matches the motion fires a little more and the pattern drifts that way;
- the network is large enough, and the velocity gain linear enough, that the drift speed is proportional to velocity; noise produces diffusive error that grows with time.

For us this is the template for a 2D map: four (or eight) direction subpopulations per slot, offset weights to the neighbour in that direction, and the CD as a bias on one subpopulation. It also warns that **without pinning, errors accumulate**. With our unit moves, the lattice can be used as an error-correcting code: tune the push so that it crosses one barrier but not two.

### 1.4 Gain fields and basis functions: the spatiotopic alternative

**Andersen, Essick & Siegel (1985)** found that the visual responses of parietal (7a/LIP) neurons are multiplied by an eye-position "gain field": the receptive field stays retinal, but its amplitude depends on where the eyes point.

**Zipser & Andersen (1988)** trained a network by back-propagation to map retinal position plus eye position to head-centred position. Its hidden units developed gain fields like the real neurons. A head-centred location is then implicit in a population of retina × eye-position units.

**Pouget & Sejnowski (1997)** (and **Pouget & Snyder 2000**) formalised this. Units tuned as a Gaussian of retinal position times a sigmoid of eye position form **basis functions**, from which any linear readout (head-centred, eye-centred, the motor vector) can be computed. **Salinas & Abbott (1996)** showed that a recurrent network can produce such multiplicative responses from additive inputs.

For Caine this offers a design where **the memory is stored spatiotopically and does not move when the eyes move**. The eye-centred motor vector is read out as target minus eye position. The remapping problem is then replaced by the problem of knowing eye position: either sensed (proprioception) or itself integrated from the CD, which is the same integration problem on one bump.

### 1.5 Working memory that holds: NMDA, E/I balance, short-term plasticity

**Wang (2001)** and **Compte, Brunel, Goldman-Rakic & Wang (2000)** showed, in spiking networks, that a stable persistent "bump" needs:

- recurrent excitation carried mostly by **slow NMDA synapses** (τ ≈ 100 ms), which average spikes and prevent runaway synchrony; with fast AMPA recurrence the persistent state oscillates and collapses;
- **inhibition faster than excitation** (GABA_A ≈ 10 ms), with inhibition dominating the recurrent interactions (E/I balance), so the bump is confined and a distractor can be resisted or can win, depending on strength.

Lisman, Fellous & Wang (1998) make the same point at the level of single neurons, from the NMDA nonlinearity.

**Mongillo, Barak & Tsodyks (2008)** proposed that working memory can be held in **synaptic facilitation** (residual calcium, τ_F ≈ 1 s) rather than continuous spiking, with depression (τ_D ≈ 200 ms) limiting the population spikes. Seeholzer, Deger & Gerstner (2019) studied spiking bump attractors under short-term plasticity: **facilitation stabilises** the bump against drift, while **depression increases its volatility**. Itskov, Hansel & Tsodyks (2011) found the same for facilitation.

For us:

- STD on memory synapses is a two-edged tool. It gives "newest write wins", which our eviction relies on, but it costs every revisit and makes bumps mobile.
- Our memory uses slow synapses (120 ms) for **everything a memory cell receives**, inhibition included. Compte et al. would call that the wrong regime: slow inhibition lags the excitation it is supposed to track, which is part of finding (c).

### 1.6 Shifter circuits and the remaining modelling literature

**Anderson & Van Essen (1987)** coined "shifter circuits": relay stages whose inhibitory control dynamically shifts how an input array maps onto an output array, proposed for stereopsis, attention, and stabilising a moving image. Our shifter (c, m) is the one-stage, one-cell-shift version of this.

**Gutkin, Laing, Colby, Chow & Ermentrout (2001)** showed that sustained activity in a spiking network can be **turned off by a brief excitatory input** that synchronises the population, after which the population falls silent. This is relevant to (e): erasing a held cell does not have to be a long fight.

Models of saccadic remapping are mostly **rate-based or neural-field** models:

- Quaia et al. 1998;
- Xing & Andersen 2000: a recurrent network with gain fields that performs double-step saccades;
- Keith, Blohm & Crawford 2010: an efference-copy-driven remapping network and its timing;
- Ziesche & Hamker 2011: CD and proprioceptive eye-position signals in LIP, explaining perisaccadic mislocalisation;
- Wang, Fung, Guan, Wu, Goldberg & Zhang 2016: a **continuous attractor network** in which the CD pushes activity, explaining LIP's perisaccadic receptive-field expansion;
- Wang, Wu, Zhang & Wu 2017: remapping learned from experience, as a travelling wave.

I found **no spiking model of saccadic remapping** in the time available. The closest spiking precedents are the spiking head-direction integrators (Song & Wang 2005) and the spiking bump attractors under short-term plasticity (Compte et al. 2000; Seeholzer et al. 2019). Caine's circuit appears to be new ground, which is another reason to borrow the fly's mechanism, the one proven in spiking hardware.

---

## 2. Why the calibration findings happen

### (a) Burst/hold ratio ≈ τ_rec / τ_shifter

The shifter integrates the slot's output through its postsynaptic decay τ_s. A memory synapse with Tsodyks–Markram STD transmits u·x per spike, and x recovers with τ_rec.

- **Burst.** A freshly ignited slot fires at about 400 Hz with x ≈ 1. It releases essentially its **whole resource pool within about 1/(u·r) ≈ 8 ms**, shorter than τ_s. The shifter current peaks at about w·N·1, where N is the number of presynaptic cells and 1 is the resource released per synapse.
- **Hold.** At a steady high rate the delivered resource per unit time saturates at r·u·x_ss = r·u / (1 + u·r·τ_rec), which tends to 1/τ_rec. Integrated over τ_s, this gives a steady current of about w·N·τ_s/τ_rec.

Ratio: **burst/hold ≈ τ_rec/τ_s**, independent of the rates once they are high, as measured.

The consequence is a gating window. A shifter must stay silent at the burst without CD (bias < −burst), fire at the hold with CD (hold + CD > burst), and stay silent with CD on an empty slot (CD < burst). So CD must lie in (burst − hold, burst), a window whose **relative width is hold/burst ≈ τ_s/τ_rec**:

| τ_s | Window (τ_rec = 100 ms) |
|---|---|
| 5 ms | ~5%: noise (σ ≈ 1) fills it |
| 30 ms | ~30% |
| 120 ms | ≥100%: no window problem, but finding (b) |

**There is no single τ_s that satisfies both (a) and (b).** That is the core conflict. It is resolved by changing the structure (veto, push instead of re-ignite), not the parameters.

### (b) Ghost shifts with slow shifters

With τ_s = 120 ms, the current a slot put into its shifters decays with e^(−t/120 ms) after the slot goes silent. A source left 20–50 ms ago still provides 65–85% of its hold drive, so the next CD fires its shifters: a ghost shift. The source lockout (w_sls / w_lss) patches this, but the lockout itself must outlast τ_s, which **forbids a legitimate shift of a just-written cell in a fast sequence**. That is again a re-ignition cost.

### (c) Fast sequences and revisits die

There are two slow processes, and each move charges both of them:

1. **STD on the recurrent synapses.** Each new slot ignites at full x. The old slot is left with x depleted, recovering with τ_rec. Revisiting within about 2–3·τ_rec (≈300 ms at τ_rec = 100–300 ms) finds the slot's recurrence too weak to ignite and hold, so the write fails. The "newest write wins" rule and "revisits fail" are the same mechanism.
2. **Slow pool inhibition.** The shared inhibitory pool is driven hard by every ignition burst. Its effect on memory cells decays with the *memory cells'* τ = 120 ms, because decay is chosen by the postsynaptic type. At one move per 50 ms the inhibition sums (50 ms ≪ 120 ms) and ratchets up until no slot can hold (dies) or until only the incumbent's self-excitation survives (stuck). Compte et al. (2000) avoid exactly this by making the inhibition onto excitatory cells fast (GABA_A).

### (d) Gates below about −100 break Izhikevich integration

The model's v' = 0.04v² + 5v + 140 − u + I is stiff for large |I|. With explicit half-steps of 0.5 ms, a large negative I drives v far below rest, where the quadratic term overshoots, and the next steps oscillate or blow up and cross threshold: spurious spikes. Real inhibition cannot do this, because it is conductance-based. Its current, g·(E_inh − v), vanishes at E_inh ≈ −80 mV. So **gates must not be implemented as large constant negative currents**.

### (e) A few shifter spikes cannot evict a strong source

The held source sits in a deep attractor basin: all-to-all recurrence within the slot, with slow 120 ms currents that keep it going for about 100 ms even if its input stops. Eviction in the current design is indirect. The destination must win the shared pool, so its drive must exceed the source's self-excitation plus pool inhibition for long enough. A short CD pulse (10 ms) produces a few shifter spikes, and a few spikes through a 120 ms synapse into a slot already being inhibited by the pool is not enough. The fly never asks a bump to be evicted. In cortex, Gutkin et al. show that turning off a held state is easiest with a brief **synchronising** input or with direct inhibition of that state, not by a competitor.

---

## 3. Engine-level changes (recommended regardless of design)

### 3.1 Receptor-type synaptic currents (per-PRE-type decay): yes, the engine needs them

Currently the decay is chosen by the **postsynaptic** type, so a memory cell's excitation and inhibition share τ = 120 ms, and a shifter's memory input and CD input share τ_s. Every design below wants different timescales for different inputs onto the **same** neuron.

**Proposal.** Each neuron keeps 2–3 current accumulators, each with its own decay, and each synapse (or projection) deposits into the channel chosen by its **presynaptic type** (or by a 2-bit tag per projection, set in `Circuit`):

| Channel | τ | Used for |
|---|---|---|
| FAST (AMPA / GABA_A) | 5 ms | feed-forward writes, shifter → destination, all inhibition onto memory cells, CD |
| MID | 30 ms | shifter integration of memory input (if not using a veto) |
| SLOW (NMDA) | 100–120 ms | memory recurrence only |

**Cost.** One or two extra f32 per neuron, plus a channel index per projection. The shader update becomes I = I_fast + I_mid + I_slow, each decayed separately.

**Payoff.**

- Pool → memory inhibition becomes fast. This fixes the inhibition ratchet in (c) and is the standard Compte/Wang regime.
- Memory recurrence stays slow (holding).
- Shifter → destination becomes fast (a crisp write).

With this, the new type 4 (medium, RS) is mostly no longer needed as a separate *cell type*: it becomes a channel.

### 3.2 A v floor, and conductance-based inhibition for gates

- **Minimum.** Clamp v ≥ −90 mV after each half-step in `brain.wgsl`. This is one line and removes (d) as a numerical hazard.
- **Better.** Give the inhibitory channel a driving force: I_inh = g_inh·(E_inh − v), with E_inh = −80 mV. Inhibition is then self-limiting (it can never push v below E_inh) and **divisive**, which is the operation a gate actually needs (Salinas & Abbott 1996: multiplicative responses from recurrent inhibition). This is the strongest single engine change for gating.

### 3.3 Short-term plasticity on memory: lower u and τ_rec, or replace it

If eviction no longer relies on "fresh beats depleted" (it does not in §4.1 or §4.2), then:

- reduce u to 0.1–0.15 and τ_rec to 50–100 ms, or remove STD from memory recurrence altogether;
- consider **facilitation** (Mongillo et al. 2008; Seeholzer et al. 2019), which stabilises bumps instead of making them volatile;
- keep STD on the *shifter input* only if it helps the burst veto. It is not needed there either.

### 3.4 Checks to keep in the test suite

- Hold stability: a held slot survives 2 s with no input.
- No spurious spikes: run a neuron with I = −150 for 1 s and expect zero spikes after the clamp.

---

## 4. Designs, ranked

### 4.1 (Recommended) Push-pull shifters with a burst veto, on receptor-typed synapses

The current architecture, with the three missing pieces the fly and cortex have.

**Wiring (per map cell c, per move m, with dest d = dest(c, m)):**

```text
 memory slot c (20 RS-mem, type 2) ──FAST──► shifters S(c,m) (4 RS, type 0) ◄──FAST── CD(m)
        │                                          │            │
        ├──FAST──► veto V(c) (2 FS, type 1) ──FAST─┤ (inhibit all S(c,·))
        │                                          │
        │                       S(c,m) ──FAST──► slot d (excite: write)
        │                       S(c,m) ──FAST──► kill K(c) (2 FS) ──FAST──► slot c (inhibit: release source)
        └──SLOW──► slot c (recurrence)        pool (FS-mem) ──FAST──► all slots (inhibition)
```

**Cell types:**

- memory: RS-mem (2), recurrence on SLOW;
- shifters: plain RS (0), not slow;
- veto V(c) and kill K(c): FS (1);
- pool: FS. With receptor channels, its output simply uses FAST.

**Why each piece exists:**

- **Veto V(c) solves (a) and replaces the lockouts.** V(c) listens to slot c on a FAST synapse, with its threshold set between hold drive and burst drive. With τ = 5 ms the burst/hold ratio is about τ_rec/5 ≈ 20, so this threshold is *easy*. V fires only while slot c is bursting, meaning it was just ignited by a write or a shift, and inhibits all of c's shifters. The shifter bias can then be shallow, just below threshold for hold drive alone. The CD becomes a modest push (CD > |bias| − hold), and the impossible τ_s/τ_rec window disappears. Because the destination of a shift bursts, V(d) automatically blocks **chained shifts within one move**, which is what `w_sl` / `w_ls` currently do. Size V with the actual measured burst duration, about 10–20 ms.
- **FAST shifters solve (b).** Their memory input decays in 5 ms, so a cell left 10 ms ago no longer drives them. No ghosts, and no source lockout needed (`w_sls` / `w_lss` can go).
- **Kill K(c) solves (e).** The shifter that moves the content also **inhibits its own source** through a local FS pair. This is push-pull: excite the destination, inhibit the source, the same antisymmetric weight as Zhang's velocity term. Eviction is no longer a contest. If the kill is strong and brief, a short synchronous excitation of slot c (Gutkin et al.) is an alternative, but K(c) is simpler to tune.
- **FAST pool inhibition and gentler STD solve (c).** The pool's effect on memory decays in about 10 ms, so it cannot ratchet across 50 ms moves. With eviction done by K(c), STD can be reduced (u ≈ 0.1, τ_rec ≈ 50–100 ms), so revisits after about 150 ms succeed.
- **(d)** All gates are now spiking FS cells with fast synapses, so there are no large constant negative currents. Add the v-clamp anyway.

**Timescales needed.** FAST (5 ms) for everything except memory recurrence, which uses SLOW (≈100–120 ms). **Requires receptor-type currents.**

Without them, the fallback is to make the pool and kill cells' targets a separate "gate" compartment. That is not possible with one current per neuron, so the inhibition ratchet in (c) remains unless the pool is made much weaker. Do the engine change.

**Expected parameter regime (starting points):**

- **Memory:** w_rec on SLOW, as now; hold rate about 40–80 Hz.
- **Shifters:**
  - memory → S: set so that hold alone gives about 60–80% of rheobase;
  - bias: shallow, a few units below rest, far from −100;
  - CD → S: about 1.5× (rheobase − hold drive), on FAST;
  - CD pulse 15–25 ms (S needs 2–4 spikes);
  - S → d: strong enough that 4 cells × 3 spikes ignite d against the pool.
- **Veto:** fires above about 0.5× burst drive and is silent at hold. Its inhibition onto S on FAST is about 2–3× the CD.
- **Kill:** K(c) is driven by any S(c, ·). Its inhibition onto slot c should exceed self-excitation for about 20 ms (one or two K bursts).
- **STD:** u ≈ 0.1–0.15, τ_rec ≈ 80 ms.

**Tests that would prove it:**

1. **Single shift, all 8 moves, all source cells:** exactly one destination held, source silent within 30 ms, per move. The current `--remaptest` does this.
2. **Fast sequence:** 10 moves at 50 ms intervals with random directions, including back-and-forth (revisit at 100 ms). Correct cell after every move in ≥ 95% of runs (this is the (c) test).
3. **No-CD control:** write a cell and hold 1 s, with zero shifter spikes (this is the (a) test). Also write a cell and give a CD 5 ms after the write: the veto must block it, by design.
4. **Ghost control:** shift c → d, then a second CD 20 ms later. Only d's shifters fire (this is the (b) test).
5. **Double-step behaviour (Sommer & Wurtz):** in the body, cue a target, make two gaze moves, then a saccade to the memory. Error should be ≤ 1 cell, versus large errors with the CD lesioned (`lesion_shift`).

**Failure modes:**

- **Veto too slow.** If the burst outlasts the CD onset, a legitimate shift is blocked. This happens only if the CD arrives within about 20 ms of a write, which is acceptable.
- **Two cells held at once** (write and shift race). Rely on the pool, now fast.
- **Kill too strong.** It reaches the destination if d is adjacent and K's targets spill. Keep K strictly local to c.
- **Unity moves not exactly one cell.** Moves of more than one cell require chained shifts, which the veto now forbids. Either add multi-cell shifters or switch to §4.2.

**Cost.** Per (c, m): 4 shifters (as now). Per c: 2 V + 2 K. That is 116 × 4 = 464 extra neurons, and the lockout populations (`w_sl` / `w_ls` / `w_sls` / `w_lss`) are removed.

### 4.2 Neighbour-coupled continuous attractor with velocity-gated offset cells (fly / Zhang / Burak & Fiete)

Turn the 13×9 WTA map into a **2D bump attractor**: local excitation to the 4 or 8 neighbours plus global inhibition. Move the bump with P-EN-like offset cells.

**Wiring:**

```text
 E(c): memory slot c (RS-mem). Recurrence: self (SLOW, strong) + 8 neighbours (SLOW, weak, ~0.15-0.3x self)
 P(c,m): P-EN cells (RS, type 0 or the MID channel), 8 moves x 116 cells x 2-4 cells
     E(c) ──FAST──► P(c,m)      CD(m) ──FAST──► P(·,m)   (bias the whole move-m sheet)
     P(c,m) ──SLOW──► E(dest(c,m))  (weak "push": neighbour pre-excitation, not a write)
 global inhibition: pool (FS) ──FAST──► all E
```

The difference from §4.1 is that P(c, m) is a **weak, sustained push** into a neighbour that is already partially excited by local coupling. The bump **slides** from c to d. Global inhibition follows the bump automatically, so no kill and no veto are needed: a newly active cell was already partially active and does not burst.

The lattice adds a barrier between neighbouring positions (Noorman et al. 2024). Calibrate the CD amplitude × duration so that the push crosses **one** barrier per move. Displacement is then quantised and errors do not accumulate, the discrete analogue of Burak & Fiete's need for accurate velocity gain.

**Timescales.** SLOW recurrence (holding and the neighbour skirt), FAST inhibition, FAST CD. P cells can be MID (30 ms), so that the push lasts for the move. **Needs receptor-type currents** for FAST inhibition onto E. It is possible without them, but then inhibition lags the bump and the bump smears or dies in sequences.

**Parameter regime:**

- Neighbour weights: 15–30% of self-weight. Too high and the bump spreads to a blob; too low and the barrier is too high to cross.
- CD duration: 30–50 ms, matching the 50 ms move period.
- STD: off, or u ≤ 0.1; prefer facilitation (Seeholzer et al. 2019). With STD the bump becomes self-propelling and drifts (the York & van Rossum mechanism; Fung/Wong/Wu's anticipative tracking).

**Tests:**

- Same as §4.1, items 1–5.
- **Speed calibration:** hold the CD for 2× and 3× its duration, and the bump must move exactly 2 and 3 cells. This proves it is an integrator, not a one-shot copy.
- **Drift:** with no CD, the bump must not move in 5 s.

**Failure modes:**

- Bump width larger than one cell, which blurs the readout for the learned gaze output.
- Edges: a bump at the border has fewer neighbours, so it is pushed inward or lost. Add a ring of "virtual" border cells, or accept loss as "left the field", as now.
- Cells next to the fovea: the fovea hole breaks the lattice. Treat it as a cell that the fixation population owns, as now.
- Calibration may be sensitive to noise σ (each crossing is a stochastic escape over a barrier).

**Why it is ranked second, not first.** It is a larger rewrite, and its holding regime (bump plus neighbour coupling) competes with the clean WTA readout that the learned gaze stage (`w_mg`) uses. But it is the only design here that **generalises to non-unit and continuous gaze changes** and to body translation. If Caine's Unity eyes move by arbitrary angles, move to this design.

### 4.3 Spatiotopic map via gain fields (Zipser & Andersen / Pouget & Sejnowski)

Store the target in a **head-centred** (or body-centred) map that does not change when the eyes move. Compute it from retina × eye position, and read out the motor vector as target − eye position.

**Wiring:**

```text
 retina r (116) ─┐
                 ├─► basis B(r, e) (one small group per retina x eye-position pair, RS)
 eye position e ─┘     B(r,e) fires iff r AND e (Gaussian x sigmoid in Pouget; a conjunction here)
 B(r,e) ──► spatiotopic memory H(h = r + e) (WTA or bump; no remapping ever)
 H(h) + eye position e ──► basis B'(h, e) ──► motor vector (h − e) ──► gaze
```

**Eye position.** Either (i) **proprioception from Unity**, sending the current eye-in-head angle as an input population (no integration, which is the big win), or (ii) a separate small attractor holding eye position, moved by the CD. The second is the same remapping problem as now, on one bump instead of the map.

**Timescales.** FAST for the basis layers, SLOW recurrence for H. Receptor types are helpful but not strictly needed, since H never has to move.

**Cost.**

- With E eye positions, the basis layers have 116·E and |H|·E groups. With a gaze range of about 9×7 positions, that is about 7,300 groups each way (×4 cells ≈ 60k neurons). This is fine for the GPU but large to wire, and the "learned" part (`w_mg`) moves onto the B' → motor stage.
- H must cover retina ⊕ gaze range, about 21×15 cells.

**Tests:**

- Same items 1–5, plus: with eye-position input lesioned, memory is correct only while the eyes don't move.
- With eye position correct, memory survives any sequence at any speed. That is the key advantage: no 50 ms limit, and revisits are trivial.

**Failure modes:**

- Wrong eye position, which needs proprioceptive calibration.
- Head and body moves still require remapping of H unless it is world-centred: the problem moves up a level.
- Biological fidelity: LIP and FEF do remap retinotopically (§1.1), so this departs from the primate solution, although gain fields coexist with remapping in the same areas.

**Ranked third.** Use it only if Unity can give eye-in-head position cheaply, and if body translation will be handled separately anyway.

---

## 5. Recommendation in one paragraph

Implement **receptor-type synaptic channels** (FAST ≈ 5 ms, SLOW ≈ 100–120 ms, optional MID ≈ 30 ms, chosen per projection or per presynaptic type) and a **v floor or conductance-based inhibition** in the engine first. These are what make cortical spiking working-memory models work (Compte et al. 2000; Wang 2001), and they remove (c) and (d) at the root. Then rebuild the shifters as **push-pull** (excite destination, inhibit source via a local FS "kill" pair) on FAST synapses, and replace deep biases and lockouts with a **per-slot FS burst veto** that tracks ignition on a FAST synapse, where the burst/hold ratio (≈ τ_rec/τ_s ≈ 20) makes the threshold easy. Reduce memory STD (u ≈ 0.1, τ_rec ≈ 80 ms) once eviction no longer depends on it. Prove it with the 10-move / 50 ms random-sequence test with revisits. Keep §4.2 (sliding bump) as the next step for continuous gaze, and §4.3 only if Unity supplies eye position.

---

## References

Each link is the page that was actually opened to verify the citation. Several publisher pages (science.org, nature.com, jneurosci.org, elifesciences.org) and PubMed article pages refused automated access (403, cookie gates, or login redirects). In those cases the opened page is a **Europe PMC** record (EBI REST API, returning the PubMed metadata and abstract), a **PubMed search** page listing the paper, or a **Crossref** record. PMIDs and DOIs are given for convenience.

**Remapping and corollary discharge**

- Duhamel J-R, Colby CL, Goldberg ME (1992). The updating of the representation of visual space in parietal cortex by intended eye movements. *Science* 255:90–92. PMID 1553535. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE:%22The%20updating%20of%20the%20representation%20of%20visual%20space%20in%20parietal%20cortex%22&format=json&resultType=core>
- Sommer MA, Wurtz RH (2002). A pathway in primate brain for internal monitoring of movements. *Science* 296:1480–1482. PMID 12029137. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE:%22A%20pathway%20in%20primate%20brain%20for%20internal%20monitoring%20of%20movements%22&format=json&resultType=core>
- Sommer MA, Wurtz RH (2006). Influence of the thalamus on spatial visual processing in frontal cortex. *Nature* 444:374–377. PMID 17093408. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE:%22Influence%20of%20the%20thalamus%20on%20spatial%20visual%20processing%20in%20frontal%20cortex%22&format=json&resultType=core>
- Sommer MA, Wurtz RH (2008). Brain circuits for the internal monitoring of movements. *Annu Rev Neurosci* 31:317–338. PMID 18558858. Opened: <https://pubmed.ncbi.nlm.nih.gov/?term=Sommer+Wurtz+Brain+circuits+for+the+internal+monitoring+of+movements>
- Quaia C, Optican LM, Goldberg ME (1998). The maintenance of spatial accuracy by the perisaccadic remapping of visual receptive fields. *Neural Networks* 11:1229–1240. PMID 12662746. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE:%22maintenance%20of%20spatial%20accuracy%20by%20the%20perisaccadic%20remapping%22&format=json&resultType=core>
- Wang X, Fung CCA, Guan S, Wu S, Goldberg ME, Zhang M (2016). Perisaccadic receptive field expansion in the lateral intraparietal area. *Neuron*. doi:10.1016/j.neuron.2016.02.035. Opened (Crossref record): <https://api.crossref.org/works?query.bibliographic=Perisaccadic+receptive+field+expansion+in+the+lateral+intraparietal+area+Wang+Fung+Guan+Wu+Goldberg+Zhang&rows=1>
- Wang X, Wu Y, Zhang M, Wu S (2017). Learning peri-saccadic remapping of receptive field from experience in lateral intraparietal area. *Front Comput Neurosci*. PMID 29249953. Opened: <https://pubmed.ncbi.nlm.nih.gov/?term=spiking+remapping+saccade+model>

**Continuous attractors and path integration**

- Zhang K (1996). Representation of spatial orientation by the intrinsic dynamics of the head-direction cell ensemble: a theory. *J Neurosci* 16:2112–2126. PMID 8604055. Opened: <https://pubmed.ncbi.nlm.nih.gov/?term=Representation+of+spatial+orientation+by+the+intrinsic+dynamics+of+the+head-direction+cell+ensemble>
- Xie X, Hahnloser RHR, Seung HS (2002). Double-ring network model of the head-direction system. *Phys Rev E* 66:041902. doi:10.1103/PhysRevE.66.041902. Opened (Crossref record): <https://api.crossref.org/works?query.bibliographic=Double-ring+network+model+of+the+head-direction+system+Xie+Hahnloser+Seung&rows=1>
- Song P, Wang X-J (2005). Angular path integration by moving "hill of activity": a spiking neuron model without recurrent excitation of the head-direction system. *J Neurosci* 25:1002–1014. doi:10.1523/JNEUROSCI.4172-04.2005. Opened (Crossref record): <https://api.crossref.org/works?query.bibliographic=Angular+path+integration+by+moving+hill+of+activity+spiking+neuron+model+Song+Wang+2005&rows=1>
- Kim SS, Rouault H, Druckmann S, Jayaraman V (2017). Ring attractor dynamics in the *Drosophila* central brain. *Science* 356:849–853. PMID 28473639. Opened: <https://pubmed.ncbi.nlm.nih.gov/?term=Ring+attractor+dynamics+in+the+Drosophila+central+brain>
- Green J, Adachi A, Shah KK, Hirokawa JD, Magani PS, Maimon G (2017). A neural circuit architecture for angular integration in *Drosophila*. *Nature* 546:101–106. PMID 28538731. Opened: <https://pubmed.ncbi.nlm.nih.gov/?term=A+neural+circuit+architecture+for+angular+integration+in+Drosophila>
- Turner-Evans D, Wegener S, Rouault H, Franconville R, et al. (2017). Angular velocity integration in a fly heading circuit. *eLife* 6:e23496. doi:10.7554/eLife.23496. elifesciences.org and PubMed returned bot challenges. Opened instead (the Crossref record, which returns the article's author-response sub-DOI .031): <https://api.crossref.org/works?query.bibliographic=Angular+velocity+integration+in+a+fly+heading+circuit+Turner-Evans+2017&rows=1>
- Burak Y, Fiete IR (2009). Accurate path integration in continuous attractor network models of grid cells. *PLoS Comput Biol* 5:e1000291. Opened: <https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000291>
- Noorman M, Hulse BK, Jayaraman V, Romani S, Hermundstad AM (2024). Maintaining and updating accurate internal representations of continuous variables with a handful of neurons. *Nat Neurosci*. doi:10.1038/s41593-024-01766-5. Opened (Crossref record): <https://api.crossref.org/works?query.bibliographic=Maintaining+and+updating+accurate+internal+representations+of+continuous+variables+with+a+handful+of+neurons+Noorman&rows=1>

**Gain fields and basis functions**

- Andersen RA, Essick GK, Siegel RM (1985). Encoding of spatial location by posterior parietal neurons. *Science* 230:456–458. PMID 4048942. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:4048942%20AND%20SRC:MED&resultType=core&format=json>
- Zipser D, Andersen RA (1988). A back-propagation programmed network that simulates response properties of a subset of posterior parietal neurons. *Nature* 331:679–684. PMID 3344044. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:3344044%20AND%20SRC:MED&resultType=core&format=json>
- Pouget A, Sejnowski TJ (1997). Spatial transformations in the parietal cortex using basis functions. *J Cogn Neurosci* 9:222–237. PMID 23962013. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:23962013%20AND%20SRC:MED&resultType=core&format=json>
- Pouget A, Snyder LH (2000). Computational approaches to sensorimotor transformations. *Nat Neurosci* 3 Suppl:1192–1198. PMID 11127837. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:11127837%20AND%20SRC:MED&resultType=core&format=json>
- Salinas E, Abbott LF (1996). A model of multiplicative neural responses in parietal cortex. *PNAS* 93:11956–11961. PMID 8876244. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:8876244%20AND%20SRC:MED&resultType=core&format=json>

**Working memory, E/I balance, short-term plasticity**

- Wang X-J (2001). Synaptic reverberation underlying mnemonic persistent activity. *Trends Neurosci* 24:455–463. PMID 11476885. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:11476885%20AND%20SRC:MED&resultType=core&format=json>
- Compte A, Brunel N, Goldman-Rakic PS, Wang X-J (2000). Synaptic mechanisms and network dynamics underlying spatial working memory in a cortical network model. *Cereb Cortex* 10:910–923. PMID 10982751. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:10982751%20AND%20SRC:MED&resultType=core&format=json>
- Lisman JE, Fellous J-M, Wang X-J (1998). A role for NMDA-receptor channels in working memory. *Nat Neurosci* 1:273–275. PMID 10195158. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:10195158%20AND%20SRC:MED&resultType=core&format=json>
- Mongillo G, Barak O, Tsodyks M (2008). Synaptic theory of working memory. *Science* 319:1543–1546. PMID 18339943. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:18339943%20AND%20SRC:MED&resultType=core&format=json>
- Seeholzer A, Deger M, Gerstner W (2019). Stability of working memory in continuous attractor networks under the control of short-term plasticity. *PLoS Comput Biol* 15:e1006928. Opened: <https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006928>
- Gutkin BS, Laing CR, Colby CL, Chow CC, Ermentrout GB (2001). Turning on and off with excitation: the role of spike-timing asynchrony and synchrony in sustained neural activity. *J Comput Neurosci* 11:121–134. PMID 11717529. Opened (metadata only): <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE:%22Turning%20on%20and%20off%20with%20excitation%22&format=json>

**Shifter circuits**

- Anderson CH, Van Essen DC (1987). Shifter circuits: a computational strategy for dynamic aspects of visual processing. *PNAS* 84:6297–6301. PMID 3114747. Opened: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:3114747%20AND%20SRC:MED&resultType=core&format=json>

**Remapping models (metadata verified through Crossref; I did not read the abstracts, so the one-line characterisations in §1.6 come from my own knowledge)**

- Xing J, Andersen RA (2000). Memory activity of LIP neurons for sequential eye movements simulated with neural networks. *J Neurophysiol* 84:651ff. doi:10.1152/jn.2000.84.2.651. Opened: <https://api.crossref.org/works?query.bibliographic=Memory+activity+of+LIP+neurons+for+sequential+eye+movements+simulated+with+neural+networks+Xing+Andersen&rows=1>
- Keith GP, Blohm G, Crawford JD (2010). Influence of saccade efference copy on the spatiotemporal properties of remapping: a neural network study. *J Neurophysiol*. doi:10.1152/jn.91191.2008. Opened: <https://api.crossref.org/works?query.bibliographic=Influence+of+saccade+efference+copy+on+the+spatiotemporal+properties+of+remapping+Keith+Blohm+Crawford&rows=1>
- Ziesche A, Hamker FH (2011). A computational model for the influence of corollary discharge and proprioception on the perisaccadic mislocalization of briefly presented stimuli in complete darkness. *J Neurosci*. doi:10.1523/JNEUROSCI.3407-11.2011. Opened: <https://api.crossref.org/works?query.bibliographic=computational+model+for+the+influence+of+corollary+discharge+and+proprioception+on+the+perisaccadic+mislocalization+Ziesche+Hamker&rows=1>

**Short-term plasticity in attractors (metadata verified through Crossref)**

- Itskov V, Hansel D, Tsodyks M (2011). Short-term facilitation may stabilize parametric working memory trace. *Front Comput Neurosci* 5:40. doi:10.3389/fncom.2011.00040. Opened: <https://api.crossref.org/works?query.bibliographic=Short-term+facilitation+may+stabilize+parametric+working+memory+trace+Itskov+Hansel+Tsodyks&rows=1>
- York LC, van Rossum MCW (2009). Recurrent networks with short term synaptic depression. *J Comput Neurosci*. doi:10.1007/s10827-009-0172-4. Opened: <https://api.crossref.org/works?query.bibliographic=Recurrent+networks+with+short+term+synaptic+depression+York+van+Rossum&rows=1>

**Not opened at all:** Fung, Wong & Wu (CANN with STD, anticipative tracking). This one is cited from memory only, as background for "STD makes bumps self-propelling". Check it before relying on it.
