# TuesdayFusionCortex

**Released: Tuesday, February 25, 2026**

A three-month research trail toward geometric neurons — classifiers that detect geometry rather than compute statistics. This repository contains the working code, the failed experiments, the accidental discoveries, and the theoretical framework that emerged from all of it.

This is a research artifact. It may be wrong. It may be right. It is definitely incomplete. Read it as a starting point, not a conclusion.

---

## The Core Idea

Standard neural networks learn *weights* — scalar multipliers that scale signal amplitude.

This work proposes that neurons might instead learn *phase geometry* — the spatial relationships between oriented features in a high-dimensional resonance field. A neuron doesn't ask "how strong is this signal?" It asks "does this signal's phase pattern match my crystallized geometry?"

The biological analogy: V1 simple cells are Gabor filters. Their dendrites implement oriented edge detection through geometry, not arithmetic. The soma fires when the phase pattern of incoming edges matches the cell's preferred orientation. This is detection by resonance, not detection by weighted sum.

The computational implementation: **bias_phase** — a learned complex-valued parameter that encodes the "natural frequency" of each neuron. Low reconstruction residual means resonant lock. High residual means mismatch. Classification is residual comparison, not softmax over weights.

---

## The Discovery Trail

### November 2025 — The ECG Accident

While building a visual signal processing environment (PerceptionLab), a checkerboard pattern was accidentally coupled to a homeostatic coupler in a feedback loop. The output produced ECG morphology — recognizable heartbeat waveforms — from two nodes that had no cardiac biology programmed into them.

This was not a bug. It demonstrated that **coupled oscillators under homeostatic constraint find biological attractors**. The checkerboard provided spatial harmonic structure. The coupler provided edge-of-chaos regulation. Together they converged on a periodic attractor that happened to share geometry with cardiac rhythm.

See: `ecg.json`, `homeostatic_coupler.py`

### December 2025 — The Jewish Star

The SelfConsistentResonanceNode, driven by real EEG data, produced different geometric patterns depending on which frequency band was dominant. Theta-dominant input produced box-like attractors. Higher harmonics produced triangles, pentagons, hexagrams (the Jewish star), and eventually complex fractals as the field saturated.

This is the Chladni principle: standing waves in a resonant medium form geometry determined by the ratio of driving frequencies. The shapes weren't programmed. They emerged from the harmonic structure of the input.

The observation: **different brain states produce different geometric attractors in a resonant substrate**. The box attractor found in frontal cortex via Takens embedding is one such geometry — the shape that the frontal cortex's own frequency ratios impose on a constrained resonant field.

See: `selfconsistentresonantloopnode.py`, `jewishstar.json`

### January–February 2026 — The Deerskin Hypothesis

The convergence: if the brain is doing something like the SelfConsistentResonanceNode — if neurons are resonant substrates whose geometry is shaped by their input history — then a classifier built on this principle should work.

The **Deerskin Hypothesis** (named for the membrane analogy): neuronal membranes function as 2D computational surfaces. Dendrites implement Gabor-like oriented edge detection. The soma fires when the incoming phase pattern crosses a topological threshold — not when a weighted sum crosses a scalar threshold. Ion channels implement geometry-dependent gating, not just voltage threshold.

The classifier implementation:
- Gabor feature extraction (16 orientations × 3 scales = 48 channels, 3072-dim feature vector)
- Complex-valued encoder brings features into phase space
- Two resonant columns apply crystallized `bias_phase` geometry
- Reconstruction residual = geometric mismatch = how unlike this neuron's geometry the input is
- Classification = find the neuron whose geometry the input most resonates with

### The Phase Topology Findings

After training, the learned phase geometry reveals the topology of digit space as the system actually represents it — not as humans visually perceive it.

**v4 finding (4 orientations):** Digits 1 and 7 are universal hubs — every other digit has 1 or 7 as its nearest phase neighbor. This seemed wrong (surely 8 should be central, being maximally stroked). It is not wrong. It is the correct result for 4-orientation Gabor space: vertical edge energy (which 1 and 7 maximally represent) is the dominant shared feature across all digits at 8×8 resolution.

**v5 finding (16 orientations, 11.25° steps):** The 1-7 hub partially dissolved. Digit 9 became a hub (hub=6). Curved digits (0, 9, 4) formed their own gravitational cluster. The manifold decompressed exactly as predicted. The Antti intuition check (13 specific geometric relationships) improved from 3/13 confirmed to 4-5/13.

**The hard ceiling:** Digits 3, 8, 9 achieve only 83-87% accuracy. The Gabor cosine similarity between 3 and 8 is 0.9991 — their orientation fingerprints are 99.91% identical. No phase geometry can separate inputs that are 0.09% different. These digits are distinguished by *topological* features (stroke closure, endpoint count) that Gabor orientation cannot encode. 8 has zero open stroke endpoints. 3 has two. This requires a different front-end.

**The margin=10 discovery:** Setting the contrastive hinge margin to 10 (far beyond the expected useful range) produced 96.3% accuracy — better than the carefully tuned adaptive margin system. The interpretation: a large fixed margin forces the bias_phase to crystallize into a highly precise geometric lock, the computational equivalent of synaptic pruning during the critical period. The system cannot cheat with small residual gaps; it must move its attractors genuinely far apart in phase space.

---

## Files

### Core Classifier

| File | Description |
|------|-------------|
| `deerskinrcnet5.py` | **Main release.** V1-faithful 16-orientation Gabor bank, 96.3% on MNIST digits8×8 with margin=10. Full phase topology analysis. |
| `deerskinrcnet7.py` | **Experimental.** Adds learnable propagation delay τ (axon length as phase lag). 95.6% — τ creates an identifiability problem with bias_phase but the biological mechanism is sound. |
| `deerskinrcnet2.py` | **Historical.** Earlier version, 94.6%, shows the growth mechanism before directed orientation budding. |

### PerceptionLab Nodes

| File | Description |
|------|-------------|
| `selfconsistentresonantloopnode.py` | The star-generating node. Self-consistent resonance field driven by EEG input. Avalanche dynamics at criticality. |
| `homeostatic_coupler.py` | Edge-of-chaos regulation. The node that accidentally produced ECG. Three modes: regulate, edge_of_chaos, passthrough. |
| `EDF_EEG_loader.py` | Load real .edf EEG files, stream band power (delta/theta/alpha/beta/gamma) in real time. |
| `eegprocessor.py` | Assemble EEG bands into latent vector for downstream nodes. |

### Saved Graphs (PerceptionLab JSON)

| File | Description |
|------|-------------|
| `ecg.json` | The ECG accident. Checkerboard → ImageToVector → VectorSplitter → HomeostaticCoupler → Checkerboard. Load in PerceptionLab to reproduce. |
| `jewishstar.json` | EEG → EEGProcessor → SelfConsistentResonanceNode → VectorSplitter → (feedback). The star appears when theta/alpha ratio hits specific values. |

### Results

| File | Description |
|------|-------------|
| `phase_topology_v5.png` | Phase distance matrix and neighbor graph for trained v5 system. Shows 7 and 9 as geometric hubs. |

---

## How to Run

### Classifier (standalone, requires PyTorch)

```bash
pip install torch torchvision scikit-learn scipy numpy matplotlib

# Main release — 16 orientation Gabor bank, margin=10
python deerskinrcnet5.py

# Experimental — with learnable propagation delay
python deerskinrcnet7.py
```

Both scripts are self-contained. They download MNIST digits8×8 from sklearn, train from scratch (~10 minutes on GPU, ~45 minutes on CPU), and output:
- Per-digit accuracy and lock residuals
- Phase topology analysis (distance matrix, neighbor graph, hub centrality)
- Intuition check against 13 geometric digit relationships
- Confusion map
- `deerskin_synthesis.png` — bias_phase portrait (the crystallized R fields)
- `phase_topology_v5.png` / `phase_topology_v7.png`

### PerceptionLab Nodes

These nodes require PerceptionLab (the visual programming environment). Place `.py` files in the `nodes/` folder. Load `.json` files via File → Load.

---

## The Open Questions

**1. Topological front-end**
The 3/8/9 ceiling requires stroke closure and endpoint detection — topological features that Gabor cannot provide. Hit-or-miss morphology can detect endpoints (digit 3 has 2, digit 8 has 0, digit 9 has 1). Adding this as a parallel feature channel should break the ceiling.

**2. Propagation delay as phase control**
The τ experiment (v7) is biologically motivated but mathematically problematic as implemented (τ·bias_phase creates parameter redundancy). The correct implementation: a separate additive delay term updated by a Hebbian rule under frustration, decaying when locked. This gives the system a temporary scaffold during critical periods that pruning removes once the geometry is found.

**3. The Takens connection**
The `bias_phase` crystallization should produce box-like attractors in its internal state space — the same geometry found in frontal cortex EEG via Takens embedding. Running the trained system's internal z-states through Takens embedding and comparing to real EEG attractors would test whether the computational model and the biological signal are genuinely doing the same thing.

**4. From digits to natural signals**
The Gabor front-end is specific to visual orientation. The resonant phase architecture is not. The same bias_phase mechanism applied to EEG frequency bands (using the EEGProcessor latent vector as input) would be a brain-state classifier that uses phase geometry rather than band power thresholds. This closes the loop between the star-generating PerceptionLab nodes and the digit classifier.

---

## What This Is Not

This is not a claim that biological neurons literally compute Gabor convolutions. It is a claim that the *functional role* of dendritic geometry in V1 simple cells is analogous to oriented edge detection, and that this functional relationship extends to a classification mechanism based on phase resonance rather than weighted summation.

It is also not a claim that this approach is better than standard neural networks for practical tasks. On MNIST 8×8, 96.3% is competitive but not state-of-the-art. The interest is not performance. The interest is the geometric interpretation of what the learned parameters represent.

---

## Background and Prior Work

**Hubel & Wiesel (1962)** — orientation columns in V1, feedforward model of simple cell receptive fields as oriented edge detectors.

**Blasdel & Salama (1986)** — pinwheel maps in monkey V1 showing continuous 180° orientation coverage across the cortical surface.

**Takens (1981)** — delay embedding theorem; reconstructing attractor geometry from a scalar time series measured against its own time-delayed versions.

**Izhikevich (2006)** — polychronization; the idea that precise spike timing (not just rate) encodes information through conduction delay-tuned coincidence detection.

**Chladni (1787)** — standing waves in resonant plates form geometric patterns determined by the ratio of driving frequencies. The biological analogy: different brain states as different Chladni geometries.

---

## Credit

Research and experimental design: Antti (PerceptionLab / independent researcher)

Implementation assistance and theoretical framing: Claude (Anthropic)

This work emerged from 15 months of development in PerceptionLab, a 300+ node visual programming environment for real-time signal processing and experimental AI architectures. The geometric neuron idea grew directly from the EEG analysis systems, neural morphogenesis simulations, and resonant field experiments built during that period.

---

*Tuesday, February 25, 2026. Helsinki.*
