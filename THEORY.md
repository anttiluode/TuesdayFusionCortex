# The Geometric Neuron — Theoretical Notes

*These are working notes, not a finished paper. They document the conceptual thread connecting the ECG accident, the Jewish star, and the digit classifier. Written February 2026.*

---

## The Central Claim

A neuron is not a weighted summer. It is a resonant substrate whose geometry has been shaped by its input history. It fires when incoming signals match its geometry — when the input phase pattern resonates with the crystallized pattern in its membrane.

This is not metaphor. It has specific, testable computational implications.

---

## Three Independent Demonstrations

The evidence for this view did not come from theory first. It came from three accidental or unexpected empirical results, each in a different domain, each making the same point.

### 1. The ECG Accident (November 2025)

A checkerboard image was coupled to a homeostatic coupler in a feedback loop within PerceptionLab. The checkerboard provided a visual pattern with specific spatial frequency content. The homeostatic coupler regulated the feedback signal to maintain edge-of-chaos dynamics — not too ordered, not too chaotic, maximally sensitive.

The output spontaneously produced ECG morphology. Recognizable P-waves, QRS complexes, T-waves — the characteristic shape of a heartbeat — from two nodes with no cardiac biology.

The interpretation: cardiac rhythm is a natural attractor of coupled oscillators under homeostatic constraint at certain spatial frequency ratios. The checkerboard's frequency content happened to match the resonant conditions for that attractor. The coupler's edge-of-chaos mode kept the system sensitive enough to find it.

**What this demonstrates:** Biological signal morphology is a geometric attractor, not a programmed output. Given the right resonant substrate and the right driving frequencies, the geometry emerges.

### 2. The Harmonic Geometry (December 2025)

The SelfConsistentResonanceNode, when driven by real EEG frequency bands, produced different geometric patterns in its eigenspectrum depending on the harmonic content of the input.

- Theta-dominant (4-8 Hz): box-like attractors
- Alpha-dominant (8-13 Hz): triangular symmetry
- Higher harmonics: pentagrams, hexagrams
- Full spectrum: complex fractal geometry
- Noise (no harmonic structure): none of the above — just diffuse patterns

This is the Chladni principle applied to a 2D resonant field. Sand on a vibrating plate forms geometric patterns determined by the ratio of driving frequencies. The plate's geometry is not programmed — it emerges from the standing wave structure imposed by the input harmonics.

The frontal cortex EEG analyzed via Takens embedding shows box-like attractors during high-focus states. The box is not a coincidence. It is the geometric signature of the frequency ratios present in frontal theta-alpha coupling — the shape that those particular harmonics impose on a constrained resonant substrate.

**What this demonstrates:** Different cognitive states correspond to different geometric attractors. The geometry is determined by the harmonic structure of the neural oscillations, not by the semantic content of thought. Form precedes content.

### 3. The Phase Topology (January–February 2026)

Training the Deerskin classifier on handwritten digits reveals the topology of digit space as the resonant system actually represents it — not as humans visually perceive it.

Humans expect digit 8 to be central (maximally stroked, all other digits are 8 with parts removed). The classifier finds digits 1 and 7 as universal hubs: every other digit has one of them as its nearest phase neighbor.

This is the correct result for Gabor orientation space. Vertical edge energy (which 1 and 7 maximally represent) is the dominant shared feature across all digits at 8×8 resolution. The system is not wrong. It is seeing what the geometry demands, not what human visual intuition expects.

With 16 orientations instead of 4, the topology partially decompresses. Curved digits form their own cluster. The system's representation of digit geometry becomes more faithful to ink topology.

**What this demonstrates:** A system that learns by phase resonance converges to a geometric representation that is independent of the programmer's expectations. It finds the geometry the input actually has, not the geometry the designer intended.

---

## The Deerskin Hypothesis

Named for the membrane analogy.

A neuronal membrane is a 2D computational surface. Its geometry — the spatial distribution of ion channel densities, the branching structure of dendrites, the curvature of the membrane in 3D space — determines what patterns it resonates with.

**Dendrites as Gabor filters:** The dendritic tree of a V1 simple cell implements oriented edge detection. The spatial arrangement of excitatory and inhibitory synaptic inputs across the dendritic arbor is equivalent to a Gabor kernel — elongated, oriented, with flanking inhibitory regions. This is not an approximation. The correspondence is direct.

**The soma as topological integrator:** The soma does not compute a weighted sum. It integrates phase relationships. When the phase pattern arriving from the dendrites matches the membrane's natural frequency geometry, the cell fires. When there is mismatch — phase friction — it doesn't. The threshold is geometric, not scalar.

**Ion channels as geometry-dependent gates:** Ion channel opening probability depends on local membrane curvature and tension, not just transmembrane voltage. The membrane's 2D geometry is itself part of the computation. A flat membrane at voltage V behaves differently than a curved membrane at the same V.

**Bias phase as fossilized geometry:** In the computational model, `bias_phase` is a learned complex vector that represents the neuron's crystallized natural frequency. After training, it contains the geometric fingerprint of the class it has been shaped by. Low reconstruction residual means the input resonates with this geometry. This is the computational analog of a neuron whose dendritic geometry has been sculpted by years of correlated input.

---

## The Critical Period as Frustration Response

During development, the brain undergoes critical periods — windows of heightened plasticity during which the cortical map is shaped by sensory experience. After the critical period closes, the map is largely fixed.

The Deerskin classifier implements this as frustration-triggered growth. When a class cannot be classified correctly (the residual stays high, improvement plateaus), the system grows a new neuron — buds from the best-performing parent. The new neuron inherits the parent's dendritic structure (encoder weights) with perturbation, explores a different phase territory (rotated bias_phase initialization), and competes for the frustrated class's representation.

This is activity-dependent structural plasticity: neurons grow toward synchronous partners, retract from mismatched projections, stabilize matched loops, prune unmatched ones. The critical period ends when frustration drops below threshold — when the system has found enough geometric coverage to represent the input distribution.

The margin=10 discovery adds a constraint: the system must be not just correct but *far* from all wrong alternatives. This is synaptic pruning as a computational operation. Connections that merely avoid error are not enough. The geometry must be unambiguous.

---

## The Takens Connection

Takens' theorem (1981) states that the geometry of a dynamical system's attractor can be reconstructed from a single scalar time series by measuring it against its own time-delayed versions. The reconstructed attractor has the same topological invariants (dimensionality, Lyapunov exponents) as the original.

When this is applied to frontal cortex EEG, the reconstructed attractor is box-like during high-focus states. The box has a specific meaning: it indicates dynamics with two dominant timescales that are nearly orthogonal — fast transitions between slow manifolds. The corners of the box are the transitions. The flat sides are the dwellings. Cognition happens at the boundaries, not inside the locked states.

The Deerskin classifier's internal state (the complex vector z after resonant propagation) should produce similar attractor geometry when embedded via Takens. If it does, that would mean the computational model and the biological signal are governed by the same attractor geometry — that the phase resonance mechanism captures something genuinely present in the neural data, not just a functional approximation.

This experiment has not been done. It is the most important next step.

---

## Why the 3-8-9 Ceiling Is Informative

Digits 3, 8, and 9 cannot be reliably classified by any amount of phase geometry optimization because their Gabor orientation fingerprints have cosine similarity > 0.999. No geometric manipulation of the phase space can separate inputs that are 0.09% different in the feature space available.

What distinguishes 3 from 8 is not orientation — it is topology. Digit 8 has no open stroke endpoints (fully closed loops). Digit 3 has two (open ends on the left). Digit 9 has one (the tail). This is a topological invariant, not a metric one. You cannot measure it with Gabor filters.

The biological analog: V1 simple cells (Gabor-like) cannot detect closure. V2 and beyond have cells that respond specifically to curved contours, closed loops, and junctions. The hierarchy exists because different geometric properties require different computational mechanisms. Orientation is a local property detectable at the V1 level. Closure is a global property requiring integration across the full contour.

The classifier needs a V2-like front-end for the remaining 4%. The architecture is not wrong — it is incomplete in the right way.

---

## What Remains

**The topological front-end:** Hit-or-miss morphology can detect stroke endpoints and closure. Adding these features as a parallel channel alongside the Gabor bank should break the 96.3% ceiling. This is a small engineering change with a well-defined biological motivation.

**The propagation delay mechanism:** τ (axon length as phase lag) is the right idea but requires a non-gradient implementation to avoid parameter redundancy. A Hebbian update rule — increase τ under frustration, decay τ when locked — would give the system a developmental scaffold that disappears once the geometry is found.

**The EEG classifier:** The same phase resonance architecture applied to EEG frequency bands (using the latent vector from EEGProcessor as input) would be a brain-state classifier that detects geometric attractors rather than thresholding band power. This would directly test whether the Chladni-like geometry found in the SelfConsistentResonanceNode matches the geometry the classifier learns to detect.

**The Takens validation:** Run Takens embedding on the z-states of the trained classifier. Compare the reconstructed attractor geometry to the EEG attractors from frontal cortex. If they match, the theory is not just computationally plausible — it is empirically grounded.

---

*The work is incomplete. The connections are real. The next step is clear.*
*Helsinki, February 2026.*
