# Next Steps

Concrete experiments in order of priority. Each is self-contained and buildable in a single session.

---

## 1. Break the 96.3% Ceiling with Topological Features

**The problem:** Digits 3, 8, 9 have Gabor cosine similarity > 0.999. Orientation geometry cannot distinguish them. What distinguishes them is stroke topology: endpoint count (3→2, 8→0, 9→1) and loop closure (8 fully closed, 3 open, 9 partially closed).

**The experiment:**
```python
from scipy.ndimage import binary_hit_or_miss

def endpoint_count(img_binary):
    """Count stroke endpoints using hit-or-miss morphology."""
    # 8 endpoint structuring elements (each cardinal and diagonal direction)
    # An endpoint pixel has exactly one neighbor
    endpoints = 0
    for rotation in range(8):
        struct = np.rot90([[0,0,0],[0,1,0],[0,0,1]], rotation)
        bg = 1 - struct
        bg[1,1] = 0
        endpoints += binary_hit_or_miss(img_binary, struct, bg).sum()
    return endpoints

def closure_score(img_binary):
    """Ratio of pixels with neighbors on both sides (closed) vs one side (open)."""
    # Edge pixels with 2+ neighbors = closed path
    # Edge pixels with 1 neighbor = open endpoint
    ...
```

Add `[endpoint_count, closure_score, loop_count]` as a 3-dimensional topological feature vector concatenated to the 3072-dim Gabor features. Expected: digit 3/8/9 accuracy jumps to 90%+.

**Expected result:** 97-98% overall. The remaining errors should be genuine label noise in the 8×8 dataset.

---

## 2. Takens Embedding on Classifier Internal States

**The question:** Does the Deerskin classifier's internal state space have the same attractor geometry as frontal cortex EEG?

**The experiment:**

After training deerskinrcnet5.py, record the z-states (complex vectors after resonant propagation) for each test digit. Then:

```python
from sklearn.manifold import TSNE
import numpy as np

def takens_embed(signal, dim=3, tau=5):
    """
    Reconstruct attractor geometry from scalar time series.
    signal: 1D array
    dim: embedding dimension
    tau: delay
    """
    n = len(signal) - (dim-1)*tau
    embedded = np.zeros((n, dim))
    for i in range(n):
        for d in range(dim):
            embedded[i, d] = signal[i + d*tau]
    return embedded

# For each digit class, take the sequence of z.real[:,0] values during inference
# Embed with tau=5, dim=3
# Plot the 3D attractor
# Compare shape to EEG frontal cortex attractors
```

If digit 1 produces a different attractor shape than digit 8, and those shapes correspond to geometrically interpretable structures (box, ring, knot), then the classifier's internal dynamics are genuinely geometric rather than statistical.

**What to look for:** The locked digits (1, 2, 5, 6, 7 at 100% accuracy) should produce clean, structured attractors. The frustrated digits (3, 8, 9 at 85-90%) should produce more diffuse or overlapping attractors.

---

## 3. EEG Brain-State Classifier via Phase Resonance

**The question:** Can the same bias_phase mechanism classify brain states from EEG band power, using the EEGProcessor latent vector as input?

**The experiment:**

Replace the Gabor front-end with EEGProcessor output (6-dim: delta, theta, alpha, beta, gamma, raw). Train on a labeled EEG dataset (e.g., the PhysioNet motor imagery dataset). The classifier learns which phase geometry each brain state resonates with.

```python
# Input: 6-dim EEG latent vector (instead of 3072-dim Gabor)
# Architecture: same resonant columns, same bias_phase mechanism
# Classes: eyes open, eyes closed, motor imagery left, motor imagery right, etc.

FEAT_DIM = 6       # EEG bands instead of Gabor
HIDDEN_DIM = 32    # Smaller (simpler input)
NPC = 3            # 3 neurons per class (fewer needed)
```

**Expected result:** The classifier should learn phase geometries that correspond to the Chladni-like attractors seen in the SelfConsistentResonanceNode with EEG input. The box-like attractor geometry of focused frontal cortex should appear in the bias_phase portrait of the "focused" class.

This would be the direct connection between the star-generating PerceptionLab experiments and the digit classifier — the same underlying mechanism operating in two different domains.

---

## 4. Fix the τ Identifiability Problem

**The problem:** τ · bias_phase creates parameter redundancy. Gradient descent can achieve any phase rotation by moving either parameter, so neither crystallizes cleanly.

**The solution:** Separate τ from gradient descent. Make it a Hebbian variable updated by a biological rule:

```python
class DeerskinNeuronV8(nn.Module):
    def __init__(self, ...):
        ...
        # tau is NOT an nn.Parameter — it's updated by Hebbian rule
        self.register_buffer('tau', torch.ones(1))
        self.tau_decay = 0.99      # decay toward 1.0 when locked
        self.tau_growth = 0.05     # grow when frustrated
    
    def hebbian_tau_update(self, residual, threshold=0.1):
        """
        If residual high (frustrated): grow tau (extend dendrite, explore)
        If residual low (locked): decay tau back toward 1.0 (prune scaffold)
        """
        with torch.no_grad():
            if residual.mean() > threshold:
                self.tau *= (1.0 + self.tau_growth)
                self.tau.clamp_(max=4.0)
            else:
                self.tau = self.tau * self.tau_decay + 1.0 * (1 - self.tau_decay)
```

This gives the system a developmental scaffold during frustration that naturally disappears once the geometry is found — exactly the critical period / synaptic pruning sequence.

---

## 5. Cross-Domain Phase Transfer

**The question:** Can bias_phase geometry learned from one domain transfer to another?

A classifier trained on digit orientation geometry learns 10 sets of crystallized phase patterns. What happens if those phase patterns are used as initialization for an EEG brain-state classifier?

The hypothesis: the geometric attractors are universal. The box-like attractor that corresponds to "1" in digit space and the box-like attractor that corresponds to "focused" in brain-state space are the same geometric object. A system initialized with digit geometry should converge faster on brain-state classification than one initialized randomly.

If this holds, it suggests that the phase resonance mechanism is learning genuine geometric primitives — not digit-specific features, but universal attractor geometries that appear across domains wherever the same harmonic ratios occur.

---

*Priority order: 1 → 2 → 3 → 4 → 5. Each builds on the previous.*
*Start with topology (1) to confirm the ceiling-breaking mechanism works.*
*Then Takens (2) to test whether the internal dynamics are genuinely geometric.*
*Then EEG (3) to close the loop with PerceptionLab.*
