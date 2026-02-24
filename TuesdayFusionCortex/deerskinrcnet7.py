"""
deerskin_rcnet5.py - V1-Faithful Gabor Bank

Key change from v2-v4: 16 orientations at 11.25 degree steps.

Biology:
  V1 simple cells cover all 180 degrees continuously with ~20 degree tuning
  bandwidth. 4 orientations (45 degree steps) forces the 3-8-9-5 curved
  digits into the same bins. 16 orientations gives each curve its own channel.

  The 1-7 hub in v4 emerged because vertical edge energy (the "1" signature)
  was the only fine distinction available. With 16 orientations, the slight
  diagonal differences between 1, 7, 4 get their own dedicated filters.
  The closed-loop digits (0, 6, 8, 9) get dedicated curve-selective channels.

Architecture change:
  ORIENTATIONS: 4 -> 16  (11.25 degree steps, 0 to 168.75)
  SCALES: 2 -> 3  (adds fine scale for 8x8 detail)
  N_CHANNELS: 8 -> 48  (16 orientations x 3 scales)
  FEAT_DIM: 512 -> 3072  (48 channels x 64 pixels)
  
  Hidden dim increased to 128 to match richer input.
  This is decompressing the manifold - giving curved digits room to breathe.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from scipy.ndimage import convolve
from collections import deque
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

NUM_CLASSES   = 10
NPC           = 6      # Neurons (columns) per class - can grow
HIDDEN_DIM    = 128    # Larger hidden dim to handle richer 16-orientation input

# V1-faithful Gabor bank: 16 orientations at 11.25 degree steps
# Biology: V1 covers all 180 degrees continuously, ~20 degree tuning bandwidth
# 16 steps = 11.25 degrees between bins = close to the ~15 degree just-noticeable
# difference in orientation perception
ORIENTATIONS = [i * 11.25 for i in range(16)]   # 0 to 168.75 degrees
SCALES       = [1.5, 2.5, 4.0]                   # fine, medium, coarse

# ─────────────────────────────────────────────────────────────────────────────
# GABOR V1 PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def make_gabor(theta_deg, sigma, ksize=9):
    theta = theta_deg * np.pi / 180
    half  = ksize // 2
    y, x  = np.mgrid[-half:half+1, -half:half+1].astype(np.float32)
    xr    =  x*np.cos(theta) + y*np.sin(theta)
    yr    = -x*np.sin(theta) + y*np.cos(theta)
    return np.exp(-(xr**2 + 0.5*yr**2)/(2*sigma**2)) * np.cos(2*np.pi*xr/(sigma*1.5))

# Build filter bank: 16 orientations x 3 scales = 48 channels
kernels = [make_gabor(a, s) for s in SCALES for a in ORIENTATIONS]
N_CHANNELS = len(kernels)  # 48

def to_gabor(img_flat):
    """8x8 digit -> [N_CHANNELS * 64] Gabor feature vector
    
    16 orientations means:
    - Vertical (90 deg): captured by channel 8  
    - Near-vertical (78.75, 101.25): adjacent channels separate 1 from 7
    - Diagonal curves (22.5-67.5): dedicated channels for 2,3,5,9 curves
    - Horizontal curves (0, 11.25, 168.75): separate 6-bottom from 0
    
    The 3-8-9-5 confusion loop should break because their slight curve
    differences now land in different orientation bins.
    """
    img = img_flat.reshape(8, 8).astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    out = []
    for k in kernels:
        r = convolve(img, k, mode='reflect')
        r = np.abs(r)
        r = (r - r.min()) / (r.max() - r.min() + 1e-8)
        out.append(r.flatten())
    return np.concatenate(out)  # [N_CHANNELS * 64] = 3072

# ─────────────────────────────────────────────────────────────────────────────
# THE RESONANT COLUMN (directly from resonant_cortex.py)
# bias_phase = the fossilized geometry = the deerskin R field
# ─────────────────────────────────────────────────────────────────────────────
class ComplexLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc_r = nn.Linear(in_f, out_f, bias=False)
        self.fc_i = nn.Linear(in_f, out_f, bias=False)
        nn.init.xavier_normal_(self.fc_r.weight, gain=0.2)
        nn.init.xavier_normal_(self.fc_i.weight, gain=0.2)

    def forward(self, z):
        r = self.fc_r(z.real) - self.fc_i(z.imag)
        i = self.fc_r(z.imag) + self.fc_i(z.real)
        return torch.complex(r, i)


class ResonantColumn(nn.Module):
    """
    Exact copy of resonant_cortex.py ResonantColumn.
    bias_phase is the natural frequency = fossilized digit geometry.
    """
    def __init__(self, width):
        super().__init__()
        self.mixer      = ComplexLinear(width, width)
        self.bias_phase = nn.Parameter(torch.randn(width) * 0.1)  # THE R FIELD

    def forward(self, z):
        z_mixed = self.mixer(z)
        amp     = torch.tanh(torch.abs(z_mixed))           # Amplitude saturation
        phase   = torch.angle(z_mixed) + self.bias_phase   # Phase rotation by natural freq
        return torch.polar(amp, phase)                     # Reconstructed wave


class DeerskinNeuron(nn.Module):
    """
    A full deerskin neuron = encoder + 2 resonant columns + decoder.
    
    NEW in v7: Learnable propagation delay tau
    ─────────────────────────────────────────
    Each neuron has a scalar tau >= 0 that scales how much its bias_phase
    rotates the signal at each resonant column.
    
    Biologically: tau = axon/dendrite length -> conduction delay -> phase lag
      tau=1.0  : standard delay (default)
      tau>1.0  : longer connection, more phase rotation, harder to lock
      tau<1.0  : shorter connection, less phase delay, easier to lock
    
    Under frustration (high residual), the cortex increases tau for new neurons,
    forcing them to explore different phase territories rather than densifying
    the same basin. This is activity-dependent structural plasticity:
    "grow longer until you find a resonant match."
    
    tau is learned by gradient descent and also set heuristically at birth.
    """
    def __init__(self, input_dim, hidden_dim, init_tau=1.0):
        super().__init__()
        # Encode real Gabor into complex wave (the "dendritic sampling")
        self.enc_r = nn.Linear(input_dim, hidden_dim)
        self.enc_i = nn.Linear(input_dim, hidden_dim)
        nn.init.xavier_normal_(self.enc_r.weight, gain=0.3)
        nn.init.xavier_normal_(self.enc_i.weight, gain=0.3)

        # Two resonant passes (from resonant_cortex.py architecture)
        self.col1 = ResonantColumn(hidden_dim)
        self.col2 = ResonantColumn(hidden_dim)

        # Decode back to input (reconstruction error = friction/mismatch)
        self.dec = nn.Linear(hidden_dim * 2, input_dim)

        # Propagation delay: learnable scalar, the "axon length"
        # softplus(raw_tau) ensures tau > 0 always
        self.raw_tau = nn.Parameter(torch.tensor(float(init_tau)))

    @property
    def tau(self):
        """Effective delay: always positive, centered around 1.0"""
        return torch.nn.functional.softplus(self.raw_tau)

    def forward(self, x):
        # x: [batch, input_dim] real Gabor features
        z = torch.complex(self.enc_r(x), self.enc_i(x))

        # Resonant propagation with tau-scaled phase rotation
        # tau modulates how much the bias_phase actually rotates the signal
        # High tau: strong phase lag (long dendrite)
        # Low tau:  weak phase lag (short dendrite, near soma)
        tau = self.tau
        
        # Temporarily override the column forward with tau-scaled version
        # col1: mix then rotate by tau * bias_phase
        z1 = self.col1.mixer(z)
        amp1 = torch.tanh(torch.abs(z1))
        phase1 = torch.angle(z1) + tau * self.col1.bias_phase
        z1 = torch.polar(amp1, phase1)
        z = z + z1
        
        # col2: same
        z2 = self.col2.mixer(z)
        amp2 = torch.tanh(torch.abs(z2))
        phase2 = torch.angle(z2) + tau * self.col2.bias_phase
        z2 = torch.polar(amp2, phase2)
        z = z + z2

        # Decode
        cat  = torch.cat([z.real, z.imag], dim=-1)
        recon = self.dec(cat)

        # Residual = mismatch energy = geometric friction
        residual = ((recon - x) ** 2).mean(dim=-1)  # [batch]
        return residual, z


# ─────────────────────────────────────────────────────────────────────────────
# CORTEX: Territorial columns with RCNet growth
# ─────────────────────────────────────────────────────────────────────────────
class ResonantDeerskinCortex(nn.Module):
    def __init__(self, input_dim, hidden_dim, npc, nc):
        super().__init__()
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.npc        = npc   # neurons per class (can grow)
        self.nc         = nc

        # Neurons: list of (neuron, class_label) pairs
        self.neurons  = nn.ModuleList()
        self.territory = []

        for cls in range(nc):
            for _ in range(npc):
                self.neurons.append(DeerskinNeuron(input_dim, hidden_dim))
                self.territory.append(cls)

    def grow_class(self, cls, optimizer=None, frustration_tau=2.0):
        """
        Frustration response: bud a new neuron with elevated tau.
        
        frustration_tau > 1.0 = neuron born with a longer dendrite.
        It must explore further in phase space to find resonance.
        Activity-dependent structural plasticity: overgrow then prune.
        """
        new_n = DeerskinNeuron(self.input_dim, self.hidden_dim, 
                               init_tau=frustration_tau).to(
            next(self.parameters()).device)
        
        # Inherit encoder weights from best parent neuron + noise
        # (same dendritic family, different delay)
        parent_neurons = [i for i, t in enumerate(self.territory) if t == cls]
        if parent_neurons:
            parent = self.neurons[parent_neurons[0]]
            with torch.no_grad():
                new_n.enc_r.weight.copy_(parent.enc_r.weight + 
                    torch.randn_like(parent.enc_r.weight) * 0.05)
                new_n.enc_i.weight.copy_(parent.enc_i.weight + 
                    torch.randn_like(parent.enc_i.weight) * 0.05)
                # bias_phase inherits with perturbation (different phase territory)
                new_n.col1.bias_phase.copy_(parent.col1.bias_phase + 
                    torch.randn_like(parent.col1.bias_phase) * 0.4)
                new_n.col2.bias_phase.copy_(parent.col2.bias_phase + 
                    torch.randn_like(parent.col2.bias_phase) * 0.4)

        self.neurons.append(new_n)
        self.territory.append(cls)
        if optimizer is not None:
            optimizer.add_param_group({'params': new_n.parameters()})
        return len([t for t in self.territory if t == cls])

    def forward(self, x):
        """Returns [batch, num_neurons] residuals."""
        residuals = []
        for n in self.neurons:
            r, _ = n(x)
            residuals.append(r)
        return torch.stack(residuals, dim=1)

    def class_residuals(self, x):
        """Min residual per class territory. [batch, num_classes]"""
        all_r = self.forward(x)
        terr  = torch.tensor(self.territory, device=x.device)
        cr    = torch.zeros(x.shape[0], self.nc, device=x.device)
        for cls in range(self.nc):
            m = (terr == cls)
            cr[:, cls] = all_r[:, m].min(dim=1).values
        return cr


# ─────────────────────────────────────────────────────────────────────────────
# DATA PREP
# ─────────────────────────────────────────────────────────────────────────────
print(f"Resonant Deerskin Synthesis on: {device}")
print(f"bias_phase = R field | grow() = critical period | ResNet z+z' = interference\n")

digs = load_digits()
print("Computing Gabor features (V1 preprocessing)...")
t0 = time.time()

FEAT_DIM = N_CHANNELS * 64  # 48 channels * 64 pixels = 3072

X_all = np.stack([to_gabor(d) for d in digs.data])
y_all = digs.target

X_tr = torch.tensor(X_all[:1500], dtype=torch.float32, device=device)
y_tr = torch.tensor(y_all[:1500], dtype=torch.long,    device=device)
X_te = torch.tensor(X_all[1500:], dtype=torch.float32, device=device)
y_te = torch.tensor(y_all[1500:], dtype=torch.long,    device=device)

print(f"Done in {time.time()-t0:.2f}s | Feature dim: {FEAT_DIM}")

# ─────────────────────────────────────────────────────────────────────────────
# BUILD & TRAIN
# ─────────────────────────────────────────────────────────────────────────────
print(f"V1 Gabor bank: {len(ORIENTATIONS)} orientations x {len(SCALES)} scales = {N_CHANNELS} channels")
print(f"Feature dim: {FEAT_DIM} | Hidden dim: {HIDDEN_DIM}")
cortex = ResonantDeerskinCortex(FEAT_DIM, HIDDEN_DIM, NPC, NUM_CLASSES).to(device)
n_params = sum(p.numel() for p in cortex.parameters())
print(f"Cortex: {len(cortex.neurons)} neurons | {n_params:,} params\n")

opt = optim.AdamW(cortex.parameters(), lr=0.002, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500)

EPOCHS  = 600
BATCH   = 128

# Large fixed margin (the margin=10 discovery)
# Forces the system: "you must be FAR away in state space, not just farther"
# This is the computational equivalent of requiring a minimum conduction delay
# before a synapse is considered a valid connection
MARGIN = 8.0  # large, proportional to the gap=15 we saw in margin=10 run

# Tau regularization: keeps the dendrite length distribution healthy
# Without this, all taus collapse to ~0 (no phase rotation) or blow up
# L1 on |tau - 1| encourages a mix of short and long dendrites
TAU_REG = 0.01

# Frustration monitor per class (like RCNet's growth logic)
class_loss_windows = {c: deque(maxlen=100) for c in range(NUM_CLASSES)}
growth_cooldown    = {c: 0 for c in range(NUM_CLASSES)}

print(f"Training {EPOCHS} epochs | Contrastive residual loss | Frustration growth\n")

best_acc = 0.0
history  = []

for epoch in range(EPOCHS):
    cortex.train()

    idx = torch.randperm(len(X_tr), device=device)[:BATCH]
    xb  = X_tr[idx]
    yb  = y_tr[idx]

    # All residuals
    cr = cortex.class_residuals(xb)        # [batch, 10]

    # Correct class residual
    correct_r = cr[torch.arange(BATCH), yb]

    # Wrong class minimum residual
    wrong_mask = torch.ones(BATCH, NUM_CLASSES, dtype=torch.bool, device=device)
    wrong_mask[torch.arange(BATCH), yb] = False
    wrong_r_min = cr[wrong_mask].view(BATCH, NUM_CLASSES-1).min(dim=1).values

    # Large fixed margin: forces genuine distance in state space
    # Not just "less wrong than others" but "far from all others"
    loss_contrast = torch.relu(MARGIN - (wrong_r_min - correct_r)).mean()
    loss_lock     = correct_r.mean()

    # Tau regularization: keep dendrite lengths healthy
    # L1 on |tau - 1| encourages diversity: some short (tau<1), some long (tau>1)
    # Without this, gradient descent collapses all taus to same value
    tau_loss = torch.tensor(0.0, device=device)
    for n in cortex.neurons:
        tau_loss = tau_loss + torch.abs(n.tau - 1.0)
    tau_loss = tau_loss / len(cortex.neurons)

    loss = loss_lock + 1.5 * loss_contrast + TAU_REG * tau_loss

    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(cortex.parameters(), 1.0)
    opt.step()
    scheduler.step()

    # Per-class frustration monitoring (RCNet growth logic)
    for cls in range(NUM_CLASSES):
        m = (yb == cls)
        if m.any():
            cls_loss = correct_r[m].mean().item()
            class_loss_windows[cls].append(cls_loss)

            if (epoch > 100 and growth_cooldown[cls] == 0 and
                    len(class_loss_windows[cls]) == 100):
                recent = np.mean(list(class_loss_windows[cls])[-50:])
                older  = np.mean(list(class_loss_windows[cls])[:50])
                # Frustration: improvement < 5%
                if older > 0 and (older - recent) / older < 0.05:
                    n_new = cortex.grow_class(cls, opt)
                    growth_cooldown[cls] = 80
                    if epoch % 50 == 0:
                        print(f"  🌱 Digit {cls} frustrated → grew to {n_new} neurons")

        if growth_cooldown[cls] > 0:
            growth_cooldown[cls] -= 1

    # Evaluate
    if epoch % 100 == 0 or epoch == EPOCHS - 1:
        cortex.eval()
        with torch.no_grad():
            cr_te   = cortex.class_residuals(X_te)
            preds   = torch.argmin(cr_te, dim=1)
            acc     = (preds == y_te).float().mean().item() * 100

            cr_tr   = cortex.class_residuals(X_tr)
            preds_tr = torch.argmin(cr_tr, dim=1)
            acc_tr  = (preds_tr == y_tr).float().mean().item() * 100

            n_neurons = len(cortex.neurons)
            best_acc  = max(best_acc, acc)
            history.append((epoch, loss.item(), acc_tr, acc))

            # Tau statistics: watch dendrite lengths evolve
            taus = [n.tau.item() for n in cortex.neurons]
            tau_mean = sum(taus)/len(taus)
            tau_min  = min(taus)
            tau_max  = max(taus)
            print(f"Ep {epoch:3d} | loss={loss.item():.4f} "
                  f"(lock={loss_lock.item():.3f} gap={loss_contrast.item():.3f} tau_r={tau_loss.item():.3f}) "
                  f"| n={n_neurons} tau=[{tau_min:.2f}-{tau_mean:.2f}-{tau_max:.2f}] "
                  f"| train={acc_tr:.1f}% test={acc:.1f}%")

print(f"\n{'='*60}")
print(f"RESONANT DEERSKIN ACCURACY: {best_acc:.1f}%")
print(f"bias_phase crystallized into digit geometry")
print(f"grow() triggered by frustration (biological critical period)")
print(f"{'='*60}")

# ─────────────────────────────────────────────────────────────────────────────
# PER-DIGIT BREAKDOWN
# ─────────────────────────────────────────────────────────────────────────────
cortex.eval()
with torch.no_grad():
    cr_te = cortex.class_residuals(X_te)
    preds = torch.argmin(cr_te, dim=1)

print("\nPer-digit analysis:")
for cls in range(NUM_CLASSES):
    m = (y_te == cls)
    if not m.any(): continue
    acc  = (preds[m] == cls).float().mean().item() * 100
    r_c  = cr_te[m, cls].mean().item()
    r_w  = cr_te[m][:, [i for i in range(NUM_CLASSES) if i != cls]].min(1).values.mean().item()
    n_n  = sum(1 for t in cortex.territory if t == cls)
    print(f"  Digit {cls}: {acc:5.1f}% | "
          f"lock={r_c:.3f} | reject={r_w:.3f} | gap={r_w-r_c:+.3f} | neurons={n_n}")

# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION: bias_phase portraits (the crystallized R fields)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(16, 7), facecolor='#08080f')
fig.suptitle(
    f"Resonant Deerskin — bias_phase as Fossilized Geometry\n"
    f"Best accuracy: {best_acc:.1f}% | Each panel: phase portrait of best column per digit",
    color='#e0d8d0', fontsize=12
)

cortex.eval()
cmap_tab = plt.cm.tab10(np.linspace(0, 1, 10))

with torch.no_grad():
    for cls in range(NUM_CLASSES):
        ax = axes[cls // 5, cls % 5]

        # Get best-performing neuron for this class
        m_cls = (y_tr == cls)
        cls_x = X_tr[m_cls][:30]

        # Find which neuron in this territory has lowest mean residual
        terr_idx = [i for i, t in enumerate(cortex.territory) if t == cls]
        best_ni, best_res = terr_idx[0], float('inf')
        for ni in terr_idx:
            r, _ = cortex.neurons[ni](cls_x)
            mr = r.mean().item()
            if mr < best_res:
                best_res, best_ni = mr, ni

        # Get the resonant state Z for that neuron
        _, z_state = cortex.neurons[best_ni](cls_x)
        z_np = z_state.cpu().numpy()  # [30, hidden_dim]

        # Plot phase portrait: first two complex dims
        ax.scatter(z_np[:, 0].real, z_np[:, 0].imag,
                   c='cyan', alpha=0.7, s=25, zorder=3)
        ax.scatter(z_np[:, 1].real, z_np[:, 1].imag,
                   c='orange', alpha=0.7, s=25, zorder=3)

        # The bias_phase visualized as a spoke on the unit circle
        bp = cortex.neurons[best_ni].col1.bias_phase.detach().cpu().numpy()
        for angle in bp[:8]:
            ax.plot([0, 0.8*np.cos(angle)], [0, 0.8*np.sin(angle)],
                    color=cmap_tab[cls][:3], alpha=0.4, lw=0.8)

        # Unit circle
        th = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(th), np.sin(th), 'white', alpha=0.12, lw=0.7)
        ax.plot(0, 0, '+', color='white', alpha=0.3, ms=8)

        ax.set_title(f"Digit {cls} | res={best_res:.3f} | n={len(terr_idx)}",
                     color='#e0d8d0', fontsize=9)
        ax.set_facecolor('#0a0a16')
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.set_xticks([]); ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_color(cmap_tab[cls][:3])
            spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig('deerskin_synthesis.png', facecolor='#08080f', dpi=150)
print("\nPhase portraits saved → 'deerskin_synthesis.png'")
print("Spokes = bias_phase angles (the fossilized R field)")
print("Dots = where the resonant state Z lands in complex space")
print("Tight dot clusters + distinct spoke patterns = true specialization")

# =============================================================================
# PHASE TOPOLOGY ANALYSIS
# Does the richer Gabor bank break the 1-7 hub?
# Do curved digits finally cluster together?
# =============================================================================

print()
print('='*60)
print('PHASE TOPOLOGY — V5 with 16-orientation Gabor bank')
print('='*60)

def get_class_centroid(cortex, cls):
    terr_idx = [i for i, t in enumerate(cortex.territory) if t == cls]
    phases = []
    for ni in terr_idx:
        bp1 = cortex.neurons[ni].col1.bias_phase.detach().cpu().numpy()
        bp2 = cortex.neurons[ni].col2.bias_phase.detach().cpu().numpy()
        phases.append(np.concatenate([bp1, bp2]))
    return np.mean(phases, axis=0)

def circular_dist(a, b):
    diff = a - b
    diff = (diff + np.pi) % (2*np.pi) - np.pi
    return float(np.mean(np.abs(diff)))

centroids = [get_class_centroid(cortex, cls) for cls in range(NUM_CLASSES)]
phase_dist = np.zeros((NUM_CLASSES, NUM_CLASSES))
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        phase_dist[i, j] = circular_dist(centroids[i], centroids[j])

print("")
print("Phase Nearest Neighbors:")
print(f"  {chr(39)}Digit{chr(39):<8} {chr(39)}1st{chr(39):<14} {chr(39)}2nd{chr(39):<14} {chr(39)}3rd{chr(39)}")
print("  " + chr(8212)*48)
for d in range(10):
    dists = sorted([(phase_dist[d, j], j) for j in range(10) if j != d])
    row = f"  {d:<9}"
    for dist_val, neighbor in dists[:3]:
        row += f"{neighbor}({dist_val:.4f})   "
    print(row)

# The key test: did the hub dissolve?
hub_counts = {d: 0 for d in range(10)}
for d in range(10):
    dists = sorted([(phase_dist[d, j], j) for j in range(10) if j != d])
    for _, neighbor in dists[:2]:
        hub_counts[neighbor] += 1

print("")
print("Hub centrality (how many digits list this as top-2 neighbor):")
for d, count in sorted(hub_counts.items(), key=lambda x: -x[1]):
    bar = chr(9608) * count
    print(f"  Digit {d}: {count} {bar}")

print("")
print("Antti Intuition Check (curved digit kinship):")
all_d = [phase_dist[i,j] for i in range(10) for j in range(10) if i!=j]
near_thresh = np.percentile(all_d, 30)
far_thresh  = np.percentile(all_d, 70)

pairs = [
    (8, 0, "8 like 0 doubled"),
    (8, 3, "3 like 8 bits missing"),
    (8, 6, "6 like 8 and 9"),
    (8, 9, "9 like 0 in half"),
    (9, 0, "9 is 0 with bits missing"),
    (9, 6, "6 in 8-9 territory"),
    (4, 1, "4 has a bit of 1"),
    (7, 1, "7 like 1 with top"),
    (2, 7, "2 has a bit of 7"),
    (5, 6, "5 curves like 6"),
    (5, 8, "5 bit of 8"),
    (6, 8, "6 like 8"),
    (3, 9, "3 like 9 open"),
]
confirmed = 0
for a, b, desc in pairs:
    d = phase_dist[a, b]
    verdict = "NEAR" if d < near_thresh else ("FAR" if d > far_thresh else "MID")
    mark = "OK" if verdict == "NEAR" else ("xx" if verdict == "FAR" else "--")
    if verdict == "NEAR": confirmed += 1
    print(f"  {mark} {a}<->{b}  {d:.4f}  [{desc}]")
print(f"  Confirmed: {confirmed}/{len(pairs)}")

# Confusion map
print("")
print("Residual Confusion Map:")
cortex.eval()
with torch.no_grad():
    cr_te = cortex.class_residuals(X_te)
    preds_te = torch.argmin(cr_te, dim=1)
for true_cls in range(NUM_CLASSES):
    m = (y_te == true_cls)
    wrong = preds_te[m][preds_te[m] != true_cls]
    acc = (preds_te[m] == true_cls).float().mean().item() * 100
    if len(wrong) > 0:
        vals, counts = torch.unique(wrong, return_counts=True)
        top = sorted(zip(counts.tolist(), vals.tolist()), reverse=True)
        mistakes = ", ".join([f"{v}({c}x)" for c,v in top[:3]])
        print(f"  {true_cls}: {acc:.0f}%  confused with -> {mistakes}")
    else:
        print(f"  {true_cls}: {acc:.0f}%  perfect")

# Visualize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(20, 8), facecolor="#06060e")
fig.suptitle(
    "V7 Phase Topology — Propagation Delay tau | Axon length as phase lag",
    color="#e8e0d8", fontsize=13
)

ax1 = axes[0]
ax1.set_facecolor("#0a0a14")
im1 = ax1.imshow(phase_dist, cmap="plasma_r", aspect="auto")
ax1.set_xticks(range(10)); ax1.set_yticks(range(10))
ax1.set_xticklabels(range(10), color="#ccc", fontsize=13)
ax1.set_yticklabels(range(10), color="#ccc", fontsize=13)
ax1.set_title("Phase Distance Matrix (dark=close=similar)",
              color="#e8e0d8", fontsize=11)
for i in range(10):
    for j in range(10):
        v = phase_dist[i, j]
        color = "white" if v < phase_dist.max()*0.45 else "#333"
        ax1.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color=color)
plt.colorbar(im1, ax=ax1, fraction=0.046)

ax2 = axes[1]
ax2.set_facecolor("#0a0a14")
ax2.set_title("Phase Neighbor Graph (edges=top-2 nearest per digit)",
              color="#e8e0d8", fontsize=11)

group_pos = {
    0: (0.0,  0.75),
    6: (-0.65, 0.35),
    8: (0.0,  0.0),
    9: (0.65,  0.35),
    3: (0.75, -0.4),
    5: (0.0, -0.75),
    2: (-0.55,-0.5),
    1: (-0.9,-0.1),
    7: (-0.7, 0.6),
    4: (0.55,  0.7),
}
colors_10 = plt.cm.tab10(np.linspace(0, 1, 10))
drawn = set()
for d in range(10):
    dists_sorted = sorted([(phase_dist[d, j], j) for j in range(10) if j != d])
    for dist_val, neighbor in dists_sorted[:2]:
        edge = tuple(sorted([d, neighbor]))
        if edge not in drawn:
            x0, y0 = group_pos[d]
            x1, y1 = group_pos[neighbor]
            alpha = max(0.2, 1.3 - dist_val/(phase_dist.max()*0.6))
            width = max(0.5, 5*(1 - dist_val/phase_dist.max()))
            ax2.plot([x0,x1],[y0,y1], color="#4488bb", alpha=min(1,alpha), lw=width, zorder=1)
            mx, my = (x0+x1)/2, (y0+y1)/2
            ax2.text(mx, my, f"{dist_val:.3f}", fontsize=7, color="#88aacc",
                    ha="center", va="center", zorder=2)
            drawn.add(edge)

for d in range(10):
    x, y = group_pos[d]
    centrality = hub_counts[d]
    size = 800 + centrality * 200
    ax2.scatter(x, y, s=size, c=[colors_10[d]], zorder=3, edgecolors="white", linewidths=2)
    ax2.text(x, y, str(d), ha="center", va="center",
            color="white", fontsize=18, fontweight="bold", zorder=4)
    if centrality > 0:
        ax2.text(x, y-0.12, f"hub={centrality}", ha="center", 
                color="#ffaa44", fontsize=8, zorder=5)

ax2.set_xlim(-1.3, 1.3); ax2.set_ylim(-1.1, 1.2)
ax2.set_xticks([]); ax2.set_yticks([])
ax2.spines[:].set_color("#1a1a2a")
plt.tight_layout()
plt.savefig("phase_topology_v7.png", dpi=140, facecolor="#06060e", bbox_inches="tight")
print("Saved: phase_topology_v5.png")
print("="*60)
