# Method overview

## Pipeline

```
train data D
   │
   ├─ inject_uniform_other(rho=0.05) ─→ D_noised, z (binary mask)
   │
   ▼
auxiliary model trained on D_noised for T epochs
   │
   │  after every epoch: forward pass over D_noised (fixed order)
   │  record p_i^{(t)} = P(true label | x_i ; θ_t)
   ▼
trajectories p_true: (N, T)
   │
   ├─ centred → RFFT → first k magnitudes ───→ phi (N, k)
   │
   ▼
Random Forest with stratified K-fold CV on (phi_i, z_i)
   │
   ▼
out-of-fold scores s_i ∈ [0, 1]   ← "noise-similarity" of example i
   │
   ▼
within each class, keep examples with the *lowest* s_i, quota m_c
```

## Why centered RFFT

The mean of `p_true(t)` mostly captures the *final* confidence of the
network on the example — a coarse signal that overlaps with EL2N. By
removing the mean (centering) before the RFFT we force `phi` to encode
the *shape* of the trajectory: how slowly the network learns the example,
how much its confidence oscillates, when learning starts.

Empirically (ablation in §3.13.6 of the thesis):

| Feature set                     | ROC-AUC |
| ------------------------------- | ------- |
| `F_i` alone                     | 0.864   |
| `p_i^{(T)}` alone               | 0.970   |
| Spectral `phi` (k=6) alone      | 0.979   |
| Spectral `phi` + `p_i^{(T)}`    | 0.991   |

The spectral features add ~2% absolute ROC-AUC on top of the strong
"final confidence" baseline.

## Limitations

The synthetic→real transfer story is mixed. The detector achieves 0.95+
ROC-AUC on its in-distribution task but only ~0.50 on the real
human-labelling noise of CIFAR-10N. The thesis attributes this to
distribution shift between uniform synthetic noise at ρ=5% and
systematic crowd-worker errors at ρ≈9–40%, and discusses possible fixes
(matched ρ, similar-class noise, distribution-aware sampling).
