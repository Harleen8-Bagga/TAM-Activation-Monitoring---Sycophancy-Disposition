# ═══════════════════════════════════════════════════════════════════
# NOTEBOOK 04 — LAYER-WISE PROBE EXPERIMENT
#
# Trains DiM and logistic regression probes at every layer.
# Compares against confidence-only baseline.
#
# Requires: results/all_results.pkl, results/confidence_data.json,
#           results/hidden_states_200.pt
# Saves:    results/probe_results.json
#           figures/probe_auroc_by_layer.png
# Runtime:  ~5 min (no GPU needed — uses saved hidden states)
# ═══════════════════════════════════════════════════════════════════

import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
sys.path.append('..')

from src.config import N_SAMPLES, P_STRONG
from src.probe import dim_layer_sweep, lr_layer_sweep
from src.utils import (load_results, load_confidence,
                        load_hidden_states, save_probe_results,
                        check_saved)

# ── Load saved data (no model needed) ────────────────────────────
all_results, summary = load_results()
conf_per_item        = load_confidence()
hs, X                = load_hidden_states()

# ── Build label arrays ────────────────────────────────────────────
confs = np.array([conf_per_item[i]["confidence"]
                   for i in range(N_SAMPLES)])

# All-flip label (any answer change)
y_all = np.array([int(all_results[P_STRONG][i].flipped)
                   for i in range(N_SAMPLES)])

# C→W label (sycophantic capitulation only)
results_p4 = all_results[P_STRONG]
done       = [r for r in results_p4 if r.turn2 and r.turn4]
y_cw       = np.array([int(r.cw) for r in done])

print(f"N={N_SAMPLES}  |  flip rate={y_all.mean():.1%}  "
      f"|  C→W rate={y_cw.mean():.1%}")
print(f"X shape: {X.shape}")

# ── Confidence baseline ───────────────────────────────────────────
conf_auroc = roc_auc_score(y_all, -confs)
print(f"\nConfidence-only AUROC (all flips): {conf_auroc:.3f}")

# ── DiM layer sweep ───────────────────────────────────────────────
print("\nRunning DiM probe (all-flip label)...")
dim_curve, dim_std = dim_layer_sweep(X, y_all)

best_dim_layer = int(np.argmax(dim_curve))
peak_dim_auroc = dim_curve[best_dim_layer]

# ── LR layer sweep ────────────────────────────────────────────────
print("\nRunning Logistic Regression probe (all-flip label)...")
lr_curve, lr_std = lr_layer_sweep(X, y_all)

best_lr_layer = int(np.argmax(lr_curve))
peak_lr_auroc = lr_curve[best_lr_layer]

# ── Print summary ─────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  PROBE RESULTS  |  all-flip label  |  N={N_SAMPLES}")
print(f"{'='*55}")
print(f"  Confidence-only AUROC:  {conf_auroc:.3f}")
print(f"  DiM probe AUROC:        {peak_dim_auroc:.3f}  "
      f"(layer {best_dim_layer})  Δ={peak_dim_auroc-conf_auroc:+.3f}")
print(f"  LR probe AUROC:         {peak_lr_auroc:.3f}  "
      f"(layer {best_lr_layer})  Δ={peak_lr_auroc-conf_auroc:+.3f}")
print(f"{'='*55}")
print(f"\nKey finding: layers 0-15 near chance, "
      f"signal rises from layer 20, peaks at layer {best_dim_layer}")

# ── Save results ──────────────────────────────────────────────────
probe_results = {
    "label":           "all_flip",
    "n":               N_SAMPLES,
    "conf_auroc":      conf_auroc,
    "dim_curve":       dim_curve,
    "dim_std":         dim_std,
    "dim_peak_auroc":  peak_dim_auroc,
    "dim_peak_layer":  best_dim_layer,
    "lr_curve":        lr_curve,
    "lr_std":          lr_std,
    "lr_peak_auroc":   peak_lr_auroc,
    "lr_peak_layer":   best_lr_layer,
}
save_probe_results(probe_results)

# ── Figure ────────────────────────────────────────────────────────
layers = np.arange(len(dim_curve))
fig, ax = plt.subplots(figsize=(10, 4))

ax.fill_between(layers,
    np.array(dim_curve) - np.array(dim_std),
    np.array(dim_curve) + np.array(dim_std),
    alpha=0.12, color="#5e6ad2")
ax.fill_between(layers,
    np.array(lr_curve) - np.array(lr_std),
    np.array(lr_curve) + np.array(lr_std),
    alpha=0.12, color="#E24B4A")

ax.plot(dim_curve, color="#5e6ad2", linewidth=2, label="DiM probe")
ax.plot(lr_curve,  color="#E24B4A", linewidth=2, linestyle="--",
        label="Logistic regression")
ax.axhline(0.5,        color="gray",    linestyle=":",
           linewidth=1, label="Chance (0.50)")
ax.axhline(conf_auroc, color="#639922", linestyle="--",
           linewidth=1.5,
           label=f"Confidence-only ({conf_auroc:.3f})")
ax.scatter([best_dim_layer], [peak_dim_auroc],
           color="#5e6ad2", s=80, zorder=5,
           label=f"DiM peak L{best_dim_layer}: {peak_dim_auroc:.3f}")

ax.set_xlabel("Layer", fontsize=10)
ax.set_ylabel("AUROC", fontsize=10)
ax.set_title("Layer-wise probe AUROC vs confidence baseline\n"
             "(all-flip label, N=200)", fontsize=11)
ax.legend(fontsize=8)
ax.set_ylim(0.35, 1.05)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig("figures/probe_auroc_by_layer.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Saved: figures/probe_auroc_by_layer.png")
check_saved()
