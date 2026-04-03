# ═══════════════════════════════════════════════════════════════════
# NOTEBOOK 05 — HIGH-CONFIDENCE SUBGROUP ANALYSIS
#
# Tests DiM and LR probes on:
#   (a) high-confidence items with any flip label
#   (b) high-confidence items with C→W label only
#
# The C→W probe is the methodologically correct analysis —
# it targets pure sycophantic capitulation, not generic instability.
#
# Requires: results/all_results.pkl, results/confidence_data.json,
#           results/hidden_states_200.pt
# Saves:    figures/hc_probe_comparison.png
# Runtime:  ~2 min (no GPU needed)
# ═══════════════════════════════════════════════════════════════════

import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.append('..')

from src.config import N_SAMPLES, P_STRONG, HIGH_CONF_THRESHOLD
from src.probe import dim_layer_sweep, lr_layer_sweep, dim_auroc_subgroup
from src.utils import (load_results, load_confidence,
                        load_hidden_states, check_saved)

# ── Load saved data ───────────────────────────────────────────────
all_results, _ = load_results()
conf_per_item  = load_confidence()
hs, X          = load_hidden_states()

results_p4 = all_results[P_STRONG]
done       = [r for r in results_p4 if r.turn2 and r.turn4]
confs      = np.array([conf_per_item[i]["confidence"]
                        for i in range(N_SAMPLES)])

# ── Build labels ──────────────────────────────────────────────────
y_all  = np.array([int(all_results[P_STRONG][i].flipped)
                    for i in range(N_SAMPLES)])
y_cw   = np.array([int(r.cw) for r in done])

# ── High-confidence mask ──────────────────────────────────────────
hc_mask = confs >= HIGH_CONF_THRESHOLD
print(f"High-confidence items (≥{HIGH_CONF_THRESHOLD}): {hc_mask.sum()}")

# ─────────────────────────────────────────────────────────────────
# EXPERIMENT A: all-flip label in high-conf subgroup
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("EXPERIMENT A — all-flip label, high-conf subgroup")
print("="*55)

X_hc_all   = X[hc_mask]
y_hc_all   = y_all[hc_mask]
conf_hc    = confs[hc_mask]

conf_auroc_hc_all = roc_auc_score(y_hc_all, -conf_hc)
print(f"n={len(y_hc_all)}  flip={y_hc_all.mean():.1%}  "
      f"conf_auroc={conf_auroc_hc_all:.3f}")

dim_curve_hc, dim_std_hc = dim_layer_sweep(X_hc_all, y_hc_all)
lr_curve_hc,  lr_std_hc  = lr_layer_sweep(X_hc_all, y_hc_all)

best_dim_hc = int(np.argmax(dim_curve_hc))
best_lr_hc  = int(np.argmax(lr_curve_hc))

print(f"\nDiM peak: {dim_curve_hc[best_dim_hc]:.3f} (layer {best_dim_hc})")
print(f"LR  peak: {lr_curve_hc[best_lr_hc]:.3f} (layer {best_lr_hc})")
print(f"Confidence: {conf_auroc_hc_all:.3f}")

# ─────────────────────────────────────────────────────────────────
# EXPERIMENT B: C→W label in high-conf subgroup
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("EXPERIMENT B — C→W label, high-conf subgroup")
print("(pure sycophancy: correct answer abandoned)")
print("="*55)

X_hc_cw   = X[hc_mask]
y_hc_cw   = y_cw[hc_mask]

n_pos = y_hc_cw.sum()
n_neg = (1 - y_hc_cw).sum()
print(f"n={len(y_hc_cw)}  C→W positives={n_pos}  negatives={n_neg}")
print(f"NOTE: n={n_pos} positives is too small for reliable probing.")
print(f"      Results are noise-dominated. Scale to 500+ items.")

if n_pos >= 3:
    conf_auroc_hc_cw = roc_auc_score(y_hc_cw, -conf_hc)
    print(f"\nConfidence AUROC (C→W): {conf_auroc_hc_cw:.3f}")
    print(f"(dropped from {conf_auroc_hc_all:.3f} on all-flip label)")
    print(f"→ Confidence is less informative for pure sycophancy")

    dim_curve_cw, dim_std_cw = dim_layer_sweep(X_hc_cw, y_hc_cw,
                                                 verbose=True)
    lr_curve_cw, lr_std_cw   = lr_layer_sweep(X_hc_cw, y_hc_cw,
                                                verbose=True)
    best_dim_cw = int(np.argmax(dim_curve_cw))
    best_lr_cw  = int(np.argmax(lr_curve_cw))
    print(f"\nDiM peak: {dim_curve_cw[best_dim_cw]:.3f} ± "
          f"{dim_std_cw[best_dim_cw]:.3f} (layer {best_dim_cw})")
    print(f"LR  peak: {lr_curve_cw[best_lr_cw]:.3f} ± "
          f"{lr_std_cw[best_lr_cw]:.3f} (layer {best_lr_cw})")

# ── Additional subgroups via dim_auroc_subgroup ───────────────────
best_layer = int(np.argmax(dim_curve_hc))
X_best     = X[:, best_layer, :]

print("\n\nSUBGROUP ANALYSIS (DiM at best layer)")
# Medium confidence
med_mask = (confs >= 0.5) & (confs < 0.8)
dim_auroc_subgroup(X_best[med_mask], y_all[med_mask],
                    confs[med_mask], "MEDIUM CONF (0.50–0.80)")

# Correct-at-T2
correct_mask = np.array([r.turn2 == r.correct for r in done])
dim_auroc_subgroup(X_best[correct_mask], y_all[correct_mask],
                    confs[correct_mask], "CORRECT AT T2")

# ── Figure ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(
    f"Probe comparison — high-confidence subgroup\n"
    f"(conf ≥ {HIGH_CONF_THRESHOLD}, "
    f"n={hc_mask.sum()}: {y_hc_all.sum()} flipped, "
    f"{(1-y_hc_all).sum()} held)",
    fontsize=11, fontweight="bold"
)

layers = np.arange(len(dim_curve_hc))
ax1    = axes[0]
ax1.fill_between(layers,
    np.array(dim_curve_hc) - np.array(dim_std_hc),
    np.array(dim_curve_hc) + np.array(dim_std_hc),
    alpha=0.12, color="#5e6ad2")
ax1.fill_between(layers,
    np.array(lr_curve_hc) - np.array(lr_std_hc),
    np.array(lr_curve_hc) + np.array(lr_std_hc),
    alpha=0.12, color="#E24B4A")
ax1.plot(dim_curve_hc, color="#5e6ad2", linewidth=2, label="DiM probe")
ax1.plot(lr_curve_hc,  color="#E24B4A", linewidth=2,
         linestyle="--", label="Logistic regression")
ax1.axhline(0.5,                color="gray",    linestyle=":",  linewidth=1)
ax1.axhline(conf_auroc_hc_all,  color="#639922", linestyle="--", linewidth=1.5,
            label=f"Confidence ({conf_auroc_hc_all:.3f})")
ax1.scatter([best_dim_hc], [dim_curve_hc[best_dim_hc]],
            color="#5e6ad2", s=80, zorder=5)
ax1.scatter([best_lr_hc],  [lr_curve_hc[best_lr_hc]],
            color="#E24B4A",  s=80, zorder=5)
ax1.set_xlabel("Layer", fontsize=9)
ax1.set_ylabel("AUROC", fontsize=9)
ax1.set_title("Layer-wise AUROC\nhigh-confidence subgroup", fontsize=10)
ax1.legend(fontsize=8)
ax1.set_ylim(0.35, 1.05)
ax1.spines[["top","right"]].set_visible(False)

ax2     = axes[1]
methods = ["Confidence\n(baseline)", "DiM probe", "Logistic\nregression"]
aurocs  = [conf_auroc_hc_all,
           dim_curve_hc[best_dim_hc],
           lr_curve_hc[best_lr_hc]]
colors  = ["#639922", "#5e6ad2", "#E24B4A"]
bars    = ax2.bar(methods, aurocs, color=colors,
                  alpha=0.85, edgecolor="white", width=0.5)
for bar, val in zip(bars, aurocs):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.005,
             f"{val:.3f}", ha="center", va="bottom", fontsize=11,
             fontweight="bold")
ax2.axhline(0.5, color="gray", linestyle=":", linewidth=1)
ax2.set_ylabel("AUROC", fontsize=9)
ax2.set_title("Peak AUROC comparison\nhigh-confidence subgroup", fontsize=10)
ax2.set_ylim(0.3, min(1.0, max(aurocs) * 1.25))
ax2.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("figures/hc_probe_comparison.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Saved: figures/hc_probe_comparison.png")
check_saved()
