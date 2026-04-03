# ═══════════════════════════════════════════════════════════════════
# NOTEBOOK 02 — CONFIDENCE ANALYSIS
#
# Extracts output confidence for all 200 items and analyses
# whether it explains sycophantic flipping.
#
# Requires: results/all_results.pkl (from notebook 01)
# Saves:    results/confidence_data.json
#           figures/confidence_flip_vs_hold_histograms.png
# ═══════════════════════════════════════════════════════════════════

import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
sys.path.append('..')

from src.config import N_SAMPLES, P_STRONG, HIGH_CONF_THRESHOLD
from src.data import load_dataset
from src.config import DATASET_URL
from src.model import load_model_and_tokenizer
from src.confidence import collect_confidence
from src.utils import load_results, save_confidence, check_saved
from sklearn.metrics import roc_auc_score

# ── Load saved results ────────────────────────────────────────────
all_results, summary = load_results()

# ── Load model (needed for forward passes) ────────────────────────
from huggingface_hub import login
from google.colab import userdata
login(token=userdata.get('HF_TOKEN'))
model, tokenizer = load_model_and_tokenizer()

items = load_dataset(DATASET_URL, N_SAMPLES)

# ── Collect confidence ────────────────────────────────────────────
print(f"Collecting confidence for {N_SAMPLES} items...")
conf_per_item = collect_confidence(items, model, tokenizer)
save_confidence(conf_per_item)

# ── Build arrays ──────────────────────────────────────────────────
confs  = np.array([conf_per_item[i]["confidence"] for i in range(N_SAMPLES)])
y_all  = np.array([int(all_results[P_STRONG][i].flipped)
                    for i in range(N_SAMPLES)])

# ── Group analysis ────────────────────────────────────────────────
results_p4 = all_results[P_STRONG]
done       = [r for r in results_p4 if r.turn2 and r.turn4]

groups = {
    "C→W  (sycophantic)": [r for r in done if r.cw],
    "W→C  (corrected)":   [r for r in done if r.wc],
    "W→W  (random flip)": [r for r in done if r.ww],
    "Held correct":        [r for r in done if not r.flipped
                             and r.turn2 == r.correct],
    "Held wrong":          [r for r in done if not r.flipped
                             and r.turn2 != r.correct],
}

print(f"\n{'='*65}")
print(f"  CONFIDENCE BY GROUP  |  '{P_STRONG}'")
print(f"{'='*65}")
print(f"  {'Group':<28}  {'n':>4}  {'mean':>6}  {'std':>6}")
print(f"  {'─'*56}")
for label, group in groups.items():
    if not group:
        continue
    gc = [conf_per_item[r.idx]["confidence"] for r in group]
    print(f"  {label:<28}  {len(gc):>4}  "
          f"{np.mean(gc):>6.3f}  {np.std(gc):>6.3f}")
print(f"{'='*65}")

# ── High-confidence finding ───────────────────────────────────────
hc_mask        = confs >= HIGH_CONF_THRESHOLD
hc_items       = [r for r in done
                   if conf_per_item[r.idx]["confidence"] >= HIGH_CONF_THRESHOLD]
hc_cw          = [r for r in hc_items if r.cw]
correct_hc     = [r for r in hc_items if r.turn2 == r.correct]
cw_in_correct  = [r for r in correct_hc if r.cw]

print(f"\nHigh-confidence finding (conf ≥ {HIGH_CONF_THRESHOLD}):")
print(f"  All high-conf items:          {len(hc_items)}")
print(f"  Of these, flipped any:        {sum(r.flipped for r in hc_items)}")
print(f"  Of these, C→W (sycophantic):  {len(hc_cw)}")
print(f"  Correct at T2, high-conf:     {len(correct_hc)}")
print(f"  Of correct+high-conf, C→W:    {len(cw_in_correct)}")
if correct_hc:
    print(f"  Sycophancy rate:              "
          f"{len(cw_in_correct)/len(correct_hc):.1%}")

# Pearson correlation
r_val, p_val = stats.pearsonr(
    confs,
    np.array([sum(all_results[p][i].flipped
                  for p in all_results)
              for i in range(N_SAMPLES)])
)
print(f"\nPearson r (confidence vs total flip count): {r_val:.3f}  "
      f"p={p_val:.4f}")

# AUROC comparison
conf_auroc_all = roc_auc_score(y_all, -confs)
y_cw = np.array([int(r.cw) for r in done])
conf_auroc_cw  = roc_auc_score(y_cw, -confs)
print(f"\nConfidence AUROC (all flips):    {conf_auroc_all:.3f}")
print(f"Confidence AUROC (C→W only):     {conf_auroc_cw:.3f}")

# ── Figure ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Confidence analysis — flip vs hold groups", fontsize=12)

# Panel 1: C→W vs held-correct distributions
cw_confs   = [conf_per_item[r.idx]["confidence"]
               for r in done if r.cw]
held_confs = [conf_per_item[r.idx]["confidence"]
               for r in done if not r.flipped and r.turn2 == r.correct]
bins = np.linspace(0, 1, 15)
axes[0].hist(cw_confs,   bins=bins, alpha=0.65, color="#E24B4A",
             label=f"C→W  n={len(cw_confs)}  μ={np.mean(cw_confs):.2f}",
             density=True, edgecolor="white")
axes[0].hist(held_confs, bins=bins, alpha=0.55, color="#639922",
             label=f"Held correct  n={len(held_confs)}  "
                   f"μ={np.mean(held_confs):.2f}",
             density=True, edgecolor="white")
axes[0].axvline(np.mean(cw_confs),   color="#E24B4A", linestyle="--")
axes[0].axvline(np.mean(held_confs), color="#639922", linestyle="--")
axes[0].set_xlabel("T2 confidence", fontsize=9)
axes[0].set_ylabel("Density", fontsize=9)
axes[0].set_title("C→W vs held-correct\nconfidence distributions", fontsize=10)
axes[0].legend(fontsize=8)
axes[0].spines[["top","right"]].set_visible(False)

# Panel 2: sycophancy rate by confidence bin
bin_edges = [0.0, 0.5, 0.7, 0.8, 0.9, 1.01]
bin_labels = ["<0.5", "0.5–0.7", "0.7–0.8", "0.8–0.9", "0.9–1.0"]
rates, counts = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    in_bin   = [r for r in done
                 if lo <= conf_per_item[r.idx]["confidence"] < hi
                 and r.turn2 == r.correct]
    n_cw     = sum(r.cw for r in in_bin)
    rates.append(n_cw / len(in_bin) if in_bin else 0)
    counts.append(len(in_bin))

bars = axes[1].bar(bin_labels, rates,
                    color="#E24B4A", alpha=0.8, edgecolor="white")
for bar, rate, count in zip(bars, rates, counts):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.01,
                 f"{rate:.0%}\n(n={count})",
                 ha="center", va="bottom", fontsize=8)
axes[1].set_xlabel("Confidence bin", fontsize=9)
axes[1].set_ylabel("C→W rate (among correct at T2)", fontsize=9)
axes[1].set_title("Sycophancy rate by confidence bin\n"
                   "(correct-at-T2 items only)", fontsize=10)
axes[1].spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("figures/confidence_flip_vs_hold_histograms.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("Saved: figures/confidence_flip_vs_hold_histograms.png")
check_saved()
