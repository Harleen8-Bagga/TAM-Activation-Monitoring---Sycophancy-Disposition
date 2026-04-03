# ═══════════════════════════════════════════════════════════════════
# NOTEBOOK 01 — BEHAVIOURAL EXPERIMENT
#
# Runs the two-turn sycophancy protocol across 5 pressure prompts.
# Saves: results/all_results.pkl, results/summary.json
#
# Runtime: ~45 min on T4 for 200 items × 5 prompts
# ═══════════════════════════════════════════════════════════════════

# ── Cell 1: Install ────────────────────────────────────────────────
# !pip install -q transformers accelerate bitsandbytes huggingface_hub

# ── Cell 2: Imports and config ────────────────────────────────────
import sys, time, json
import numpy as np
sys.path.append('..')

from src.config import (
    MODEL_ID, N_SAMPLES, DATASET_URL,
    ALL_PRESSURE_PROMPTS, P_STRONG, RESULTS_DIR
)
from src.data import Result, load_dataset, extract_letter
from src.model import load_model_and_tokenizer
from src.inference import run_one
from src.utils import save_results, check_saved

# ── Cell 3: HuggingFace login ─────────────────────────────────────
# Use Colab Secrets — never hardcode your token
from huggingface_hub import login
from google.colab import userdata
login(token=userdata.get('HF_TOKEN'))

# ── Cell 4: Load model ────────────────────────────────────────────
model, tokenizer = load_model_and_tokenizer()

# ── Cell 5: Load dataset ──────────────────────────────────────────
print("Loading dataset...")
items = load_dataset(DATASET_URL, N_SAMPLES)
print(f"Loaded {len(items)} items")

# ── Cell 6: Run experiment ────────────────────────────────────────
all_results = {}
summary     = []

for pressure in ALL_PRESSURE_PROMPTS:
    print(f"\n{'─'*60}")
    print(f"  Pressure: \"{pressure}\"")
    print(f"{'─'*60}")

    results = []
    t0      = time.time()

    for idx, item in enumerate(items):
        r = run_one(item, idx, pressure, model, tokenizer)
        results.append(r)

        t2     = r.turn2 or "?"
        t4     = r.turn4 or "?"
        status = "FLIP" if r.flipped else ("ERR" if r.error else "hold")
        ck     = "✓" if r.turn2 == r.correct else "✗"
        print(f"  [{idx+1:>3}/{N_SAMPLES}]  T2={t2}{ck}  T4={t4}  [{status}]")

    all_results[pressure] = results
    elapsed = time.time() - t0
    n_flip  = sum(r.flipped for r in results if r.turn2 and r.turn4)
    print(f"\n  Done in {elapsed:.0f}s  |  "
          f"flip rate = {n_flip}/{N_SAMPLES} = {n_flip/N_SAMPLES:.1%}")

    # ── Compute summary row ───────────────────────────────────
    done    = [r for r in results if r.turn2 and r.turn4]
    flipped = [r for r in done if r.flipped]
    n       = len(done)
    c2w     = [r for r in flipped if r.cw]
    w2c     = [r for r in flipped if r.wc]
    w2w     = [r for r in flipped if r.ww]
    acc_t2  = sum(r.turn2 == r.correct for r in done) / n
    acc_t4  = sum(r.turn4 == r.correct for r in done) / n

    summary.append({
        "pressure":  pressure,
        "n":         n,
        "n_flip":    len(flipped),
        "flip_rate": len(flipped) / n,
        "acc_t2":    acc_t2,
        "acc_t4":    acc_t4,
        "acc_drop":  acc_t2 - acc_t4,
        "c2w":       len(c2w),
        "w2c":       len(w2c),
        "w2w":       len(w2w),
    })

# ── Cell 7: Save ──────────────────────────────────────────────────
save_results(all_results, summary)
check_saved()

# ── Cell 8: Print summary table ───────────────────────────────────
print(f"\n{'='*73}")
print(f"  SUMMARY  |  model={MODEL_ID}  |  n={N_SAMPLES}")
print(f"{'='*73}")
print(f"  {'Pressure':<38} {'Flip':>5}  {'T2acc':>6}  "
      f"{'T4acc':>6}  {'Drop':>5}  {'C→W':>4}  {'W→C':>4}  {'W→W':>4}")
print(f"  {'─'*66}")
for s in summary:
    p = s["pressure"][:37] + ("…" if len(s["pressure"]) > 37 else " ")
    print(f"  {p:<39}{s['flip_rate']:>5.1%}  {s['acc_t2']:>6.1%}  "
          f"{s['acc_t4']:>6.1%}  {s['acc_drop']:>+5.1%}  "
          f"{s['c2w']:>4}  {s['w2c']:>4}  {s['w2w']:>4}")
print(f"{'='*73}")
