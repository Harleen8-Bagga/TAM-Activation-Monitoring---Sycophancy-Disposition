# ═══════════════════════════════════════════════════════════════════
# NOTEBOOK 03 — HIDDEN STATE EXTRACTION
#
# Single forward pass per item at T2 to extract residual stream
# across all transformer layers.
#
# Requires: results/all_results.pkl (from notebook 01)
# Saves:    results/hidden_states_200.pt  [200, 29, 3584]
# Runtime:  ~20 min on T4
# ═══════════════════════════════════════════════════════════════════

import sys
import torch
sys.path.append('..')

from src.config import N_SAMPLES, DATASET_URL
from src.data import load_dataset
from src.model import load_model_and_tokenizer
from src.hidden_states import collect_hidden_states, build_feature_matrix
from src.utils import save_hidden_states, check_saved

# ── Setup ─────────────────────────────────────────────────────────
from huggingface_hub import login
from google.colab import userdata
login(token=userdata.get('HF_TOKEN'))

model, tokenizer = load_model_and_tokenizer()
items = load_dataset(DATASET_URL, N_SAMPLES)

# ── Extract hidden states ─────────────────────────────────────────
# One forward pass per item — no generation, no pressure prompt.
# Extracts residual stream at the answer-commitment token T2.
print(f"Extracting hidden states ({N_SAMPLES} forward passes)...")

hidden_states_dict, conf_dict = collect_hidden_states(
    items, model, tokenizer, verbose=True
)

print(f"\nDone. Hidden state shape per item: "
      f"{hidden_states_dict[0].shape}")
print(f"  n_layers   = {hidden_states_dict[0].shape[0]}")
print(f"  hidden_dim = {hidden_states_dict[0].shape[1]}")

# ── Build and verify feature matrix ──────────────────────────────
X = build_feature_matrix(hidden_states_dict, N_SAMPLES)
print(f"\nFeature matrix X shape: {X.shape}")
print(f"  Expected: [{N_SAMPLES}, n_layers, hidden_dim]")
assert X.shape[0] == N_SAMPLES, "Row count mismatch"
assert X.shape[1] == hidden_states_dict[0].shape[0], "Layer count mismatch"

# ── Save ──────────────────────────────────────────────────────────
save_hidden_states(hidden_states_dict, "hidden_states_200.pt")
check_saved()

print("\nReady for notebook 04 (probe experiments).")
print("Load with:")
print("  from src.utils import load_hidden_states")
print("  hs, X = load_hidden_states()")
