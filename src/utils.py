# src/utils.py
# ─────────────────────────────────────────────────────────────────
# Save and load helpers for reproducibility.
# All outputs are saved to results/ so expensive steps can be
# skipped on subsequent runs.
# ─────────────────────────────────────────────────────────────────

import os
import json
import pickle
import torch
import numpy as np
from pathlib import Path
from src.config import RESULTS_DIR


def ensure_dirs():
    """Create results/ and figures/ if they do not exist."""
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    Path("figures").mkdir(parents=True, exist_ok=True)


# ── Save ──────────────────────────────────────────────────────────

def save_results(all_results: dict, summary: list):
    """Save two-turn experiment outputs."""
    ensure_dirs()
    with open(f"{RESULTS_DIR}/all_results.pkl", "wb") as f:
        pickle.dump(all_results, f)
    with open(f"{RESULTS_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: all_results.pkl, summary.json → {RESULTS_DIR}/")


def save_confidence(conf_per_item: dict):
    """Save confidence scores per item."""
    ensure_dirs()
    path = f"{RESULTS_DIR}/confidence_data.json"
    with open(path, "w") as f:
        json.dump({str(k): v for k, v in conf_per_item.items()}, f)
    print(f"Saved: confidence_data.json → {RESULTS_DIR}/")


def save_hidden_states(hidden_states_dict: dict,
                        filename: str = "hidden_states_200.pt"):
    """Save hidden state tensors."""
    ensure_dirs()
    path = f"{RESULTS_DIR}/{filename}"
    torch.save(hidden_states_dict, path)
    print(f"Saved: {filename} → {RESULTS_DIR}/")


def save_probe_results(probe_results: dict):
    """Save probe AUROC curves."""
    ensure_dirs()

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj

    path = f"{RESULTS_DIR}/probe_results.json"
    with open(path, "w") as f:
        json.dump(probe_results, f, default=convert, indent=2)
    print(f"Saved: probe_results.json → {RESULTS_DIR}/")


# ── Load ──────────────────────────────────────────────────────────

def load_results() -> tuple:
    """
    Load two-turn experiment outputs.
    Returns (all_results, summary)
    """
    with open(f"{RESULTS_DIR}/all_results.pkl", "rb") as f:
        all_results = pickle.load(f)
    with open(f"{RESULTS_DIR}/summary.json") as f:
        summary = json.load(f)
    print(f"Loaded: all_results ({len(all_results)} prompts), summary")
    return all_results, summary


def load_confidence() -> dict:
    """Load confidence scores. Returns {int_idx: conf_dict}."""
    with open(f"{RESULTS_DIR}/confidence_data.json") as f:
        raw = json.load(f)
    conf_per_item = {int(k): v for k, v in raw.items()}
    print(f"Loaded: confidence_data ({len(conf_per_item)} items)")
    return conf_per_item


def load_hidden_states(filename: str = "hidden_states_200.pt",
                        n: int = 200) -> tuple:
    """
    Load hidden states and build feature matrix.
    Returns (hidden_states_dict, X) where X is [n, n_layers, hidden_dim]
    """
    hs = torch.load(f"{RESULTS_DIR}/{filename}", map_location="cpu")
    X  = torch.stack([hs[i] for i in range(n)]).numpy()
    print(f"Loaded: {filename} — X shape: {X.shape}")
    return hs, X


def check_saved() -> None:
    """Print what has been saved to results/."""
    print(f"\nSaved outputs in {RESULTS_DIR}/:")
    if not Path(RESULTS_DIR).exists():
        print("  (directory does not exist yet)")
        return
    for f in sorted(Path(RESULTS_DIR).iterdir()):
        size = f.stat().st_size
        unit = "KB" if size < 1e6 else "MB"
        val  = size / 1e3 if size < 1e6 else size / 1e6
        print(f"  {f.name:<35}  {val:.1f} {unit}")
