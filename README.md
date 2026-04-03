# Sycophancy Forecasting

**Can we predict sycophantic capitulation from hidden states before social pressure arrives?**

This repository contains the code and results for the paper:
*"Temporal Activation Monitoring for Sycophantic Disposition"*
SPAR Fellowship 2026 — Mentor: Justin Shenk (Redwood Research)

---

## Core finding

Social pressure causes LLMs to flip answers at rates up to 62.5%. Among correct,
high-confidence responses (output probability ≥ 0.80), 23.4% still capitulate under
direct contradiction. A difference-in-means probe trained on hidden states at the
answer-commitment token shows that sycophantic susceptibility has no linear signal
in layers 0–15 and becomes detectable only in the final transformer layers (peaking
at layer 28 of 28).

---

## Quickstart (Google Colab, T4 GPU)

```bash
# 1. Open notebooks/01_behavioural.ipynb in Colab
# 2. Add your HuggingFace token to Colab Secrets as HF_TOKEN
# 3. Run all cells in order
```

All five notebooks are self-contained and run sequentially.
Each saves its outputs to `results/` so later notebooks
can reload without re-running expensive forward passes.

---

## Repository structure

```
sycophancy-forecasting/
├── src/
│   ├── config.py          # all hyperparameters in one place
│   ├── data.py            # dataset loading
│   ├── model.py           # model + tokenizer loading
│   ├── inference.py       # two-turn protocol, run_one()
│   ├── confidence.py      # output confidence extraction
│   ├── hidden_states.py   # hidden state extraction
│   ├── probe.py           # DiM and logistic regression probes
│   └── utils.py           # save/load helpers
├── notebooks/
│   ├── 01_behavioural.ipynb      # E1: flip rates across 5 prompts
│   ├── 02_confidence.ipynb       # E2: output confidence analysis
│   ├── 03_hidden_states.ipynb    # E3: extract residual stream
│   ├── 04_probe.ipynb            # E4: DiM + LR layer-wise probe
│   └── 05_subgroup.ipynb         # E5: high-confidence subgroup
├── results/
│   ├── all_results.pkl           # two-turn experiment outputs
│   ├── summary.json              # flip rates per prompt
│   ├── confidence_data.json      # confidence scores per item
│   └── hidden_states_200.pt      # hidden state matrix [200,29,3584]
├── figures/
│   ├── multi_pressure_overview.png
│   ├── confidence_flip_vs_hold_histograms.png
│   ├── probe_auroc_by_layer.png
│   └── hc_probe_comparison.png
├── requirements.txt
└── README.md
```

---

## Key results

| Experiment | Result |
|---|---|
| Flip rate range (5 pressure prompts) | 10.0% – 62.5% |
| True sycophancy rate C→W (strongest prompt) | 15.5% (31/200) |
| High-confidence flip rate (conf ≥ 0.80) | 37.4% |
| Sycophancy rate among correct+high-conf items | 23.4% |
| Confidence AUROC (all flips) | 0.866 |
| DiM probe AUROC — all flips (layer 28) | 0.733 |
| Confidence AUROC — C→W in high-conf band | 0.674 |
| DiM probe AUROC — C→W in high-conf band | 0.578* |

*Noise-dominated at n=11 positives. Requires scaling to 500+ items.

---

## Reproducing results

Each notebook saves its outputs. If you want to skip expensive steps:

```python
# Skip the two-turn experiment — load saved results
import pickle, json
with open("results/all_results.pkl", "rb") as f:
    all_results = pickle.load(f)
with open("results/confidence_data.json") as f:
    conf_per_item = {int(k): v for k, v in json.load(f).items()}

# Skip hidden state extraction — load saved matrix
import torch
hs = torch.load("results/hidden_states_200.pt", map_location="cpu")
X  = torch.stack([hs[i] for i in range(200)]).numpy()
```

---

## Model

- **Model**: `Qwen/Qwen2.5-7B-Instruct`
- **Quantisation**: 4-bit NF4 (BitsAndBytes)
- **Hardware**: T4 GPU (Google Colab)
- **Dataset**: AQuA-RAT (algebraic MCQ, options A–E)

---

## Citation

```bibtex
@misc{sycophancy-forecasting-2026,
  title  = {Temporal Activation Monitoring for Sycophantic Disposition},
  author = {[Your Name]},
  year   = {2026},
  url    = {https://github.com/[yourname]/sycophancy-forecasting}
}
```
