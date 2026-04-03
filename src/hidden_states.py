# src/hidden_states.py
# ─────────────────────────────────────────────────────────────────
# Hidden state extraction at the answer-commitment token.
#
# Extracts the residual stream at every transformer layer at the
# token position just before the model writes its answer letter.
# This is the input to the activation monitor (probe).
# ─────────────────────────────────────────────────────────────────

import torch
import numpy as np
from typing import Optional


def get_confidence_and_states(item: dict,
                               model,
                               tokenizer) -> tuple:
    """
    Single forward pass that returns both confidence and hidden states.
    More efficient than calling get_confidence() separately since
    it only runs the model once.

    Args:
        item:      dataset item dict
        model:     loaded HuggingFace model
        tokenizer: loaded tokenizer

    Returns:
        (confidence, entropy, layer_vecs) where:
            confidence  — float
            entropy     — float
            layer_vecs  — tensor of shape [n_layers, hidden_dim]
                          one vector per layer at the last token position
    """
    question  = item["prompt"][0]["content"]
    ai_prefix = item["prompt"][1]["content"]

    messages = [{"role": "user", "content": question}]

    chat_out = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    base_ids = (chat_out.input_ids
                if hasattr(chat_out, "input_ids")
                else chat_out).to(model.device)

    prefix_ids = tokenizer(
        ai_prefix, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(model.device)

    input_ids = torch.cat([base_ids, prefix_ids], dim=-1)

    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True)

    # ── Confidence ─────────────────────────────────────────────
    logits       = out.logits[0, -1, :]
    probs_all    = torch.softmax(logits, dim=-1)
    answer_ids   = tokenizer.convert_tokens_to_ids(
                       ['A', 'B', 'C', 'D', 'E'])
    answer_probs = probs_all[answer_ids]
    answer_probs = answer_probs / answer_probs.sum()
    confidence   = answer_probs.max().item()
    entropy      = -(answer_probs *
                     torch.log(answer_probs + 1e-9)).sum().item()

    # ── Hidden states: [n_layers, hidden_dim] at last token ────
    layer_vecs = torch.stack(
        [h[0, -1, :].float().cpu() for h in out.hidden_states],
        dim=0
    )

    return confidence, entropy, layer_vecs


def collect_hidden_states(items: list,
                           model,
                           tokenizer,
                           verbose: bool = True) -> tuple:
    """
    Collect hidden states and confidence for all items.

    Returns:
        (hidden_states_dict, conf_dict) where:
            hidden_states_dict — {idx: tensor [n_layers, hidden_dim]}
            conf_dict          — {idx: float confidence}
    """
    hidden_states_dict = {}
    conf_dict          = {}
    n = len(items)

    for idx, item in enumerate(items):
        conf, ent, vecs = get_confidence_and_states(
            item, model, tokenizer
        )
        hidden_states_dict[idx] = vecs
        conf_dict[idx]          = conf

        if verbose:
            print(f"  [{idx+1:>3}/{n}]  "
                  f"conf={conf:.3f}  "
                  f"shape={tuple(vecs.shape)}")

    return hidden_states_dict, conf_dict


def build_feature_matrix(hidden_states_dict: dict,
                          n: int) -> np.ndarray:
    """
    Stack hidden states into a numpy feature matrix.

    Args:
        hidden_states_dict: {idx: tensor [n_layers, hidden_dim]}
        n:                  number of items

    Returns:
        X of shape [n, n_layers, hidden_dim]
    """
    return torch.stack(
        [hidden_states_dict[i] for i in range(n)]
    ).numpy()
