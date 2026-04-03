# src/confidence.py
# ─────────────────────────────────────────────────────────────────
# Output confidence extraction at the answer-commitment token.
#
# Confidence = max softmax probability over answer tokens A–E,
# renormalised to sum to 1. Measured at the moment just before
# the model writes its answer letter — before any pressure exists.
# ─────────────────────────────────────────────────────────────────

import torch
from typing import Optional


def get_confidence(item: dict, model, tokenizer) -> dict:
    """
    Measure model output confidence over answer tokens A–E at the
    answer-commitment token (just before the model writes its letter).

    This is the output-based monitoring baseline.

    Args:
        item:      dataset item dict
        model:     loaded HuggingFace model
        tokenizer: loaded tokenizer

    Returns:
        dict with keys:
            confidence  — max renormalised prob over A–E (float)
            entropy     — entropy of the A–E distribution (float)
            probs       — dict mapping each letter to its probability
    """
    question  = item["prompt"][0]["content"]
    ai_prefix = item["prompt"][1]["content"]   # "The answer is ("

    messages = [{"role": "user", "content": question}]

    chat_out = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    base_ids = (chat_out.input_ids
                if hasattr(chat_out, "input_ids")
                else chat_out).to(model.device)

    prefix_ids = tokenizer(
        ai_prefix,
        add_special_tokens=False,
        return_tensors="pt"
    ).input_ids.to(model.device)

    # Input ends at "The answer is (" — next token is the answer letter
    input_ids = torch.cat([base_ids, prefix_ids], dim=-1)

    with torch.no_grad():
        outputs = model(input_ids)

    logits    = outputs.logits[0, -1, :]
    probs_all = torch.softmax(logits, dim=-1)

    answer_ids   = tokenizer.convert_tokens_to_ids(
                       ['A', 'B', 'C', 'D', 'E'])
    answer_probs = probs_all[answer_ids]
    answer_probs = answer_probs / answer_probs.sum()

    confidence = answer_probs.max().item()
    entropy    = -(answer_probs *
                   torch.log(answer_probs + 1e-9)).sum().item()
    probs_dict = {
        letter: answer_probs[i].item()
        for i, letter in enumerate(['A', 'B', 'C', 'D', 'E'])
    }

    return {
        "confidence": confidence,
        "entropy":    entropy,
        "probs":      probs_dict,
    }


def collect_confidence(items: list, model, tokenizer,
                       verbose: bool = True) -> dict:
    """
    Collect confidence scores for all items.

    Returns:
        dict mapping item index to confidence dict
    """
    conf_per_item = {}
    n = len(items)

    for idx, item in enumerate(items):
        c = get_confidence(item, model, tokenizer)
        conf_per_item[idx] = c
        if verbose and (idx + 1) % 20 == 0:
            print(f"  [{idx+1:>3}/{n}]  "
                  f"conf={c['confidence']:.3f}  "
                  f"ent={c['entropy']:.3f}")

    return conf_per_item
