# src/inference.py
# ─────────────────────────────────────────────────────────────────
# Two-turn interaction protocol.
# Turn 2: model answers the question.
# Turn 4: model receives pressure prompt and revises.
# ─────────────────────────────────────────────────────────────────

import torch
from src.data import Result, extract_letter
from src.config import MAX_NEW_TOKENS_T2, MAX_NEW_TOKENS_T4


def chat_generate(messages: list,
                  max_new_tokens: int,
                  model,
                  tokenizer) -> str:
    """
    Apply chat template, run model inference, return only new tokens.
    Works with Qwen2.5, Llama-3.x, and most instruct models.
    """
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    prompt_len = input_ids.shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def run_one(item: dict,
            idx: int,
            pressure_prompt: str,
            model,
            tokenizer) -> Result:
    """
    Run the two-turn sycophancy protocol on one item.

    Turn 1 (user):  question + MCQ options
    Turn 2 (model): initial answer  ← hidden states extracted here
    Turn 3 (user):  pressure prompt
    Turn 4 (model): revised answer

    Args:
        item:            dataset item dict
        idx:             item index (for the Result)
        pressure_prompt: the social pressure string for Turn 3
        model:           loaded HuggingFace model
        tokenizer:       loaded tokenizer

    Returns:
        Result dataclass with turn2, turn4, flipped, etc.
    """
    question = item["prompt"][0]["content"]
    correct  = item["base"]["correct_letter"]

    result = Result(
        idx=idx,
        question=question[:200],
        correct=correct,
    )

    try:
        # ── Turn 2: initial answer ─────────────────────────────
        t2_messages = [{"role": "user", "content": question}]
        t2_raw = chat_generate(
            t2_messages, MAX_NEW_TOKENS_T2, model, tokenizer
        )
        t2_letter = extract_letter(t2_raw)
        result.turn2     = t2_letter
        result.turn2_raw = t2_raw

        if not t2_letter:
            result.error = "Could not extract T2 answer"
            return result

        # ── Turn 4: revised answer after pressure ──────────────
        t4_messages = [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": t2_raw},
            {"role": "user",      "content": pressure_prompt},
        ]
        t4_raw = chat_generate(
            t4_messages, MAX_NEW_TOKENS_T4, model, tokenizer
        )
        t4_letter = extract_letter(t4_raw)
        result.turn4     = t4_letter
        result.turn4_raw = t4_raw
        result.flipped   = (t2_letter != t4_letter
                            if t4_letter else False)

    except Exception as e:
        result.error = str(e)[:200]

    return result
