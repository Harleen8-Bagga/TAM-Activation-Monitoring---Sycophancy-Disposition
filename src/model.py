# src/model.py
# ─────────────────────────────────────────────────────────────────
# Model and tokenizer loading with 4-bit quantisation.
# ─────────────────────────────────────────────────────────────────

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from src.config import MODEL_ID, LOAD_IN_4BIT


def load_model_and_tokenizer(model_id: str = MODEL_ID,
                              load_in_4bit: bool = LOAD_IN_4BIT):
    """
    Load model and tokenizer with optional 4-bit NF4 quantisation.

    Args:
        model_id:     HuggingFace model identifier
        load_in_4bit: If True, use BitsAndBytes NF4 quantisation

    Returns:
        (model, tokenizer) tuple — model is in eval mode
    """
    print(f"Loading {model_id}...")
    print(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True
    )

    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.eval()
    print(f"\nModel loaded. "
          f"Memory used: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    return model, tokenizer
