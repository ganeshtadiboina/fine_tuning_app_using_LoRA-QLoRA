from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from peft import (
    LoraConfig,
    get_peft_model,
)

import torch

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Tokenizer loaded successfully")

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
)

print("Model loaded successfully")

# --------------------------------
# LORA CONFIG
# --------------------------------

print("Creating LoRA config...")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

print("LoRA config created")


# ------------------------------
# APPLY LORA
# ------------------------------

print("Injecting LoRA adapters....")

model = get_peft_model(
    model,
    lora_config,
)

print("LoRA adapters injected successfully")

# -----------------------------------
# TRAINABLE PARAMETERS
# ------------------------------------

print("\nTRAINABLE PARAMETERS")
print("=" * 50)

model.print_trainable_parameters()