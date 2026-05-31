from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

import torch

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


print("Loading tokenizer....")


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Tokenizer loaded successfully")

print("Loading model....")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
)

print("Model loaded successfully")

print("\nMODEL INFO")
print("=" * 50)

print(f"Model name: {MODEL_NAME}")

print(f"Device: {model.device}")

print(f"Torch version: {torch.__version__}")

