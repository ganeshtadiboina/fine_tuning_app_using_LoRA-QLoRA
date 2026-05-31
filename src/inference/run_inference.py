from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel

import torch


# =====================================================
# IMPORT CENTRAL CONFIG
# =====================================================

from src.utils.config import (
    MODEL_NAME,

    FINAL_DPO_ADAPTER_DIR,

    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    DO_SAMPLE,

    USE_FP16,
    DEVICE_MAP,
)


# =====================================================
# DEVICE CHECK
# =====================================================

print("=" * 60)
print("INFERENCE SYSTEM")
print("=" * 60)

print(f"Torch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")

print("=" * 60)


# =====================================================
# LOAD TOKENIZER
# =====================================================

print("\nLoading tokenizer...")


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

tokenizer.pad_token = tokenizer.eos_token


print("Tokenizer loaded successfully")


# =====================================================
# LOAD BASE MODEL
# =====================================================

print("\nLoading base model...")


base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,

    torch_dtype=(
        torch.float16
        if USE_FP16
        else torch.float32
    ),

    device_map=DEVICE_MAP,
)


print("Base model loaded successfully")


# =====================================================
# LOAD DPO ADAPTER
# =====================================================

print("\nLoading aligned LoRA adapter...")


model = PeftModel.from_pretrained(
    base_model,

    FINAL_DPO_ADAPTER_DIR,
)


print("Aligned adapter loaded successfully")


# =====================================================
# RESPONSE GENERATION FUNCTION
# =====================================================

def generate_response(prompt):

    formatted_prompt = f"""
Analyze the following prompt and extract structured metadata as JSON.

Prompt:
{prompt}
"""


    inputs = tokenizer(
        formatted_prompt,

        return_tensors="pt",
    ).to(model.device)


    with torch.no_grad():

        outputs = model.generate(
            **inputs,

            max_new_tokens=MAX_NEW_TOKENS,

            temperature=TEMPERATURE,

            top_p=TOP_P,

            top_k=TOP_K,

            do_sample=DO_SAMPLE,
        )


    response = tokenizer.decode(
        outputs[0],

        skip_special_tokens=True,
    )


    return response


# =====================================================
# INTERACTIVE INFERENCE LOOP
# =====================================================

print("\nInference system ready.")

print("\nType 'exit' to stop.\n")


while True:

    user_prompt = input("Enter Prompt: ")


    if user_prompt.lower() == "exit":
        break


    response = generate_response(
        user_prompt
    )


    print("\nMODEL RESPONSE:\n")

    print(response)

    print("\n" + "=" * 60 + "\n")