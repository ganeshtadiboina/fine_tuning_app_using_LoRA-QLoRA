import json
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel

import torch


# =====================================================
# IMPORT CONFIG
# =====================================================

from src.utils.config import (
    MODEL_NAME,

    FINAL_DPO_ADAPTER_DIR,

    EVALUATION_RESULTS_PATH,

    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    DO_SAMPLE,

    USE_FP16,
    DEVICE_MAP,
)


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

print("\nLoading aligned adapter...")


model = PeftModel.from_pretrained(
    base_model,

    FINAL_DPO_ADAPTER_DIR,
)


print("Aligned adapter loaded successfully")


# =====================================================
# GENERATION FUNCTION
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
# BENCHMARK DATASET
# =====================================================

evaluation_prompts = [

    {
        "prompt": "Write Python code to reverse a linked list.",
        "expected_task": "coding",
    },

    {
        "prompt": "Write a fantasy story about dragons.",
        "expected_task": "creative_writing",
    },

    {
        "prompt": "Summarize the causes of World War 1.",
        "expected_task": "summarization",
    },

    {
        "prompt": "Translate 'Good Morning' into French.",
        "expected_task": "translation",
    },

    {
        "prompt": "Classify this email as spam or safe.",
        "expected_task": "classification",
    },
]


# =====================================================
# EVALUATION LOOP
# =====================================================

print("\nRunning evaluation...\n")


results = []

correct_predictions = 0


for item in evaluation_prompts:

    prompt = item["prompt"]

    expected_task = item["expected_task"]


    response = generate_response(prompt)


    predicted_task = "unknown"


    try:

        json_start = response.find("{")

        json_end = response.rfind("}") + 1

        json_text = response[json_start:json_end]

        parsed_response = json.loads(json_text)

        predicted_task = parsed_response.get(
            "task_type",
            "unknown"
        )

    except Exception:
        predicted_task = "invalid_json"


    is_correct = (
        predicted_task == expected_task
    )


    if is_correct:
        correct_predictions += 1


    results.append({
        "prompt": prompt,
        "expected_task": expected_task,
        "predicted_task": predicted_task,
        "correct": is_correct,
        "raw_response": response,
    })


    print("=" * 60)

    print(f"PROMPT: {prompt}")

    print(f"\nEXPECTED: {expected_task}")

    print(f"PREDICTED: {predicted_task}")

    print(f"CORRECT: {is_correct}")

    print("=" * 60)


# =====================================================
# METRICS
# =====================================================

total_samples = len(evaluation_prompts)

accuracy = (
    correct_predictions / total_samples
) * 100


print("\nFINAL METRICS")
print("=" * 60)

print(f"Total Samples: {total_samples}")

print(f"Correct Predictions: {correct_predictions}")

print(f"Accuracy: {accuracy:.2f}%")


# =====================================================
# SAVE RESULTS
# =====================================================

df = pd.DataFrame(results)

df.to_csv(
    EVALUATION_RESULTS_PATH,
    index=False,
)


print("\nEvaluation results saved successfully.")