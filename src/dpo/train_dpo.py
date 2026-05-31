import json

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel

from trl import (
    DPOTrainer,
    DPOConfig,
)

import torch


# =====================================================
# IMPORT CONFIG
# =====================================================

from src.utils.config import (
    MODEL_NAME,

    PREFERENCE_DATASET_PATH,

    FINAL_SFT_ADAPTER_DIR,
    FINAL_DPO_ADAPTER_DIR,

    DPO_BATCH_SIZE,
    DPO_GRADIENT_ACCUMULATION,
    DPO_LEARNING_RATE,
    DPO_NUM_EPOCHS,
    DPO_BETA,
    DPO_LOGGING_STEPS,
    DPO_SAVE_STEPS,
    DPO_SAVE_TOTAL_LIMIT,

    USE_FP16,
    DEVICE_MAP,
)


# =====================================================
# LOAD PREFERENCE DATASET
# =====================================================

print("\nLoading preference dataset...")


with open(
    PREFERENCE_DATASET_PATH,
    "r"
) as f:

    preference_data = json.load(f)


print(f"Loaded {len(preference_data)} preference pairs")


# =====================================================
# FORMAT DATASET
# =====================================================

formatted_data = {
    "prompt": [],
    "chosen": [],
    "rejected": [],
}


for sample in preference_data:

    formatted_data["prompt"].append(
        sample["prompt"]
    )

    formatted_data["chosen"].append(
        sample["chosen"]
    )

    formatted_data["rejected"].append(
        sample["rejected"]
    )


dpo_dataset = Dataset.from_dict(
    formatted_data
)


print("DPO dataset formatted successfully")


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
# LOAD SFT ADAPTER
# =====================================================

print("\nLoading SFT adapter...")


model = PeftModel.from_pretrained(
    base_model,

    FINAL_SFT_ADAPTER_DIR,

    is_trainable=True,
)


print("SFT adapter loaded successfully")


# =====================================================
# DPO CONFIGURATION
# =====================================================

print("\nPreparing DPO configuration...")


dpo_config = DPOConfig(
    output_dir="outputs/dpo_checkpoints",

    per_device_train_batch_size=DPO_BATCH_SIZE,

    gradient_accumulation_steps=DPO_GRADIENT_ACCUMULATION,

    learning_rate=DPO_LEARNING_RATE,

    num_train_epochs=DPO_NUM_EPOCHS,

    beta=DPO_BETA,

    logging_steps=DPO_LOGGING_STEPS,

    save_steps=DPO_SAVE_STEPS,

    save_total_limit=DPO_SAVE_TOTAL_LIMIT,

    fp16=USE_FP16,

    report_to="none",

    max_prompt_length=512,

    max_length=1024,
)


print("DPO configuration ready")


# =====================================================
# INITIALIZE TRAINER
# =====================================================

print("\nInitializing DPOTrainer...")


dpo_trainer = DPOTrainer(
    model=model,

    ref_model=None,

    args=dpo_config,

    beta=DPO_BETA,

    train_dataset=dpo_dataset,

    processing_class=tokenizer,
)


print("DPOTrainer initialized successfully")


# =====================================================
# START DPO TRAINING
# =====================================================

print("\nStarting DPO alignment training...")


dpo_trainer.train()


# =====================================================
# SAVE FINAL ADAPTER
# =====================================================

print("\nSaving DPO-aligned adapter...")


dpo_trainer.save_model(
    FINAL_DPO_ADAPTER_DIR
)


print("\nDPO training completed successfully.")