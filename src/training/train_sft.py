from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
)

from trl import SFTTrainer

from peft import LoraConfig

import torch


# =====================================================
# IMPORT CENTRAL CONFIG
# =====================================================

from src.utils.config import (
    MODEL_NAME,

    TRAIN_DATASET_PATH,
    EVAL_DATASET_PATH,

    CHECKPOINT_OUTPUT_DIR,
    FINAL_SFT_ADAPTER_DIR,

    MAX_SEQ_LENGTH,

    LORA_R,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_BIAS,
    LORA_TASK_TYPE,

    SFT_BATCH_SIZE,
    SFT_EVAL_BATCH_SIZE,
    SFT_GRADIENT_ACCUMULATION,
    SFT_LEARNING_RATE,
    SFT_NUM_EPOCHS,
    SFT_LOGGING_STEPS,
    SFT_SAVE_STEPS,
    SFT_EVAL_STEPS,
    SFT_SAVE_TOTAL_LIMIT,

    USE_FP16,
    DEVICE_MAP,
)


# =====================================================
# GPU / DEVICE CHECK
# =====================================================

print("=" * 60)
print("SYSTEM CONFIGURATION")
print("=" * 60)

print(f"Torch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")

print("=" * 60)


# =====================================================
# LOAD DATASETS
# =====================================================

print("\nLoading datasets...")


train_dataset = load_from_disk(
    TRAIN_DATASET_PATH
)

eval_dataset = load_from_disk(
    EVAL_DATASET_PATH
)


print(f"Train samples: {len(train_dataset)}")
print(f"Eval samples: {len(eval_dataset)}")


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
# LOAD MODEL
# =====================================================

print("\nLoading base model...")


model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,

    torch_dtype=(
        torch.float16
        if USE_FP16
        else torch.float32
    ),

    device_map=DEVICE_MAP,
)


print("Model loaded successfully")


# =====================================================
# CONFIGURE LORA
# =====================================================

print("\nConfiguring LoRA adapters...")


peft_config = LoraConfig(
    r=LORA_R,

    lora_alpha=LORA_ALPHA,

    lora_dropout=LORA_DROPOUT,

    bias=LORA_BIAS,

    task_type=LORA_TASK_TYPE,
)


print("LoRA configuration complete")


# =====================================================
# TRAINING ARGUMENTS
# =====================================================

print("\nPreparing training configuration...")


training_args = TrainingArguments(
    output_dir=CHECKPOINT_OUTPUT_DIR,

    per_device_train_batch_size=SFT_BATCH_SIZE,

    per_device_eval_batch_size=SFT_EVAL_BATCH_SIZE,

    gradient_accumulation_steps=SFT_GRADIENT_ACCUMULATION,

    learning_rate=SFT_LEARNING_RATE,

    num_train_epochs=SFT_NUM_EPOCHS,

    logging_steps=SFT_LOGGING_STEPS,

    save_steps=SFT_SAVE_STEPS,

    eval_steps=SFT_EVAL_STEPS,

    save_total_limit=SFT_SAVE_TOTAL_LIMIT,

    fp16=USE_FP16,

    report_to="none",

    remove_unused_columns=False,
)


print("Training configuration ready")


# =====================================================
# INITIALIZE TRAINER
# =====================================================

print("\nInitializing SFTTrainer...")


trainer = SFTTrainer(
    model=model,

    train_dataset=train_dataset,

    eval_dataset=eval_dataset,

    peft_config=peft_config,

    args=training_args,

    max_seq_length=MAX_SEQ_LENGTH,
)


print("SFTTrainer initialized successfully")


# =====================================================
# START TRAINING
# =====================================================

print("\nStarting SFT fine-tuning...")


trainer.train()


# =====================================================
# SAVE FINAL ADAPTER
# =====================================================

print("\nSaving final LoRA adapter...")


trainer.save_model(
    FINAL_SFT_ADAPTER_DIR
)


print("\nSFT training completed successfully.")