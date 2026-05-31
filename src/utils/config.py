# =====================================================
# MODEL CONFIGURATION
# =====================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


# =====================================================
# DATASET PATHS
# =====================================================

TRAIN_DATASET_PATH = "data/train_dataset"

EVAL_DATASET_PATH = "data/eval_dataset"

VALIDATED_DATASET_PATH = "data/validated_dataset.json"

PROCESSED_DATASET_PATH = "data/processed_dataset.json"

PREFERENCE_DATASET_PATH = "data/preferences/preference_dataset.json"


# =====================================================
# OUTPUT PATHS
# =====================================================

CHECKPOINT_OUTPUT_DIR = "outputs/checkpoints"

FINAL_SFT_ADAPTER_DIR = "outputs/final_adapter"

FINAL_DPO_ADAPTER_DIR = "outputs/final_dpo_adapter"

EVALUATION_RESULTS_PATH = "outputs/evaluation_results.csv"


# =====================================================
# TOKENIZATION CONFIG
# =====================================================

MAX_SEQ_LENGTH = 512

PADDING_STRATEGY = "max_length"

TRUNCATION = True


# =====================================================
# LORA CONFIG
# =====================================================

LORA_R = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

LORA_BIAS = "none"

LORA_TASK_TYPE = "CAUSAL_LM"


# =====================================================
# SFT TRAINING CONFIG
# =====================================================

SFT_BATCH_SIZE = 1

SFT_EVAL_BATCH_SIZE = 1

SFT_GRADIENT_ACCUMULATION = 4

SFT_LEARNING_RATE = 2e-4

SFT_NUM_EPOCHS = 1

SFT_LOGGING_STEPS = 10

SFT_SAVE_STEPS = 50

SFT_EVAL_STEPS = 50

SFT_SAVE_TOTAL_LIMIT = 2


# =====================================================
# DPO TRAINING CONFIG
# =====================================================

DPO_BATCH_SIZE = 1

DPO_GRADIENT_ACCUMULATION = 2

DPO_LEARNING_RATE = 5e-5

DPO_NUM_EPOCHS = 1

DPO_BETA = 0.1

DPO_LOGGING_STEPS = 1

DPO_SAVE_STEPS = 10

DPO_SAVE_TOTAL_LIMIT = 2


# =====================================================
# GENERATION CONFIG
# =====================================================

MAX_NEW_TOKENS = 128

TEMPERATURE = 0.3

TOP_P = 0.8

TOP_K = 20

DO_SAMPLE = False


# =====================================================
# DEVICE CONFIG
# =====================================================

USE_FP16 = True

DEVICE_MAP = "auto"