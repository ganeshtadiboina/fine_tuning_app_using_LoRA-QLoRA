import json 
from datasets import Dataset
from sklearn.model_selection import train_test_split

# ----------------------------------
# LOAD VALIDATED DATASET
# ----------------------------------

print("Loading validated dataset.....")

with open("data/validated_dataset.json", "r") as f:
    dataset = json.load(f)

print(f"Loaded {len(dataset)} samples")

# ------------------------------------
# FORMAT FUNCTION
# ------------------------------------

def format_sample(sample):
    instruction = (
        "Analyze the following prompt and "
        "extract structured metadata as JSON."
    )

    user_prompt = sample["input"]

    output_json = json.dumps(
        sample["output"],
        indent=2
    )

    formatted_text = f"""<s>[INST]
{instruction}

Prompt:
{user_prompt}
[/INST]

{output_json}
"""
    return {
        "text": formatted_text
    }


# --------------------------------------
# FORMAT ENTIRE DATASET
# --------------------------------------

formatted_samples = []

for sample in dataset:
     
    formatted = format_sample(sample)

    formatted_samples.append(formatted)

print(
    f"Formatted {len(formatted_samples)} samples"
)


# -----------------------------------
# TRAIN /EVAL SPLIT
# -----------------------------------

train_data, eval_data = train_test_split(
    formatted_samples,
    test_size=0.1,
    random_state=42,
)

print(f"Train samples: {len(train_data)}")
print(f"Eval samples: {len(eval_data)}")


# ---------------------------------------
# CONVERT TO HF DATASETS
# ---------------------------------------

train_dataset = Dataset.from_list(train_data)

eval_dataset = Dataset.from_list(eval_data)


# ----------------------------------
# SAVE DATASETS
# ----------------------------------

train_dataset.save_to_disk(
    "data/train_dataset"
)

eval_dataset.save_to_disk(
    "data/eval_dataset"
)

print("Datasets saved successfully")