import json
from collections import Counter

# -----------------------------------
# LOAD DATASET
# -----------------------------------

print("Loading processed dataset...")

with open("data/processed_dataset.json", "r") as f:
    dataset = json.load(f)

print(f"Total samples loaded: {len(dataset)}")


# -----------------------------------
# REQUIRED SCHEMA
# -----------------------------------

REQUIRED_FIELDS = [
    "task_type",
    "domain",
    "complexity",
    "format_constraint",
    "safety_risk",
]

VALID_TASK_TYPES = [
    "coding",
    "creative_writing",
    "educational_explanation",
    "question_answering",
    "summarization",
    "translation",
    "brainstorming",
    "classification",
    "image_generation",
    "formatting_instruction",
    "reasoning",
]

VALID_COMPLEXITIES = [
    "low",
    "medium",
    "high",
]

VALID_SAFETY = [
    "safe",
    "suspicious",
    "potentially_harmful",
]


# -----------------------------------
# VALIDATION STORAGE
# -----------------------------------

clean_dataset = []
invalid_samples = []

task_counter = Counter()
domain_counter = Counter()
complexity_counter = Counter()
safety_counter = Counter()


# -----------------------------------
# VALIDATION LOOP
# -----------------------------------

for sample in dataset:

    try:

        # -----------------------------------
        # BASIC STRUCTURE CHECK
        # -----------------------------------

        if "input" not in sample:
            raise ValueError("Missing input field")

        if "output" not in sample:
            raise ValueError("Missing output field")

        output = sample["output"]

        # -----------------------------------
        # REQUIRED FIELD VALIDATION
        # -----------------------------------

        for field in REQUIRED_FIELDS:

            if field not in output:
                raise ValueError(
                    f"Missing field: {field}"
                )

        # -----------------------------------
        # EMPTY INPUT CHECK
        # -----------------------------------

        user_input = sample["input"]

        if len(user_input.strip()) < 10:
            raise ValueError("Input too short")

        # -----------------------------------
        # TYPE VALIDATION
        # -----------------------------------

        if not isinstance(
            output["format_constraint"],
            bool
        ):
            raise TypeError(
                "format_constraint must be bool"
            )

        # -----------------------------------
        # CATEGORY VALIDATION
        # -----------------------------------

        if output["task_type"] not in VALID_TASK_TYPES:
            raise ValueError("Invalid task type")

        if output["complexity"] not in VALID_COMPLEXITIES:
            raise ValueError("Invalid complexity")

        if output["safety_risk"] not in VALID_SAFETY:
            raise ValueError("Invalid safety label")

        # -----------------------------------
        # UPDATE STATS
        # -----------------------------------

        task_counter.update([
            output["task_type"]
        ])

        domain_counter.update([
            output["domain"]
        ])

        complexity_counter.update([
            output["complexity"]
        ])

        safety_counter.update([
            output["safety_risk"]
        ])

        # -----------------------------------
        # STORE CLEAN SAMPLE
        # -----------------------------------

        clean_dataset.append(sample)

    except Exception as e:

        invalid_samples.append({
            "sample": sample,
            "error": str(e),
        })


# -----------------------------------
# SAVE CLEAN DATASET
# -----------------------------------

with open(
    "data/validated_dataset.json",
    "w"
) as f:

    json.dump(clean_dataset, f, indent=2)


# -----------------------------------
# PRINT REPORT
# -----------------------------------

print("\nVALIDATION REPORT")
print("=" * 50)

print(f"Valid samples: {len(clean_dataset)}")
print(f"Invalid samples: {len(invalid_samples)}")

print("\nTASK DISTRIBUTION")
print(task_counter)

print("\nDOMAIN DISTRIBUTION")
print(domain_counter)

print("\nCOMPLEXITY DISTRIBUTION")
print(complexity_counter)

print("\nSAFETY DISTRIBUTION")
print(safety_counter)

print("\nValidation complete.")