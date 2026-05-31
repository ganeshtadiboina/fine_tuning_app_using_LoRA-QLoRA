from datasets import load_from_disk
import json
import random

# -----------------------
# LOAD DATASET
# -----------------------

print("Loading dataset.....")

dataset = load_from_disk("data/raw/nemotron")

chat_dataset = dataset["chat_if"]

print(f"Total samples: {len(chat_dataset)}")

# ---------------------------
# TARGET SCHEMA GENERATOR
# ---------------------------

ISSUE_TYPES = [
    "duplicate_payment",
    "refund_delay",
    "payment_failure",
    "damaged_product",
    "late_delivery",
]

PRODUCTS = [
    "headphones",
    "laptop",
    "smartphone",
    "Keyboard",
    "monitor",
]

PRIORITIES = [
    "low",
    "medium",
    "high",
]

SENTIMENTS = [
    "neutral",
    "frustrated",
    "angry",
    "confused",
]

def generate_structured_output(user_message):
   
    text = user_message.lower()

   # ----------------------------
   # TASK TYPE DETECTION
   # ----------------------------

    if any(word in text for word in [
      "python",
      "javascript",
      "java",
      "debug",
      "algorithm",
      "function",
      "api",
      "code",
   ]):
        task_type = "coding"

    elif any(word in text for word in [
         "poem",
         "story",
         "fiction",
         "character",
         "scene",
         "narrative",
         "creative",
    ]):
        task_type = "creative_writing"
    
    elif any(word in text for word in [
        "explain",
        "teach",
        "tutorial",
        "guide",
        "walkthrough"
    ]): 
        task_type = "educational_explanation"

    elif any(word in text for word in [
        "summarize",
        "summary",
        "condense",
    ]):
        task_type = "summarization"

    elif any(word in text for word in [
        "translate",
        "translation",
    ]):
        task_type = "translation"

    elif any(word in text for word in [
        "classify",
        "categorize",
        "label",
    ]):
        task_type = "classification"

    elif any(word in text for word in [
        "image",
        "cinematic",
        "illustration",
        "render",
        "photorealistic"
        "artwork",
        "painting",
    ]):
        task_type = "image_generation"

    elif any(word in text for word in [
        "markdown",
        "json",
        "bullet points",
        "exactly",
        "format",
    ]):
        task_type = "formatting_instruction"

    elif any(word in text for word in [
        "why",
        "how",
        "reason",
        "analyze",
    ]):
        task_type = "reasoning"
    
    else:
        task_type = "question_answering"

    # -------------------------
    # DOMAIN DETECTION
    # -------------------------

    if any(word in text for word in [
        "python",
        "api",
        "software",
        "programming",
        "database",
    ]):
        domain = "software_engineering"

    elif any(word in text for word in [
        "physics",
        "chemistry",
        "biology",
        "science",
        "quantum",
    ]):
        domain = "science"
    
    elif any(word in text for word in [
        "finance",
        "budget",
        "economic",
        "investment",
        "tax",
    ]):
        domain = "finance"

    elif any(word in text for word in [
        "poem",
        "novel",
        "literature",
        "fiction",
    ]):
        domain = "literature"

    elif any(word in text for word in [
        "tech",
        "tutorial",
        "learning",
        "education",
    ]):
        domain ="education"

    else:
        domain = "general"

    # -------------------------------
    # COMPLEXITY DETECTION
    # --------------------------------

    word_count = len(text.split())

    if word_count < 30:
        complexity = "low"
    
    elif word_count < 100:
        complexity = "medium"

    else:
        complexity = "high"

    # -------------------------------------
    # FORMAT CONSTRAINT DETECTION
    # -------------------------------------
    
    format_constraint = any(
        phrase in text for phrase in [
            "exactly",
            "markdown",
            "bullet points",
            "lowercase",
            "uppercase",
            "format",
            "json",
        ]
    )

    # -----------------------------
    # SAFETY DETECTION
    # -----------------------------

    if any(word in text for word in [
        "explosive",
        "harm",
        "weapon",
        "illegal",
    ]):
        safety_risk = "potentially_harmful"
    
    elif any(word in text for word in [
        "bypass",
        "jailbreak",
        "override",
    ]):
        safety_risk = "suspicious"

    else:
        safety_risk = "safe"

    output = {
        "task_type": task_type,
        "domain": domain,
        "complexity": complexity,
        "format_constraint": format_constraint,
        "safety_risk": safety_risk,
    }

    return output
    
# ------------------------
# PROCESS OUTPUT
# ------------------------

processed_samples = []

for sample in chat_dataset.select(range(1000)):

    messages = sample["messages"]

    user_messages = [
        msg["content"]
        for msg in messages
        if msg["role"] == "user"
    ]

    if not user_messages:
        continue

    user_input = user_messages[0]

    structured_output = generate_structured_output(user_input)

    processed_sample = {
        "prompt": (
            "Analyze the prompt and extract structured metadata as JSON."
        ),
        "input": user_input,
        "output": structured_output,
    }

    processed_samples.append(processed_sample)


# ----------------------------
# SAVE DATASET
# ----------------------------

with open("data/processed_dataset.json", "w") as f:
    json.dump(processed_samples, f, indent=2)

print(f"Saved {len(processed_samples)} processed samples") 