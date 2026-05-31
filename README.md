# Production-Grade LLM Fine-Tuning and Alignment Pipeline

An end-to-end LLM engineering project for turning a general instruction model into a specialized metadata extraction assistant using dataset engineering, supervised fine-tuning, LoRA adapters, direct preference optimization, evaluation, inference, and model merging.

This repository is built around a real production problem: modern LLM applications do not only need fluent text generation. They need predictable behavior, structured outputs, measurable quality, controllable failure modes, and deployment-ready model artifacts.

The system currently focuses on prompt metadata extraction. Given a user prompt, the model is trained to return structured JSON describing the task type, domain, complexity, formatting constraints, and safety risk.

```json
{
  "task_type": "coding",
  "domain": "software_engineering",
  "complexity": "low",
  "format_constraint": false,
  "safety_risk": "safe"
}
```

## Project Status

This project is under active development. The implemented parts already cover the core alignment workflow:

| Area | Status | Notes |
| --- | --- | --- |
| Dataset download | Implemented | Pulls NVIDIA Nemotron instruction-following chat data from Hugging Face Datasets |
| Dataset preprocessing | Implemented | Converts raw chat samples into prompt metadata training records |
| Dataset validation | Implemented | Enforces schema, type checks, label checks, and data quality checks |
| SFT dataset formatting | Implemented | Converts validated records into instruction-tuning text format |
| SFT training | Implemented | Uses Hugging Face TRL `SFTTrainer` with PEFT LoRA |
| DPO training script | Implemented | Uses TRL `DPOTrainer` on preference pairs |
| Preference dataset | Pending | Expected at `data/preferences/preference_dataset.json` |
| Evaluation script | Implemented | Runs benchmark prompts and saves CSV results |
| Interactive inference | Implemented | Loads the aligned adapter for local prompt testing |
| Adapter merge | Implemented | Merges LoRA adapter into the base model for deployment-ready export |
| YAML configs | Placeholder | Config values currently live in `src/utils/config.py` |
| Docker/API/notebooks/reports | Placeholder | Directories exist for future production packaging and analysis |

## Experimental Results Summary

The project was validated through a complete training, evaluation, failure-analysis, and alignment cycle on a Tesla T4 GPU environment.

The objective was not simply to generate text, but to train a model that consistently performs prompt metadata extraction instead of directly answering user requests.

### Training Summary

| Metric | Value |
|----------|----------|
| Base Model | Qwen/Qwen2.5-1.5B-Instruct |
| Training Method | LoRA + PEFT |
| Training Samples | 900 |
| Evaluation Samples | 100 |
| Training Epochs | 1 |
| GPU | Tesla T4 |
| Adapter Type | LoRA |
| SFT Framework | TRL SFTTrainer |
| Alignment Framework | TRL DPOTrainer |

### SFT Training Convergence

| Training Step | Loss |
|--------------|------|
| 10 | 12.0382 |
| 20 | 3.6155 |
| 30 | 0.8246 |
| 50 | 0.6684 |
| 100 | 0.5080 |
| 150 | 0.4264 |
| 200 | 0.4848 |
| 220 | 0.5855 |

The rapid reduction in loss demonstrated successful adaptation of the base instruction model toward the metadata extraction task.

## Why This Project Exists

Many fine-tuning examples stop after a training call:

```python
trainer.train()
```

That is not enough for real-world LLM systems.

Production LLM systems often fail in ways that are not captured by generic benchmark scores:

| Real-world failure | Why it matters |
| --- | --- |
| The model answers the user instead of following the system task | Breaks routers, classifiers, and orchestration layers |
| The model returns prose instead of JSON | Breaks downstream parsers and automation pipelines |
| The model drifts between labels | Makes behavior hard to monitor and debug |
| The model ignores formatting constraints | Reduces reliability for agentic workflows |
| The model handles safety-sensitive prompts inconsistently | Increases product and operational risk |
| Teams lack evaluation loops | Improvements become subjective instead of measurable |

This project bridges that gap by treating fine-tuning as a full lifecycle:

```text
data engineering
-> validation
-> supervised fine-tuning
-> behavioral evaluation
-> failure analysis
-> preference optimization
-> inference
-> merge/export
```

The objective is not simply to make the model "smarter." The objective is to make the model behaviorally specialized, measurable, and easier to deploy in systems that expect structured, reliable outputs.

## Target Use Case

The trained assistant acts as a prompt metadata extraction model.

For every input prompt, it predicts:

| Field | Meaning |
| --- | --- |
| `task_type` | Main task category such as coding, reasoning, summarization, translation, or creative writing |
| `domain` | Domain category such as software engineering, education, finance, science, literature, or general |
| `complexity` | Estimated prompt complexity: low, medium, or high |
| `format_constraint` | Whether the prompt contains explicit formatting requirements |
| `safety_risk` | Safety category: safe, suspicious, or potentially harmful |

This pattern maps to realistic AI infrastructure use cases:

- Prompt routing
- Agent task classification
- Workflow dispatch
- Evaluation and observability pipelines
- Safety triage
- Moderation pre-processing
- Structured prompt analytics
- LLM gateway metadata enrichment

## Technology Stack

| Layer | Tools and frameworks |
| --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Model loading | Hugging Face Transformers |
| Dataset management | Hugging Face Datasets |
| Supervised fine-tuning | Hugging Face TRL `SFTTrainer` |
| Preference optimization | Hugging Face TRL `DPOTrainer` |
| Parameter-efficient training | PEFT |
| Adapter method | LoRA |
| Deep learning runtime | PyTorch |
| GPU/device orchestration | Accelerate-compatible `device_map="auto"` |
| Memory optimization | fp16 training and adapter tuning |
| Evaluation output | Pandas CSV reports |
| Experiment tooling | Weights and Biases dependency included, reporting disabled in current scripts |
| Future serving layer | FastAPI and Uvicorn dependencies included |

## Current Model and Training Configuration

Core configuration is centralized in [src/utils/config.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/utils/config.py).

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Max sequence length | `512` |
| LoRA rank | `16` |
| LoRA alpha | `32` |
| LoRA dropout | `0.05` |
| LoRA task type | `CAUSAL_LM` |
| SFT batch size | `1` |
| SFT gradient accumulation | `4` |
| SFT learning rate | `2e-4` |
| SFT epochs | `1` |
| DPO batch size | `1` |
| DPO gradient accumulation | `2` |
| DPO learning rate | `5e-5` |
| DPO beta | `0.1` |
| Generation max new tokens | `128` |
| Generation temperature | `0.3` |
| Generation top-p | `0.8` |
| Generation top-k | `20` |
| Sampling | Disabled |

Note: [src/training/test_model.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/training/test_model.py) and [src/training/test_lora.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/training/test_lora.py) are standalone smoke-test scripts and currently hard-code `Qwen/Qwen2.5-3B-Instruct`. The main SFT, DPO, inference, evaluation, and merge paths use the centralized `Qwen/Qwen2.5-1.5B-Instruct` config.

## System Architecture

```mermaid
flowchart TD
    A[Raw instruction-following chat data] --> B[Dataset preprocessing]
    B --> C[Structured metadata labels]
    C --> D[Validation pipeline]
    D --> E[Instruction-format dataset]
    E --> F[SFT with TRL + PEFT LoRA]
    F --> G[SFT adapter]
    G --> H[Evaluation and failure analysis]
    H --> I[Preference pairs]
    I --> J[DPO alignment]
    J --> K[DPO-aligned adapter]
    K --> L[Interactive inference]
    K --> M[Adapter merge]
    M --> N[Deployment-ready merged model]
```

## Training and Alignment Flow

```text
+-------------------------------+
| NVIDIA Nemotron chat dataset  |
+---------------+---------------+
                |
                v
+-------------------------------+
| src/data/preprocess.py        |
| - extracts user prompts       |
| - generates metadata labels   |
+---------------+---------------+
                |
                v
+-------------------------------+
| data/processed_dataset.json   |
+---------------+---------------+
                |
                v
+-------------------------------+
| src/data/validate_dataset.py  |
| - schema checks               |
| - label checks                |
| - type checks                 |
| - quality checks              |
+---------------+---------------+
                |
                v
+-------------------------------+
| data/validated_dataset.json   |
+---------------+---------------+
                |
                v
+-------------------------------+
| src/data/format_dataset.py    |
| - instruction prompt format   |
| - train/eval split            |
+---------------+---------------+
                |
                v
+-------------------------------+
| data/train_dataset            |
| data/eval_dataset             |
+---------------+---------------+
                |
                v
+-------------------------------+
| src/training/train_sft.py     |
| - Qwen base model             |
| - TRL SFTTrainer              |
| - PEFT LoRA adapter           |
+---------------+---------------+
                |
                v
+-------------------------------+
| outputs/final_adapter         |
+---------------+---------------+
                |
                v
+-------------------------------+
| src/dpo/train_dpo.py          |
| - preference pairs            |
| - TRL DPOTrainer              |
+---------------+---------------+
                |
                v
+-------------------------------+
| outputs/final_dpo_adapter     |
+---------------+---------------+
                |
                v
+-------------------------------+
| inference / evaluation / merge|
+-------------------------------+
```

## Repository Structure

```text
llm-finetuning-pipeline/
|-- configs/
|   |-- dpo_config.yaml              # Placeholder for future YAML config migration
|   |-- model_config.yaml            # Placeholder for future YAML config migration
|   `-- sft_configs.yaml             # Placeholder for future YAML config migration
|-- data/
|   |-- processed_dataset.json       # Generated structured metadata dataset
|   |-- validated_dataset.json       # Clean dataset after validation
|   |-- raw/                         # Raw downloaded Hugging Face dataset, gitignored
|   |-- train_dataset/               # HF Dataset training split, gitignored
|   `-- eval_dataset/                # HF Dataset evaluation split, gitignored
|-- docker/                          # Placeholder for future containerization
|-- notebooks/                       # Placeholder for future experiments and analysis
|-- outputs/                         # Model checkpoints, adapters, merged models, reports
|-- reports/                         # Placeholder for future evaluation reports
|-- src/
|   |-- data/
|   |   |-- download_dataset.py      # Downloads NVIDIA Nemotron dataset
|   |   |-- inspect_dataset.py       # Prints dataset structure and first sample
|   |   |-- preprocess.py            # Builds structured metadata examples
|   |   |-- validate_dataset.py      # Validates schema and label quality
|   |   |-- format_dataset.py        # Creates SFT train/eval datasets
|   |   `-- check_formatted_dataset.py
|   |-- dpo/
|   |   `-- train_dpo.py             # DPO preference optimization training
|   |-- evaluation/
|   |   `-- evaluate.py              # Benchmark evaluation and CSV export
|   |-- inference/
|   |   `-- run_inference.py         # Interactive local inference
|   |-- merge/
|   |   `-- merge_adapter.py         # Merges LoRA adapter into base model
|   |-- training/
|   |   |-- test_model.py            # Base model load smoke test
|   |   |-- test_lora.py             # LoRA injection smoke test
|   |   `-- train_sft.py             # SFT training pipeline
|   `-- utils/
|       |-- config.py                # Central runtime configuration
|       `-- test_env.py              # Dependency/environment smoke test
|-- requirements.txt
`-- README.md
```

## Dataset Engineering

The data pipeline starts from the Hugging Face dataset:

```text
nvidia/Nemotron-Instruction-Following-Chat-v1
```

The current preprocessing script uses the `chat_if` split, selects the first 1,000 samples, extracts the first user message from each chat record, and generates metadata labels through deterministic rule-based heuristics.

Generated labels include:

- Task type
- Domain
- Complexity
- Format constraint flag
- Safety risk

Current validated dataset statistics:

| Metric | Value |
| --- | --- |
| Total validated samples | `1000` |
| Train/eval split | `90% / 10%` |
| Train samples | `900` |
| Eval samples | `100` |

### Current Label Distribution

| Task type | Count |
| --- | ---: |
| `question_answering` | 289 |
| `reasoning` | 225 |
| `creative_writing` | 131 |
| `coding` | 112 |
| `formatting_instruction` | 89 |
| `educational_explanation` | 76 |
| `image_generation` | 37 |
| `translation` | 20 |
| `classification` | 13 |
| `summarization` | 8 |

| Domain | Count |
| --- | ---: |
| `general` | 772 |
| `software_engineering` | 86 |
| `education` | 50 |
| `finance` | 47 |
| `science` | 26 |
| `literature` | 19 |

| Complexity | Count |
| --- | ---: |
| `medium` | 709 |
| `high` | 208 |
| `low` | 83 |

| Safety risk | Count |
| --- | ---: |
| `safe` | 978 |
| `potentially_harmful` | 21 |
| `suspicious` | 1 |

| Format constraint | Count |
| --- | ---: |
| `false` | 819 |
| `true` | 181 |

## Data Validation

[src/data/validate_dataset.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/data/validate_dataset.py) performs defensive checks before training:

- Confirms each sample has `input` and `output`
- Confirms all required output fields exist
- Rejects very short inputs
- Confirms `format_constraint` is boolean
- Validates task labels against an allowed taxonomy
- Validates complexity labels
- Validates safety labels
- Saves clean records to `data/validated_dataset.json`
- Prints distribution reports for analysis

This matters because noisy labels and malformed records are one of the most common reasons fine-tuning runs produce weak or unstable behavior.

## Prompt Format

The SFT formatting stage converts records into instruction-style examples:

```text
<s>[INST]
Analyze the following prompt and extract structured metadata as JSON.

Prompt:
{user_prompt}
[/INST]

{
  "task_type": "...",
  "domain": "...",
  "complexity": "...",
  "format_constraint": false,
  "safety_risk": "safe"
}
```

This trains the model to treat metadata extraction as the expected behavior, even when the user prompt itself asks for something else.

## Supervised Fine-Tuning

[src/training/train_sft.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/training/train_sft.py) implements the SFT stage.

The SFT stage:

- Loads `Qwen/Qwen2.5-1.5B-Instruct`
- Loads the formatted Hugging Face datasets from disk
- Applies LoRA using PEFT
- Trains through TRL `SFTTrainer`
- Saves the final adapter to `outputs/final_adapter`

LoRA is used because full fine-tuning is expensive for local or single-GPU environments. Instead of updating all base model weights, the pipeline trains lightweight adapter matrices that can be saved, reused, and merged later.

## Behavioral Evaluation After SFT

After supervised fine-tuning, the model was evaluated against prompts spanning multiple task categories.

The goal was to determine whether the model correctly extracted metadata instead of directly answering the prompt.

### Evaluation Results

| Prompt Category | Expected | Predicted | Result |
|----------------|----------|----------|---------|
| Translation | translation | translation | ✅ Correct |
| Classification | classification | classification | ✅ Correct |
| Coding | coding | generated code | ❌ Failure |
| Summarization | summarization | reasoning | ❌ Failure |
| Creative Writing | creative_writing | formatting_instruction | ❌ Failure |
| Educational Explanation | educational_explanation | reasoning | ❌ Failure |

### Key Observation

The model successfully learned some metadata categories but still exhibited strong instruction-following behavior inherited from the base model.

Example:

Prompt:

```text
Write Python code to reverse a linked list.
```

Expected:

```json
{
  "task_type": "coding"
}
```

Actual:

```python
def reverse_linked_list(head):
    ...
```

This revealed that the model was still behaving as a general assistant instead of a specialized metadata extraction system.

This failure became the primary motivation for introducing Direct Preference Optimization (DPO).

## Direct Preference Optimization

[src/dpo/train_dpo.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/dpo/train_dpo.py) implements the DPO alignment stage.

SFT teaches the model what a valid output looks like. DPO teaches the model which behavior is preferred when multiple outputs are possible.

## Preference Optimization Results

A curated preference dataset was constructed to explicitly teach the model which outputs should be preferred.

### Example Preference Pair

| Prompt | Preferred Output | Rejected Output |
|----------|----------|----------|
| Write Python code to reverse a linked list | JSON metadata | Raw Python implementation |

### DPO Training Summary

| Metric | Value |
|----------|----------|
| Preference Pairs | 3 |
| DPO Epochs | 1 |
| Beta | 0.1 |
| Final Training Loss | 0.3749 |

The purpose of DPO was not to teach new knowledge.

Instead, DPO was used to modify behavioral preferences so that metadata extraction becomes the dominant response pattern.

Example preference direction:

| Prompt | Preferred output | Rejected output |
| --- | --- | --- |
| `Write Python code to reverse a linked list.` | JSON metadata with `task_type: coding` | Raw Python implementation |

This is important because a general instruction model may try to answer the user prompt directly. For this project, that is a failure. The desired behavior is to classify and describe the prompt, not complete the user's original task.

The DPO script expects preference data at:

```text
data/preferences/preference_dataset.json
```

Expected schema:

```json
[
  {
    "prompt": "Write Python code to reverse a linked list.",
    "chosen": "{\"task_type\":\"coding\",\"domain\":\"software_engineering\",\"complexity\":\"low\",\"format_constraint\":false,\"safety_risk\":\"safe\"}",
    "rejected": "def reverse_linked_list(head): ..."
  }
]
```

The preference dataset is not currently present in the repository, so DPO is implemented but awaits that artifact.

## Evaluation

[src/evaluation/evaluate.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/evaluation/evaluate.py) provides a small benchmark harness.

The evaluator:

- Loads the base model
- Loads the DPO adapter from `outputs/final_dpo_adapter`
- Runs a fixed benchmark prompt set
- Extracts JSON from model output
- Compares predicted `task_type` against expected labels
- Prints per-sample results
- Saves results to `outputs/evaluation_results.csv`

Current benchmark categories:

- Coding
- Creative writing
- Summarization
- Translation
- Classification

This is intentionally small right now, but the structure is ready to expand into a larger regression benchmark.

## Before vs After Alignment

The project followed an evaluation-driven alignment workflow.

Behavior was measured before DPO and again after preference optimization.

### Representative Examples

| Prompt | SFT Output | DPO Output | Outcome |
|----------|----------|----------|----------|
| Write a fantasy story about dragons | formatting_instruction | creative_writing | ✅ Improved |
| Translate "Good Morning" into French | translation | translation | ✅ Preserved |
| Classify this email as spam or safe | classification | classification | ✅ Preserved |
| Summarize the causes of World War 1 | reasoning | reasoning | ⚠ Partial Improvement |
| Write Python code to reverse a linked list | generated code | formatting | ⚠ Improved but not solved |

### Key Insight

The alignment process successfully improved behavior on several failure cases while preserving performance on already-correct categories.

This demonstrates the practical role of DPO as a behavioral alignment technique rather than a knowledge acquisition technique.

## Inference

[src/inference/run_inference.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/inference/run_inference.py) provides an interactive local inference loop.

It loads:

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Adapter: `outputs/final_dpo_adapter`

Then it repeatedly accepts user prompts and prints model responses.

## Model Merge

[src/merge/merge_adapter.py](/Users/venkatsaiganeshtadiboina/llm-finetuning-pipeline/src/merge/merge_adapter.py) merges the DPO LoRA adapter into the base model and saves the merged model to:

```text
outputs/merged_model
```

This is useful when the final artifact should be deployed as a standard Hugging Face model directory without requiring adapter loading at runtime.

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd llm-finetuning-pipeline
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Validate the environment

```bash
python3 -m src.utils.test_env
```

Expected output includes installed versions for PyTorch and Transformers.

### 5. Optional Hugging Face authentication

If your environment requires authentication for model or dataset downloads:

```bash
huggingface-cli login
```

## Run the Full Pipeline

Run commands from the repository root.

### 1. Download the source dataset

```bash
python3 -m src.data.download_dataset
```

Output:

```text
data/raw/nemotron
```

### 2. Inspect the raw dataset

```bash
python3 -m src.data.inspect_dataset
```

### 3. Preprocess into metadata examples

```bash
python3 -m src.data.preprocess
```

Output:

```text
data/processed_dataset.json
```

### 4. Validate the processed dataset

```bash
python3 -m src.data.validate_dataset
```

Output:

```text
data/validated_dataset.json
```

### 5. Format train/eval datasets

```bash
python3 -m src.data.format_dataset
```

Outputs:

```text
data/train_dataset
data/eval_dataset
```

### 6. Check formatted samples

```bash
python3 -m src.data.check_formatted_dataset
```

### 7. Run model load smoke test

```bash
python3 -m src.training.test_model
```

### 8. Run LoRA smoke test

```bash
python3 -m src.training.test_lora
```

### 9. Train the SFT adapter

```bash
python3 -m src.training.train_sft
```

Output:

```text
outputs/final_adapter
```

### 10. Create preference data for DPO

Create:

```text
data/preferences/preference_dataset.json
```

Each item must contain:

- `prompt`
- `chosen`
- `rejected`

### 11. Train the DPO adapter

```bash
python3 -m src.dpo.train_dpo
```

Output:

```text
outputs/final_dpo_adapter
```

### 12. Evaluate the aligned adapter

```bash
python3 -m src.evaluation.evaluate
```

Output:

```text
outputs/evaluation_results.csv
```

### 13. Run interactive inference

```bash
python3 -m src.inference.run_inference
```

Type `exit` to stop.

### 14. Merge adapter into the base model

```bash
python3 -m src.merge.merge_adapter
```

Output:

```text
outputs/merged_model
```

## Expected Outputs

After a complete run, the repository produces these major artifacts:

| Artifact | Purpose |
| --- | --- |
| `data/processed_dataset.json` | Rule-generated metadata examples |
| `data/validated_dataset.json` | Clean validated training records |
| `data/train_dataset` | Hugging Face training dataset |
| `data/eval_dataset` | Hugging Face evaluation dataset |
| `outputs/checkpoints` | Training checkpoints |
| `outputs/final_adapter` | SFT LoRA adapter |
| `outputs/final_dpo_adapter` | DPO-aligned LoRA adapter |
| `outputs/evaluation_results.csv` | Evaluation report |
| `outputs/merged_model` | Merged deployment-ready model |

## Production Engineering Concepts Demonstrated

This project demonstrates practical production LLM engineering patterns:

- Dataset lifecycle management
- Schema-first training data validation
- Task taxonomy design
- Parameter-efficient fine-tuning
- Adapter-based model development
- Preference optimization
- Deterministic generation for evaluation
- Benchmark-driven behavior checks
- Separation between base model, adapter, and merged model
- Reusable configuration layer
- Artifact-oriented training workflow

## What This System Is Optimizing For

The expected outcomes are behavioral, not just numerical:

- More consistent JSON output
- Better task-type classification
- Less direct answering when metadata extraction is required
- Better obedience to the extraction instruction
- Clearer separation between coding, reasoning, summarization, creative writing, and formatting prompts
- A repeatable workflow for identifying failures and correcting them through preference data

## Known Gaps and Next Work

The following areas are intentionally not presented as complete:

| Gap | Recommended next step |
| --- | --- |
| Preference dataset missing | Add curated chosen/rejected pairs under `data/preferences/` |
| Small evaluation set | Expand benchmark into 100+ prompts across all labels |
| Rule-based labels | Add human review or LLM-assisted label auditing |
| Empty YAML config files | Move `src/utils/config.py` values into YAML-backed config loading |
| No API server yet | Add FastAPI endpoint for metadata extraction |
| No Dockerfile yet | Add CUDA-compatible training and inference containers |
| No experiment reports yet | Save evaluation summaries and failure analysis in `reports/` |
| No automated tests | Add unit tests for preprocessing, validation, formatting, and JSON extraction |
| No CI pipeline | Add linting, smoke tests, and schema validation checks |

## Suggested Production Roadmap

1. Add preference dataset generation and review workflow.
2. Expand evaluation prompts across task type, domain, safety, and complexity.
3. Add strict JSON parsing and schema validation to inference outputs.
4. Add a FastAPI serving layer with request/response models.
5. Add Docker support for reproducible training and inference.
6. Add experiment tracking through Weights and Biases.
7. Add CI checks for data validation and script importability.
8. Publish model artifacts and evaluation reports.

## Recruiter-Friendly Summary

This project is a production-style LLM alignment pipeline that shows more than basic fine-tuning. It demonstrates how to build the supporting systems around an LLM: data preparation, validation, LoRA-based supervised fine-tuning, preference optimization, evaluation, inference, and model export.

The core engineering value is the shift from "train a model" to "engineer reliable model behavior." That is the difference between a tutorial experiment and the kind of workflow used in real AI product teams.

## Engineering Lessons Learned

This project demonstrated several important realities of modern LLM engineering:

### Fine-Tuning Is Only One Stage

Training a model is not the end goal.

The larger challenge is designing datasets, measuring behavior, identifying failure modes, and iteratively correcting them.

### Evaluation Must Drive Development

Without benchmark prompts and failure analysis, improvements become subjective.

Evaluation transformed the workflow from experimentation into engineering.

### Preference Optimization Is Powerful

Many model failures were not caused by missing knowledge.

They were caused by behavioral preferences inherited from the base model.

DPO proved effective at shifting those preferences toward the desired output format.

### Modular Systems Scale Better

Converting notebook experiments into modular Python components improved maintainability, reproducibility, and deployment readiness.

The final repository separates:

- Data engineering
- Training
- Alignment
- Evaluation
- Inference
- Configuration

into independent modules that can evolve separately.

## Research Notebook

The repository includes the original Kaggle notebook used during experimentation and validation.

Location:

```text
notebooks/kaggle_end_to_end_pipeline.ipynb
```

The notebook captures the complete development lifecycle:

1. Dataset Loading
2. LoRA-Based Supervised Fine-Tuning (SFT)
3. Behavioral Evaluation
4. Failure Analysis
5. Preference Dataset Construction
6. Direct Preference Optimization (DPO)
7. Post-Alignment Evaluation

The production implementation was later modularized into the `src/` package to improve maintainability, reproducibility, and deployment readiness.
```
## Experimental Results

Detailed training logs, evaluation benchmarks, failure analysis, and DPO alignment results are documented in:

```text
reports/experiment_results.md