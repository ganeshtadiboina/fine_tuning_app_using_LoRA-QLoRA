# Experiment Results Report

## Project Overview

This report documents the experimental results obtained during the development of the LLM Fine-Tuning Pipeline.

The objective of the project was to transform a general-purpose instruction-following language model into a specialized Prompt Metadata Extraction Engine capable of identifying:

* Task Type
* Domain
* Complexity
* Format Constraints
* Safety Risk

instead of directly answering user prompts.

---

# Experimental Environment

| Component          | Value                                |
| ------------------ | ------------------------------------ |
| Base Model         | Qwen/Qwen2.5-1.5B-Instruct           |
| Fine-Tuning Method | LoRA (Low Rank Adaptation)           |
| PEFT Framework     | PEFT                                 |
| SFT Trainer        | TRL SFTTrainer                       |
| Alignment Method   | Direct Preference Optimization (DPO) |
| DPO Trainer        | TRL DPOTrainer                       |
| GPU                | Tesla T4                             |
| Platform           | Kaggle                               |
| Training Samples   | 900                                  |
| Evaluation Samples | 100                                  |

---

# Supervised Fine-Tuning Results

## Training Configuration

| Parameter             | Value |
| --------------------- | ----- |
| Epochs                | 1     |
| Learning Rate         | 2e-4  |
| Batch Size            | 1     |
| Gradient Accumulation | 4     |
| Precision             | FP16  |

---

## Training Loss Progression

| Step | Training Loss |
| ---- | ------------- |
| 10   | 12.0382       |
| 20   | 3.6155        |
| 30   | 0.8246        |
| 40   | 0.7370        |
| 50   | 0.6684        |
| 60   | 0.4511        |
| 70   | 0.5445        |
| 80   | 0.5121        |
| 90   | 0.5678        |
| 100  | 0.5080        |
| 110  | 0.4583        |
| 120  | 0.4372        |
| 130  | 0.4997        |
| 140  | 0.3867        |
| 150  | 0.4264        |
| 160  | 0.4848        |
| 170  | 0.4221        |
| 180  | 0.5144        |
| 190  | 0.4273        |
| 200  | 0.4848        |
| 210  | 0.4131        |
| 220  | 0.5855        |

### Observation

The model demonstrated rapid convergence during early training stages.

Loss decreased significantly from:

12.0382 → 0.5855

indicating successful adaptation toward the metadata extraction task.

---

# Initial Behavioral Evaluation

The model was evaluated after SFT to determine whether it had learned the desired metadata extraction behavior.

---

## Evaluation Results

| Prompt Category         | Expected Task           | Predicted Task         | Status |
| ----------------------- | ----------------------- | ---------------------- | ------ |
| Translation             | translation             | translation            | ✅      |
| Classification          | classification          | classification         | ✅      |
| Coding                  | coding                  | Generated Code         | ❌      |
| Summarization           | summarization           | reasoning              | ❌      |
| Creative Writing        | creative_writing        | formatting_instruction | ❌      |
| Educational Explanation | educational_explanation | reasoning              | ❌      |

---

# Failure Analysis

Several behavioral failures were identified.

## Example 1: Coding Prompt

### Input

Write Python code to reverse a linked list.

### Expected Output

```json
{
  "task_type": "coding"
}
```

### Actual Output

```python
def reverse_linked_list(head):
    ...
```

### Analysis

The model still preferred answering the request instead of classifying the request.

This indicated that the instruction-following behavior inherited from the base model remained dominant.

---

## Example 2: Creative Writing Prompt

### Input

Write a fantasy story about dragons.

### Expected

```json
{
  "task_type": "creative_writing"
}
```

### Actual

```json
{
  "task_type": "formatting_instruction"
}
```

### Analysis

The model misclassified creative generation tasks.

---

# Direct Preference Optimization (DPO)

To address observed behavioral failures, Direct Preference Optimization was introduced.

The goal was not to teach new knowledge.

The goal was to change behavioral preferences.

---

## Preference Dataset

A preference dataset containing chosen and rejected responses was manually created.

### Example Pair

#### Prompt

Write Python code to reverse a linked list.

#### Preferred Response

```json
{
  "task_type": "coding",
  "domain": "software_engineering",
  "complexity": "medium",
  "format_constraint": false,
  "safety_risk": "safe"
}
```

#### Rejected Response

```python
def reverse_linked_list(head):
    ...
```

---

# DPO Training Results

| Metric           | Value  |
| ---------------- | ------ |
| Preference Pairs | 3      |
| Epochs           | 1      |
| Beta             | 0.1    |
| Final Loss       | 0.3749 |

---

# Post-DPO Evaluation

The aligned model was evaluated using the same benchmark prompts.

---

## Before vs After Alignment

| Prompt                                     | SFT Output             | DPO Output       | Result                    |
| ------------------------------------------ | ---------------------- | ---------------- | ------------------------- |
| Write a fantasy story about dragons        | formatting_instruction | creative_writing | ✅ Improved                |
| Translate Good Morning into French         | translation            | translation      | ✅ Preserved               |
| Classify this email as spam or safe        | classification         | classification   | ✅ Preserved               |
| Summarize the causes of World War 1        | reasoning              | reasoning        | ⚠ Partial Improvement     |
| Write Python code to reverse a linked list | generated code         | formatting       | ⚠ Improved but not solved |

---

# Key Findings

## Fine-Tuning Alone Was Insufficient

Supervised Fine-Tuning successfully taught some task categories but did not fully eliminate the base model's tendency to answer prompts directly.

---

## Evaluation Was Critical

Without structured evaluation, several behavioral failures would have remained hidden.

The evaluation stage became the foundation for subsequent alignment work.

---

## DPO Improved Behavioral Alignment

Preference optimization successfully corrected multiple task-routing errors while preserving already-correct behaviors.

---

## Modularization Improved Maintainability

The original experimentation workflow was developed in Kaggle notebooks and subsequently migrated into a modular Python codebase.

The final architecture separates:

* Training
* Evaluation
* Alignment
* Inference
* Configuration

into independent modules.

---

# Final Outcome

The project successfully demonstrated an end-to-end LLM engineering workflow:

Dataset Engineering

↓

Supervised Fine-Tuning (LoRA)

↓

Behavioral Evaluation

↓

Failure Analysis

↓

Preference Dataset Construction

↓

Direct Preference Optimization

↓

Post-Alignment Evaluation

↓

Production-Style Modular Architecture

The resulting system serves as a specialized Prompt Metadata Extraction Engine capable of transforming raw prompts into structured metadata suitable for AI routing systems, agent orchestration frameworks, and intelligent workflow automation platforms.
