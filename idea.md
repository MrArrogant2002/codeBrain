# CodeBrain AI — Migration to NVIDIA Nemotron + Clean Output Format

## Overview

This document explains how to upgrade `codebrain.py` from **DeepSeek Coder 1.3B** to **NVIDIA Nemotron-3-Nano-30B-A3B-BF16**, and how to restructure the output for clean, readable results.

---

## 1. Model Swap — What Changes

### Original (DeepSeek Coder 1.3B)

```python
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(
        "deepseek-ai/deepseek-coder-1.3b-instruct"
    )
    model = AutoModelForCausalLM.from_pretrained(
        "deepseek-ai/deepseek-coder-1.3b-instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return tokenizer, model
```

### New (NVIDIA Nemotron-3-Nano-30B)

```python
def load_llm():
    print("Loading LLM: NVIDIA Nemotron-3-Nano-30B...")
    tokenizer = AutoTokenizer.from_pretrained(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    )
    model = AutoModelForCausalLM.from_pretrained(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        torch_dtype=torch.bfloat16,       # Changed: float16 → bfloat16
        trust_remote_code=True,            # Added: required for Nemotron
        device_map="auto"
    )
    return tokenizer, model
```

### Key Differences

| Property | DeepSeek Coder 1.3B | NVIDIA Nemotron-3-Nano-30B |
|---|---|---|
| Size | 1.3B params | 30B params (3B active via MoE) |
| dtype | float16 | bfloat16 |
| trust_remote_code | Not needed | Required |
| VRAM requirement | ~3 GB | ~8–12 GB (sparse MoE) |
| Code reasoning | Basic | Strong (NVIDIA tuned) |

> **Note:** Nemotron uses a Mixture-of-Experts (MoE) architecture — 30B total but only ~3B parameters are active per forward pass. This makes it efficient despite its large size.

---

## 2. Hardware Requirements

Before running, ensure your environment meets:

- **GPU:** NVIDIA GPU with at least 12 GB VRAM (RTX 3080 / A10 / T4 or better)
- **CUDA:** 11.8 or 12.x
- **RAM:** 32 GB system RAM recommended
- **Disk:** ~60 GB free (model weights are large)
- **Python:** 3.10+

For machines with less VRAM, add `load_in_4bit=True` using `bitsandbytes`:

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)

model = AutoModelForCausalLM.from_pretrained(
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    quantization_config=bnb_config,
    trust_remote_code=True,
    device_map="auto"
)
```

---

## 3. Output Formatting — Problem & Fix

### Problem with Current Output

The current `explain_code()` returns the **full decoded output**, which includes:
- The original prompt echoed back
- Raw token output with no structure
- No separation between sections

### Solution — Structured Output with Post-Processing

#### Step 1: Trim the prompt echo

After decoding, strip the prompt from the output since the model echoes it:

```python
def explain_code(question, code, tokenizer, model):
    prompt = f"""You are an embedded systems expert analyzing C code.

### Question:
{question}

### Code:
{code}

### Task:
1. Briefly explain what this code does (2-3 sentences).
2. Identify any BMS (Battery Management System) related logic.
3. Flag any potential bugs or issues.

Respond in this exact format:
EXPLANATION: <your explanation>
BMS LOGIC: <bms logic found or "None">
ISSUES: <issues found or "None">
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.2,          # Lower = more focused output
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode only NEW tokens (not the prompt)
    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return answer.strip()
```

#### Step 2: Clean display in `query()`

```python
def query(question, embed_model, index, chunks, meta, tokenizer, llm):
    q = embed_model.encode([question])
    D, I = index.search(np.array(q), 3)

    print("\n" + "="*60)
    print(f"  CODEBRAIN RESULTS FOR: {question}")
    print("="*60)

    for rank, idx in enumerate(I[0], start=1):
        code = chunks[idx]
        file = meta[idx]

        print(f"\n[Result {rank}]")
        print(f"  File    : {file}")
        print(f"  Snippet :")
        print("-"*40)
        # Print code with line numbers
        for i, line in enumerate(code.splitlines(), 1):
            print(f"  {i:>3} | {line}")
        print("-"*40)

        print("\n  Analysis:")
        explanation = explain_code(question, code, tokenizer, llm)

        # Parse structured output
        for line in explanation.splitlines():
            line = line.strip()
            if line.startswith("EXPLANATION:"):
                print(f"  📄 {line}")
            elif line.startswith("BMS LOGIC:"):
                print(f"  🔋 {line}")
            elif line.startswith("ISSUES:"):
                print(f"  ⚠️  {line}")
            elif line:
                print(f"      {line}")

        print("\n" + "-"*60)
```

---

## 4. Full Updated `codebrain.py`

Below is the complete modified version of the file with all changes applied:

```python
import os
import numpy as np
import faiss
import torch
from git import Repo
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO_URL = "https://github.com/TheAlgorithms/C.git"
REPO_DIR = "repo"


def clone_repo():
    if not os.path.exists(REPO_DIR):
        print("Cloning repository...")
        Repo.clone_from(REPO_URL, REPO_DIR)
    else:
        print("Repository already exists")


def get_c_files():
    files = []
    for root, dirs, fs in os.walk(REPO_DIR):
        for f in fs:
            if f.endswith(".c") or f.endswith(".h"):
                files.append(os.path.join(root, f))
    return files


def load_files(files):
    docs = []
    for f in files:
        try:
            with open(f, "r", encoding="utf8", errors="ignore") as file:
                docs.append((f, file.read()))
        except Exception:
            pass
    return docs


def split_code(text, size=500):
    return [text[i:i+size] for i in range(0, len(text), size)]


def build_dataset(docs):
    chunks, meta = [], []
    for file, code in docs:
        for part in split_code(code):
            chunks.append(part)
            meta.append(file)
    return chunks, meta


def create_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks, show_progress_bar=True)
    return model, embeddings


def build_vector_db(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index


def load_llm():
    print("Loading NVIDIA Nemotron-3-Nano-30B...")
    tokenizer = AutoTokenizer.from_pretrained(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    )
    model = AutoModelForCausalLM.from_pretrained(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto"
    )
    return tokenizer, model


def explain_code(question, code, tokenizer, model):
    prompt = f"""You are an embedded systems expert analyzing C code.

### Question:
{question}

### Code:
{code}

### Task:
1. Briefly explain what this code does (2-3 sentences).
2. Identify any BMS (Battery Management System) related logic.
3. Flag any potential bugs or issues.

Respond in this exact format:
EXPLANATION: <your explanation>
BMS LOGIC: <bms logic found or "None">
ISSUES: <issues found or "None">
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def query(question, embed_model, index, chunks, meta, tokenizer, llm):
    q = embed_model.encode([question])
    D, I = index.search(np.array(q), 3)

    print("\n" + "="*60)
    print(f"  CODEBRAIN RESULTS FOR: {question}")
    print("="*60)

    for rank, idx in enumerate(I[0], start=1):
        code = chunks[idx]
        file = meta[idx]

        print(f"\n[Result {rank}]")
        print(f"  File    : {file}")
        print(f"  Snippet :")
        print("-"*40)
        for i, line in enumerate(code.splitlines(), 1):
            print(f"  {i:>3} | {line}")
        print("-"*40)
        print("\n  Analysis:")

        explanation = explain_code(question, code, tokenizer, llm)
        for line in explanation.splitlines():
            line = line.strip()
            if line.startswith("EXPLANATION:"):
                print(f"  📄 {line}")
            elif line.startswith("BMS LOGIC:"):
                print(f"  🔋 {line}")
            elif line.startswith("ISSUES:"):
                print(f"  ⚠️  {line}")
            elif line:
                print(f"      {line}")

        print("\n" + "-"*60)


def main():
    clone_repo()
    files = get_c_files()
    docs = load_files(files)
    chunks, meta = build_dataset(docs)
    embed_model, embeddings = create_embeddings(chunks)
    index = build_vector_db(embeddings)
    tokenizer, llm = load_llm()

    print("\n✅ CodeBrain AI Ready (Nemotron-3-Nano-30B)\n")

    while True:
        q = input("Ask CodeBrain: ").strip()
        if q.lower() == "exit":
            break
        query(q, embed_model, index, chunks, meta, tokenizer, llm)


if __name__ == "__main__":
    main()
```

---

## 5. Running the Code

### Install dependencies

```bash
pip install transformers accelerate faiss-cpu sentence-transformers gitpython torch
# Optional: for 4-bit quantization
pip install bitsandbytes
```

### Run

```bash
python codebrain.py
```

### Sample Output

```
======================================================
  CODEBRAIN RESULTS FOR: battery charging logic
======================================================

[Result 1]
  File    : repo/battery/bms.c
  Snippet :
----------------------------------------
    1 | void charge_control(float voltage, float current) {
    2 |     if (voltage >= MAX_VOLTAGE) {
    3 |         stop_charging();
    4 |     }
----------------------------------------

  Analysis:
  📄 EXPLANATION: This function monitors voltage and halts charging when max threshold is exceeded.
  🔋 BMS LOGIC: Overvoltage cutoff — standard BMS protection mechanism.
  ⚠️  ISSUES: No current-based cutoff (CC/CV missing). Race condition possible if stop_charging() is async.

------------------------------------------------------------
```

---

## 6. Summary of All Changes

| Area | Change |
|---|---|
| Model ID | `deepseek-ai/deepseek-coder-1.3b-instruct` → `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` |
| dtype | `torch.float16` → `torch.bfloat16` |
| trust_remote_code | Not set → `True` (required) |
| Prompt format | Unstructured → Structured with labeled sections |
| Output decoding | Full sequence → New tokens only (no prompt echo) |
| Display | Raw print → Numbered results with file, code, labeled analysis |
| Generation params | Default → `temperature=0.2`, `do_sample=True` for focused output |