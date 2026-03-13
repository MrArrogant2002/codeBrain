import os
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import faiss
import numpy as np
import torch
from git import Repo
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # Optional dependency for 4-bit loading.
    BitsAndBytesConfig = None


REPO_URL = "https://github.com/TheAlgorithms/C.git"
REPO_DIR = Path("repo")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
TOP_K_RESULTS = 3
CHUNK_SIZE = 500


def clone_repo() -> None:
    if REPO_DIR.exists():
        print(f"Repository already exists at {REPO_DIR}")
        return

    print(f"Cloning repository from {REPO_URL}...")
    Repo.clone_from(REPO_URL, REPO_DIR)


def get_c_files() -> List[Path]:
    files: List[Path] = []
    for root, _, names in os.walk(REPO_DIR):
        for name in names:
            if name.endswith((".c", ".h")):
                files.append(Path(root) / name)
    return files


def load_files(files: Sequence[Path]) -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for path in files:
        try:
            docs.append((str(path), path.read_text(encoding="utf-8", errors="ignore")))
        except OSError as exc:
            print(f"Skipping unreadable file {path}: {exc}", file=sys.stderr)
    return docs


def split_code(text: str, size: int = CHUNK_SIZE) -> List[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def build_dataset(docs: Sequence[Tuple[str, str]]) -> Tuple[List[str], List[str]]:
    chunks: List[str] = []
    meta: List[str] = []
    for file_name, code in docs:
        for part in split_code(code):
            chunks.append(part)
            meta.append(file_name)
    return chunks, meta


def create_embeddings(chunks: Sequence[str]) -> Tuple[SentenceTransformer, np.ndarray]:
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(list(chunks), show_progress_bar=True, convert_to_numpy=True)
    return model, embeddings.astype("float32")


def build_vector_db(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def _use_4bit_quantization() -> bool:
    value = os.getenv("CODEBRAIN_LOAD_IN_4BIT", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def load_llm():
    print(f"Loading LLM: {LLM_MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        # This model is realistically GPU-oriented, but the fallback keeps behavior explicit.
        model_kwargs["torch_dtype"] = torch.float32
        print("CUDA not detected. Loading on CPU may be extremely slow or fail.")

    if _use_4bit_quantization():
        if BitsAndBytesConfig is None:
            raise RuntimeError(
                "CODEBRAIN_LOAD_IN_4BIT is enabled, but bitsandbytes is not installed."
            )
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs.pop("torch_dtype", None)

    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME, **model_kwargs)
    return tokenizer, model


def build_prompt(question: str, code: str) -> str:
    return f"""You are an embedded systems expert analyzing C code.

### Question:
{question}

### Code:
{code}

### Task:
1. Briefly explain what this code does (2-3 sentences).
2. Flag any potential bugs or issues.

Respond in this exact format:
EXPLANATION: <your explanation>
ISSUES: <issues found or "None">
"""


def explain_code(question: str, code: str, tokenizer, model) -> str:
    prompt = build_prompt(question, code)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def print_structured_analysis(explanation: str) -> None:
    icons = {
        "EXPLANATION:": "[Explanation]",
        "ISSUES:": "[Issues]",
    }

    for raw_line in explanation.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        matched_prefix = next((prefix for prefix in icons if line.startswith(prefix)), None)
        if matched_prefix:
            print(f"  {icons[matched_prefix]} {line}")
        else:
            print(f"    {line}")


def query(question: str, embed_model, index, chunks: Sequence[str], meta: Sequence[str], tokenizer, llm) -> None:
    query_embedding = embed_model.encode([question], convert_to_numpy=True).astype("float32")
    _, indices = index.search(query_embedding, TOP_K_RESULTS)

    print("\n" + "=" * 60)
    print(f"  CODEBRAIN RESULTS FOR: {question}")
    print("=" * 60)

    for rank, idx in enumerate(indices[0], start=1):
        code = chunks[idx]
        file_name = meta[idx]

        print(f"\n[Result {rank}]")
        print(f"  File    : {file_name}")
        print("  Snippet :")
        print("-" * 40)
        for line_number, line in enumerate(code.splitlines(), start=1):
            print(f"  {line_number:>3} | {line}")
        print("-" * 40)

        print("\n  Analysis:")
        explanation = explain_code(question, code, tokenizer, llm)
        print_structured_analysis(explanation)
        print("\n" + "-" * 60)


def main() -> None:
    clone_repo()
    files = get_c_files()
    docs = load_files(files)

    if not docs:
        raise RuntimeError("No C source files were found after cloning the repository.")

    chunks, meta = build_dataset(docs)
    embed_model, embeddings = create_embeddings(chunks)
    index = build_vector_db(embeddings)
    tokenizer, llm = load_llm()

    print("\n[Ready] CodeBrain AI is ready.\n")
    print("Tips:")
    print("  - Ask about algorithms, bugs, battery logic, or implementation details.")
    print("  - Type 'exit' to quit.")
    print("  - Set CODEBRAIN_LOAD_IN_4BIT=1 to try 4-bit loading if supported.\n")

    while True:
        try:
            question = input("Ask CodeBrain: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting CodeBrain.")
            break

        if not question:
            continue
        if question.lower() == "exit":
            break

        query(question, embed_model, index, chunks, meta, tokenizer, llm)


if __name__ == "__main__":
    main()
