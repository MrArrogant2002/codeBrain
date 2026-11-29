# CodeBrain (v1 prototype)

> **Newer version:** [CodeBrain-2.0](https://github.com/MrArrogant2002/CodeBrain-2.0) compares normal RAG with Graph RAG and supports Python and C. This repo is the first single-script prototype.

A retrieval-augmented question-answering script for C codebases. It indexes a repository, finds the code chunks most relevant to a question, and asks an LLM to explain them.

## How it works

`codebrain.py` runs this pipeline:

1. Clone the target repository (default: [TheAlgorithms/C](https://github.com/TheAlgorithms/C)).
2. Collect the `.c` files and split them into 500-character chunks.
3. Embed each chunk with `all-MiniLM-L6-v2` (sentence-transformers).
4. Store the vectors in a FAISS `IndexFlatL2` index.
5. For each question, retrieve the 3 closest chunks and prompt the LLM to explain them.

The LLM is `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, with optional 4-bit loading when `bitsandbytes` is installed.

## Run it

```bash
pip install -r requirements.txt
python codebrain.py
```

The default model is large. [Hardware Requirements.md](Hardware%20Requirements.md) and [gpu-comparision.md](gpu-comparision.md) list what it needs.

## Design notes

| File | Contents |
|---|---|
| [CodeBrain A Research Grade.md](CodeBrain%20A%20Research%20Grade.md) | Vision for a repository-scale code reasoning agent |
| [idea.md](idea.md) | Migration from DeepSeek Coder 1.3B to Nemotron, and the output format |
| [benchmarks.md](benchmarks.md) | Benchmark plan |
