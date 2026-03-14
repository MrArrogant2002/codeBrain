## Hardware Requirements

### GPU — Primary Compute for Embedding + LLM Inference + Fine-Tuning

| Specification | Recommended        | Minimum (Prototype) |
|---------------|--------------------|---------------------|
| GPU Model     | 2× NVIDIA RTX 4090 | 1× NVIDIA RTX 3090 |
| VRAM per card | 24 GB              | 24 GB |
| Total VRAM    | **48 GB**          | 24 GB |
| CUDA version  | 12.x               | 11.8+ |
| NVLink        | Preferred          | Not required |
| Tensor Cores  | Required           | Required |


**Model VRAM requirements at different precisions:**

| Model               | BF16 Full | 8-bit   | 4-bit (QLoRA) |
|---------------------|-----------|---------|---------------|
| DeepSeek Coder 1.3B | ~3 GB     | ~1.5 GB | ~1 GB |
| GPT-OSS 20B         | ~40 GB    | ~20 GB  | ~12 GB |
| Nemotron Nano 30B   | ~60 GB    | ~30 GB  | ~18 GB |

For the final system running Nemotron Nano 30B at 4-bit: one RTX 4090 handles LLM inference, the second handles embedding generation concurrently.


## Recommended Hardware Configuration

Based on the above analysis, the following configuration is validated against all 10 benchmarks and represents the minimum research-grade setup for CodeBrain:

```
GPU:     2× NVIDIA RTX 4090 (24 GB VRAM each = 48 GB total)
CPU:     AMD Ryzen Threadripper PRO 5975WX (32 cores / 64 threads)
RAM:     128 GB DDR5-4800 (ECC preferred)
Storage: 2 TB PCIe 4.0 NVMe (primary: OS, models, FAISS indexes)
         2 TB PCIe 4.0 NVMe (secondary: datasets, embeddings, repos)
OS:      Ubuntu 22.04 LTS
CUDA:    12.x
```
